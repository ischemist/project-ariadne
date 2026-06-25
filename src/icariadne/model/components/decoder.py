from typing import cast

import torch
import torch.nn as nn

from icariadne.model.components.attention import MultiHeadAttentionLayer
from icariadne.model.components.moe import FFN, SparseMoE

type Tensor = torch.Tensor

activation_dict = {
    "relu": nn.ReLU(),
    "gelu": nn.GELU(),
    # if you add swiglu, it would go here, but FFN would need to support it
}


class TransformerBlock(nn.Module):
    """A single, pre-layernorm transformer block."""

    def __init__(
        self,
        hid_dim: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        attn_bias: bool,
        context_window: int,
        ff_bias: bool = False,
    ):
        super().__init__()
        self.ln_1 = nn.RMSNorm(hid_dim)
        self.ln_2 = nn.RMSNorm(hid_dim)
        self.attention = MultiHeadAttentionLayer(
            hid_dim=hid_dim,
            n_heads=n_heads,
            dropout=dropout,
            attn_bias=attn_bias,
            use_rope=True,
            context_window=context_window,
        )

        self.mlp: nn.Module = FFN(hid_dim=hid_dim, ff_mult=ff_mult, dropout=dropout, bias=ff_bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x_BLD: Tensor, attn_mask_B1LL: Tensor, past_key_value: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor | None]:
        normed_x_BLD = self.ln_1(x_BLD)
        attn_output_BLD, present_key_value = self.attention(
            normed_x_BLD, normed_x_BLD, normed_x_BLD, attn_mask_B1LL, past_key_value=past_key_value
        )
        x_BLD = x_BLD + self.dropout(attn_output_BLD)

        normed_x_BLD = self.ln_2(x_BLD)
        ff_output_BLD = self.mlp(normed_x_BLD)
        x_BLD = x_BLD + self.dropout(ff_output_BLD)
        return x_BLD, present_key_value, None


class MoETransformerBlock(TransformerBlock):
    """A pre-ln transformer block that uses a Sparse Mixture-of-Experts layer."""

    def __init__(
        self,
        hid_dim: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        attn_bias: bool,
        n_experts: int,
        top_k: int,
        capacity_factor: float,
        context_window: int,
    ):
        super().__init__(
            hid_dim=hid_dim,
            n_heads=n_heads,
            ff_mult=ff_mult,
            dropout=dropout,
            attn_bias=attn_bias,
            context_window=context_window,
        )
        # override the mlp with the moe version
        self.mlp = SparseMoE(
            hid_dim=hid_dim,
            n_experts=n_experts,
            top_k=top_k,
            ff_mult=ff_mult,
            dropout=dropout,
            capacity_factor=capacity_factor,
        )

    def forward(
        self, x_BLD: Tensor, attn_mask_B1LL: Tensor, past_key_value: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor | None]:
        """forward pass for the moe block, returning auxiliary moe loss data."""
        normed_x_BLD = self.ln_1(x_BLD)
        attn_output_BLD, present_key_value = self.attention(
            normed_x_BLD, normed_x_BLD, normed_x_BLD, attn_mask_B1LL, past_key_value=past_key_value
        )
        x_BLD = x_BLD + self.dropout(attn_output_BLD)

        normed_x_BLD = self.ln_2(x_BLD)
        # self.mlp is a SparseMoE, which returns a tuple
        ff_output_BLD, router_gates_BLE = self.mlp(normed_x_BLD)
        x_BLD = x_BLD + self.dropout(ff_output_BLD)
        return x_BLD, present_key_value, router_gates_BLE


class Decoder(nn.Module):
    """The full decoder-only transformer model (Pre-LN, RoPE only)."""

    def __init__(
        self,
        vocab_dim: int,
        hid_dim: int,
        n_layers: int,
        n_heads: int,
        ff_mult: int,
        dropout: float,
        attn_bias: bool,
        context_window: int,
        n_experts: int = 0,
        top_k: int = 0,
        capacity_factor: float = 1.25,
        use_abs_pos: bool = False,
        use_prefix_lm: bool = True,
        n_confidence_labels: int = 0,
    ):
        super().__init__()
        self.tok_embedding = nn.Embedding(vocab_dim, hid_dim)
        self.use_abs_pos = use_abs_pos
        self.use_prefix_lm = use_prefix_lm
        if self.use_abs_pos:
            self.pos_embedding = nn.Embedding(context_window, hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = hid_dim**0.5
        self._causal_mask_cache: dict[tuple[str, int, int], Tensor] = {}
        self._position_ids_cache: dict[tuple[str, int, int], Tensor] = {}

        layers: list[nn.Module] = []
        for _ in range(n_layers):
            if n_experts > 0:
                layers.append(
                    MoETransformerBlock(
                        hid_dim=hid_dim,
                        n_heads=n_heads,
                        ff_mult=ff_mult,
                        dropout=dropout,
                        attn_bias=attn_bias,
                        n_experts=n_experts,
                        top_k=top_k,
                        capacity_factor=capacity_factor,
                        context_window=context_window,
                    )
                )
            else:
                layers.append(
                    TransformerBlock(
                        hid_dim=hid_dim,
                        n_heads=n_heads,
                        ff_mult=ff_mult,
                        dropout=dropout,
                        attn_bias=attn_bias,
                        context_window=context_window,
                    )
                )
        self.layers = nn.ModuleList(layers)

        self.final_ln = nn.RMSNorm(hid_dim)
        self.lm_head = nn.Linear(hid_dim, vocab_dim, bias=False)
        self.confidence_head = nn.Linear(hid_dim, n_confidence_labels) if n_confidence_labels > 0 else None

    @property
    def device(self) -> torch.device:
        """returns the device the model's parameters are on."""
        # this is a robust way to get the device, assuming the model has parameters.
        return next(self.parameters()).device

    def _device_cache_key(self, device: torch.device, length: int) -> tuple[str, int, int]:
        return (device.type, device.index if device.index is not None else -1, length)

    def _get_position_ids(self, length: int, device: torch.device) -> Tensor:
        cache_key = self._device_cache_key(device, length)
        cached = self._position_ids_cache.get(cache_key)
        if cached is None:
            cached = torch.arange(length, device=device)
            self._position_ids_cache[cache_key] = cached
        return cached

    def _get_causal_mask(self, length: int, device: torch.device) -> Tensor:
        cache_key = self._device_cache_key(device, length)
        cached = self._causal_mask_cache.get(cache_key)
        if cached is None:
            cached = torch.tril(torch.ones(length, length, device=device, dtype=torch.bool))
            self._causal_mask_cache[cache_key] = cached
        return cached

    def forward(
        self,
        input_ids_BL: Tensor,
        padding_mask_BL: Tensor | None = None,
        past_key_values: list[tuple[Tensor, Tensor]] | None = None,
        use_cache: bool = False,
        prompt_lengths_B: Tensor | None = None,
        return_layer_states: int | None = None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]] | None, list[Tensor], Tensor | None]:
        B, L = input_ids_BL.shape
        device = input_ids_BL.device
        position_ids_L = self._get_position_ids(L, device)

        tok_emb_BLD = self.tok_embedding(input_ids_BL) * self.scale
        if self.use_abs_pos:
            pos_emb_BLD = self.pos_embedding(position_ids_L.unsqueeze(0).expand(B, -1))
            x_BLD = self.dropout(tok_emb_BLD + pos_emb_BLD)
        else:
            x_BLD = self.dropout(tok_emb_BLD)

        # 1. create standard causal mask
        causal_mask_LL = self._get_causal_mask(L, device)

        # 2. if prompt_lengths are given, create a bidirectional mask for the prompt part
        if self.use_prefix_lm and prompt_lengths_B is not None:
            prompt_mask_BL = position_ids_L.unsqueeze(0).expand(B, -1) < prompt_lengths_B.unsqueeze(-1)
            # (B, L, 1) & (B, 1, L) -> (B, L, L)
            bidirectional_prompt_mask_BLL = prompt_mask_BL.unsqueeze(2) & prompt_mask_BL.unsqueeze(1)
            final_causal_mask_BLL = causal_mask_LL.unsqueeze(0) | bidirectional_prompt_mask_BLL
        else:
            final_causal_mask_BLL = causal_mask_LL.unsqueeze(0)

        if padding_mask_BL is None:
            # if no padding mask provided, assume all tokens are valid
            padding_mask_BL = torch.ones(B, L, device=device, dtype=torch.bool)

        # 3. combine with padding mask
        combined_mask_BLL = padding_mask_BL.unsqueeze(1) & final_causal_mask_BLL
        attn_mask_B1LL = combined_mask_BLL.unsqueeze(1)

        # --- THE FIX ---
        # if we are using a kv cache, the key/value sequence length (M) is different
        # from the query sequence length (L). the mask must be explicitly expanded
        # to the correct size to avoid a non-contiguous broadcast inside F.sdpa.
        if past_key_values is not None:
            M = past_key_values[0][0].shape[2] + L
            if attn_mask_B1LL.shape[3] != M:
                # this happens during generation when L=1
                attn_mask_B1LL = attn_mask_B1LL.expand(B, 1, L, M)
        # --- END FIX ---

        present_key_values: list[tuple[Tensor, Tensor]] = []
        aux_outputs: list[Tensor] = []
        hidden_states_to_return: Tensor | None = None

        for i, layer in enumerate(self.layers):
            past_kv_for_layer = past_key_values[i] if past_key_values is not None else None
            # layer returns x, kv_cache, and optional aux_data
            x_BLD, present_kv_for_layer, aux_data = layer(
                x_BLD,
                attn_mask_B1LL,
                past_key_value=past_kv_for_layer,
            )
            if use_cache:
                present_key_values.append(present_kv_for_layer)
            if aux_data is not None:
                aux_outputs.append(aux_data)

            # check if we should return hidden states from this layer
            if return_layer_states is not None and return_layer_states == i:
                hidden_states_to_return = x_BLD.clone()

        x_BLD = self.final_ln(x_BLD)

        # check if we should return final hidden states (after final_ln, before lm_head)
        if return_layer_states == -1:
            hidden_states_to_return = x_BLD.clone()

        logits_BLV = self.lm_head(x_BLD)

        output_cache = present_key_values if use_cache else None
        return cast(Tensor, logits_BLV), output_cache, aux_outputs, hidden_states_to_return

    def confidence_logits(
        self,
        input_ids_BL: Tensor,
        padding_mask_BL: Tensor | None = None,
        prompt_lengths_B: Tensor | None = None,
        pooling: str = "last",
    ) -> Tensor:
        """compute sequence-level confidence logits from final hidden states."""
        if self.confidence_head is None:
            raise RuntimeError("confidence head is not configured for this model.")

        _, _, _, hidden_states_BLD = self.forward(
            input_ids_BL=input_ids_BL,
            padding_mask_BL=padding_mask_BL,
            prompt_lengths_B=prompt_lengths_B,
            return_layer_states=-1,
        )
        if hidden_states_BLD is None:
            raise RuntimeError("final hidden states were not returned.")
        if padding_mask_BL is None:
            padding_mask_BL = torch.ones(input_ids_BL.shape, device=input_ids_BL.device, dtype=torch.bool)

        if pooling == "last":
            last_indices_B = torch.clamp(padding_mask_BL.sum(dim=1) - 1, min=0)
            pooled_BD = hidden_states_BLD[
                torch.arange(input_ids_BL.size(0), device=input_ids_BL.device), last_indices_B
            ]
        elif pooling == "mean":
            mask_BLD = padding_mask_BL.unsqueeze(-1).to(dtype=hidden_states_BLD.dtype)
            pooled_BD = (hidden_states_BLD * mask_BLD).sum(dim=1) / torch.clamp(mask_BLD.sum(dim=1), min=1.0)
        else:
            raise ValueError(f"unknown confidence pooling mode: {pooling}")

        return self.confidence_head(pooled_BD)
