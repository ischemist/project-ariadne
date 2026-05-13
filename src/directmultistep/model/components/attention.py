from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from directmultistep.exceptions import ModelConfigurationError, ModelRuntimeError
from directmultistep.model.components.rope import RotaryEmbedding

Tensor = torch.Tensor


class MultiHeadAttentionLayer(nn.Module):
    """
    Standard Multi-Head Attention layer with optional RoPE.
    """

    def __init__(
        self,
        hid_dim: int,
        n_heads: int,
        dropout: float,
        attn_bias: bool,
        context_window: int,
        use_rope: bool = False,
    ):
        super().__init__()

        if hid_dim % n_heads != 0:
            raise ModelConfigurationError(
                f"model dim D={hid_dim} must be divisible by n_heads H={n_heads}",
                context={"hid_dim": hid_dim, "n_heads": n_heads},
            )

        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads  # K = D // H or H * K = D

        self.query = nn.Linear(hid_dim, hid_dim, bias=attn_bias)
        self.key = nn.Linear(hid_dim, hid_dim, bias=attn_bias)
        self.value = nn.Linear(hid_dim, hid_dim, bias=attn_bias)

        self.projection = nn.Linear(hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryEmbedding(self.head_dim, max_seq_len=context_window)

    def forward(
        self,
        query_BLD: Tensor,
        key_BMD: Tensor,
        value_BMD: Tensor,
        mask_B1LM: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """
        Forward pass for MHA.

        Args:
            query_BLD: Query tensor of shape (B, L, D).
            key_BMD: Key tensor of shape (B, M, D).
            value_BMD: Value tensor of shape (B, M, D).
            mask_B11M: Attention mask of shape (B, 1, 1, M) or similar broadcastable shape.
            past_key_value: Tuple of (past_key, past_value) tensors, used for caching.

        Returns:
            A tuple of (output tensor of shape (B, L, D), (present_key, present_value)).
        """
        B, L, _ = query_BLD.shape
        _, M, _ = key_BMD.shape

        # 1. project inputs
        Q_BLD = self.query(query_BLD)
        K_BMD = self.key(key_BMD)
        V_BMD = self.value(value_BMD)

        # 2. reshape and permute for multi-head format
        # (B, L, D) -> (B, L, H, K) -> (B, H, L, K)
        Q_BHLK = Q_BLD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        K_BHMK = K_BMD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        V_BHMK = V_BMD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        if past_key_value is not None:
            past_k_BHMK, past_v_BHMK = past_key_value
            if past_k_BHMK.shape[2] != past_v_BHMK.shape[2]:
                raise ModelRuntimeError(
                    "past key and value must have the same sequence length.",
                    context={
                        "past_key_length": past_k_BHMK.shape[2],
                        "past_value_length": past_v_BHMK.shape[2],
                    },
                )
            # concatenate new keys/values with cached ones along the sequence dimension
            K_BHMK = torch.cat([past_k_BHMK, K_BHMK], dim=2)
            V_BHMK = torch.cat([past_v_BHMK, V_BHMK], dim=2)

        present_key_value = (K_BHMK, V_BHMK)

        # 3. apply rotary positional encoding
        if self.use_rope:
            # determine position_ids based on whether we're using a cache
            # # if cache exists, new queries are at position `cache_len`. keys are from 0 to `cache_len + new_len - 1`.
            cache_len = past_key_value[0].shape[2] if past_key_value is not None else 0
            pos_ids_q = torch.arange(cache_len, cache_len + L, device=Q_BHLK.device).unsqueeze(0)
            pos_ids_k = torch.arange(0, K_BHMK.shape[2], device=K_BHMK.device).unsqueeze(0)
            Q_BHLK, K_BHMK = self.rope(Q_BHLK, K_BHMK, position_ids_q=pos_ids_q, position_ids_k=pos_ids_k)
            Q_BHLK = Q_BHLK.contiguous()
            K_BHMK = K_BHMK.contiguous()

        # 4. compute attention using fused, memory-efficient implementation
        # F.sdpa handles causal masking and dropout internally.

        # during generation with a kv cache, L=1 and M > 1, so is_causal would be false.
        # the mask must be constructed correctly by the top-level model component.
        use_internal_causal_mask = mask_B1LM is None
        attn_output_BHLK = F.scaled_dot_product_attention(
            query=Q_BHLK,
            key=K_BHMK,
            value=V_BHMK,
            attn_mask=mask_B1LM if not use_internal_causal_mask else None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=use_internal_causal_mask,
        )

        # 5. reshape and project back to model dimension
        # (B, H, L, K) -> (B, L, H, K) -> (B, L, D)
        attn_output_BLD = attn_output_BHLK.permute(0, 2, 1, 3).contiguous().view(B, L, self.hid_dim)
        projected_output_BLD = self.projection(attn_output_BLD)
        return cast(Tensor, projected_output_BLD), present_key_value
