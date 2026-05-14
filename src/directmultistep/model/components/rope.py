import torch
import torch.nn as nn

from directmultistep.exceptions import ModelConfigurationError

type Tensor = torch.Tensor


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Implements the rotary position embedding from the RoFormer paper.
    https://arxiv.org/abs/2104.09864

    Shape suffix convention:
        S: sequence length
        P: position dimension (same as head dim, K)
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: int = 10000) -> None:
        """
        Args:
            head_dim: Dimension of the embedding (must be even), same as head dim K.
            base: The base for frequency calculation.
        """
        super().__init__()
        self.inv_freq: Tensor
        if head_dim % 2 != 0:
            raise ModelConfigurationError(
                f"RoPE dimension K={head_dim} must be even",
                context={"head_dim": head_dim},
            )

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        # θ_i = 1 / (base^(2i / head_dim))
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # Step size of 2 selects even indices for RoPE frequency pairs
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.cos_cached: Tensor
        self.sin_cached: Tensor

        # pre-compute the sin/cos tables for the max sequence length.
        t = torch.arange(max_seq_len)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = freqs.repeat_interleave(2, dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        q_BHLK: Tensor,
        k_BHMK: Tensor,
        position_ids_q: Tensor | None = None,
        position_ids_k: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Apply RoPE to query and key tensors.

        Args:
            q_BHLK: Query tensor of shape (B, H, L, K).
            k_BHMK: Key tensor of shape (B, H, M, K).
            position_ids_q: Optional tensor of shape (B, L) specifying the absolute
                positions of each query token. If None, positions are assumed to be
                the sequential range [0, 1, ..., L-1]. This is crucial for
                correctly handling KV caches in generation.
            position_ids_k: Optional tensor of shape (B, M) specifying the absolute
                positions of each key token. If None, positions are assumed to be
                the sequential range [0, 1, ..., M-1].

        Returns:
            Tuple of rotated query and key tensors.
        """
        L = q_BHLK.shape[2]
        M = k_BHMK.shape[2]

        # If position_ids are not provided, create them for the full sequence length
        if position_ids_q is None:
            position_ids_q = torch.arange(L, device=q_BHLK.device).unsqueeze(0)
        if position_ids_k is None:
            position_ids_k = torch.arange(M, device=k_BHMK.device).unsqueeze(0)

        # Gather the correct sin/cos values based on position IDs
        cos_q = self.cos_cached[position_ids_q].unsqueeze(1)  # (B, 1, L, K)
        sin_q = self.sin_cached[position_ids_q].unsqueeze(1)  # (B, 1, L, K)
        cos_k = self.cos_cached[position_ids_k].unsqueeze(1)  # (B, 1, M, K)
        sin_k = self.sin_cached[position_ids_k].unsqueeze(1)  # (B, 1, M, K)

        # apply rotation to q and k using their respective sequence lengths
        q_rotated_BHLK = self._apply_rotary(q_BHLK, cos_q, sin_q)
        k_rotated_BHMK = self._apply_rotary(k_BHMK, cos_k, sin_k)
        return q_rotated_BHLK, k_rotated_BHMK

    @staticmethod
    def _apply_rotary(x_BHSK: Tensor, cos_B1SK: Tensor, sin_B1SK: Tensor) -> Tensor:
        """
        Applies the rotary embedding to the input tensor x using pre-gathered cos/sin tensors.

        Args:
            x_BHSK: Input tensor, shape (B, H, S, K).
            cos_B1SK: Cosine tensor, already sliced and shaped for broadcasting, shape (B, 1, S, K).
            sin_B1SK: Sine tensor, already sliced and shaped for broadcasting, shape (B, 1, S, K).

        Returns:
            Rotated tensor of the same shape as input.
        """
        x_even = x_BHSK[..., ::2]
        x_odd = x_BHSK[..., 1::2]
        x_rotated_interleaved = torch.stack([-x_odd, x_even], dim=-1)
        x_rotated = x_rotated_interleaved.flatten(start_dim=-2)

        return x_BHSK * cos_B1SK + x_rotated * sin_B1SK
