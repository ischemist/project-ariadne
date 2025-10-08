import torch
import torch.nn as nn

from directmultistep.exceptions import ModelConfigurationError, ModelRuntimeError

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

    def __init__(self, head_dim: int, base: int = 10000) -> None:
        """
        Args:
            head_dim: Dimension of the embedding (must be even), same as head dim K.
            base: The base for frequency calculation.
        """
        super().__init__()
        self.inv_freq: Tensor
        if head_dim % 2 != 0:
            raise ModelConfigurationError(f"RoPE dimension K={head_dim} must be even")

        self.head_dim = head_dim
        self.base = base

        # θ_i = 1 / (base^(2i / head_dim))
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        # Step size of 2 selects even indices for RoPE frequency pairs
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # cache for computed sin/cos values
        self._seq_len_cached: int = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None

    def _update_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        """updates the cache if the new sequence length is greater than the cached one."""
        if seq_len > self._seq_len_cached:
            self._seq_len_cached = seq_len
            t = torch.arange(seq_len, device=device, dtype=dtype)
            # freqs.shape: (S, P/2)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            # emb.shape: (S, P)
            emb = freqs.repeat_interleave(2, dim=-1)
            # now emb.shape: (S, P) and emb[m] is [m*theta_0, m*theta_0, m*theta_1, m*theta_1, ...]
            self._cos_cached = emb.cos()
            self._sin_cached = emb.sin()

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

        # 1. Start with the actual sequence lengths
        max_len_needed = max(L, M)

        # 2. If position_ids are provided, they might require an even larger cache
        if position_ids_q is not None:
            # .max() can be empty on zero-length tensors, default to -1
            max_pos_q = int(position_ids_q.max().item() if position_ids_q.numel() > 0 else -1)
            max_len_needed = max(max_len_needed, max_pos_q + 1)

        if position_ids_k is not None:
            max_pos_k = int(position_ids_k.max().item() if position_ids_k.numel() > 0 else -1)
            max_len_needed = max(max_len_needed, max_pos_k + 1)

        # Now, update the cache with the correctly determined required length
        self._update_cos_sin_cache(max_len_needed, q_BHLK.device, q_BHLK.dtype)

        if self._cos_cached is None or self._sin_cached is None:
            # this should never happen bc of the update call above
            raise ModelRuntimeError("RoPE cache not initialized")

        # If position_ids are not provided, create them for the full sequence length
        if position_ids_q is None:
            position_ids_q = torch.arange(L, device=q_BHLK.device).unsqueeze(0)
        if position_ids_k is None:
            position_ids_k = torch.arange(M, device=k_BHMK.device).unsqueeze(0)

        # Gather the correct sin/cos values based on position IDs
        cos_q = self._cos_cached[position_ids_q].unsqueeze(1)  # (B, 1, L, K)
        sin_q = self._sin_cached[position_ids_q].unsqueeze(1)  # (B, 1, L, K)
        cos_k = self._cos_cached[position_ids_k].unsqueeze(1)  # (B, 1, M, K)
        sin_k = self._sin_cached[position_ids_k].unsqueeze(1)  # (B, 1, M, K)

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
