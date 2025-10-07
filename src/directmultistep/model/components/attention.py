from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from directmultistep.exceptions import ModelConfigurationError
from directmultistep.model.components.rope import RotaryEmbedding

Tensor = torch.Tensor


class MultiHeadAttentionLayer(nn.Module):
    """
    Standard Multi-Head Attention layer with optional RoPE.

    Shape suffixes convention:
        B: batch size
        T: target/query sequence length
        M: memory/context sequence length (for key/value)
        D: model dimension
        H: number of attention heads
        K: size of each attention key/query/value head (d_head)
    """

    def __init__(
        self,
        hid_dim: int,
        n_heads: int,
        dropout: float,
        attn_bias: bool,
        use_rope: bool = False,
    ):
        super().__init__()

        if hid_dim % n_heads != 0:
            raise ModelConfigurationError(f"model dim D={hid_dim} must be divisible by n_heads H={n_heads}")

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
            self.rope = RotaryEmbedding(self.head_dim)

    def forward(
        self,
        query_BTD: Tensor,
        key_BMD: Tensor,
        value_BMD: Tensor,
        mask_B11M: Tensor | None = None,
    ) -> Tensor:
        """
        Forward pass for MHA.

        Args:
            query_BTD: Query tensor of shape (B, T, D).
            key_BMD: Key tensor of shape (B, M, D).
            value_BMD: Value tensor of shape (B, M, D).
            mask_B11M: Attention mask of shape (B, 1, 1, M) or similar broadcastable shape.

        Returns:
            The output tensor of shape (B, T, D).
        """
        B, T, _ = query_BTD.shape
        _, M, _ = key_BMD.shape

        # 1. project inputs
        Q_BLD = self.query(query_BTD)
        K_BMD = self.key(key_BMD)
        V_BMD = self.value(value_BMD)

        # 2. reshape and permute for multi-head format
        # (B, T, D) -> (B, T, H, K) -> (B, H, T, K)
        Q_BHTK = Q_BLD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K_BHMK = K_BMD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V_BHMK = V_BMD.view(B, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        # 3. apply rotary positional encoding
        if self.use_rope:
            Q_BHTK, K_BHMK = self.rope(Q_BHTK, K_BHMK)

        # 4. compute attention using fused, memory-efficient implementation
        # F.sdpa handles causal masking and dropout internally.
        is_causal = mask_B11M is None and T == M  # common case for decoder self-attention
        attn_output_BHTK = F.scaled_dot_product_attention(
            query=Q_BHTK,
            key=K_BHMK,
            value=V_BHMK,
            attn_mask=mask_B11M,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=is_causal,
        )

        # 5. reshape and project back to model dimension
        # (B, H, T, K) -> (B, T, H, K) -> (B, T, D)
        attn_output_BTD = attn_output_BHTK.permute(0, 2, 1, 3).contiguous().view(B, T, self.hid_dim)
        output_BTD = cast(Tensor, self.projection(attn_output_BTD))
        return output_BTD
