from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as torch_F

type Tensor = torch.Tensor


class FFN(nn.Module):
    """SwiGLU Positionwise feedforward layer.

    Applies a two-layer feedforward network to the input.
    implements the swiglu activation function from https://arxiv.org/abs/2002.05202
    """

    def __init__(self, hid_dim: int, ff_mult: int, dropout: float, bias: bool = True):
        """Initializes the PositionwiseFeedforwardLayer.

        Args:
            hid_dim: The hidden dimension size (D).
            ff_mult: The feed-forward expansion factor.
            dropout: The dropout rate.
            bias: whether to use bias in the linear layers.
        """
        super().__init__()

        # ff_dim calculation from llama paper (appendix a)
        ff_dim = int(2 * (ff_mult * hid_dim) / 3)
        self.w1 = nn.Linear(hid_dim, ff_dim, bias=bias)
        self.w2 = nn.Linear(ff_dim, hid_dim, bias=bias)
        self.w3 = nn.Linear(hid_dim, ff_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_BLD: Tensor) -> Tensor:
        """
        Forward pass with SwiGLU activation.ArithmeticError

        the core idea is to change the ffn from a simple
            linear -> activation -> linear
        to a gated structure:
            (silu(linear1(x)) * linear3(x)) @ linear2.t
        """
        # f.silu is the activation function for swiglu
        return cast(Tensor, self.dropout(self.w2(torch_F.silu(self.w1(x_BLD)) * self.w3(x_BLD))))


class NoisyTopkRouter(nn.Module):
    """Noisy top-k router for MoE.

    Routes inputs to the top-k experts based on noisy logits.
    """

    def __init__(self, hid_dim: int, n_experts: int, top_k: int):
        """Initializes the NoisyTopkRouter.

        Args:
            hid_dim: The hidden dimension size (D).
            n_experts: The number of experts (E).
            top_k: The number of top experts to route to (k).
        """
        super().__init__()
        self.top_k = top_k
        self.topkroute_linear = nn.Linear(hid_dim, n_experts)
        self.noise_linear = nn.Linear(hid_dim, n_experts)

    def forward(self, x_BLD: Tensor) -> tuple[Tensor, Tensor]:
        """Forward pass of the NoisyTopkRouter.

        Returns:
            A tuple containing:
              - The router output tensor of shape (B, L, E).
              - The indices of the top-k experts of shape (B, L, K).
        """
        logits_BLE = self.topkroute_linear(x_BLD)
        if self.training:
            noise_logits_BLE = self.noise_linear(x_BLD)
            # Adding scaled unit gaussian noise to the logits
            noise_BLE = torch.randn_like(logits_BLE) * torch_F.softplus(noise_logits_BLE)
            final_logits_BLE = logits_BLE + noise_BLE
        else:
            final_logits_BLE = logits_BLE

        top_k_logits_BLE, indices_BLk = final_logits_BLE.topk(self.top_k, dim=-1)
        # zeros_BLE = torch.full_like(final_logits_BLE, float("-inf"))
        top_k_probs_BLk = torch_F.softmax(top_k_logits_BLE, dim=-1)

        # # creating a sparse tensor with top-k logits
        # sparse_logits_BLE = zeros_BLE.scatter(-1, indices_BLk, top_k_logits_BLE)
        # router_output_BLE = torch_F.softmax(sparse_logits_BLE, dim=-1)
        #
        # scatter the probabilities back to the original expert dimension
        router_output_BLE = torch.zeros_like(final_logits_BLE)
        router_output_BLE.scatter_(-1, indices_BLk, top_k_probs_BLk)
        return router_output_BLE, indices_BLk


class SparseMoE(nn.Module):
    """Sparse Mixture of Experts layer.

    Routes inputs to a subset of experts and combines their outputs.
    """

    def __init__(
        self,
        hid_dim: int,
        n_experts: int,
        top_k: int,
        ff_mult: int,
        dropout: float,
        capacity_factor: float,
    ):
        """Initializes the SparseMoE layer.

        Args:
            hid_dim: The hidden dimension size (D).
            n_experts: The number of experts (E).
            top_k: The number of top experts to route to (k).
            ff_mult: The feed-forward expansion factor.
            dropout: The dropout rate.
            capacity_factor: The capacity factor for each expert.
        """
        super().__init__()
        self.router = NoisyTopkRouter(hid_dim, n_experts, top_k)

        ff_dim = int(2 * (ff_mult * hid_dim) / 3)
        self.w1 = nn.Parameter(torch.empty(n_experts, hid_dim, ff_dim))
        self.w2 = nn.Parameter(torch.empty(n_experts, ff_dim, hid_dim))
        self.w3 = nn.Parameter(torch.empty(n_experts, hid_dim, ff_dim))

        for i in range(n_experts):
            nn.init.kaiming_uniform_(self.w1[i])
            nn.init.kaiming_uniform_(self.w2[i])
            nn.init.kaiming_uniform_(self.w3[i])

        self.dropout = nn.Dropout(dropout)

        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

    def forward(self, x_BLD: Tensor) -> tuple[Tensor, Tensor]:
        """
        forward pass using an expert-by-expert iteration to guarantee memory safety.
        this avoids materializing a giant (U*k, D, F) tensor of weights.
        """
        B, L, D = x_BLD.shape
        E = self.n_experts
        k = self.top_k
        U = B * L

        # 1. route tokens and get gates.
        gating_output_BLE, indices_BLk = self.router(x_BLD)
        indices_Uk = indices_BLk.view(U, k)
        x_UD = x_BLD.view(U, D)

        # 2. apply capacity logic during training to get final, possibly masked, gates.
        if self.training:
            capacity = int((U / E) * self.capacity_factor)
            expert_mask_UE = torch_F.one_hot(indices_Uk, num_classes=E).any(dim=1)
            token_rank_per_expert_UE = torch.cumsum(expert_mask_UE, dim=0) - 1
            rank_for_assignment_Uk = torch.gather(token_rank_per_expert_UE, 1, indices_Uk)
            capacity_mask_Uk = rank_for_assignment_Uk < capacity
            gates_for_assignment_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_Uk)
            final_gates_Uk = gates_for_assignment_Uk * capacity_mask_Uk
        else:
            final_gates_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_Uk)

        # 3. iterate over experts to process tokens in a memory-efficient way.
        final_output_UD = torch.zeros_like(x_UD)
        for i in range(E):
            # find which token assignments were routed to this expert (i).
            # `token_indices` are the indices (from 0 to U-1) of the tokens.
            # `k_indices` are which of the k choices (from 0 to k-1) this was.
            token_indices, k_indices = torch.where(indices_Uk == i)

            if token_indices.numel() == 0:
                continue  # no tokens for this expert, skip.

            # gather the specific tokens and their corresponding gates for this expert.
            tokens_for_expert = x_UD[token_indices]
            gates_for_expert = final_gates_Uk[token_indices, k_indices]

            # get this expert's weights. CRUCIALLY, we only load ONE expert's weights
            # into memory at a time.
            w1, w2, w3 = self.w1[i], self.w2[i], self.w3[i]

            # perform the computation for this batch of tokens.
            hidden1 = tokens_for_expert @ w1
            hidden3 = tokens_for_expert @ w3
            activated = torch_F.silu(hidden1) * hidden3
            expert_output = activated @ w2

            # apply gates.
            gated_output = expert_output * gates_for_expert.unsqueeze(1)

            # scatter-add the results back to the correct positions in the output tensor.
            # `index_add_` is a memory-safe way to handle this accumulation.
            final_output_UD.index_add_(0, token_indices, gated_output)

        # 4. reshape back to original shape and apply dropout.
        final_output_BLD = self.dropout(final_output_UD.view(B, L, D))

        return final_output_BLD, gating_output_BLE
