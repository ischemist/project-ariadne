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
        zeros_BLE = torch.full_like(final_logits_BLE, float("-inf"))

        # creating a sparse tensor with top-k logits
        sparse_logits_BLE = zeros_BLE.scatter(-1, indices_BLk, top_k_logits_BLE)
        router_output_BLE = torch_F.softmax(sparse_logits_BLE, dim=-1)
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

    # def forward(self, x_BLD: Tensor) -> tuple[Tensor, Tensor]:
    #     """forward pass of the sparsemoe layer using token dispatch and capacity logic."""
    #     B, L, D = x_BLD.shape
    #     E = self.n_experts
    #     k = self.top_k
    #     U = B * L

    #     # 1. route tokens and flatten everything to a token-centric view
    #     gating_output_BLE, indices_BLk = self.router(x_BLD)
    #     indices_Uk = indices_BLk.view(U, k)
    #     x_UD = x_BLD.view(U, D)

    #     # 2. apply capacity constraints during training
    #     if self.training:
    #         # this logic is rote copied from your original, working implementation.
    #         capacity = int((U / E) * self.capacity_factor)
    #         expert_mask_UE = torch_F.one_hot(indices_Uk, num_classes=E).any(dim=1)
    #         token_rank_per_expert_UE = torch.cumsum(expert_mask_UE, dim=0) - 1
    #         rank_for_assignment_Uk = torch.gather(token_rank_per_expert_UE, 1, indices_Uk)
    #         capacity_mask_Uk = rank_for_assignment_Uk < capacity
    #         gates_for_assignment_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_Uk)
    #         # zero out the gates for tokens that are dropped due to capacity.
    #         final_gates_Uk = gates_for_assignment_Uk * capacity_mask_Uk
    #     else:
    #         # during inference, we don't drop tokens.
    #         final_gates_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_Uk)

    #     # 3. dispatch tokens for expert computation
    #     flat_indices_Uk = indices_Uk.flatten()
    #     sorted_expert_ids_Uk, sort_order_Uk = flat_indices_Uk.sort(0)
    #     undo_sort_order_Uk = sort_order_Uk.argsort(0)

    #     expanded_x_UkD = x_UD.repeat_interleave(k, dim=0)
    #     permuted_x_UkD = expanded_x_UkD[sort_order_Uk]

    #     permuted_w1_UkDF = self.w1[sorted_expert_ids_Uk]
    #     permuted_w2_UkFD = self.w2[sorted_expert_ids_Uk]
    #     permuted_w3_UkDF = self.w3[sorted_expert_ids_Uk]

    #     hidden1_UkF = torch.bmm(permuted_x_UkD.unsqueeze(1), permuted_w1_UkDF).squeeze(1)
    #     hidden3_UkF = torch.bmm(permuted_x_UkD.unsqueeze(1), permuted_w3_UkDF).squeeze(1)
    #     activated_UkF = torch_F.silu(hidden1_UkF) * hidden3_UkF
    #     permuted_outputs_UkD = torch.bmm(activated_UkF.unsqueeze(1), permuted_w2_UkFD).squeeze(1)

    #     # 4. undo the permutation (scatter)
    #     unpermuted_outputs_UkD = permuted_outputs_UkD[undo_sort_order_Uk].view(U, k, D)

    #     # 5. combine expert outputs using the (potentially masked) gates
    #     weighted_outputs_UD = (unpermuted_outputs_UkD * final_gates_Uk.unsqueeze(-1)).sum(dim=1)
    #     final_output_BLD = self.dropout(weighted_outputs_UD.view(B, L, D))

    #     return final_output_BLD, gating_output_BLE

    # def forward(self, x_BLD: Tensor) -> tuple[Tensor, Tensor]:
    #     """forward pass of the sparsemoe layer."""
    #     B, L, D = x_BLD.shape
    #     F = self.w1.shape[-1]
    #     E = self.n_experts
    #     k = self.top_k
    #     U = B * L

    #     # 1. route tokens to get assignments and gates
    #     gating_output_BLE, indices_BLk = self.router(x_BLD)

    #     if self.training:
    #         # 2. during training, apply capacity constraints to prevent overfitting to a few experts.
    #         U = B * L
    #         capacity = int((U / E) * self.capacity_factor)
    #         expert_mask_UE = torch_F.one_hot(indices_BLk.view(U, k), num_classes=E).any(dim=1)
    #         # get the rank of each token for its assigned expert.
    #         # cumsum gives us the "position in line" for each expert.
    #         # tokens that exceed capacity will have a rank >= capacity.
    #         token_rank_per_expert_UE = torch.cumsum(expert_mask_UE, dim=0) - 1

    #         # we only care about the ranks for the experts a token was actually assigned to.
    #         # gather these ranks using the top-k indices.
    #         rank_for_assignment_Uk = torch.gather(token_rank_per_expert_UE, 1, indices_BLk.view(U, k))

    #         # create the capacity mask. assignments are kept if their rank is < capacity.
    #         capacity_mask_Uk = rank_for_assignment_Uk < capacity

    #         # zero out the gates for tokens that are dropped due to capacity.
    #         gates_for_assignment_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_BLk.view(U, k))
    #         masked_gates_Uk = gates_for_assignment_Uk * capacity_mask_Uk
    #         gates_BLk = masked_gates_Uk.view(B, L, k)
    #     else:
    #         # 2. during inference, we don't drop tokens. just use the top-k gates.
    #         gates_BLk = torch.gather(gating_output_BLE, 2, indices_BLk)

    #     # 3. dispatch tokens and perform expert computation

    #     # select the weights for the top-k experts for each token
    #     # this is the magic of tensorized indexing.
    #     # indices_BLk is [B, L, k], w1 is [E, D, F] -> selected_w1 is [B, L, k, D, F]
    #     selected_w1_BLkDF = self.w1[indices_BLk]  # shape (B, L, k, D, F)
    #     selected_w2_BLkDF = self.w2[indices_BLk]
    #     selected_w3_BLkDF = self.w3[indices_BLk]

    #     # now reshape everything to be memory-efficient for bmm.
    #     # flatten (B, L, k) into a single dimension (U*k).
    #     x_reshaped_Uk_D = x_BLD.unsqueeze(2).expand(-1, -1, k, -1).reshape(U * k, D)
    #     w1_reshaped_Uk_DF = selected_w1_BLkDF.reshape(U * k, D, F)
    #     w2_reshaped_Uk_FD = selected_w2_BLkDF.reshape(U * k, F, D)
    #     w3_reshaped_Uk_DF = selected_w3_BLkDF.reshape(U * k, D, F)

    #     # perform the matmuls. no more crazy einsums.
    #     # (U*k, 1, D) @ (U*k, D, F) -> (U*k, 1, F) -> (U*k, F)
    #     hidden1_Uk_F = torch.bmm(x_reshaped_Uk_D.unsqueeze(1), w1_reshaped_Uk_DF).squeeze(1)
    #     hidden3_Uk_F = torch.bmm(x_reshaped_Uk_D.unsqueeze(1), w3_reshaped_Uk_DF).squeeze(1)

    #     activated_Uk_F = torch_F.silu(hidden1_Uk_F) * hidden3_Uk_F

    #     # (U*k, 1, F) @ (U*k, F, D) -> (U*k, 1, D) -> (U*k, D)
    #     expert_outputs_Uk_D = torch.bmm(activated_Uk_F.unsqueeze(1), w2_reshaped_Uk_FD).squeeze(1)

    #     # now reshape the outputs back to (B, L, k, D)
    #     expert_outputs_BLkD = expert_outputs_Uk_D.view(B, L, k, D)

    #     # 4. combine expert outputs
    #     # weight the outputs by the (masked) gates and sum over the k experts.
    #     weighted_outputs_BLkD = expert_outputs_BLkD * gates_BLk.unsqueeze(-1)
    #     final_output_BLD = self.dropout(weighted_outputs_BLkD.sum(dim=2))

    #     return final_output_BLD, gating_output_BLE
