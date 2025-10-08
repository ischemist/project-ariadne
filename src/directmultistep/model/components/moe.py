import torch
import torch.nn as nn
import torch.nn.functional as F

type Tensor = torch.Tensor


class FFN(nn.Module):
    """Positionwise feedforward layer.

    Applies a two-layer feedforward network to the input.
    """

    def __init__(
        self,
        hid_dim: int,
        ff_mult: int,
        ff_activation: nn.Module,
        dropout: float,
    ):
        """Initializes the PositionwiseFeedforwardLayer.

        Args:
            hid_dim: The hidden dimension size (D).
            ff_mult: The feed-forward expansion factor.
            ff_activation: The activation function.
            dropout: The dropout rate.
        """
        super().__init__()

        self.fc_1 = nn.Linear(hid_dim, ff_mult * hid_dim)
        self.activ = ff_activation
        self.fc_2 = nn.Linear(hid_dim * ff_mult, hid_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_BLD: Tensor) -> Tensor:
        """Forward pass of the PositionwiseFeedforwardLayer"""
        x_BLF = self.dropout(self.activ(self.fc_1(x_BLD)))
        x_BLD = self.fc_2(x_BLF)
        return x_BLD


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
        noise_logits_BLE = self.noise_linear(x_BLD)
        # Adding scaled unit gaussian noise to the logits
        noise_BLE = torch.randn_like(logits_BLE) * F.softplus(noise_logits_BLE)
        noisy_logits_BLE = logits_BLE + noise_BLE

        top_k_logits_BLE, indices_BLk = noisy_logits_BLE.topk(self.top_k, dim=-1)
        zeros_BLE = torch.full_like(noisy_logits_BLE, float("-inf"))
        # creating a sparse tensor with top-k logits
        sparse_logits_BLE = zeros_BLE.scatter(-1, indices_BLk, top_k_logits_BLE)
        router_output_BLE = F.softmax(sparse_logits_BLE, dim=-1)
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
        ff_activation: nn.Module,
        dropout: float,
        capacity_factor: float,
    ):
        """Initializes the SparseMoE layer.

        Args:
            hid_dim: The hidden dimension size (D).
            n_experts: The number of experts (E).
            top_k: The number of top experts to route to (k).
            ff_mult: The feed-forward expansion factor.
            ff_activation: The activation function type.
            dropout: The dropout rate.
            capacity_factor: The capacity factor for each expert.
        """
        super().__init__()
        self.router = NoisyTopkRouter(hid_dim, n_experts, top_k)

        ff_dim = hid_dim * ff_mult
        self.w1 = nn.Parameter(torch.empty(n_experts, hid_dim, ff_dim))
        self.b1 = nn.Parameter(torch.empty(n_experts, ff_dim))
        self.w2 = nn.Parameter(torch.empty(n_experts, ff_dim, hid_dim))
        self.b2 = nn.Parameter(torch.empty(n_experts, hid_dim))

        for i in range(n_experts):
            nn.init.kaiming_uniform_(self.w1[i])
            nn.init.zeros_(self.b1[i])
            nn.init.kaiming_uniform_(self.w2[i])
            nn.init.zeros_(self.b2[i])

        self.activ = ff_activation

        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

    # def forward(self, x_BLD: Tensor) -> Tensor:
    #     """Forward pass of the SparseMoE layer."""
    #     B, L, _ = x_BLD.shape
    #     gating_output_BLE, indices_BLk = self.router(x_BLD)
    #     final_output_BLD = torch.zeros_like(x_BLD)

    #     flat_x_UD = x_BLD.view(-1, x_BLD.size(-1))  # [B*L, D], define B*L=U
    #     flat_gating_output_UE = gating_output_BLE.view(-1, gating_output_BLE.size(-1))
    #     capacity = int((B * L / self.n_experts) * self.capacity_factor)

    #     updates_UD = torch.zeros_like(flat_x_UD)
    #     for i, expert in enumerate(self.experts):
    #         # Create a mask for the inputs where the current expert is in top-k
    #         expert_mask_BT = (indices_BLk == i).any(dim=-1)
    #         flat_mask_U = expert_mask_BT.view(-1)
    #         selected_idxs_U = torch.nonzero(flat_mask_U).squeeze(-1)

    #         if selected_idxs_U.numel() > capacity:
    #             limited_idxs_U = selected_idxs_U[:capacity]
    #         else:
    #             limited_idxs_U = selected_idxs_U

    #         if limited_idxs_U.numel() > 0:
    #             expert_input_sD = flat_x_UD[limited_idxs_U]  # s = limited_idxs_U.numel()
    #             expert_output_sD = expert(expert_input_sD)

    #             # Extract and apply gating scores, [S] -> [S, 1]
    #             gating_scores_s1 = flat_gating_output_UE[limited_idxs_U, i].unsqueeze(1)
    #             weighted_output_sD = expert_output_sD * gating_scores_s1
    #             updates_UD.index_add_(0, limited_idxs_U, weighted_output_sD)

    #     final_output_BLD += updates_UD.view(B, L, -1)

    #     return final_output_BLD

    def forward(self, x_BLD: Tensor) -> Tensor:
        """forward pass of the sparsemoe layer."""
        B, L, D = x_BLD.shape
        E = self.n_experts
        k = self.top_k

        # 1. route tokens to get assignments and gates
        gating_output_BLE, indices_BLk = self.router(x_BLD)

        # 2. vectorized capacity check
        # flatten tokens and assignments
        U = B * L  # total unrolled tokens
        indices_Uk = indices_BLk.view(U, k)

        # create a mask for which experts were chosen for each token
        # shape: [U, E] where mask[i, j] = 1 if expert j is in top-k for token i
        expert_mask_UE = F.one_hot(indices_Uk, num_classes=E).any(dim=1)

        # get the rank of each token for its assigned expert.
        # cumsum gives us the "position in line" for each expert.
        # tokens that exceed capacity will have a rank >= capacity.
        capacity = int((U / E) * self.capacity_factor)
        token_rank_per_expert_UE = torch.cumsum(expert_mask_UE, dim=0) - 1

        # we only care about the ranks for the experts a token was actually assigned to.
        # gather these ranks using the top-k indices.
        rank_for_assignment_Uk = torch.gather(token_rank_per_expert_UE, 1, indices_Uk)

        # create the capacity mask. assignments are kept if their rank is < capacity.
        capacity_mask_Uk = rank_for_assignment_Uk < capacity

        # 3. compute expert outputs
        # zero out the gates for tokens that are dropped due to capacity.
        # gather the gates for the top-k experts
        gates_for_assignment_Uk = torch.gather(gating_output_BLE.view(U, E), 1, indices_Uk)
        masked_gates_Uk = gates_for_assignment_Uk * capacity_mask_Uk

        # reshape gates for broadcasting
        gates_BLk = masked_gates_Uk.view(B, L, k)

        # select the weights for the top-k experts for each token
        # this is the magic of tensorized indexing.
        # indices_BLk is [B, L, k], w1 is [E, D, F] -> selected_w1 is [B, L, k, D, F]
        selected_w1 = self.w1[indices_BLk]
        selected_b1 = self.b1[indices_BLk]
        selected_w2 = self.w2[indices_BLk]
        selected_b2 = self.b2[indices_BLk]

        # expand input for matmul: [B, L, D] -> [B, L, 1, D]
        x_BL1D = x_BLD.unsqueeze(2)

        # einsum does the heavy lifting. it's basically a batched matmul for each
        # token against its k selected expert weight sets.
        # (B, L, 1, D) @ (B, L, k, D, F) -> (B, L, k, F)
        hidden_BLkF = torch.einsum("blnd,blkdf->blkf", x_BL1D, selected_w1) + selected_b1
        activated_BLkF = self.activ(hidden_BLkF)
        # (B, L, k, F) @ (B, L, k, F, D) -> (B, L, k, D)
        expert_outputs_BLkD = torch.einsum("blkf,blkfd->blkd", activated_BLkF, selected_w2) + selected_b2

        # 4. combine expert outputs
        # weight the outputs by the (masked) gates and sum over the k experts.
        weighted_outputs_BLkD = expert_outputs_BLkD * gates_BLk.unsqueeze(-1)
        final_output_BLD = weighted_outputs_BLkD.sum(dim=2)

        return final_output_BLD
