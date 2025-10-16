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
        self.w1 = nn.ParameterList([nn.Parameter(torch.empty(hid_dim, ff_dim)) for _ in range(n_experts)])
        self.w2 = nn.ParameterList([nn.Parameter(torch.empty(ff_dim, hid_dim)) for _ in range(n_experts)])
        self.w3 = nn.ParameterList([nn.Parameter(torch.empty(hid_dim, ff_dim)) for _ in range(n_experts)])

        for p1, p2, p3 in zip(self.w1, self.w2, self.w3, strict=True):
            nn.init.kaiming_uniform_(p1)
            nn.init.kaiming_uniform_(p2)
            nn.init.kaiming_uniform_(p3)

        self.dropout = nn.Dropout(dropout)

        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

    def forward(self, x_BLD: Tensor) -> tuple[Tensor, Tensor]:
        """
        forward pass for sparse moe using token dispatching with capacity factor.

        this is a memory-efficient and compile-friendly implementation that avoids
        both naive python loops and materializing giant intermediate weight tensors.
        it works by sorting all token-expert assignments, dropping those that
        exceed capacity during training, processing them expert-by-expert
        on contiguous token blocks, and then un-sorting the results.
        """
        B, L, D = x_BLD.shape
        E = self.n_experts
        k = self.top_k
        U = B * L

        # 1. get routing decisions and flatten everything
        router_gates_BLE, top_indices_BLk = self.router(x_BLD)

        flat_indices_Uk = top_indices_BLk.view(-1)  # shape (U * k)
        x_UkD = x_BLD.view(U, D).unsqueeze(1).expand(-1, k, -1).reshape(-1, D)
        flat_gates_Uk = torch.gather(router_gates_BLE.view(U, E), 1, top_indices_BLk.view(U, k)).view(-1)

        # 2. create a permutation to sort all (U*k) assignments by expert id
        sorted_expert_ids, permutation = flat_indices_Uk.sort(0)
        permuted_tokens_UkD = x_UkD[permutation]
        permuted_gates_Uk = flat_gates_Uk[permutation]

        # 3. apply capacity logic during training
        if self.training:
            capacity = int((U / E) * self.capacity_factor)
            tokens_per_expert = torch.bincount(sorted_expert_ids, minlength=E)

            # find the start index of each expert's block in the sorted tensor
            expert_boundaries = torch.cat(
                [torch.tensor([0], device=sorted_expert_ids.device), tokens_per_expert.cumsum(0)[:-1]]
            )

            # compute the rank of each token within its expert's queue
            # since tokens are sorted by expert, this is equivalent to:
            # arange(total_assignments) - start_index_of_that_assignment's_expert
            start_indices_broadcast = torch.repeat_interleave(expert_boundaries, tokens_per_expert)
            ranks = torch.arange(len(sorted_expert_ids), device=sorted_expert_ids.device) - start_indices_broadcast

            # zero out the gates for tokens that exceed capacity
            capacity_mask = ranks < capacity
            permuted_gates_Uk = permuted_gates_Uk * capacity_mask

        # 4. process tokens expert by expert on sorted, contiguous blocks
        tokens_per_expert = torch.bincount(sorted_expert_ids, minlength=E)
        tokens_split_by_expert = permuted_tokens_UkD.split(tokens_per_expert.tolist())  # type: ignore

        expert_outputs = []
        for i in range(E):
            tokens_for_expert = tokens_split_by_expert[i]
            if tokens_for_expert.numel() == 0:
                expert_outputs.append(torch.empty(0, D, device=x_BLD.device, dtype=x_BLD.dtype))
                continue

            w1, w2, w3 = self.w1[i], self.w2[i], self.w3[i]
            hidden1 = tokens_for_expert @ w1
            hidden3 = tokens_for_expert @ w3
            activated = torch_F.silu(hidden1) * hidden3
            output = activated @ w2
            expert_outputs.append(output)

        # 5. combine results, apply (potentially masked) gates, and "un-sort"
        concatenated_outputs = torch.cat(expert_outputs, dim=0)
        gated_permuted_output = concatenated_outputs * permuted_gates_Uk.unsqueeze(-1)

        inverse_permutation = permutation.argsort()
        output_UkD = gated_permuted_output[inverse_permutation]

        # 6. sum the k expert outputs for each token and reshape
        summed_output_UD = output_UkD.view(U, k, D).sum(dim=1)
        final_output_BLD = self.dropout(summed_output_UD.view(B, L, D))

        return final_output_BLD, router_gates_BLE
