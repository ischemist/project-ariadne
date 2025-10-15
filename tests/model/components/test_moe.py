import pytest
import torch
import torch.nn as nn

from directmultistep.model.components.moe import FFN, NoisyTopkRouter, SparseMoE

# --- Fixtures for reusable setup ---


@pytest.fixture(scope="module")
def moe_config():
    """provides a shared, default configuration for moe tests."""
    return {
        "hid_dim": 32,
        "n_experts": 4,
        "top_k": 2,
        "ff_mult": 2,
        "ff_activation": nn.GELU(),
        "dropout": 0.0,
        "capacity_factor": 1.25,
        "batch_size": 8,
        "seq_len": 16,
    }


@pytest.fixture
def dummy_input_bld(moe_config):
    """provides a standard dummy input tensor for contract tests."""
    # 1. Arrange
    B = moe_config["batch_size"]
    L = moe_config["seq_len"]
    D = moe_config["hid_dim"]
    return torch.randn(B, L, D)


# --- Test Suites per Class ---


class TestFFN:
    @pytest.mark.contract
    def test_ffn_contract_preserves_shape(self, moe_config, dummy_input_bld):
        # 1. Arrange
        ffn = FFN(
            hid_dim=moe_config["hid_dim"],
            ff_mult=moe_config["ff_mult"],
            ff_activation=moe_config["ff_activation"],
            dropout=moe_config["dropout"],
        )
        expected_shape = dummy_input_bld.shape

        # 2. Act
        output = ffn(dummy_input_bld)

        # 3. Assert
        assert output.shape == expected_shape, "ffn changed the tensor shape."


class TestNoisyTopkRouter:
    @pytest.mark.contract
    def test_router_contract_output_shapes(self, moe_config, dummy_input_bld):
        # 1. Arrange
        router = NoisyTopkRouter(
            hid_dim=moe_config["hid_dim"],
            n_experts=moe_config["n_experts"],
            top_k=moe_config["top_k"],
        )
        B, L, _ = dummy_input_bld.shape
        E = moe_config["n_experts"]
        k = moe_config["top_k"]

        # 2. Act
        gating_output, indices = router(dummy_input_bld)

        # 3. Assert
        assert gating_output.shape == (B, L, E), "gating output shape is wrong."
        assert indices.shape == (B, L, k), "indices shape is wrong."

    @pytest.mark.unit
    def test_router_output_is_valid_sparse_distribution(self, moe_config, dummy_input_bld):
        # 1. Arrange
        torch.manual_seed(42)
        router = NoisyTopkRouter(
            hid_dim=moe_config["hid_dim"],
            n_experts=moe_config["n_experts"],
            top_k=moe_config["top_k"],
        )

        # 2. Act
        gating_output, _ = router(dummy_input_bld)

        # 3. Assert
        # check that it's a valid probability distribution across experts
        assert torch.allclose(gating_output.sum(dim=-1), torch.ones(gating_output.shape[:-1])), (
            "gating outputs do not sum to 1."
        )
        # check that only top_k experts have non-zero gates
        assert (gating_output > 0).sum(dim=-1).max() <= moe_config["top_k"], "more than k gates are non-zero."


class TestSparseMoE:
    @pytest.mark.contract
    def test_moe_contract_preserves_shape(self, moe_config, dummy_input_bld):
        # 1. Arrange
        moe = SparseMoE(
            hid_dim=moe_config["hid_dim"],
            n_experts=moe_config["n_experts"],
            top_k=moe_config["top_k"],
            ff_mult=moe_config["ff_mult"],
            ff_activation=moe_config["ff_activation"],
            dropout=moe_config["dropout"],
            capacity_factor=moe_config["capacity_factor"],
        )
        expected_shape = dummy_input_bld.shape

        # 2. Act
        output, gates = moe(dummy_input_bld)

        # 3. Assert
        assert output.shape == expected_shape, "moe module changed the tensor shape."
        assert gates.shape == (moe_config["batch_size"], moe_config["seq_len"], moe_config["n_experts"])

    @pytest.mark.unit
    def test_moe_drops_tokens_when_capacity_exceeded(self):
        # 1. Arrange: create a pathological case.
        # one expert, top_k=1 -> all tokens go to the same expert.
        # capacity_factor is low -> capacity < total_tokens.
        torch.manual_seed(1337)
        hid_dim, n_experts, top_k = 16, 1, 1
        B, L = 4, 8
        capacity_factor = 0.5  # capacity = (4*8 / 1) * 0.5 = 16. total tokens = 32.

        moe = SparseMoE(
            hid_dim=hid_dim,
            n_experts=n_experts,
            top_k=top_k,
            ff_mult=2,
            ff_activation=nn.GELU(),
            dropout=0.0,
            capacity_factor=capacity_factor,
        )
        # non-zero input so we can detect zeroed-out (dropped) tokens
        test_input = torch.ones(B, L, hid_dim)

        # 2. Act
        output, _ = moe(test_input)

        # 3. Assert
        # since tokens are dropped, some of the output vectors should be zero.
        # a non-dropped token would be processed and be non-zero.
        output_is_zero = torch.all(output == 0, dim=-1)
        num_dropped = torch.sum(output_is_zero)

        assert num_dropped > 0, "no tokens were dropped, capacity logic might be broken."
        assert num_dropped == (B * L) / 2, "exactly half the tokens should have been dropped."

    @pytest.mark.regression
    def test_moe_regression_output_matches_golden_tensor(self, golden_tensors_path):
        # 1. Arrange
        # load the fixed input and the expected "golden" output
        input_tensor = torch.load(golden_tensors_path / "moe_input.pt")
        golden_output = torch.load(golden_tensors_path / "moe_output_golden.pt")

        # recreate the EXACT same model configuration
        torch.manual_seed(42)
        moe = SparseMoE(
            hid_dim=32,
            n_experts=8,
            top_k=2,
            ff_mult=4,
            ff_activation=nn.GELU(),
            dropout=0.0,
            capacity_factor=1.25,
        )

        # 2. Act
        # run the model in eval mode to disable any potential dropout layers etc.
        moe.eval()
        with torch.no_grad():
            result_output, _ = moe(input_tensor)

        # 3. Assert
        assert torch.allclose(result_output, golden_output, atol=1e-6), (
            "moe output does not match the golden tensor. a regression has occurred."
        )

    @pytest.mark.unit
    def test_moe_processes_all_tokens_when_capacity_is_sufficient(self):
        # 1. Arrange: set up a case where capacity CANNOT be exceeded.
        # a massive capacity_factor guarantees this.
        torch.manual_seed(42)
        hid_dim, n_experts, top_k = 16, 4, 1
        B, L = 4, 8
        capacity_factor = 100.0  # Absurdly high

        # capacity will be (4*8 / 4) * 100.0 = 800.
        # max possible tokens to any expert is 32.

        moe = SparseMoE(
            hid_dim=hid_dim,
            n_experts=n_experts,
            top_k=top_k,
            ff_mult=2,
            ff_activation=nn.GELU(),
            dropout=0.0,
            capacity_factor=capacity_factor,
        )
        # use a non-zero input so we can detect if any tokens are zeroed out (dropped).
        test_input = torch.ones(B, L, hid_dim)

        # 2. Act
        output, _ = moe(test_input)

        # 3. Assert
        # the core assertion: no token's output vector should be all zeros,
        # which would indicate it was dropped.
        output_is_zero_mask = torch.all(output == 0, dim=-1)
        num_dropped_tokens = torch.sum(output_is_zero_mask)

        assert num_dropped_tokens == 0, "tokens were dropped even with sufficient capacity."
        assert output.shape == test_input.shape  # sanity check
