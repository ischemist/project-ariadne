import pytest
import torch

from directmultistep.model import ModelConfig, create_model


@pytest.mark.contract
def test_create_model_produces_correct_output_shape():
    # 1. Arrange
    config = ModelConfig(vocab_dim=128, hid_dim=64, n_layers=2, n_heads=4, ff_mult=2)
    model = create_model(config)

    batch_size = 4
    seq_len = 16
    dummy_input = torch.randint(0, config.vocab_dim, (batch_size, seq_len))
    expected_shape = (batch_size, seq_len, config.vocab_dim)

    # 2. Act
    output, cache, aux = model(dummy_input)

    # 3. Assert
    assert output.shape == expected_shape
    assert cache is None  # default use_cache is False
    assert aux == []


@pytest.mark.contract
def test_create_model_handles_moe_toggle():
    # 1. Arrange: create a dense and moe config and models
    dense_config = ModelConfig(vocab_dim=64, hid_dim=32, n_layers=1, n_heads=2, ff_mult=2)
    moe_config = dense_config.model_copy(update={"n_experts": 4, "top_k": 2})

    dense_model = create_model(dense_config)
    moe_model = create_model(moe_config)

    # 2. Act: count params
    dense_params = sum(p.numel() for p in dense_model.parameters())
    moe_params = sum(p.numel() for p in moe_model.parameters())

    # 3. Assert: moe model should have substantially more params due to expert FFNs
    assert moe_params > dense_params * 2  # a reasonable heuristic


@pytest.mark.regression
def test_model_output_matches_golden_tensor(golden_tensors_path):
    # 1. Arrange
    # small_model_config would be a pytest fixture for a small, fixed config
    model = create_model(
        ModelConfig(
            vocab_dim=512,
            hid_dim=64,
            n_layers=3,
            n_heads=4,
            ff_mult=2,
            ff_activation="gelu",
            dropout=0.0,
        )
    )

    # load a fixed, version-controlled state dict
    state_dict = torch.load(golden_tensors_path / "dms_v2_weights.pt")
    model.load_state_dict(state_dict)
    model.eval()

    # load fixed, version-controlled input and expected output
    input_tensor = torch.load(golden_tensors_path / "dms_v2_input.pt")
    expected_output = torch.load(golden_tensors_path / "dms_v2_output.pt")

    # 2. Act
    with torch.no_grad():
        actual_output, _, _ = model(input_tensor)

    # 3. Assert
    # use torch.allclose for floating point comparisons
    assert torch.allclose(actual_output, expected_output, atol=1e-5)
