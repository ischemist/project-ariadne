import pytest
import torch

from icariadne.model import create_model
from icariadne.model.config import ModelConfig
from icariadne.model.utils import load_compatible_state_dict


@pytest.mark.contract
def test_model_confidence_head_forward_shape(decoder_config: dict):
    config = ModelConfig.model_validate(
        {
            **decoder_config,
            "confidence_head_labels": ["route_valid", "solv_0", "matches_acceptable"],
        }
    )
    model = create_model(config)
    input_ids = torch.randint(0, config.vocab_dim, (2, 7))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    logits = model.confidence_logits(input_ids, padding_mask_BL=attention_mask, pooling=config.confidence_head_pooling)

    assert logits.shape == (2, 3)


@pytest.mark.contract
def test_confidence_head_config_loads_old_trunk_checkpoint(decoder_config: dict):
    trunk_config = ModelConfig.model_validate(decoder_config)
    trunk_model = create_model(trunk_config)
    head_config = trunk_config.model_copy(update={"confidence_head_labels": ("route_valid", "solv_0")})
    head_model = create_model(head_config)

    missing, unexpected = load_compatible_state_dict(head_model, trunk_model.state_dict())

    assert missing == ["confidence_head.weight", "confidence_head.bias"]
    assert unexpected == []


@pytest.mark.unit
def test_model_config_rejects_duplicate_confidence_labels(decoder_config: dict):
    with pytest.raises(ValueError, match="confidence_head_labels must be unique"):
        ModelConfig.model_validate({**decoder_config, "confidence_head_labels": ["solv_0", "solv_0"]})
