from directmultistep.model import create_model
from directmultistep.model.config import ModelConfig


conf = ModelConfig(
    vocab_dim = 56,
    hid_dim=256,
    n_layers=24,
    n_heads=8,
    ff_mult=3,
    n_experts=4,
    top_k=3,
    context_window=2048,
)

model = create_model(
    config=conf
)
