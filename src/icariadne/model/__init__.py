from icariadne.logging import logger
from icariadne.model.components.decoder import Decoder
from icariadne.model.config import ModelConfig

# for the v2 architecture, the model IS the decoder component.
# we use an alias to give it the "official" model name without a useless wrapper class.
IcAriadneV2 = Decoder


def create_model(config: ModelConfig) -> IcAriadneV2:
    """instantiates the icariadne v2 model from a config."""
    # note: the Decoder class now needs to take a ModelConfig object
    # instead of a long list of args. this is a trivial refactor.
    model = IcAriadneV2(
        vocab_dim=config.vocab_dim,
        hid_dim=config.hid_dim,
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        ff_mult=config.ff_mult,
        dropout=config.dropout,
        attn_bias=config.attn_bias,
        n_experts=config.n_experts,
        top_k=config.top_k,
        capacity_factor=config.capacity_factor,
        use_abs_pos=config.use_abs_pos,
        context_window=config.context_window,
        use_prefix_lm=config.use_prefix_lm,
        n_confidence_labels=len(config.confidence_head_labels),
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"DMS v2 created with {n_params:,} trainable parameters.")

    return model
