from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelConfig(BaseModel):
    """configuration for a decoder-only transformer, with optional moe."""

    # architecture
    vocab_dim: int
    hid_dim: int = Field(..., gt=0)
    n_layers: int = Field(..., gt=0)
    n_heads: int = Field(..., gt=0)
    ff_mult: int = Field(..., gt=0)
    context_window: int = Field(2048, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    attn_bias: bool = False
    use_abs_pos: bool = False
    use_prefix_lm: bool = True  # enables bidirectional attention on the prompt spec

    # moe-specific (optional)
    n_experts: int = Field(default=0, ge=0)
    top_k: int = Field(default=0, ge=0)
    capacity_factor: float = Field(default=1.25, gt=0.0)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def validate_model_params(self) -> "ModelConfig":
        if self.hid_dim % self.n_heads != 0:
            raise ValueError(f"hid_dim ({self.hid_dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_experts > 0 and self.top_k <= 0:
            raise ValueError("if n_experts > 0, top_k must also be > 0")
        if self.n_experts > 0 and self.top_k > self.n_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot be greater than n_experts ({self.n_experts})")
        return self
