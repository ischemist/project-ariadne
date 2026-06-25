from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from icariadne.model.config import ModelConfig


class LossEvalSetConfig(BaseModel):
    """configuration for a named non-training loss evaluation split."""

    sequences_dir: Path
    files: dict[str, str]


class DataConfig(BaseModel):
    logbook_dir: Path
    dataset_dir: Path
    train_file: str
    val_files: dict[str, str] = Field(default_factory=dict)
    test_sequences_dir: Path | None = None
    test_files: dict[str, str] = Field(default_factory=dict)
    eval_sets: dict[str, LossEvalSetConfig] = Field(default_factory=dict)
    vocab_name: str
    batch_size: int = 32
    val_batch_size: int = 32
    num_workers: int = 4

    bucket_boundaries: list[int]

    @property
    def train_path(self) -> Path:
        return self.dataset_dir / self.train_file

    @property
    def train_file_gz(self) -> Path:
        train_path = self.train_path
        if train_path.suffix == ".gz":
            return train_path
        return train_path.with_suffix(train_path.suffix + ".gz")

    @property
    def validation_sequences_dir(self) -> Path:
        validation_dir = self.dataset_dir / "validation-sequences"
        legacy_dir = self.dataset_dir / "eval-sequences"
        if validation_dir.exists() or not legacy_dir.exists():
            return validation_dir
        return legacy_dir

    @property
    def val_paths(self) -> dict[str, Path]:
        return {name: self.validation_sequences_dir / path for name, path in self.val_files.items()}

    @property
    def test_paths(self) -> dict[str, Path]:
        if not self.test_files:
            return {}
        if self.test_sequences_dir is None:
            raise ValueError("test_sequences_dir must be set when test_files is non-empty.")
        return {name: self.test_sequences_dir / path for name, path in self.test_files.items()}

    @property
    def loss_eval_paths(self) -> dict[str, dict[str, Path]]:
        paths_by_split: dict[str, dict[str, Path]] = {}
        if self.val_files:
            paths_by_split["val"] = self.val_paths
        if self.test_files:
            paths_by_split["test"] = self.test_paths
        reserved_split_names = {"val", "test"}
        for split_name, eval_set in self.eval_sets.items():
            if split_name in reserved_split_names:
                raise ValueError(f"eval_sets key '{split_name}' is reserved; use val_files/test_files instead.")
            paths_by_split[split_name] = {name: eval_set.sequences_dir / path for name, path in eval_set.files.items()}
        return paths_by_split

    @property
    def train_manifest(self) -> Path:
        train_file = self.train_file_gz.with_suffix("") if self.train_file_gz.suffix == ".gz" else self.train_file_gz
        return train_file.with_suffix(".manifest.json")

    @property
    def val_manifest(self) -> Path:
        validation_manifest = self.validation_sequences_dir / "validation.manifest.json"
        legacy_manifest = self.validation_sequences_dir / "val.manifest.json"
        if validation_manifest.exists() or not legacy_manifest.exists():
            return validation_manifest
        return legacy_manifest


class OptimizerConfig(BaseModel):
    use_muon: bool = True

    # adam-specific lrs. use 'default' for params not in other groups.
    adam_lrs: dict[str, float] = {"default": 3e-4, "embed": 6e-4, "head": 3e-4}
    muon_lr: float = 0.05
    muon_momentum: float = 0.95

    warmup_tokens: int = 200_000_000  # 200m tokens for warmup
    decay_tokens: int = 12_000_000_000  # decay over 12b tokens, then hold min_lr
    decay_factor: float = 0.1  # min_lr is 10% of max_lr
    weight_decay: float = 0.1  # per Moonshoot (https://arxiv.org/abs/2502.16982)
    grad_clip: float = 1.0
    aux_loss_weight: float = 0.01


SpecFieldName = Literal["route_depth", "route_steps"]


class DirectSpecFieldCEConfig(BaseModel):
    """extra ce on direct prompt-side integer fields with no route target."""

    enabled: bool = False
    fields: list[SpecFieldName] = ["route_depth"]
    weight: float = Field(default=1.0, ge=0.0)
    direct_prompts_only: bool = True


class PromptCEConfig(BaseModel):
    """extra ce on masked prompt tokens."""

    enabled: bool = False
    weight: float = Field(default=0.0, ge=0.0)
    include_direct_prompts: bool = False
    include_route_delimiter: bool = False


class RoutePrefixCEConfig(BaseModel):
    """extra ce on the first route tokens after the prompt boundary."""

    enabled: bool = False
    weight: float = Field(default=0.0, ge=0.0)
    n_tokens: int = Field(default=32, gt=0)


def _default_numeric_values_by_field() -> dict[str, list[int]]:
    return {
        "route_depth": [1, 2, 3, 4, 5],
        "route_steps": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    }


class NumericSpecFieldAuxConfig(BaseModel):
    """single-digit ordinal/counting losses on prompt-side integer fields."""

    enabled: bool = False
    fields: list[SpecFieldName] = ["route_depth"]
    values_by_field: dict[str, list[int]] = Field(default_factory=_default_numeric_values_by_field)
    direct_prompts_only: bool = False
    categorical_ce_weight: float = Field(default=0.0, ge=0.0)
    soft_ordinal_ce_weight: float = Field(default=0.0, ge=0.0)
    soft_ordinal_tau: float = Field(default=1.0, gt=0.0)
    expected_value_mse_weight: float = Field(default=0.0, ge=0.0)
    cumulative_bce_weight: float = Field(default=0.0, ge=0.0)
    pairwise_margin_weight: float = Field(default=0.0, ge=0.0)
    pairwise_margin: float = Field(default=1.0, ge=0.0)


class CheckpointConfig(BaseModel):
    save_dir: Path = Path("runs")
    save_every_n_tokens: int | None = 100_000_000  # save every 100M tokens
    keep_last_n: int = 3  # keep only the last 3 checkpoints

    resume_from: str | None = None


class LRFinderConfig(BaseModel):
    """configuration for the learning rate range test."""

    start_lr: float = 1e-7
    end_lr: float = 1.0
    num_steps: int = 100
    smoothing_beta: float = 0.98  # for ema smoothing of the loss


class GRPOConfig(BaseModel):
    """configuration for a grpo reinforcement learning run."""

    # paths and data
    sft_checkpoint_path: Path = Field(..., description="path to the sft model checkpoint to start rl from.")
    prompt_dataset_path: Path = Field(..., description="path to the .txt.gz file containing one prompt per line.")
    stock_path: Path

    # algorithm hyperparameters
    group_size: int = Field(..., gt=1, description="number of trajectories to sample per prompt (g).")
    max_new_tokens: int = Field(..., gt=0, description="maximum number of tokens to generate per trajectory.")
    kl_coeff: float = Field(default=0.04, ge=0.0, description="coefficient for the kl penalty (β).")
    ppo_clip_eps: float = Field(default=0.2, ge=0.0, description="clipping epsilon for the ppo objective (ε).")
    ratio_clipping: float = Field(
        default=10.0, ge=1.0, description="upper bound for probability ratios to prevent instability."
    )
    reward_shaping: bool = Field(default=False, description="if true, use shaped reward instead of binary.")
    reward_clipping: float | None = Field(default=10.0, description="clip absolute reward values to this magnitude.")

    # rollout & optimization settings
    rollout_batch_size: int = Field(default=32, description="number of PROMPTS to collect before updating.")
    train_batch_size: int = Field(default=4, description="mini-batch size for the inner SGD loop.")
    inner_epochs: int = Field(default=1, description="how many times to iterate over the collected buffer.")

    # optimizer and scheduler for rl phase
    learning_rate: float = 1e-6
    warmup_steps: int = 100
    total_steps: int = 10_000

    # logging and saving
    log_every_n_steps: int = 20
    save_every_n_steps: int = 500
    show_pbar: bool = False


class TrainConfig(BaseModel):
    run_name: str
    seed: int = 42
    total_tokens_to_train: int = 15_000_000_000  # ~20 epochs of 740M tokens
    log_every_n_tokens: int = 200_000_000  # log every 200m tokens
    val_every_n_tokens: int = 5_000_000_000  # validate every 5b tokens
    initial_weights_path: Path | None = None

    gradient_accumulation_steps: int = 1

    data: DataConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    checkpoint: CheckpointConfig
    direct_spec_field_ce: DirectSpecFieldCEConfig | None = None
    prompt_ce: PromptCEConfig | None = None
    route_prefix_ce: RoutePrefixCEConfig | None = None
    numeric_spec_field_aux: NumericSpecFieldAuxConfig | None = None
    lr_finder: LRFinderConfig | None = None
    grpo: GRPOConfig | None = None

    @property
    def checkpoint_dir(self) -> Path:
        return self.data.logbook_dir / self.run_name / "training" / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.data.logbook_dir / self.run_name / "training" / "metrics"


if __name__ == "__main__":
    path = Path("data/logbooks/training/6x3-0x0-256/config.yaml")
    import yaml

    with open(path) as f:
        config_dict = yaml.safe_load(f)
    config = TrainConfig.model_validate(config_dict)
    print(config)
    # uv run -m icariadne.training.config
