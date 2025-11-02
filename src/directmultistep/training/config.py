from pathlib import Path

from pydantic import BaseModel

from directmultistep.model.config import ModelConfig


class DataConfig(BaseModel):
    logbook_dir: Path
    dataset_dir: Path
    train_file: str
    val_files: dict[str, str]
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
        return self.dataset_dir / (self.train_file + ".gz")

    @property
    def val_paths(self) -> dict[str, Path]:
        return {name: self.dataset_dir / "eval-sequences" / path for name, path in self.val_files.items()}

    @property
    def train_manifest(self) -> Path:
        return self.dataset_dir / "train-augmented.manifest.json"

    @property
    def val_manifest(self) -> Path:
        return Path(self.dataset_dir) / "val.manifest.json"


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
    lr_finder: LRFinderConfig | None = None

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
    # uv run -m directmultistep.training.config
