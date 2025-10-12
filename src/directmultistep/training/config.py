from pathlib import Path

from pydantic import BaseModel

from directmultistep.model.config import ModelConfig


class DataConfig(BaseModel):
    dataset_folder: str
    train_file: str
    val_file: str
    vocab_name: str
    batch_size: int = 32
    num_workers: int = 4

    bucket_boundaries: list[int]

    @property
    def train_path(self) -> Path:
        return Path(self.dataset_folder) / self.train_file

    @property
    def train_file_gz(self) -> Path:
        return Path(self.dataset_folder) / (self.train_file + ".gz")

    @property
    def val_path(self) -> Path:
        return Path(self.dataset_folder) / self.val_file

    @property
    def train_manifest(self) -> Path:
        return Path(self.dataset_folder) / "train-augmented.manifest.json"

    @property
    def val_manifest(self) -> Path:
        return Path(self.dataset_folder) / "val.manifest.json"


class OptimizerConfig(BaseModel):
    lr: float = 3e-4
    warmup_steps: int = 2000
    decay_steps: int = 100000
    decay_factor: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0


class CheckpointConfig(BaseModel):
    save_dir: Path = Path("runs")
    save_every_n_steps: int | None = 5000  # save every N steps
    save_every_n_epochs: int | None = None  # or every N epochs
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
    max_epochs: int = 10
    log_every_n_steps: int = 100

    data: DataConfig
    model: ModelConfig
    optimizer: OptimizerConfig
    checkpoint: CheckpointConfig
    lr_finder: LRFinderConfig | None = None

    @property
    def checkpoint_dir(self) -> Path:
        return self.checkpoint.save_dir / self.run_name / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        return self.checkpoint.save_dir / self.run_name / "metrics"
