from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FilePath, model_validator

from directmultistep.training.utils import find_latest_checkpoint


class BeamSearchConfig(BaseModel):
    beam_size: int = Field(..., gt=0)
    max_new_tokens: int = Field(..., gt=0)
    length_penalty: float = 0.5


class EvalConfig(BaseModel):
    training_run_dir: Path
    # unique name for this evaluation run
    eval_name: str
    # which checkpoint to use. "latest" will be resolved automatically.
    checkpoint_step: int | Literal["latest"] = "latest"

    benchmark_path: FilePath
    stock_path: FilePath | None = None

    beam_search: BeamSearchConfig

    @property
    def output_dir(self) -> Path:
        """the directory where all outputs for this eval will be saved."""
        return self.training_run_dir / "evaluations" / self.eval_name

    @property
    def results_path(self) -> Path:
        return self.output_dir / "results.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / "metrics.json"

    @property
    def model_config_path(self) -> Path:
        """infers the path to the training config."""
        return self.training_run_dir / "config.yaml"

    @property
    def checkpoint_path(self) -> Path:
        """infers the path to the specific checkpoint directory."""
        checkpoints_root = self.training_run_dir / "training" / "checkpoints"
        if self.checkpoint_step == "latest":
            latest = find_latest_checkpoint(checkpoints_root)
            if latest is None:
                raise FileNotFoundError(f"no checkpoints found in {checkpoints_root}")
            return latest
        else:
            return checkpoints_root / f"step_{self.checkpoint_step}"

    @model_validator(mode="after")
    def check_paths(self) -> "EvalConfig":
        if not self.training_run_dir.is_dir():
            raise ValueError(f"training_run_dir does not exist: {self.training_run_dir}")
        return self
