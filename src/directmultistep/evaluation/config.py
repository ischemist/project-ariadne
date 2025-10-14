from pathlib import Path

from pydantic import BaseModel, Field, FilePath

from directmultistep.model.config import ModelConfig


class BeamSearchConfig(BaseModel):
    beam_size: int = Field(..., gt=0)
    max_new_tokens: int = Field(..., gt=0)
    length_penalty: float = 0.5


class EvalConfig(BaseModel):
    run_name: str
    checkpoint_path: Path
    model: ModelConfig

    benchmark_path: FilePath
    stock_path: FilePath | None = None

    output_dir: Path
    beam_search: BeamSearchConfig

    @property
    def results_path(self) -> Path:
        return self.output_dir / f"{self.run_name}_results.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / f"{self.run_name}_metrics.json"
