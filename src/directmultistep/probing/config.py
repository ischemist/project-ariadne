"""
configuration models for probing experiments.

defines pydantic models for declarative YAML-based configuration of feature
extraction, correlation analysis, and baseline comparisons.
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DatasetConfig(BaseModel):
    """configuration for loading molecular property datasets."""

    path: Path
    name: str
    format: Literal["tab"] = "tab"

    @field_validator("path")
    @classmethod
    def check_path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"dataset path does not exist: {v}")
        return v


class ExtractionConfig(BaseModel):
    """configuration for feature extraction from model checkpoints."""

    layers: list[int] | Literal["all"]
    pooling_strategy: str = "target_prompt"
    batch_size: int = Field(32, gt=0)
    device: str = "cpu"

    @field_validator("pooling_strategy")
    @classmethod
    def validate_pooling(cls, v: str) -> str:
        valid = {"last", "mean", "first", "sos", "target_prompt"}
        if v not in valid:
            raise ValueError(f"pooling_strategy must be one of {valid}, got '{v}'")
        return v


class MLPConfig(BaseModel):
    """configuration for MLP classifier/regressor."""

    hidden_layer_sizes: list[int] = Field(default=[1024], min_length=1)
    activation: str = "relu"
    max_iter: int = Field(1000, gt=0)
    early_stopping: bool = True
    validation_fraction: float = Field(0.1, gt=0, lt=1)
    n_iter_no_change: int = Field(10, gt=0)


class AnalysisConfig(BaseModel):
    """configuration for correlation analysis."""

    models: list[Literal["logistic", "mlp", "linear"]]
    mlp_config: MLPConfig = Field(default_factory=MLPConfig)
    cv_folds: int = Field(5, gt=1)
    random_state: int = 42

    @field_validator("models")
    @classmethod
    def validate_models(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("at least one model must be specified")
        return v


class BaselineConfig(BaseModel):
    """configuration for ECFP4 baseline comparisons."""

    enabled: bool = True
    ecfp_radius: int = Field(2, ge=1)
    ecfp_nbits: int = Field(2048, gt=0)
    use_features: bool = False


class ProbingConfig(BaseModel):
    """
    main configuration for probing experiments.

    organizes all settings for feature extraction, correlation analysis,
    and baseline comparisons in a declarative YAML-friendly format.
    """

    name: str
    task_type: Literal["classification", "regression"]

    logbook_dir: Path
    checkpoint_tokens: str
    vocab_version: str = "v2_sexp_dms"

    dataset: DatasetConfig
    extraction: ExtractionConfig
    analysis: AnalysisConfig
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)

    @field_validator("logbook_dir")
    @classmethod
    def check_logbook_exists(cls, v: Path) -> Path:
        if not v.is_dir():
            raise ValueError(f"logbook_dir does not exist: {v}")
        return v

    @property
    def checkpoint_path(self) -> Path:
        """resolve checkpoint path from logbook and token count."""
        return self.logbook_dir / "training" / "checkpoints" / f"tokens_{self.checkpoint_tokens}"

    @property
    def model_config_path(self) -> Path:
        """path to the training config YAML."""
        return self.logbook_dir / "config.yaml"

    @property
    def output_dir(self) -> Path:
        """root directory for all probing outputs for this dataset."""
        return self.logbook_dir / "probing" / self.dataset.name

    @property
    def features_dir(self) -> Path:
        """directory for extracted features."""
        return self.output_dir / "features"

    @property
    def analysis_dir(self) -> Path:
        """directory for correlation analysis results."""
        return self.output_dir / "analysis"

    @property
    def baseline_dir(self) -> Path:
        """directory for baseline (ECFP4) results."""
        return self.output_dir / "baseline"

    def compute_config_hash(self) -> str:
        """
        compute a hash of extraction-relevant config fields.

        used for cache invalidation: if config changes, features are re-extracted.
        """
        relevant_fields = {
            "checkpoint_tokens": self.checkpoint_tokens,
            "logbook_dir": str(self.logbook_dir),
            "layers": self.extraction.layers,
            "pooling_strategy": self.extraction.pooling_strategy,
            "vocab_version": self.vocab_version,
        }
        content = json.dumps(relevant_fields, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
