import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FilePath, model_validator

from directmultistep.data.prompt import PromptMode


class CheckpointInfo(BaseModel):
    """a simple container for a checkpoint's path and token count."""

    path: Path
    tokens: int


class CheckpointSelectionConfig(BaseModel):
    """configures which checkpoint(s) to evaluate."""

    mode: Literal["specific", "latest", "sweep"] = "latest"
    # for mode='specific', provide a list of token counts
    tokens: list[int] | None = None
    # for mode='sweep', evaluate every Nth checkpoint
    every_n: int | None = Field(None, gt=0)
    reverse: bool = False

    @model_validator(mode="after")
    def check_params_for_mode(self) -> "CheckpointSelectionConfig":
        if self.mode == "specific" and not self.tokens:
            raise ValueError("mode 'specific' requires a non-empty list for 'tokens'.")
        if self.mode == "sweep" and (self.every_n is None or self.every_n <= 0):
            raise ValueError("mode 'sweep' requires a positive integer for 'every_n'.")
        return self


class BeamSearchConfig(BaseModel):
    beam_size: int = Field(..., gt=0)
    max_new_tokens: int = Field(..., gt=0)
    length_penalty: float = 0.5


class EvalConfig(BaseModel):
    logbook_dir: Path
    model_name_prefix: str  # for model name in retrocast exports
    eval_name_prefix: str  # e.g., "mkt-cnv-160"

    # configure which checkpoint(s) to run
    checkpoints: CheckpointSelectionConfig = Field(default_factory=CheckpointSelectionConfig)  # type: ignore

    prompt_mode: PromptMode = PromptMode.T

    benchmark_path: FilePath
    stock_path: FilePath | None = None

    beam_search: BeamSearchConfig

    @property
    def eval_name(self) -> str:
        """generates a unique name for the run, e.g., 'mkt-cnv-160-prompt=TLSd'"""
        return f"{self.eval_name_prefix}-prompt={self.prompt_mode.value}"

    @property
    def output_dir(self) -> Path:
        """the directory where all dms-native outputs for this eval will be saved."""
        return self.logbook_dir / "evaluations" / self.eval_name

    @property
    def retrocast_export_root(self) -> Path:
        """a deterministic subdirectory for retrocast standard artifacts."""
        return self.output_dir / "retrocast_export"

    @property
    def model_config_path(self) -> Path:
        """infers the path to the training config."""
        return self.logbook_dir / "config.yaml"

    def resolve_checkpoints(self) -> list[CheckpointInfo]:
        """finds all checkpoint paths to evaluate based on the selection config.""" ""
        checkpoints_root = self.logbook_dir / "training" / "checkpoints"
        if not checkpoints_root.exists():
            raise FileNotFoundError(f"checkpoints directory not found at {checkpoints_root}")
        all_checkpoint_infos: list[CheckpointInfo] = []
        for path in checkpoints_root.glob("tokens_*"):
            match = re.search(r"tokens_(\d+)", path.name)
            if match:
                all_checkpoint_infos.append(CheckpointInfo(path=path, tokens=int(match.group(1))))

        # sort by token count to ensure predictable order for 'latest' and 'sweep'
        all_checkpoint_infos.sort(key=lambda ci: ci.tokens, reverse=self.checkpoints.reverse)

        if not all_checkpoint_infos:
            raise FileNotFoundError(f"no checkpoints found in {checkpoints_root}")

        if self.checkpoints.mode == "latest":
            return [all_checkpoint_infos[-1]]

        if self.checkpoints.mode == "sweep":
            assert self.checkpoints.every_n is not None
            return all_checkpoint_infos[:: self.checkpoints.every_n]

        if self.checkpoints.mode == "specific":
            assert self.checkpoints.tokens is not None
            token_set = set(self.checkpoints.tokens)
            return [ci for ci in all_checkpoint_infos if ci.tokens in token_set]

        return []  # should be unreachable

    @model_validator(mode="after")
    def check_paths(self) -> "EvalConfig":
        if not self.logbook_dir.is_dir():
            raise ValueError(f"logbook_dir does not exist: {self.logbook_dir}")
        return self
