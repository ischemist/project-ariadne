import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, FilePath, field_validator, model_validator

from icariadne.data.prompt import PromptMode
from icariadne.evaluation.utils import format_token_count
from icariadne.exceptions import ConfigurationError, FileIOError


class CheckpointInfo(BaseModel):
    """a simple container for a checkpoint's path and token count."""

    path: Path
    tokens: int


class CheckpointSelectionConfig(BaseModel):
    """configures which checkpoint(s) to evaluate."""

    mode: Literal["specific", "closest", "latest", "sweep", "interval"] = "latest"
    # for mode='specific', provide a list of token counts
    tokens: list[int] | None = None
    # for mode='sweep', evaluate every Nth checkpoint
    every_n: int | None = Field(None, gt=0)
    token_interval: float | int | None = Field(None, gt=0)

    min_tokens: float | int | None = None
    max_tokens: float | int | None = None

    reverse: bool = False

    @field_validator("tokens", mode="before")
    @classmethod
    def cast_list_to_int(cls, v: list[int | float | str] | None) -> list[int] | None:
        if v is None:
            return None
        return [int(float(x)) for x in v]

    # validator for the single value fields
    @field_validator("min_tokens", "max_tokens", mode="before")
    @classmethod
    def cast_to_int(cls, v: float | int | str | None) -> int | None:
        if v is None:
            return None
        return int(float(v))

    @model_validator(mode="after")
    def check_params_for_mode(self) -> "CheckpointSelectionConfig":
        if self.mode in ("specific", "closest") and not self.tokens:
            raise ValueError(f"mode '{self.mode}' requires a non-empty list for 'tokens'.")
        if self.mode == "sweep" and (self.every_n is None or self.every_n <= 0):
            raise ValueError("mode 'sweep' requires a positive integer for 'every_n'.")
        if self.mode == "interval" and not self.token_interval:
            raise ValueError("mode 'interval' requires 'token_interval'.")
        return self


class BeamSearchConfig(BaseModel):
    beam_size: int = Field(..., gt=0)
    max_new_tokens: int = Field(..., gt=0)
    length_penalty: float = 0.5
    batch_size: int = Field(1, gt=0)
    prune_after_tokens: int | None = Field(None, gt=0)
    continuation_beam_size: int | None = Field(None, gt=0)
    profile_generation: bool = False

    @model_validator(mode="after")
    def check_dynamic_beam_params(self) -> "BeamSearchConfig":
        if self.continuation_beam_size is not None and self.prune_after_tokens is None:
            raise ValueError("prune_after_tokens is required when continuation_beam_size is set.")
        if self.continuation_beam_size is not None and self.continuation_beam_size > self.beam_size:
            raise ValueError("continuation_beam_size cannot exceed beam_size.")
        return self

    @property
    def final_beam_size(self) -> int:
        return self.continuation_beam_size or self.beam_size

    @property
    def search_label(self) -> str:
        if self.continuation_beam_size is None:
            return f"beam={self.beam_size}"
        return f"beam={self.beam_size}-prune{self.prune_after_tokens}-to{self.continuation_beam_size}"


# --- selection logic ---


def _apply_bounds(available: list[CheckpointInfo], config: CheckpointSelectionConfig) -> list[CheckpointInfo]:
    """filters checkpoints outside the [min, max] range."""
    min_t = config.min_tokens if config.min_tokens is not None else -1
    max_t = config.max_tokens if config.max_tokens is not None else float("inf")

    filtered = [c for c in available if min_t <= c.tokens <= max_t]

    if not filtered and available:
        all_tokens = [c.tokens for c in available]
        raise ConfigurationError(
            f"no checkpoints found within bounds "
            f"[{config.min_tokens or '-inf'}, {config.max_tokens or 'inf'}]. "
            f"available range: {min(all_tokens)} to {max(all_tokens)}",
            code="config.checkpoint_bounds_exclude_all",
            context={
                "min_tokens": config.min_tokens,
                "max_tokens": config.max_tokens,
                "available_min_tokens": min(all_tokens),
                "available_max_tokens": max(all_tokens),
            },
        )
    return filtered


def _select_closest(available: list[CheckpointInfo], targets: list[int]) -> list[CheckpointInfo]:
    """finds the nearest neighbor checkpoint for each target token count."""
    if not available:
        return []

    selected_map = {}
    for t in targets:
        # find the single checkpoint with minimal distance to target t
        best = min(available, key=lambda ci: abs(ci.tokens - t))
        selected_map[best.tokens] = best

    # return sorted unique checkpoints
    return sorted(selected_map.values(), key=lambda x: x.tokens)


def _select_interval(available: list[CheckpointInfo], interval: int | float) -> list[CheckpointInfo]:
    """snaps checkpoints to a global token grid (e.g. 0.25B, 0.50B, ...)."""
    if not available:
        return []

    max_tokens = available[-1].tokens
    targets = []
    curr = interval

    # build the ideal grid up to the max token count
    # allow a small buffer (10%) so we don't miss the final checkpoint if it's slightly off-grid
    while curr <= (max_tokens + interval * 0.1):
        targets.append(curr)
        curr += interval

    # find closest checkpoint for each grid point
    selected_map = {}
    for t in targets:
        # linear scan is fine, N_checkpoints is small
        best = min(available, key=lambda ci: abs(ci.tokens - t))
        selected_map[best.tokens] = best

    latest = available[-1]
    selected_map[latest.tokens] = latest

    return sorted(selected_map.values(), key=lambda x: x.tokens)


def _filter_checkpoints(available: list[CheckpointInfo], config: CheckpointSelectionConfig) -> list[CheckpointInfo]:
    # sort ascending by default for logic consistency
    available = sorted(available, key=lambda x: x.tokens)

    if config.mode == "latest":
        return [available[-1]]

    if config.mode == "specific":
        assert config.tokens is not None
        target_set = set(config.tokens)
        return [c for c in available if c.tokens in target_set]

    if config.mode == "closest":
        assert config.tokens is not None
        return _select_closest(available, config.tokens)

    if config.mode == "sweep":
        assert config.every_n is not None
        # if user wants reverse sweep, we flip, slice, then sort back
        source = available[::-1] if config.reverse else available
        selection = source[:: config.every_n]
        return sorted(selection, key=lambda x: x.tokens)

    if config.mode == "interval":
        assert config.token_interval is not None
        return _select_interval(available, config.token_interval)

    return []


def _discover_checkpoints(root: Path) -> list[CheckpointInfo]:
    if not root.exists():
        raise FileIOError(
            f"checkpoints directory not found at {root}",
            code="io.checkpoints_dir_not_found",
            context={"path": str(root)},
        )

    infos = []
    for path in root.glob("tokens_*"):
        match = re.search(r"tokens_(\d+)", path.name)
        if match:
            infos.append(CheckpointInfo(path=path, tokens=int(match.group(1))))

    if not infos:
        raise FileIOError(
            f"no checkpoints found in {root}",
            code="io.checkpoints_not_found",
            context={"path": str(root)},
        )
    return infos


class EvalConfig(BaseModel):
    logbook_dir: Path
    model_name_prefix: str  # for model name in retrocast exports
    eval_name_prefix: str  # e.g., "mkt-cnv-160"

    # configure which checkpoint(s) to run
    checkpoints: CheckpointSelectionConfig = Field(default_factory=CheckpointSelectionConfig)

    prompt_mode: PromptMode = PromptMode.T

    benchmark_path: FilePath
    score_benchmark_paths: list[FilePath] | None = None

    beam_search: BeamSearchConfig

    @property
    def eval_name(self) -> str:
        """generates a unique benchmark name for the run, e.g., 'mkt-cnv-160-prompt=TLSd'"""
        return f"{self.eval_name_prefix}-prompt={self.prompt_mode.value}"

    def model_name(self, token_count: int) -> str:
        """generates the model name for retrocast exports, e.g., 'r3-causal-12x3-160.0B-beam=50'"""
        return f"{self.model_name_prefix}-{format_token_count(token_count)}-{self.beam_search.search_label}"

    @property
    def retrocast_export_root(self) -> Path:
        """
        centralized location for all retrocast exports for this run.
        structure: logbook_dir/evaluations/retrocast_export
        """
        return self.logbook_dir / "evaluations" / "retrocast_export"

    @property
    def model_config_path(self) -> Path:
        """infers the path to the training config."""
        return self.logbook_dir / "config.yaml"

    @property
    def resolved_score_benchmark_paths(self) -> list[Path]:
        return list(self.score_benchmark_paths or [self.benchmark_path])

    def resolve_checkpoints(self) -> list[CheckpointInfo]:
        """orchestrates discovery and filtering."""
        checkpoints_root = self.logbook_dir / "training" / "checkpoints"

        # 1. discover
        available = _discover_checkpoints(checkpoints_root)

        # 2. apply bounds
        # this ensures 'latest' or 'sweep' only sees the valid window
        available = _apply_bounds(available, self.checkpoints)

        # 3. apply strategy
        selected = _filter_checkpoints(available, self.checkpoints)

        # 4. final sort
        return sorted(selected, key=lambda x: x.tokens, reverse=self.checkpoints.reverse)

    @model_validator(mode="after")
    def check_paths(self) -> "EvalConfig":
        if not self.logbook_dir.is_dir():
            raise ValueError(f"logbook_dir does not exist: {self.logbook_dir}")
        return self
