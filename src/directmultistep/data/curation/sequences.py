from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from tqdm import tqdm

from directmultistep.data.curation._common import (
    GeneratedTextFileSummary,
    summarize_text_output,
)
from directmultistep.data.io import ContentHasher
from directmultistep.data.prompt import PromptVariation, SmStrategy, SynthesisSpec, build_training_sequence
from directmultistep.data.representation import PermutationStrategy, RouteNode
from directmultistep.logging import logger

if TYPE_CHECKING:
    from retrocast.curation.training.records import TrainingRouteRecord


AUGMENTATION_STRATEGIES = (
    PermutationStrategy.FULL,
    PermutationStrategy.ROOT_ONLY,
    PermutationStrategy.DEEPEST_ONLY,
)


@dataclass(frozen=True)
class SequenceGenerationSummary:
    source_route_count: int
    total_sequences: int
    output_files: dict[str, GeneratedTextFileSummary]
    source_split: str | None = None


@dataclass
class _OutputWriterState:
    path: Path
    writer: TextIO
    hasher: ContentHasher
    line_count: int = 0


def _observe_retrocast_split(observed_split: str | None, next_split: str | None) -> str | None:
    if observed_split is None:
        return next_split
    if next_split is None or next_split == observed_split:
        return observed_split
    raise ValueError(f"retrocast training-set file mixes splits: saw '{observed_split}' then '{next_split}'")


def create_spec_variations(route: RouteNode, variations: Iterable[PromptVariation]) -> list[SynthesisSpec]:
    """create conditioning specs for a route under the requested prompt variations."""
    query = route.smiles
    depth = route.route_depth

    specs = []
    for variation in variations:
        spec_depth = depth if variation.use_length else None

        if variation.sm_strategy == SmStrategy.NONE:
            specs.append(SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth))
        elif variation.sm_strategy == SmStrategy.DEEPEST:
            specs.append(
                SynthesisSpec._from_canon_str(
                    query=query,
                    route_depth=spec_depth,
                    required_leaves=[route.get_deepest_leaf()],
                )
            )
        elif variation.sm_strategy == SmStrategy.EACH:
            for smiles in route.starting_materials:
                specs.append(
                    SynthesisSpec._from_canon_str(
                        query=query,
                        route_depth=spec_depth,
                        required_leaves=[smiles],
                    )
                )
        elif variation.sm_strategy == SmStrategy.COMBINED:
            specs.append(
                SynthesisSpec._from_canon_str(
                    query=query,
                    route_depth=spec_depth,
                    required_leaves=route.starting_materials,
                )
            )
    return specs


def _iter_sequences_for_route(
    route: RouteNode,
    variations: Iterable[PromptVariation],
    *,
    use_augmentation: bool,
) -> Iterator[tuple[PromptVariation, str]]:
    routes_to_process = (
        [route.get_single_permutation(strategy) for strategy in AUGMENTATION_STRATEGIES] + [route]
        if use_augmentation
        else [route]
    )
    for augmented_route in routes_to_process:
        for variation in variations:
            for spec in create_spec_variations(augmented_route, [variation]):
                yield variation, build_training_sequence(augmented_route, spec)


def write_training_sequences(
    routes: Iterable[RouteNode],
    *,
    variations: list[PromptVariation],
    output_path: Path,
) -> SequenceGenerationSummary:
    """stream routes into one augmented training sequence file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = ContentHasher()
    route_count = 0
    sequence_count = 0

    with ExitStack() as stack:
        raw_file = stack.enter_context(output_path.open("wb"))
        gzip_file = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0))
        writer = stack.enter_context(TextIOWrapper(gzip_file, encoding="utf-8"))
        pbar = tqdm(
            routes,
            desc=f"writing training sequences to {output_path.name}",
            unit="route",
            dynamic_ncols=True,
        )
        for route in pbar:
            route_count += 1
            for _, sequence in _iter_sequences_for_route(route, variations, use_augmentation=True):
                writer.write(sequence + "\n")
                sequence_count += 1
                hasher.update(sequence)

    logger.info(f"wrote {sequence_count} sequences to {output_path}")
    return SequenceGenerationSummary(
        source_route_count=route_count,
        total_sequences=sequence_count,
        output_files={
            "training_sequences": summarize_text_output(
                output_path,
                line_count=sequence_count,
                hasher=hasher,
            )
        },
    )


def write_evaluation_sequences(
    routes: Iterable[RouteNode],
    *,
    output_dir: Path,
    output_prefix: str,
    variations: list[PromptVariation],
) -> SequenceGenerationSummary:
    """stream routes into one evaluation file per prompt variation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_states: dict[str, _OutputWriterState] = {}
    output_files: dict[str, GeneratedTextFileSummary] = {}
    route_count = 0
    total_sequences = 0

    with ExitStack() as stack:
        for variation in variations:
            output_path = output_dir / f"{output_prefix}-{variation.key}.sexpr.gz"
            raw_file = stack.enter_context(output_path.open("wb"))
            gzip_file = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0))
            output_states[variation.key] = _OutputWriterState(
                path=output_path,
                writer=stack.enter_context(TextIOWrapper(gzip_file, encoding="utf-8")),
                hasher=ContentHasher(),
            )

        pbar = tqdm(
            routes,
            desc=f"writing {output_prefix} sequences",
            unit="route",
            dynamic_ncols=True,
        )
        for route in pbar:
            route_count += 1
            for variation in variations:
                state = output_states[variation.key]
                for _, sequence in _iter_sequences_for_route(route, [variation], use_augmentation=False):
                    state.writer.write(sequence + "\n")
                    state.hasher.update(sequence)
                    state.line_count += 1
                    total_sequences += 1

    for key, state in output_states.items():
        output_files[key] = summarize_text_output(state.path, line_count=state.line_count, hasher=state.hasher)

    logger.info(f"generated evaluation sequences for {len(variations)} variations in {output_dir}")
    return SequenceGenerationSummary(
        source_route_count=route_count,
        total_sequences=total_sequences,
        output_files=output_files,
    )


def write_retrocast_training_sequences(
    records: Iterable[TrainingRouteRecord],
    *,
    variations: list[PromptVariation],
    output_path: Path,
) -> SequenceGenerationSummary:
    """stream retrocast training records into one augmented training sequence file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = ContentHasher()
    observed_split: str | None = None
    route_count = 0
    sequence_count = 0

    with ExitStack() as stack:
        raw_file = stack.enter_context(output_path.open("wb"))
        gzip_file = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0))
        writer = stack.enter_context(TextIOWrapper(gzip_file, encoding="utf-8"))
        pbar = tqdm(
            records,
            desc=f"writing training sequences to {output_path.name}",
            unit="record",
            dynamic_ncols=True,
        )
        for record in pbar:
            observed_split = _observe_retrocast_split(observed_split, record.split)
            route = RouteNode.from_retrocast_route(record.route)
            route_count += 1
            for _, sequence in _iter_sequences_for_route(route, variations, use_augmentation=True):
                writer.write(sequence + "\n")
                sequence_count += 1
                hasher.update(sequence)

    logger.info(f"wrote {sequence_count} retrocast training sequences to {output_path}")
    return SequenceGenerationSummary(
        source_route_count=route_count,
        total_sequences=sequence_count,
        output_files={
            "training_sequences": summarize_text_output(
                output_path,
                line_count=sequence_count,
                hasher=hasher,
            )
        },
        source_split=observed_split,
    )


def write_retrocast_validation_sequences(
    records: Iterable[TrainingRouteRecord],
    *,
    output_dir: Path,
    output_prefix: str,
    variations: list[PromptVariation],
) -> SequenceGenerationSummary:
    """stream retrocast validation records into one evaluation file per prompt variation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_states: dict[str, _OutputWriterState] = {}
    output_files: dict[str, GeneratedTextFileSummary] = {}
    observed_split: str | None = None
    route_count = 0
    total_sequences = 0

    with ExitStack() as stack:
        for variation in variations:
            output_path = output_dir / f"{output_prefix}-{variation.key}.sexpr.gz"
            raw_file = stack.enter_context(output_path.open("wb"))
            gzip_file = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0))
            output_states[variation.key] = _OutputWriterState(
                path=output_path,
                writer=stack.enter_context(TextIOWrapper(gzip_file, encoding="utf-8")),
                hasher=ContentHasher(),
            )

        pbar = tqdm(
            records,
            desc=f"writing {output_prefix} sequences",
            unit="record",
            dynamic_ncols=True,
        )
        for record in pbar:
            observed_split = _observe_retrocast_split(observed_split, record.split)
            route = RouteNode.from_retrocast_route(record.route)
            route_count += 1
            for variation in variations:
                state = output_states[variation.key]
                for _, sequence in _iter_sequences_for_route(route, [variation], use_augmentation=False):
                    state.writer.write(sequence + "\n")
                    state.hasher.update(sequence)
                    state.line_count += 1
                    total_sequences += 1

    for key, state in output_states.items():
        output_files[key] = summarize_text_output(state.path, line_count=state.line_count, hasher=state.hasher)

    logger.info(f"generated retrocast validation sequences for {len(variations)} variations in {output_dir}")
    return SequenceGenerationSummary(
        source_route_count=route_count,
        total_sequences=total_sequences,
        output_files=output_files,
        source_split=observed_split,
    )
