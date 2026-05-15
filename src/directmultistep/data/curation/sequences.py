from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO

from tqdm import tqdm

from directmultistep.data.curation._common import GeneratedTextFileSummary, summarize_text_output
from directmultistep.data.io import ContentHasher
from directmultistep.data.prompt import PromptVariation, SmStrategy, SynthesisSpec, build_training_sequence
from directmultistep.data.representation import PermutationStrategy, RouteNode
from directmultistep.logging import logger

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


@dataclass
class _OutputWriterState:
    path: Path
    writer: TextIO
    hasher: ContentHasher
    line_count: int = 0


def stream_specs_for_variation(route: RouteNode, variation: PromptVariation) -> Iterator[SynthesisSpec]:
    """stream conditioning specs for one route under one prompt variation."""
    query = route.smiles
    spec_depth = route.route_depth if variation.use_length else None

    if variation.sm_strategy == SmStrategy.NONE:
        yield SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth)
        return

    if variation.sm_strategy == SmStrategy.DEEPEST:
        yield SynthesisSpec._from_canon_str(
            query=query,
            route_depth=spec_depth,
            required_leaves=[route.get_deepest_leaf()],
        )
        return

    if variation.sm_strategy == SmStrategy.EACH:
        for smiles in route.starting_materials:
            yield SynthesisSpec._from_canon_str(
                query=query,
                route_depth=spec_depth,
                required_leaves=[smiles],
            )
        return

    if variation.sm_strategy == SmStrategy.COMBINED:
        yield SynthesisSpec._from_canon_str(
            query=query,
            route_depth=spec_depth,
            required_leaves=route.starting_materials,
        )
        return

    raise ValueError(f"unsupported prompt variation: {variation}")


def create_spec_variations(route: RouteNode, variations: Iterable[PromptVariation]) -> list[SynthesisSpec]:
    """create conditioning specs for a route under the requested prompt variations."""
    specs: list[SynthesisSpec] = []
    for variation in variations:
        specs.extend(stream_specs_for_variation(route, variation))
    return specs


def _stream_sequences_for_variation(
    route: RouteNode,
    variation: PromptVariation,
    *,
    use_augmentation: bool,
) -> Iterator[str]:
    routes_to_process = (
        [route.get_single_permutation(strategy) for strategy in AUGMENTATION_STRATEGIES] + [route]
        if use_augmentation
        else [route]
    )
    for augmented_route in routes_to_process:
        for spec in stream_specs_for_variation(augmented_route, variation):
            yield build_training_sequence(augmented_route, spec)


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

    with (
        output_path.open("wb") as raw_file,
        gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0) as gzip_file,
        TextIOWrapper(gzip_file, encoding="utf-8") as writer,
    ):
        pbar = tqdm(
            routes,
            desc=f"writing training sequences to {output_path.name}",
            unit="route",
            dynamic_ncols=True,
        )
        for route in pbar:
            route_count += 1
            for variation in variations:
                for sequence in _stream_sequences_for_variation(route, variation, use_augmentation=True):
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
    """
    stream routes into one evaluation file per prompt variation.

    we intentionally keep one writer open per variation and walk the input routes
    only once. that avoids reparsing and recompressing the source corpus once per
    output file, which matters more than the extra control-flow plumbing as the
    dataset grows.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_states: dict[str, _OutputWriterState] = {}
    output_files: dict[str, GeneratedTextFileSummary] = {}
    route_count = 0
    total_sequences = 0

    # the number of output files depends on the requested variations, so we use
    # exitstack to manage a dynamic set of writers while still streaming the
    # input routes in a single pass.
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
                for sequence in _stream_sequences_for_variation(route, variation, use_augmentation=False):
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
