"""
build mixed corpora for route-depth, route-step, and single-step transfer experiments.

examples:
    uv run scripts/curation/build-depth-cot-corpus.py \
        --base-sequence-file data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/trainval-sequences-T/training-augmented.sexpr.gz \
        --n5-reactions-dir data/retrocast/training/paroutes/v2026-06-05/n5-single-step-reactions \
        --output-dir data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/trainval-sequences-T-n5-ss-t-tl-steps-x8 \
        --copy-base \
        --single-step-repeat 8 \
        --single-step-modes t depth steps depth_steps direct_depth direct_steps \
        --write-buckets
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, get_args

from icariadne.chem import canonicalize_smiles
from icariadne.data.curation.analysis import create_bucket_boundaries, scan_sequence_files
from icariadne.data.io import (
    ContentHasher,
    build_file_info,
    save_lines_gz,
    stream_jsonl,
    stream_text_lines,
    write_manifest,
)
from icariadne.data.prompt import SynthesisSpec, build_training_sequence, parse_synthesis_generation
from icariadne.data.representation import RouteNode
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.types import SmilesStr

SequenceMode = Literal["t", "depth", "steps", "depth_steps", "direct_depth", "direct_steps", "direct_depth_steps"]

DEFAULT_N5_REACTIONS_DIR = Path("data/retrocast/training/paroutes/v2026-06-05/n5-single-step-reactions")
ACTION = "scripts/curation/build-depth-cot-corpus.py"


def main() -> None:
    parser = argparse.ArgumentParser(description="build depth/cot experiment sequence corpora")
    parser.add_argument("--base-sequence-file", type=Path)
    parser.add_argument("--n5-reactions-dir", type=Path, default=DEFAULT_N5_REACTIONS_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--copy-base", action="store_true", help="copy --base-sequence-file into the output corpus")
    parser.add_argument("--base-repeat", type=int, default=1, help="repeat copied base corpus this many times")
    parser.add_argument("--max-base-sequences", type=int, help="debug limit applied per base pass")
    parser.add_argument(
        "--base-transform-modes",
        nargs="*",
        choices=get_args(SequenceMode),
        default=[],
        help="parse base routes and emit transformed variants",
    )
    parser.add_argument(
        "--base-transform-repeat",
        type=int,
        default=1,
        help="repeat transformed base variants this many times",
    )
    parser.add_argument(
        "--single-step-modes",
        nargs="*",
        choices=get_args(SequenceMode),
        default=[],
        help="emit n5 single-step reaction variants in these modes",
    )
    parser.add_argument("--single-step-repeat", type=int, default=1)
    parser.add_argument("--max-single-step-records", type=int, help="debug limit applied per single-step pass")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-lengths", action="store_true")
    parser.add_argument("--write-buckets", action="store_true")
    parser.add_argument("--num-head-buckets", type=int, default=8)
    parser.add_argument("--num-tail-buckets", type=int, default=4)
    parser.add_argument("--tail-split-percentile", type=float, default=95.0)
    args = parser.parse_args()

    output_path = args.output_dir / "training-augmented.sexpr.gz"
    manifest_path = args.output_dir / "training-augmented.manifest.json"
    n5_jsonl_path = args.n5_reactions_dir / "all.jsonl.gz"
    n5_manifest_path = args.n5_reactions_dir / "manifest.json"

    _validate_args(
        base_sequence_file=args.base_sequence_file,
        n5_jsonl_path=n5_jsonl_path,
        n5_manifest_path=n5_manifest_path,
        output_path=output_path,
        copy_base=args.copy_base,
        base_transform_modes=args.base_transform_modes,
        single_step_modes=args.single_step_modes,
        overwrite=args.overwrite,
        base_repeat=args.base_repeat,
        base_transform_repeat=args.base_transform_repeat,
        single_step_repeat=args.single_step_repeat,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        _remove_existing_outputs(args.output_dir)

    content_hasher = ContentHasher()
    counts: Counter[str] = Counter()

    def stream_output_sequences() -> Iterator[str]:
        if args.copy_base:
            assert args.base_sequence_file is not None
            for _ in range(args.base_repeat):
                for row_index, sequence in enumerate(stream_text_lines(args.base_sequence_file), start=1):
                    if args.max_base_sequences is not None and row_index > args.max_base_sequences:
                        break
                    if sequence:
                        counts["base_copy"] += 1
                        content_hasher.update(sequence)
                        yield sequence

        if args.base_transform_modes:
            assert args.base_sequence_file is not None
            for _ in range(args.base_transform_repeat):
                for row_index, sequence in enumerate(stream_text_lines(args.base_sequence_file), start=1):
                    if args.max_base_sequences is not None and row_index > args.max_base_sequences:
                        break
                    if not sequence:
                        continue
                    route = parse_synthesis_generation(sequence).route
                    for mode in args.base_transform_modes:
                        transformed = _build_sequence_for_mode(route, mode)
                        counts[f"base_transform_{mode}"] += 1
                        content_hasher.update(transformed)
                        yield transformed

        if args.single_step_modes:
            for _ in range(args.single_step_repeat):
                for row_index, record in enumerate(stream_jsonl(n5_jsonl_path), start=1):
                    if args.max_single_step_records is not None and row_index > args.max_single_step_records:
                        break
                    route = _n5_single_step_record_to_route(record)
                    for mode in args.single_step_modes:
                        sequence = _build_sequence_for_mode(route, mode)
                        counts[f"single_step_{mode}"] += 1
                        content_hasher.update(sequence)
                        yield sequence

    total_written = save_lines_gz(stream_output_sequences(), output_path)
    scan_summary = None
    if not args.skip_lengths:
        scan_summary = scan_sequence_files(paths=[output_path], write_lengths=True)
    if args.write_buckets:
        lengths_path = output_path.with_suffix("").with_suffix(".lengths.pt")
        create_bucket_boundaries(
            lengths_file=lengths_path,
            tail_split_percentile=args.tail_split_percentile,
            num_head_buckets=args.num_head_buckets,
            num_tail_buckets=args.num_tail_buckets,
        )

    source_files = []
    if args.base_sequence_file is not None:
        source_files.append(build_file_info(args.base_sequence_file, label="base_sequence_file"))
    if args.single_step_modes:
        source_files.extend(
            [
                build_file_info(n5_jsonl_path, label="n5_single_step_reactions"),
                build_file_info(n5_manifest_path, label="n5_single_step_manifest"),
            ]
        )

    statistics: dict[str, object] = {
        "total_sequences": total_written,
        "counts_by_component": dict(sorted(counts.items())),
    }
    if scan_summary is not None:
        statistics["total_tokens"] = scan_summary.total_tokens
        statistics["max_sequence_length"] = scan_summary.max_sequence_length

    write_manifest(
        manifest_path,
        action=ACTION,
        source_files=source_files,
        output_files={
            "training_sequences": build_file_info(
                output_path,
                label="training_sequences",
                content_sha256=content_hasher.hexdigest(),
            ),
        },
        parameters={
            "copy_base": args.copy_base,
            "base_repeat": args.base_repeat,
            "base_transform_modes": args.base_transform_modes,
            "base_transform_repeat": args.base_transform_repeat,
            "max_base_sequences": args.max_base_sequences,
            "single_step_modes": args.single_step_modes,
            "single_step_repeat": args.single_step_repeat,
            "max_single_step_records": args.max_single_step_records,
        },
        statistics=statistics,
    )

    print(f"wrote {output_path}")
    print(f"total sequences: {total_written}")
    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")


def _validate_args(
    *,
    base_sequence_file: Path | None,
    n5_jsonl_path: Path,
    n5_manifest_path: Path,
    output_path: Path,
    copy_base: bool,
    base_transform_modes: list[str],
    single_step_modes: list[str],
    overwrite: bool,
    base_repeat: int,
    base_transform_repeat: int,
    single_step_repeat: int,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}. pass --overwrite to replace it.")
    if copy_base or base_transform_modes:
        if base_sequence_file is None:
            raise ValueError("--base-sequence-file is required for base copy or transform modes")
        if not base_sequence_file.exists():
            raise FileNotFoundError(f"base sequence file not found: {base_sequence_file}")
    if single_step_modes:
        if not n5_jsonl_path.exists():
            raise FileNotFoundError(f"n5 reaction file not found: {n5_jsonl_path}")
        if not n5_manifest_path.exists():
            raise FileNotFoundError(f"n5 manifest not found: {n5_manifest_path}")
    if not copy_base and not base_transform_modes and not single_step_modes:
        raise ValueError("nothing to write; enable --copy-base, --base-transform-modes, or --single-step-modes")
    if base_repeat < 1 or base_transform_repeat < 1 or single_step_repeat < 1:
        raise ValueError("repeat counts must be positive")


def _remove_existing_outputs(output_dir: Path) -> None:
    for path in output_dir.glob("training-augmented.*"):
        path.unlink()
    bucketing_manifest = output_dir / "bucketing.manifest.json"
    if bucketing_manifest.exists():
        bucketing_manifest.unlink()


def _n5_single_step_record_to_route(record: dict) -> RouteNode:
    product = SmilesStr(canonicalize_smiles(record["product"]))
    reactants = tuple(RouteNode(smiles=SmilesStr(canonicalize_smiles(reactant))) for reactant in record["reactants"])
    return RouteNode(smiles=product, children=reactants)


def _build_sequence_for_mode(route: RouteNode, mode: str) -> str:
    has_depth = "depth" in mode
    has_steps = "steps" in mode
    spec = SynthesisSpec._from_canon_str(
        query=route.smiles,
        route_depth=route.route_depth if has_depth else None,
        route_steps=route.route_steps if has_steps else None,
    )
    if mode.startswith("direct_"):
        return f"{spec.to_training_prefix()} {SExpressionTokenizer.eos_token}"
    return build_training_sequence(route, spec)


if __name__ == "__main__":
    main()
