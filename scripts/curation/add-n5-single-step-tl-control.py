"""
append n5 single-step reactions to an existing training sequence file as TL sequences.

this is for control runs that should reuse an already-preprocessed sequence
corpus instead of regenerating all sequences from a paroutes release.

usage:
    uv run scripts/curation/add-n5-single-step-tl-control.py
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from icariadne.chem import canonicalize_smiles
from icariadne.data.curation.analysis import scan_sequence_files
from icariadne.data.io import (
    ContentHasher,
    build_file_info,
    save_lines_gz,
    stream_jsonl,
    stream_text_lines,
    write_manifest,
)
from icariadne.data.prompt import SynthesisSpec, build_training_sequence
from icariadne.data.representation import RouteNode
from icariadne.types import SmilesStr

DEFAULT_BASE_SEQUENCE_FILE = Path(
    "data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/"
    "trainval-sequences-T-TL-TLSe-TSe/training-augmented.sexpr.gz"
)
DEFAULT_N5_REACTIONS_DIR = Path("data/retrocast/training/paroutes/v2026-06-05/n5-single-step-reactions")
DEFAULT_OUTPUT_DIR = Path(
    "data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/"
    "trainval-sequences-T-TL-TLSe-TSe-n5-ss-tl-control"
)
ACTION = "scripts/curation/add-n5-single-step-tl-control.py"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="append n5 single-step reactions to an existing sequence corpus as TL depth-1 routes."
    )
    parser.add_argument("--base-sequence-file", type=Path, default=DEFAULT_BASE_SEQUENCE_FILE)
    parser.add_argument("--n5-reactions-dir", type=Path, default=DEFAULT_N5_REACTIONS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove existing training-augmented outputs in --output-dir before writing.",
    )
    parser.add_argument(
        "--skip-lengths",
        action="store_true",
        help="skip token length tensor generation.",
    )
    args = parser.parse_args()

    output_path = args.output_dir / "training-augmented.sexpr.gz"
    manifest_path = args.output_dir / "training-augmented.manifest.json"
    n5_jsonl_path = args.n5_reactions_dir / "all.jsonl.gz"
    n5_manifest_path = args.n5_reactions_dir / "manifest.json"

    _validate_inputs(
        base_sequence_file=args.base_sequence_file,
        n5_jsonl_path=n5_jsonl_path,
        n5_manifest_path=n5_manifest_path,
        output_path=output_path,
        overwrite=args.overwrite,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        _remove_existing_outputs(args.output_dir)

    base_count, n5_count, content_hash = _write_combined_sequence_file(
        base_sequence_file=args.base_sequence_file,
        n5_jsonl_path=n5_jsonl_path,
        output_path=output_path,
    )

    if not args.skip_lengths:
        scan_sequence_files(paths=[output_path], write_lengths=True)

    write_manifest(
        manifest_path,
        action=ACTION,
        source_files=[
            build_file_info(args.base_sequence_file, label="base_training_sequences"),
            build_file_info(n5_jsonl_path, label="n5_single_step_reactions"),
            build_file_info(n5_manifest_path, label="n5_single_step_manifest"),
        ],
        output_files={
            "training_sequences": build_file_info(
                output_path,
                label="training_sequences",
                content_sha256=content_hash,
            ),
        },
        parameters={
            "base_sequence_file": str(args.base_sequence_file),
            "appended_prompt_mode": "TL",
            "appended_route_depth": 1,
            "appended_source_format": "retrocast-n5-single-step-reactions-jsonl-gz",
            "appended_fields": {"query": "product", "route_children": "reactants"},
            "use_existing_preprocessed_sequences": True,
            "use_augmentation_for_appended_n5": False,
        },
        statistics={
            "base_sequences": base_count,
            "appended_n5_single_step_sequences": n5_count,
            "total_sequences": base_count + n5_count,
        },
    )

    print(f"wrote {output_path}")
    print(f"base sequences: {base_count}")
    print(f"n5 single-step TL sequences: {n5_count}")
    print(f"total sequences: {base_count + n5_count}")


def _validate_inputs(
    *,
    base_sequence_file: Path,
    n5_jsonl_path: Path,
    n5_manifest_path: Path,
    output_path: Path,
    overwrite: bool,
) -> None:
    if not base_sequence_file.exists():
        raise FileNotFoundError(f"base sequence file not found: {base_sequence_file}")
    if not n5_jsonl_path.exists():
        raise FileNotFoundError(f"n5 reaction file not found: {n5_jsonl_path}")
    if not n5_manifest_path.exists():
        raise FileNotFoundError(f"n5 manifest not found: {n5_manifest_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {output_path}. pass --overwrite to replace it.")


def _remove_existing_outputs(output_dir: Path) -> None:
    for path in output_dir.glob("training-augmented.*"):
        path.unlink()
    bucketing_manifest = output_dir / "bucketing.manifest.json"
    if bucketing_manifest.exists():
        bucketing_manifest.unlink()


def _write_combined_sequence_file(
    *,
    base_sequence_file: Path,
    n5_jsonl_path: Path,
    output_path: Path,
) -> tuple[int, int, str]:
    hasher = ContentHasher()
    base_count = 0
    n5_count = 0

    def stream_combined_sequences() -> Iterator[str]:
        nonlocal base_count, n5_count

        for sequence in stream_text_lines(base_sequence_file):
            if not sequence:
                continue
            hasher.update(sequence)
            base_count += 1
            yield sequence

        for record in stream_jsonl(n5_jsonl_path):
            sequence = _n5_single_step_record_to_tl_sequence(record)
            hasher.update(sequence)
            n5_count += 1
            yield sequence

    save_lines_gz(stream_combined_sequences(), output_path)
    return base_count, n5_count, hasher.hexdigest()


def _n5_single_step_record_to_tl_sequence(record: dict) -> str:
    product = SmilesStr(canonicalize_smiles(record["product"]))
    reactants = tuple(RouteNode(smiles=SmilesStr(canonicalize_smiles(reactant))) for reactant in record["reactants"])
    route = RouteNode(smiles=product, children=reactants)
    spec = SynthesisSpec._from_canon_str(query=product, route_depth=1)
    return build_training_sequence(route, spec)


if __name__ == "__main__":
    main()
