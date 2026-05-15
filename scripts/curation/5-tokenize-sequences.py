"""
builds a base vocabulary from the retrocast training corpus, or audits/extends an
existing vocabulary with additional sequence files.

usage:
    uv run scripts/curation/5-tokenize-sequences.py --dataset-dir data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5 --output v4_sexp_dms_vocab.yaml --version 4.0
    uv run scripts/curation/5-tokenize-sequences.py --existing-vocab v5_reaction_holdout_sexp_dms_vocab.yaml --extra-coverage-paths data/processed/retrocast/benchmarks/mkt-cnv-160/eval-sequences data/processed/retrocast/benchmarks/mkt-lin-500/eval-sequences
    uv run scripts/curation/5-tokenize-sequences.py --existing-vocab v5_reaction_holdout_sexp_dms_vocab.yaml --extra-coverage-paths data/processed/retrocast/benchmarks/mkt-cnv-160/eval-sequences --apply-updates

"""

import argparse
from pathlib import Path
from typing import Any

import yaml

from directmultistep.data.curation.analysis import create_vocabulary_from_sequences, scan_sequence_files
from directmultistep.data.io import to_repo_relative_str

base_dir = Path(__file__).resolve().parents[2]
default_test_seq_dir = base_dir / "data" / "processed" / "paroutes" / "test_sequences"
default_vocab_dir = base_dir / "src" / "directmultistep" / "assets" / "vocabulary"


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return base_dir / path


def _resolve_output_vocab_path(output_name: str) -> Path:
    output_path = Path(output_name)
    if output_path.is_absolute():
        return output_path
    return default_vocab_dir / output_path


def _resolve_existing_vocab_path(existing_vocab: str) -> Path:
    path = Path(existing_vocab)
    if path.is_absolute():
        return path
    if path.parent != Path("."):
        return _resolve_path(existing_vocab)
    if path.suffix == ".yaml":
        return default_vocab_dir / path.name
    return default_vocab_dir / f"{existing_vocab}.yaml"


def _resolve_train_seq_dir(dataset_dir: Path, requested_dir: str | None) -> Path:
    if requested_dir:
        return dataset_dir / requested_dir

    candidates = sorted(
        path
        for path in dataset_dir.iterdir()
        if path.is_dir() and path.name.startswith(("training-sequences-", "train-sequences-"))
    )
    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"could not infer a unique training sequence directory under '{dataset_dir}'. pass --train-seq-dir explicitly."
    )


def _resolve_validation_seq_dir(dataset_dir: Path) -> Path:
    validation_dir = dataset_dir / "validation-sequences"
    if validation_dir.exists():
        return validation_dir
    return dataset_dir / "eval-sequences"


def _collect_sequence_files(paths: list[str]) -> list[Path]:
    sequence_files_by_key: dict[Path, Path] = {}
    for path_str in paths:
        path = _resolve_path(path_str)
        if path.is_file():
            if path.suffix not in {".sexpr", ".gz"} or not path.name.endswith((".sexpr", ".sexpr.gz")):
                raise ValueError(f"coverage file is not a supported sequence file: {path}")
            resolved_path = path.resolve()
            key = resolved_path.with_suffix("") if resolved_path.suffix == ".gz" else resolved_path
            sequence_files_by_key.setdefault(key, resolved_path)
            continue
        if path.is_dir():
            candidates = sorted(list(path.rglob("*.sexpr")) + list(path.rglob("*.sexpr.gz")))
            for candidate in candidates:
                resolved_candidate = candidate.resolve()
                key = resolved_candidate.with_suffix("") if resolved_candidate.suffix == ".gz" else resolved_candidate
                existing = sequence_files_by_key.get(key)
                if existing is None or (existing.suffix != ".gz" and resolved_candidate.suffix == ".gz"):
                    sequence_files_by_key[key] = resolved_candidate
            continue
        raise FileNotFoundError(f"coverage path not found: {path}")

    deduped_files = sorted(sequence_files_by_key.values())
    if not deduped_files:
        raise ValueError("no sequence files found in the provided coverage paths")
    return deduped_files


def _load_vocab_yaml(vocab_path: Path) -> dict[str, Any]:
    with vocab_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_vocab_yaml(vocab_path: Path, vocab_data: dict[str, Any]) -> None:
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    with vocab_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(vocab_data, f, sort_keys=False, allow_unicode=False)


def _audit_or_extend_vocab(
    *,
    vocab_path: Path,
    sequence_files: list[Path],
    apply_updates: bool,
) -> None:
    vocab_data = _load_vocab_yaml(vocab_path)
    summary = scan_sequence_files(paths=sequence_files, write_lengths=apply_updates)

    existing_vocab = vocab_data["vocab"]
    existing_tokens = set(existing_vocab)
    new_tokens = sorted(summary.unique_tokens - existing_tokens)

    metadata = dict(vocab_data.get("metadata") or {})
    old_max_length = int(metadata.get("max_sequence_length", 0))
    new_max_length = max(old_max_length, summary.max_sequence_length)

    print(f"scanned {len(sequence_files)} files / {summary.total_sequences} sequences")
    print(f"new tokens: {len(new_tokens)}")
    if new_tokens:
        print("tokens added by new coverage:")
        print(", ".join(new_tokens))
    print(f"max sequence length: {old_max_length} -> {new_max_length}")

    if not apply_updates:
        return

    next_index = max(existing_vocab.values(), default=-1) + 1
    for token in new_tokens:
        existing_vocab[token] = next_index
        next_index += 1

    metadata["max_sequence_length"] = new_max_length
    metadata["coverage_audit_sequence_count"] = summary.total_sequences
    metadata["coverage_audit_file_count"] = len(sequence_files)
    metadata["coverage_audit_paths"] = [to_repo_relative_str(path) for path in sequence_files]
    vocab_data["metadata"] = metadata

    _write_vocab_yaml(vocab_path, vocab_data)
    print(f"updated vocabulary at {vocab_path}")


def _build_base_vocab(args: argparse.Namespace) -> Path:
    if args.dataset_dir is None:
        raise ValueError("--dataset-dir is required when building a new vocabulary")

    dataset_dir = _resolve_path(args.dataset_dir)
    train_seq_dir = _resolve_train_seq_dir(dataset_dir, args.train_seq_dir)
    test_seq_dir = _resolve_path(args.test_seq_dir)

    output_path = _resolve_output_vocab_path(args.output)

    create_vocabulary_from_sequences(
        train_seq_folder=train_seq_dir,
        eval_seq_folder=_resolve_validation_seq_dir(dataset_dir),
        test_seq_folder=test_seq_dir,
        output_path=output_path,
        version=args.version,
        description=args.description,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="build or audit retrocast vocabularies from sequence corpora")
    parser.add_argument("--dataset-dir", help="retrocast dataset directory with validation-sequences/")
    parser.add_argument("--train-seq-dir", help="training sequence directory name inside --dataset-dir")
    parser.add_argument(
        "--test-seq-dir",
        default=str(default_test_seq_dir),
        help="root directory of the full n1/n5 benchmark test sequences to include in the base vocabulary build.",
    )
    parser.add_argument("--output", "-o", help="output vocabulary YAML file for base-build mode")
    parser.add_argument("--version", type=float, default=5.0, help="vocabulary version for base-build mode")
    parser.add_argument(
        "--description",
        default="Vocabulary for retrocast reaction-holdout training set",
        help="vocabulary description for base-build mode",
    )
    parser.add_argument(
        "--existing-vocab",
        help="existing vocabulary yaml filename or path for audit/extend mode",
    )
    parser.add_argument(
        "--extra-coverage-paths",
        nargs="+",
        default=[],
        help="extra sequence files or directories to scan for new tokens and length deltas",
    )
    parser.add_argument(
        "--apply-updates",
        action="store_true",
        help="when auditing an existing vocabulary, append any new tokens and update max length in-place",
    )

    args = parser.parse_args()

    built_vocab_path: Path | None = None
    if args.dataset_dir is not None:
        if not args.output:
            raise ValueError("--output is required when --dataset-dir is provided")
        built_vocab_path = _build_base_vocab(args)

    if args.existing_vocab is None and not args.extra_coverage_paths:
        return

    if built_vocab_path is None and args.existing_vocab is None:
        raise ValueError("--existing-vocab is required when auditing extra coverage without a base build in this run")

    vocab_path = built_vocab_path or _resolve_existing_vocab_path(args.existing_vocab)
    if not vocab_path.exists():
        raise FileNotFoundError(f"vocabulary file not found: {vocab_path}")

    sequence_files = _collect_sequence_files(args.extra_coverage_paths)
    _audit_or_extend_vocab(
        vocab_path=vocab_path,
        sequence_files=sequence_files,
        apply_updates=args.apply_updates,
    )


if __name__ == "__main__":
    main()
