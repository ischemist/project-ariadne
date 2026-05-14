import gzip
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import yaml
from retrocast.io import iter_training_route_records, load_benchmark
from tqdm import tqdm

from directmultistep.data.io import (
    sequence_lengths_path,
    sexpr_manifest_path,
    stream_routes_from_sexpr,
    stream_sequence_from_sexpr,
)
from directmultistep.data.prompt import PromptVariation, SmStrategy, SynthesisSpec, build_training_sequence
from directmultistep.data.representation import PermutationStrategy, RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import ConfigurationError, FileIOError, VocabularyError
from directmultistep.logging import logger

REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass
class SequenceScanSummary:
    unique_tokens: set[str]
    lengths: list[int]
    total_tokens: int
    total_sequences: int

    @property
    def max_sequence_length(self) -> int:
        return max(self.lengths) if self.lengths else 0


class StreamingContentHasher:
    """calculates a deterministic, order-dependent hash of streaming text content."""

    def __init__(self) -> None:
        self._hasher = hashlib.sha256()

    def update(self, line: str) -> None:
        """update the hash with a new line of text."""
        line_hash = hashlib.sha256(line.encode("utf-8")).digest()
        self._hasher.update(line_hash)

    def hexdigest(self) -> str:
        """return the final hash as a hex digest."""
        return self._hasher.hexdigest()


def _calculate_file_sha256(file_path: Path) -> str:
    """calculates the sha256 hash of a file, reading in chunks."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def to_repo_relative_str(path: Path) -> str:
    """returns a repo-relative path string when possible, else an absolute path."""
    resolved_path = Path(path).resolve()
    try:
        return str(resolved_path.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved_path)


def convert_retrocast_route_records_to_sexpr(*, input_path: Path, output_path: Path) -> Path:
    """
    converts retrocast route-record jsonl.gz files into canonical line-delimited s-expressions.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hasher = StreamingContentHasher()
    record_count = 0
    observed_split: str | None = None

    try:
        with gzip.open(output_path, "wt", encoding="utf-8") as f_out:
            pbar = tqdm(
                iter_training_route_records(input_path),
                desc=f"converting {input_path.name}",
                unit="record",
                dynamic_ncols=True,
            )
            for record in pbar:
                route = RouteNode.from_retrocast_route(record.route)
                split = record.split
                if observed_split is None:
                    observed_split = split
                elif split is not None and split != observed_split:
                    raise ValueError(f"retrocast training-set file mixes splits: saw '{observed_split}' then '{split}'")

                sexpr = route.to_s_expr()
                f_out.write(sexpr + "\n")
                hasher.update(sexpr)
                record_count += 1
    except OSError as e:
        raise FileIOError(f"failed to convert retrocast route records from '{input_path}': {e}") from e

    manifest_path = sexpr_manifest_path(output_path)
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "parameters": {
            "source_file": to_repo_relative_str(input_path),
            "source_file_sha256": _calculate_file_sha256(input_path),
            "source_split": observed_split,
            "source_format": "retrocast-route-records-jsonl-gz",
        },
        "counts": {
            "total": record_count,
        },
        "outputs": {
            "route_file": output_path.name,
            "route_file_sha256": _calculate_file_sha256(output_path),
            "route_content_hash": hasher.hexdigest(),
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"converted {record_count} retrocast routes into {output_path}")
    logger.info(f"wrote manifest to {manifest_path}")
    return manifest_path


def convert_retrocast_benchmark_primary_routes_to_sexpr(*, input_path: Path, output_path: Path) -> Path:
    """
    converts the primary acceptable route for each retrocast benchmark target into
    canonical line-delimited s-expressions.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    benchmark = load_benchmark(input_path)
    hasher = StreamingContentHasher()
    route_count = 0
    skipped_count = 0

    try:
        with gzip.open(output_path, "wt", encoding="utf-8") as f_out:
            pbar = tqdm(
                benchmark.targets.values(),
                desc=f"converting {input_path.name}",
                unit="target",
                dynamic_ncols=True,
            )
            for target in pbar:
                if target.primary_route is None:
                    skipped_count += 1
                    continue

                route = RouteNode.from_retrocast_route(target.primary_route)
                sexpr = route.to_s_expr()
                f_out.write(sexpr + "\n")
                hasher.update(sexpr)
                route_count += 1
    except OSError as e:
        raise FileIOError(f"failed to convert retrocast benchmark routes from '{input_path}': {e}") from e

    manifest_path = sexpr_manifest_path(output_path)
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "parameters": {
            "source_file": to_repo_relative_str(input_path),
            "source_file_sha256": _calculate_file_sha256(input_path),
            "source_format": "retrocast-benchmark-json-gz",
            "benchmark_name": benchmark.name,
            "stock_name": benchmark.stock_name,
        },
        "counts": {
            "targets_total": len(benchmark.targets),
            "routes_written": route_count,
            "targets_skipped_without_primary_route": skipped_count,
        },
        "outputs": {
            "route_file": output_path.name,
            "route_file_sha256": _calculate_file_sha256(output_path),
            "route_content_hash": hasher.hexdigest(),
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"converted {route_count} retrocast benchmark routes into {output_path}")
    logger.info(f"wrote manifest to {manifest_path}")
    return manifest_path


def scan_sequence_files(
    *,
    paths: Iterable[Path],
    tokenizer: SExpressionTokenizer | None = None,
    write_lengths: bool = False,
) -> SequenceScanSummary:
    """
    tokenizes line-delimited sequence files, optionally materializing per-file length tensors.
    """
    tokenizer = tokenizer or SExpressionTokenizer()
    unique_tokens: set[str] = set()
    lengths: list[int] = []
    total_tokens = 0
    total_sequences = 0

    for file_path in paths:
        file_path = Path(file_path)
        routes = stream_sequence_from_sexpr(file_path)
        file_lens: list[int] = []
        pbar = tqdm(routes, desc=f"processing {file_path.name}", unit="route", dynamic_ncols=True)
        for sexp in pbar:
            tokens = tokenizer.tokenize(sexp)
            token_count = len(tokens)

            unique_tokens.update(tokens)
            lengths.append(token_count)
            file_lens.append(token_count)
            total_tokens += token_count
            total_sequences += 1

        if write_lengths:
            torch.save(torch.tensor(file_lens, dtype=torch.int32), sequence_lengths_path(file_path))

    return SequenceScanSummary(
        unique_tokens=unique_tokens,
        lengths=lengths,
        total_tokens=total_tokens,
        total_sequences=total_sequences,
    )


def exclude_routes(
    *,
    main_routes_path: Path,
    exclusion_paths: list[Path],
    output_path: Path,
    enforce_uniqueness: bool = True,
) -> None:
    """
    streams routes from main_routes_path and writes them to output_path,
    skipping any route present in the exclusion_paths files.

    Args:
        main_routes_path: path to the primary routes file to be filtered.
        exclusion_paths: list of paths to files containing routes to exclude.
        output_path: path to write the filtered, unique routes.
        enforce_uniqueness: if true, de-duplicates routes from the main file.
                            set to false for very large files where memory for
                            tracking seen routes could be an issue.

    Raises:
        ConfigurationError: if any file in exclusion_paths cannot be found/read.
    """
    # 1. build the exclusion set from all exclusion files.
    routes_to_exclude: set[RouteNode] = set()
    logger.info(f"building exclusion set from {len(exclusion_paths)} file(s)...")
    for path in exclusion_paths:
        try:
            routes_to_exclude.update(stream_routes_from_sexpr(path))
        except FileIOError as e:
            raise ConfigurationError(
                f"Exclusion file specified but could not be read: {path}. All paths in exclusion_paths must be valid.",
                code="config.exclusion_path_invalid",
                context={"path": str(path)},
            ) from e
    logger.info(f"found {len(routes_to_exclude)} unique routes to exclude.")

    # 2. stream the main file, filter, and write.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seen_routes: set[RouteNode] = set()
    excluded_count = 0
    duplicate_count = 0
    written_count = 0

    with gzip.open(output_path, "wt", encoding="utf-8") as f_out:
        stream = stream_routes_from_sexpr(main_routes_path)

        with tqdm(desc=f"filtering {main_routes_path.name}", unit=" routes", dynamic_ncols=True) as pbar:
            for route in stream:
                pbar.update(1)

                # check 1: is it in the hard exclusion list?
                if route in routes_to_exclude:
                    excluded_count += 1
                    continue

                # check 2: if enforcing uniqueness, have we already written it?
                if enforce_uniqueness:
                    if route in seen_routes:
                        duplicate_count += 1
                        continue
                    seen_routes.add(route)

                f_out.write(route.to_s_expr() + "\n")
                written_count += 1
                pbar.set_postfix(excluded=excluded_count, duplicates=duplicate_count, written=written_count)

    logger.info(f"filtering complete for {main_routes_path.name}.")
    logger.info(f"  routes written: {written_count}")
    logger.info(f"  routes excluded: {excluded_count}")
    if enforce_uniqueness:
        logger.info(f"  duplicate routes ignored: {duplicate_count}")


def create_train_val_split(
    *,
    input_path: Path,
    splits_root_dir: Path,
    train_frac: float = 0.9,
    seed: int = 42,
) -> Path:
    """
    splits routes into train/validation sets within a versioned directory.

    creates a new timestamped subdirectory in `splits_root_dir`. inside this
    directory, it writes `train.sexpr.gz`, `val.sexpr.gz`, and a `manifest.json`
    file containing full provenance for the split.

    args:
        input_path: path to the input s-expression file.
        splits_root_dir: the parent directory where versioned split folders will be created.
        train_frac: fraction of data to use for training.
        seed: random seed for reproducibility.

    returns:
        the path to the newly created versioned split directory.
    """
    if not (0 < train_frac < 1):
        raise ValueError("train_frac must be between 0 and 1")

    # 1. prepare data and versioned output directory
    routes = list(stream_routes_from_sexpr(input_path))
    rng = random.Random(seed)
    rng.shuffle(routes)

    timestamp = datetime.now(UTC).strftime("%Y-%m-%d-%H-%M")
    output_dir = splits_root_dir / f"split_{timestamp}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 2. split data
    split_idx = int(len(routes) * train_frac)
    logger.info(f"Will create {split_idx} training routes and {len(routes) - split_idx} validation routes.")
    train_routes = routes[:split_idx]
    val_routes = routes[split_idx:]

    train_hasher = StreamingContentHasher()
    val_hasher = StreamingContentHasher()

    train_path = output_dir / "train.sexpr.gz"
    val_path = output_dir / "val.sexpr.gz"

    # 3. write data files
    with gzip.open(train_path, "wt", encoding="utf-8") as f:
        for route in train_routes:
            sexpr = route.to_s_expr()
            f.write(sexpr + "\n")
            train_hasher.update(sexpr)

    with gzip.open(val_path, "wt") as f:
        for route in val_routes:
            sexpr = route.to_s_expr()
            f.write(sexpr + "\n")
            val_hasher.update(sexpr)

    # 4. write manifest for provenance
    manifest = {
        "creation_timestamp_utc": timestamp,
        "parameters": {
            "input_file": str(input_path.relative_to(input_path.parents[2])),  # relative path
            "input_file_sha256": _calculate_file_sha256(input_path),
            "train_fraction": train_frac,
            "seed": seed,
        },
        "counts": {
            "total": len(routes),
            "train": len(train_routes),
            "validation": len(val_routes),
        },
        "outputs": {
            "train_file": str(train_path.name),
            "train_file_sha256": _calculate_file_sha256(train_path),
            "train_content_hash": train_hasher.hexdigest(),
            "validation_file": str(val_path.name),
            "validation_file_sha256": _calculate_file_sha256(val_path),
            "validation_content_hash": val_hasher.hexdigest(),
        },
    }

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return output_dir


def create_spec_variations(route: RouteNode, variations: Iterable[PromptVariation]) -> list[SynthesisSpec]:
    """creates multiple conditioning specs for a single route based on the provided variations."""
    query = route.smiles
    depth = route.route_depth

    specs = []
    for var in variations:
        spec_depth = depth if var.use_length else None

        # handle different sm strategies
        if var.sm_strategy == SmStrategy.NONE:
            specs.append(SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth))
        elif var.sm_strategy == SmStrategy.DEEPEST:
            sms = [route.get_deepest_leaf()]
            specs.append(SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth, required_leaves=sms))
        elif var.sm_strategy == SmStrategy.EACH:
            for sm in route.starting_materials:
                specs.append(SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth, required_leaves=[sm]))
        elif var.sm_strategy == SmStrategy.COMBINED:
            sms = route.starting_materials
            specs.append(SynthesisSpec._from_canon_str(query=query, route_depth=spec_depth, required_leaves=sms))
    return specs


def _generate_sequences_from_routes(
    routes: Iterable[RouteNode], variations: list[PromptVariation], *, use_augmentation: bool
) -> Iterator[tuple[PromptVariation, str, int]]:
    """
    a generator that yields sequences for given routes and variations.
    this is the core logic shared between training and evaluation sequence generation.

    yields:
        a tuple of (variation, sequence_string, route_count)
    """
    strategies = [PermutationStrategy.FULL, PermutationStrategy.ROOT_ONLY, PermutationStrategy.DEEPEST_ONLY]
    for route_count, route in enumerate(routes):
        routes_to_process = (
            [route.get_single_permutation(s) for s in strategies] + [route] if use_augmentation else [route]
        )

        for aug_route in routes_to_process:
            for var in variations:
                specs = create_spec_variations(aug_route, [var])
                for spec in specs:
                    sequence = build_training_sequence(aug_route, spec)
                    yield var, sequence, route_count


def pre_generate_training_sequences(
    routes: Iterable[RouteNode], variations: list[PromptVariation], output_path: Path
) -> None:
    """
    processes routes and writes all training sequence variations to a gzipped file.
    also creates a .manifest.json file with metadata about the generated sequences.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    strategies = [PermutationStrategy.FULL, PermutationStrategy.ROOT_ONLY, PermutationStrategy.DEEPEST_ONLY]
    hasher = StreamingContentHasher()
    final_route_count, sequence_count = -1, 0
    seq_generator = _generate_sequences_from_routes(routes, variations, use_augmentation=True)

    with gzip.open(output_path, "wt", encoding="utf-8") as f:
        pbar = tqdm(seq_generator, desc=f"writing training sequences to {output_path.name}", unit="seq")
        for _, sequence, route_count in pbar:
            f.write(sequence + "\n")
            sequence_count += 1
            final_route_count = route_count
            hasher.update(sequence)

    # create the manifest file
    manifest_path = sexpr_manifest_path(output_path)
    output_file_hash = _calculate_file_sha256(output_path)
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_route_count": final_route_count + 1,
        "total_sequences": sequence_count,
        "augmentation_details": {
            "permutation_strategies": [s.name for s in strategies] + ["none"],
            "spec_variations_used": [v.key for v in variations],
        },
        "sequence_file": output_path.name,
        "sequence_file_sha256": output_file_hash,
        "content_hash_sha256": hasher.hexdigest(),
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"wrote {sequence_count} sequences to {output_path}")
    logger.info(f"wrote manifest to {manifest_path}")


def pre_generate_evaluation_sequences(
    *,
    input_routes_path: Path,
    output_dir: Path,
    output_prefix: str,
    variations: list[PromptVariation],
) -> None:
    """
    generates non-permuted evaluation sequences, creating one file per prompt variation.
    also creates a manifest file describing the generated sequences.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_files_info = []
    final_route_count = -1

    # use a separate pass for each variation to keep tqdm progress bars clean and simple
    for var in variations:
        filepath = output_dir / f"{output_prefix}-{var.key}.sexpr.gz"
        pbar_desc = f"generating '{var.key}'"
        sequence_count = 0
        hasher = StreamingContentHasher()

        # we must re-initialize the stream for each pass
        routes_for_pass = stream_routes_from_sexpr(input_routes_path)
        seq_generator = _generate_sequences_from_routes(routes_for_pass, [var], use_augmentation=False)

        with gzip.open(filepath, "wt", encoding="utf-8") as f_out:
            pbar = tqdm(seq_generator, desc=pbar_desc, dynamic_ncols=True, leave=False, unit="seq")
            for _, sequence, route_count in pbar:
                f_out.write(sequence + "\n")
                sequence_count += 1
                final_route_count = route_count  # will be the same for all, just grab the last one
                hasher.update(sequence)

        file_hash = _calculate_file_sha256(filepath)
        manifest_files_info.append(
            {
                "key": var.key,
                "filename": filepath.name,
                "sequence_count": sequence_count,
                "file_sha256": file_hash,
                "content_hash_sha256": hasher.hexdigest(),
            }
        )

    manifest_path = output_dir / f"{output_prefix}.manifest.json"
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_file": to_repo_relative_str(input_routes_path),
        "source_route_count": final_route_count + 1,
        "files": manifest_files_info,
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"generated evaluation sequences for {len(variations)} variations in {output_dir}")

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"wrote manifest to {manifest_path}")


def pre_generate_evaluation_prompts(
    *,
    input_routes_path: Path,
    output_dir: Path,
    output_prefix: str,
    variations: list[PromptVariation],
) -> None:
    """
    generates prompt-only files (without SOS token or routes), creating one file per prompt variation.
    useful for creating evaluation prompt files without special tokens or full sequences.
    also creates a manifest file describing the generated prompts.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_files_info = []
    final_route_count = -1

    # use a separate pass for each variation to keep tqdm progress bars clean and simple
    for var in variations:
        filepath = output_dir / f"{output_prefix}-{var.key}.sexpr.gz"
        pbar_desc = f"generating '{var.key}' prompts"
        prompt_count = 0
        hasher = StreamingContentHasher()

        # we must re-initialize the stream for each pass
        routes_for_pass = stream_routes_from_sexpr(input_routes_path)

        with gzip.open(filepath, "wt", encoding="utf-8") as f_out:
            pbar = tqdm(routes_for_pass, desc=pbar_desc, dynamic_ncols=True, leave=False, unit="route")
            for route_count, route in enumerate(pbar):
                # create specs for this route and variation
                specs = create_spec_variations(route, [var])
                for spec in specs:
                    prompt = spec.to_prompt_prefix()
                    f_out.write(prompt + "\n")
                    prompt_count += 1
                    hasher.update(prompt)
                final_route_count = route_count

        file_hash = _calculate_file_sha256(filepath)
        manifest_files_info.append(
            {
                "key": var.key,
                "filename": filepath.name,
                "prompt_count": prompt_count,
                "file_sha256": file_hash,
                "content_hash_sha256": hasher.hexdigest(),
            }
        )

    manifest_path = output_dir / f"{output_prefix}.manifest.json"
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "source_file": to_repo_relative_str(input_routes_path),
        "source_route_count": final_route_count + 1,
        "files": manifest_files_info,
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"generated evaluation prompts for {len(variations)} variations in {output_dir}")
    logger.info(f"wrote manifest to {manifest_path}")


def create_vocabulary_from_sequences(
    *,
    train_seq_folder: Path,
    eval_seq_folder: Path,
    test_seq_folder: Path,
    output_path: str | Path,
    version: float,
    description: str,
) -> None:
    """
    Load processed paroutes, generate training sequences with different conditioning,
    tokenize all sequences, and create vocabulary with metadata.

    Args:
        input_files: Paths to processed paroutes files
        output_path: Path to save vocabulary YAML file
        version: Vocabulary version number
        description: Description of the vocabulary
    """
    unique_tokens: set[str] = set()

    tokenizer = SExpressionTokenizer()
    all_seq_lens: list[int] = []
    train_seq_lens: list[int] = []

    def _process_split(paths: Iterable[Path], *, is_training_data: bool) -> int:
        """process a file split, returns total tokens in that split."""
        summary = scan_sequence_files(paths=paths, tokenizer=tokenizer, write_lengths=True)
        unique_tokens.update(summary.unique_tokens)
        all_seq_lens.extend(summary.lengths)
        if is_training_data:
            train_seq_lens.extend(summary.lengths)
        return summary.total_tokens

    train_files = list(train_seq_folder.glob("*.sexpr.gz"))
    val_files = list(eval_seq_folder.glob("*.sexpr.gz"))
    n1_files = list((test_seq_folder / "n1").glob("*.sexpr.gz"))
    n5_files = list((test_seq_folder / "n5").glob("*.sexpr.gz"))
    test_files = n1_files + n5_files

    # process splits by calling the helper
    total_train_tokens = _process_split(train_files, is_training_data=True)
    _process_split(val_files, is_training_data=False)
    _process_split(test_files, is_training_data=False)

    logger.info(f"there are {total_train_tokens:.3e} tokens in the primary training set.")

    unique_tokens.add(tokenizer.pad_token)  # training sequences are unpadded

    special_tokens = [tokenizer.sos_token, tokenizer.eos_token, tokenizer.pad_token]

    # Defensive check: ensure all special tokens are present
    missing_special = [token for token in special_tokens if token not in unique_tokens]
    if missing_special:
        raise VocabularyError(
            f"Special tokens missing from training sequences: {missing_special}. "
            f"This indicates that training data does not include these required tokens.",
            code="vocab.missing_special_tokens",
            context={"missing_tokens": missing_special},
        )

    missing_keywords = sorted(kw for kw in SExpressionTokenizer.STRUCTURAL_TOKENS if kw not in unique_tokens)
    if missing_keywords:
        logger.warning(
            "structural tokens absent from observed sequences will still be reserved in the vocabulary: "
            f"{missing_keywords}"
        )
    vocab_dict = {}
    idx = 0

    for special_token in special_tokens:
        vocab_dict[special_token] = idx
        idx += 1

    for keyword in sorted(SExpressionTokenizer.STRUCTURAL_TOKENS):
        vocab_dict[keyword] = idx
        idx += 1

    for token in sorted(unique_tokens):
        if token not in vocab_dict:
            vocab_dict[token] = idx
            idx += 1

    max_seq_len = max(all_seq_lens) if all_seq_lens else 0
    vocab_config = {
        "version": version,
        "description": description,
        "special_tokens": special_tokens,
        "vocab": vocab_dict,
        "metadata": {
            "max_sequence_length": max_seq_len,
            "total_train_tokens": total_train_tokens,
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        yaml.dump(vocab_config, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Created vocabulary with {len(vocab_dict)} tokens at {output_path}")
    logger.info(f"Max sequence length: {max_seq_len}")

    torch.save(torch.tensor(train_seq_lens, dtype=torch.int32), train_seq_folder / "train-seq-lens.pt")
    torch.save(torch.tensor(all_seq_lens, dtype=torch.int32), train_seq_folder / "all-seq-lens.pt")


def choose_bucket_boundaries(lengths: npt.NDArray[np.int32], num_buckets: int) -> list[int]:
    """chooses optimal bucket boundaries based on quantiles for a given set of lengths."""
    if len(lengths) == 0:
        return []
    quantiles = np.linspace(0, 1, num_buckets + 1)
    boundaries = np.quantile(lengths, quantiles, method="higher").astype(int)
    return [int(b) for b in np.unique(boundaries)]


def align_to_multiple(n: int, m: int = 8) -> int:
    """rounds up n to the nearest multiple of m."""
    return ((n + m - 1) // m) * m


def create_bucket_boundaries(
    *,
    lengths_file: Path,
    tail_split_percentile: float,
    num_head_buckets: int,
    num_tail_buckets: int,
) -> list[int]:
    """
    Creates bucket boundaries for sequence length bucketing based on a head/tail split strategy.

    Args:
        lengths_file: Path to a .pt file containing sequence lengths tensor
        tail_split_percentile: Percentile at which to split head/tail (e.g. 90.0)
        num_head_buckets: Number of buckets for the head (shorter sequences)
        num_tail_buckets: Number of buckets for the tail (longer sequences)

    Returns:
        List of bucket boundaries aligned to multiples of 8
    """
    logger.info(f"loading lengths from {lengths_file}...")
    lengths_tensor = torch.load(lengths_file)
    lengths_np = lengths_tensor.numpy()
    total_sequences = len(lengths_np)
    logger.info(f"loaded {len(lengths_np)} sequence lengths.")

    # 1. split data into 'head' and 'tail'
    tail_start_length = int(np.percentile(lengths_np, tail_split_percentile))
    head_lengths = lengths_np[lengths_np < tail_start_length]
    tail_lengths = lengths_np[lengths_np >= tail_start_length]

    logger.info(f"splitting data at the {tail_split_percentile:.0f}th percentile (length >= {tail_start_length})")
    logger.info(f"  head: {len(head_lengths)} samples (< {tail_start_length})")
    logger.info(f"  tail: {len(tail_lengths)} samples (>= {tail_start_length})")

    # 2. create boundaries for each part
    head_boundaries = choose_bucket_boundaries(head_lengths, num_head_buckets)
    tail_boundaries = choose_bucket_boundaries(tail_lengths, num_tail_buckets)

    # 3. combine, clean, and align
    combined_boundaries = sorted(list(set(head_boundaries + tail_boundaries)))

    # align all boundaries up to the nearest multiple of 8 for tensor core perf
    aligned_boundaries = [align_to_multiple(b) for b in combined_boundaries]
    final_boundaries = sorted(list(set(aligned_boundaries)))  # remove duplicates from alignment

    # --- start of the analysis block ---
    counts: Counter[int] = Counter()
    for length in lengths_np:
        for boundary in final_boundaries:
            if length <= boundary:
                counts[boundary] += 1
                break

    logger.info("bucket distribution analysis:")
    logger.info(f"{'aligned max len':<15} | {'# samples':>12} | {'% of total':>12}")
    logger.info("-" * 45)

    cumulative_samples = 0
    distribution_analysis = []
    for boundary in final_boundaries:
        count = counts[boundary]
        percentage = (count / total_sequences) * 100
        cumulative_samples += count
        logger.info(f"{boundary:<15} | {count:>12} | {percentage:>11.2f}%")
        distribution_analysis.append(
            {
                "boundary": boundary,
                "count": count,
                "percentage": round(percentage, 4),
            }
        )

    logger.info("-" * 45)
    logger.info(f"{'total':<15} | {cumulative_samples:>12} | {100.0:>11.2f}%")
    # --- end of the analysis block ---
    #
    manifest_path = lengths_file.parent / "bucketing.manifest.json"
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "parameters": {
            "source_lengths_file": lengths_file.name,
            "tail_split_percentile": tail_split_percentile,
            "num_head_buckets": num_head_buckets,
            "num_tail_buckets": num_tail_buckets,
        },
        "summary": {
            "total_sequences": total_sequences,
            "head_count": len(head_lengths),
            "tail_count": len(tail_lengths),
            "tail_start_length": tail_start_length,
        },
        "suggested_boundaries": final_boundaries,
        "distribution_analysis": distribution_analysis,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"wrote bucketing analysis to {manifest_path}")

    logger.info("suggested bucket boundaries:")
    logger.info(f"bucket_boundaries = {final_boundaries}")

    return final_boundaries
