import gzip
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


def _load_tokenize_sequences_module():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "curation" / "5-tokenize-sequences.py"
    spec = importlib.util.spec_from_file_location("tokenize_sequences_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_gzipped_sequences(path: Path, sequences: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for sequence in sequences:
            f.write(sequence + "\n")


@pytest.mark.unit
def test_collect_sequence_files_includes_plaintext_and_prefers_gzip_siblings(tmp_path: Path):
    module = _load_tokenize_sequences_module()

    plain_only = tmp_path / "plain-only.sexpr"
    plain_only.write_text("(task (spec (query (mol C))))\n", encoding="utf-8")

    gzipped = tmp_path / "paired.sexpr.gz"
    _write_gzipped_sequences(gzipped, ["(task (spec (query (mol O))))"])
    stale_plain = tmp_path / "paired.sexpr"
    stale_plain.write_text("(task (spec (query (mol stale))))\n", encoding="utf-8")

    collected = module._collect_sequence_files([str(tmp_path)])

    assert set(collected) == {plain_only.resolve(), gzipped.resolve()}


@pytest.mark.unit
def test_main_does_not_write_lengths_without_apply_updates(tmp_path: Path):
    module = _load_tokenize_sequences_module()

    vocab_path = tmp_path / "vocab.yaml"
    with vocab_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "version": 5.0,
                "description": "test vocab",
                "special_tokens": ["<sos>", "<eos>", "<pad>"],
                "vocab": {"<sos>": 0, "<eos>": 1, "<pad>": 2, "(": 3, ")": 4, "task": 5},
                "metadata": {"max_sequence_length": 0},
            },
            f,
            sort_keys=False,
        )

    seq_path = tmp_path / "audit.sexpr.gz"
    _write_gzipped_sequences(seq_path, ["<sos> (task) <eos>"])

    with patch(
        "sys.argv",
        [
            "5-tokenize-sequences.py",
            "--existing-vocab",
            str(vocab_path),
            "--extra-coverage-paths",
            str(seq_path),
        ],
    ):
        module.main()

    assert not (tmp_path / "audit.sexpr.lengths").exists()
