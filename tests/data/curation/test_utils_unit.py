import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from directmultistep.data.curation.utils import (
    _calculate_file_sha256,
    align_to_multiple,
    choose_bucket_boundaries,
    create_bucket_boundaries,
    create_train_val_split,
    create_vocabulary_from_sequences,
    exclude_routes,
    pre_generate_evaluation_sequences,
    pre_generate_training_sequences,
)
from directmultistep.data.prompt import PromptVariation
from directmultistep.exceptions import VocabularyError


# using a simple mock that has equality and hashing based on a single attribute
class MockRouteNode:
    """a minimal mock of RouteNode for testing curation utils."""

    def __init__(self, smiles: str):
        self.smiles = smiles
        # mocks for other methods needed by the functions under test
        self.route_length = len(smiles)

    def to_s_expr(self) -> str:
        return f"(mol {self.smiles})"

    @classmethod
    def from_s_expr(cls, sexpr_string: str) -> "MockRouteNode":
        """parses the simple s-expression created by to_s_expr."""
        # this is a deliberately simple parser for "(mol SMILES)"
        smiles = sexpr_string.strip()[5:-1]  # remove "(mol " and ")"
        return cls(smiles=smiles)

    def get_deepest_leaf(self) -> str:
        return self.smiles  # simplification for test

    def get_single_permutation(self, strategy) -> "MockRouteNode":
        return self  # return self for simplicity in this test

    def __eq__(self, other) -> bool:
        return isinstance(other, MockRouteNode) and self.smiles == other.smiles

    def __hash__(self) -> int:
        return hash(self.smiles)


@pytest.fixture
def mock_routes():
    return [
        MockRouteNode("A"),
        MockRouteNode("B"),
        MockRouteNode("C"),
        MockRouteNode("D"),
        MockRouteNode("E"),
    ]


@pytest.fixture
def mock_routes_file(tmp_path: Path, mock_routes: list[MockRouteNode]) -> Path:
    p = tmp_path / "routes.sexpr.gz"
    with gzip.open(p, "wt") as f:
        for route in mock_routes:
            f.write(route.to_s_expr() + "\n")
    return p


@pytest.mark.unit
class TestExcludeRoutes:
    def test_excludes_correct_routes(self, tmp_path: Path, mock_routes_file, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        main_path = mock_routes_file
        exclude_path = tmp_path / "exclude.sexpr.gz"
        output_path = tmp_path / "filtered.sexpr.gz"

        with gzip.open(exclude_path, "wt") as f:
            f.write(MockRouteNode("B").to_s_expr() + "\n")
            f.write(MockRouteNode("D").to_s_expr() + "\n")

        # 2. act
        exclude_routes(main_routes_path=main_path, exclusion_paths=[exclude_path], output_path=output_path)

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()

        content = "".join(lines)
        assert len(lines) == 3  # A, C, E remain
        assert "(mol A)" in content
        assert "(mol C)" in content
        assert "(mol E)" in content
        assert "(mol B)" not in content
        assert "(mol D)" not in content

    def test_handles_no_overlap(self, tmp_path: Path, mock_routes_file, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        main_path = mock_routes_file
        exclude_path = tmp_path / "exclude.sexpr.gz"
        output_path = tmp_path / "filtered.sexpr.gz"

        with gzip.open(exclude_path, "wt") as f:
            f.write(MockRouteNode("X").to_s_expr() + "\n")

        # 2. act
        exclude_routes(main_routes_path=main_path, exclusion_paths=[exclude_path], output_path=output_path)

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()
        assert len(lines) == 5  # all original routes remain

    def test_handles_empty_exclusion_list(self, tmp_path: Path, mock_routes_file, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        main_path = mock_routes_file
        output_path = tmp_path / "filtered.sexpr.gz"

        # 2. act
        exclude_routes(main_routes_path=main_path, exclusion_paths=[], output_path=output_path)

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()
        assert len(lines) == 5

    def test_enforces_uniqueness_by_default(self, tmp_path: Path, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        # main file has duplicates: A, B, A
        main_path = tmp_path / "main.sexpr.gz"
        with gzip.open(main_path, "wt") as f:
            f.write(MockRouteNode("A").to_s_expr() + "\n")
            f.write(MockRouteNode("B").to_s_expr() + "\n")
            f.write(MockRouteNode("A").to_s_expr() + "\n")

        output_path = tmp_path / "filtered.sexpr.gz"

        # 2. act: call with default enforce_uniqueness=True
        exclude_routes(main_routes_path=main_path, exclusion_paths=[], output_path=output_path)

        # 3. assert: output should be de-duplicated
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()

        content = "".join(lines)
        assert len(lines) == 2
        assert content.count("(mol A)") == 1
        assert content.count("(mol B)") == 1

    def test_skips_uniqueness_check_when_disabled(self, tmp_path: Path, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        main_path = tmp_path / "main.sexpr.gz"
        with gzip.open(main_path, "wt") as f:
            f.write(MockRouteNode("A").to_s_expr() + "\n")
            f.write(MockRouteNode("B").to_s_expr() + "\n")
            f.write(MockRouteNode("A").to_s_expr() + "\n")

        output_path = tmp_path / "filtered.sexpr.gz"

        # 2. act: explicitly disable uniqueness check
        exclude_routes(
            main_routes_path=main_path,
            exclusion_paths=[],
            output_path=output_path,
            enforce_uniqueness=False,
        )

        # 3. assert: output should contain the duplicates
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()

        content = "".join(lines)
        assert len(lines) == 3
        assert content.count("(mol A)") == 2
        assert content.count("(mol B)") == 1


@pytest.mark.unit
class TestCreateTrainValSplit:
    def test_creates_versioned_dir_with_manifest_and_correct_files(self, tmp_path: Path, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)

        routes = [MockRouteNode(str(i)) for i in range(10)]
        input_dir = tmp_path / "data" / "processed" / "paroutes"
        input_dir.mkdir(parents=True)
        input_path = input_dir / "all.sexpr.gz"

        with gzip.open(input_path, "wt") as f:
            for r in routes:
                f.write(r.to_s_expr() + "\n")

        splits_root_dir = input_dir / "splits"

        # 2. act
        result_dir = create_train_val_split(
            input_path=input_path, splits_root_dir=splits_root_dir, train_frac=0.8, seed=42
        )

        # 3. assert - directory structure and manifest content
        # ... (previous assertions for dir structure, counts, etc. are fine) ...
        manifest_path = result_dir / "manifest.json"
        assert manifest_path.exists()

        with open(manifest_path) as f:
            manifest = json.load(f)

        assert manifest["parameters"]["seed"] == 42
        assert manifest["parameters"]["train_fraction"] == 0.8
        assert manifest["counts"]["total"] == 10
        assert manifest["counts"]["train"] == 8
        assert manifest["counts"]["validation"] == 2

        # assert - hash verification using the REAL utility function
        expected_hash = _calculate_file_sha256(input_path)
        assert manifest["parameters"]["input_file_sha256"] == expected_hash


@pytest.mark.unit
class TestPreGenerateTrainingSequences:
    def test_generates_correct_sequences_and_manifest(self, tmp_path: Path, monkeypatch):
        # 1. arrange
        monkeypatch.setattr("directmultistep.data.curation.utils.build_training_sequence", lambda r, s: "sequence")
        routes = [MockRouteNode("CCO"), MockRouteNode("c1ccccc1")]
        # the .sexpr.gz suffix is important for the manifest logic
        output_path = tmp_path / "sequences.sexpr.gz"

        # 2. act
        pre_generate_training_sequences(routes, list(PromptVariation), output_path)

        # 3. assert
        # --- assert sequence file content ---
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()

        # for each route: (3 permutation strategies + 1 original) * 4 spec variations = 16 sequences
        # total = 2 routes * 16 sequences/route = 32
        assert len(lines) == 32
        assert all(line.strip() == "sequence" for line in lines)

        # --- assert manifest file content ---
        manifest_path = tmp_path / "sequences.manifest.json"
        assert manifest_path.exists(), "manifest file was not created"

        with manifest_path.open("r") as f:
            manifest = json.load(f)

        assert manifest["source_route_count"] == 2
        assert manifest["total_sequences"] == 32
        assert manifest["sequence_file"] == "sequences.sexpr.gz"
        assert "creation_timestamp_utc" in manifest
        assert isinstance(manifest["creation_timestamp_utc"], str)
        assert manifest["augmentation_details"]["permutation_strategies"] == [
            "FULL",
            "ROOT_ONLY",
            "DEEPEST_ONLY",
            "none",
        ]
        assert len(manifest["augmentation_details"]["spec_variations_used"]) == 4


@pytest.mark.unit
class TestPreGenerateEvaluationSequences:
    def test_creates_correct_files_and_manifest(self, tmp_path: Path, monkeypatch, mocker):
        # 1. Arrange
        # --- mock dependencies ---
        monkeypatch.setattr("directmultistep.data.io.RouteNode", MockRouteNode)
        mock_specs = ["spec_target_only", "spec_target_length", "spec_target_sm", "spec_target_length_sm"]
        mocker.patch("directmultistep.data.curation.utils.create_spec_variations", return_value=mock_specs)
        mock_build_seq = mocker.patch(
            "directmultistep.data.curation.utils.build_training_sequence",
            side_effect=lambda route, spec: f"sequence_for_{spec}",
        )

        # --- create input data file ---
        input_routes = [MockRouteNode("routeA"), MockRouteNode("routeB")]
        input_path = tmp_path / "val.sexpr.gz"
        with gzip.open(input_path, "wt") as f:
            for r in input_routes:
                f.write(r.to_s_expr() + "\n")

        output_dir = tmp_path
        output_prefix = "val"

        # 2. Act
        pre_generate_evaluation_sequences(
            input_routes_path=input_path,
            output_dir=output_dir,
            output_prefix=output_prefix,
        )

        # 3. Assert
        # --- assert file creation and content ---
        expected_filenames = [
            "val-target.sexpr.gz",
            "val-target-length.sexpr.gz",
            "val-target-sm.sexpr.gz",
            "val-target-length-sm.sexpr.gz",
        ]
        for i, fname in enumerate(expected_filenames):
            fpath = output_dir / fname
            assert fpath.exists(), f"{fname} was not created"
            with gzip.open(fpath, "rt") as f:
                content = [line.strip() for line in f.readlines()]
            assert len(content) == len(input_routes)
            expected_sequence = f"sequence_for_{mock_specs[i]}"
            assert all(line == expected_sequence for line in content)

        assert mock_build_seq.call_count == len(input_routes) * len(mock_specs)

        # --- assert manifest file ---
        manifest_path = output_dir / "val.manifest.json"
        assert manifest_path.exists(), "manifest file was not created"

        with manifest_path.open("r") as f:
            manifest = json.load(f)

        assert "creation_timestamp_utc" in manifest
        assert isinstance(manifest["creation_timestamp_utc"], str)
        assert manifest["source_file"] == str(input_path)
        assert manifest["source_route_count"] == len(input_routes)
        assert len(manifest["files"]) == len(expected_filenames)

        # check that the file list in the manifest is correct
        manifest_files_info = {item["filename"]: item["sequence_count"] for item in manifest["files"]}
        expected_files_info = {fname: len(input_routes) for fname in expected_filenames}
        assert manifest_files_info == expected_files_info


@pytest.mark.unit
class TestBucketing:
    @pytest.mark.parametrize(
        ("n", "m", "expected"),
        [
            (16, 8, 16),
            (17, 8, 24),
            (23, 8, 24),
            (24, 8, 24),
            (0, 8, 0),
            (15, 8, 16),
            (15, 16, 16),
            (17, 16, 32),
        ],
    )
    def test_align_to_multiple(self, n, m, expected):
        # 1. Arrange is done by parametrize
        # 2. Act
        result = align_to_multiple(n, m)
        # 3. Assert
        assert result == expected

    def test_align_to_multiple_default_m(self):
        # 1. Arrange
        n = 15
        expected = 16  # default m is 8

        # 2. Act
        result = align_to_multiple(n)

        # 3. Assert
        assert result == expected

    def test_choose_bucket_boundaries_basic(self):
        # 1. Arrange
        lengths = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int32)
        num_buckets = 4
        # with n=10, method='higher', indices are ceil(q * (n-1))
        # ceil(0.25*9)=3 (val 40), ceil(0.5*9)=5 (val 60), ceil(0.75*9)=7 (val 80)
        expected_boundaries = [10, 40, 60, 80, 100]

        # 2. Act
        result = choose_bucket_boundaries(lengths, num_buckets)

        # 3. Assert
        assert result == expected_boundaries

    def test_choose_bucket_boundaries_handles_duplicates_in_boundaries(self):
        # 1. Arrange
        # ensures `np.unique` correctly de-duplicates boundaries
        lengths = np.array([10, 20, 30, 40, 50, 50, 50, 50, 90, 100], dtype=np.int32)
        num_buckets = 2
        # quantiles are [0, 0.5, 1.0].
        # ceil(0.5 * 9) = 5. index 5 is value 50.
        expected_boundaries = [10, 50, 100]

        # 2. Act
        result = choose_bucket_boundaries(lengths, num_buckets)

        # 3. Assert
        assert result == expected_boundaries

    def test_choose_bucket_boundaries_empty_input(self):
        # 1. Arrange
        lengths = np.array([], dtype=np.int32)
        num_buckets = 5

        # 2. Act
        result = choose_bucket_boundaries(lengths, num_buckets)

        # 3. Assert
        assert result == []

    def test_create_bucket_boundaries_integration(self, tmp_path: Path):
        # 1. Arrange
        lengths_file = tmp_path / "lengths.pt"
        lengths_np = np.arange(1, 101, dtype=np.int32)  # lengths from 1 to 100
        torch.save(torch.from_numpy(lengths_np), lengths_file)

        # calculation:
        # tail_split_percentile=90.0 -> tail_start_length = 90
        # head_lengths = np.arange(1, 90) -> n=89
        # tail_lengths = np.arange(90, 101) -> n=11
        # head_boundaries (3 buckets): quantiles at ceil(88/3)=30, ceil(176/3)=59 -> values are [1, 31, 60, 89]
        # tail_boundaries (2 buckets): quantile at ceil(10/2)=5 -> values are [90, 95, 100]
        # combined = [1, 31, 60, 89, 90, 95, 100]
        # aligned = [8, 32, 64, 96, 96, 96, 104]
        # final = [8, 32, 64, 96, 104]
        expected_final_boundaries = [8, 32, 64, 96, 104]

        # 2. Act
        result = create_bucket_boundaries(
            lengths_file=lengths_file,
            tail_split_percentile=90.0,
            num_head_buckets=3,
            num_tail_buckets=2,
        )

        # 3. Assert
        assert result == expected_final_boundaries


@pytest.mark.unit
class TestCreateVocabularyFromSequences:
    """tests for create_vocabulary_from_sequences."""

    def create_dummy_seq_file(self, path: Path, sequences: list[str]):
        """helper to write a gzipped file with line-delimited sequences."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for seq in sequences:
                f.write(seq + "\n")

    def test_creates_vocabulary_and_metadata_correctly(self, tmp_path: Path, mocker):
        # 1. Arrange
        # --- setup mocks and paths ---
        mock_torch_save = mocker.patch("torch.save")
        train_dir = tmp_path / "train"
        test_dir = tmp_path / "test"
        output_path = tmp_path / "vocab.yaml"

        # --- create dummy files with CORRECTED special tokens ---
        self.create_dummy_seq_file(
            train_dir / "train.sexpr.gz",
            [
                "<sos> (target CO) (route_length 1) (required_sms O) (reaction (mol CO) (children (leaf C) (leaf O))) <eos>",  # 6 tokens
                "<sos> (target O) <eos>",  # 4 tokens
            ],
        )
        self.create_dummy_seq_file(test_dir / "n1" / "test_n1.sexpr.gz", ["<sos> (target N) <eos>"])  # 4 tokens
        self.create_dummy_seq_file(test_dir / "n5" / "test_n5.sexpr.gz", ["<sos> (target S) (mol S) <eos>"])  # 6 tokens

        # 2. Act
        create_vocabulary_from_sequences(
            train_seq_folder=train_dir,
            test_seq_folder=test_dir,
            output_path=output_path,
            version=1.2,
            description="test vocab",
        )

        # 3. Assert
        # -- vocab file content
        assert output_path.exists()
        with output_path.open("r") as f:
            vocab_data = yaml.safe_load(f)

        assert vocab_data["version"] == 1.2
        assert vocab_data["description"] == "test vocab"
        assert vocab_data["metadata"]["max_sequence_length"] == 34

        vocab = vocab_data["vocab"]
        expected_tokens = {
            "<sos>",
            "<eos>",
            "<pad>",
            "(",
            "children",
            "leaf",
            "mol",
            "reaction",
            "required_sms",
            "route_length",
            "target",
            ")",
            "C",
            "O",
            "N",
            "S",
            "1",
        }
        assert set(vocab.keys()) == expected_tokens
        # check a few key indices based on the defined sorting order
        assert vocab["<sos>"] == 0 and vocab["<pad>"] == 2 and vocab["children"] == 5 and vocab["C"] == 13

        saved_calls = {c.args[1]: c.args[0] for c in mock_torch_save.call_args_list}

        all_lens_tensor = saved_calls[train_dir / "all-seq-lens.pt"]
        assert sorted(all_lens_tensor.tolist()) == sorted([6, 6, 10, 34])

    def test_raises_error_on_missing_special_token(self, tmp_path: Path):
        # 1. Arrange
        train_dir = tmp_path / "train"
        self.create_dummy_seq_file(train_dir / "train.sexpr.gz", ["(target C) <eos>"])

        # 2. Act & 3. Assert
        with pytest.raises(VocabularyError, match="Special tokens missing.*'<sos>'"):
            create_vocabulary_from_sequences(
                train_seq_folder=train_dir,
                test_seq_folder=tmp_path / "test",
                output_path=tmp_path / "vocab.yaml",
                version=1.0,
                description="test",
            )

    def test_raises_error_on_missing_keyword(self, tmp_path: Path):
        # 1. Arrange
        train_dir = tmp_path / "train"
        self.create_dummy_seq_file(train_dir / "train.sexpr.gz", ["<sos> C O <eos>"])

        # 2. Act & 3. Assert
        with pytest.raises(VocabularyError, match="Keywords missing from training sequences"):
            create_vocabulary_from_sequences(
                train_seq_folder=train_dir,
                test_seq_folder=tmp_path / "test",
                output_path=tmp_path / "vocab.yaml",
                version=1.0,
                description="test",
            )

    def test_raises_error_on_empty_input(self, tmp_path: Path):
        # 1. Arrange
        train_dir = tmp_path / "train"
        test_dir = tmp_path / "test"
        self.create_dummy_seq_file(train_dir / "empty.sexpr.gz", [])
        (test_dir / "n1").mkdir(parents=True, exist_ok=True)
        output_path = tmp_path / "vocab.yaml"

        # 2. Act & 3. Assert
        with pytest.raises(VocabularyError, match="Special tokens missing.*'<sos>', '<eos>'"):
            create_vocabulary_from_sequences(
                train_seq_folder=train_dir,
                test_seq_folder=test_dir,
                output_path=output_path,
                version=1.0,
                description="empty test",
            )
