import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pytest_mock import MockerFixture
from retrocast.chem import get_inchi_key
from retrocast.io import load_benchmark

from icariadne.data.curation.analysis import (
    align_to_multiple,
    choose_bucket_boundaries,
    create_bucket_boundaries,
    create_vocabulary_from_sequences,
    scan_sequence_files,
)
from icariadne.data.curation.retrocast import stream_primary_routes_from_benchmark
from icariadne.data.curation.sequences import (
    create_spec_variations,
    write_evaluation_sequences,
    write_training_sequences,
)
from icariadne.data.io import (
    ContentHasher,
    build_file_info,
    stream_retrocast_training_route_records,
    stream_routes_from_retrocast_training_records,
    write_manifest,
)
from icariadne.data.prompt import PROMPT_VARIATION_REGISTRY, PromptMode
from icariadne.data.representation import RouteNode
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.exceptions import FileFormatError, VocabularyError
from icariadne.types import RouteDict


@pytest.mark.unit
class TestContentHasher:
    def test_hasher_is_deterministic(self):
        # 1. arrange
        lines = ["line one", "line two", "another line"]
        hasher1 = ContentHasher()
        hasher2 = ContentHasher()

        # 2. act
        for line in lines:
            hasher1.update(line)
            hasher2.update(line)

        # 3. assert
        assert hasher1.hexdigest() == hasher2.hexdigest()

    def test_hasher_is_order_dependent(self):
        # 1. arrange
        lines = ["line one", "line two"]
        hasher1 = ContentHasher()
        hasher2 = ContentHasher()

        # 2. act
        for line in lines:
            hasher1.update(line)
        for line in reversed(lines):
            hasher2.update(line)

        # 3. assert
        assert hasher1.hexdigest() != hasher2.hexdigest()


@pytest.mark.unit
class TestCreateSpecVariations:
    @pytest.fixture
    def multi_level_route_node(self, route_multi_level: RouteDict) -> RouteNode:
        return RouteNode.from_dict(route_multi_level)

    def test_sm_strategy_none(self, multi_level_route_node: RouteNode):
        # 1. arrange
        variation = PROMPT_VARIATION_REGISTRY[PromptMode.T]  # use_length=False, sm_strategy=NONE
        # 2. act
        specs = create_spec_variations(multi_level_route_node, [variation])
        # 3. assert
        assert len(specs) == 1
        assert specs[0].query == multi_level_route_node.smiles
        assert specs[0].route_depth is None
        assert specs[0].required_leaves is None

    def test_sm_strategy_deepest_with_length(self, multi_level_route_node: RouteNode):
        # 1. arrange
        variation = PROMPT_VARIATION_REGISTRY[PromptMode.TLSd]  # use_length=True, sm_strategy=DEEPEST
        # 2. act
        specs = create_spec_variations(multi_level_route_node, [variation])
        # 3. assert
        assert len(specs) == 1
        assert specs[0].route_depth == multi_level_route_node.route_depth
        assert specs[0].required_leaves == [multi_level_route_node.get_deepest_leaf()]

    def test_sm_strategy_each(self, multi_level_route_node: RouteNode):
        # 1. arrange
        variation = PROMPT_VARIATION_REGISTRY[PromptMode.TSe]  # use_length=False, sm_strategy=EACH
        expected_sms = multi_level_route_node.starting_materials
        # 2. act
        specs = create_spec_variations(multi_level_route_node, [variation])
        # 3. assert
        assert len(specs) == len(expected_sms)
        generated_sms = {s.required_leaves[0] for s in specs if s.required_leaves}
        assert generated_sms == set(expected_sms)

    def test_sm_strategy_combined(self, multi_level_route_node: RouteNode):
        # 1. arrange
        variation = PROMPT_VARIATION_REGISTRY[PromptMode.TSc]  # use_length=False, sm_strategy=COMBINED
        expected_sms = multi_level_route_node.starting_materials
        # 2. act
        specs = create_spec_variations(multi_level_route_node, [variation])
        # 3. assert
        assert len(specs) == 1
        assert set(specs[0].required_leaves or []) == set(expected_sms)


@pytest.mark.unit
class TestSequenceWriters:
    def test_write_training_sequences_generates_correct_summary(self, tmp_path: Path, route_multi_level: RouteDict):
        # 1. arrange
        route = RouteNode.from_dict(route_multi_level)
        num_sms = len(route.starting_materials)
        assert num_sms == 2, "fixture `route_multi_level` should have 2 starting materials: C, O"

        # TSe creates 2 sequences (one for each SM). TSc creates 1 sequence (all SMs).
        variations = [PROMPT_VARIATION_REGISTRY[PromptMode.TSe], PROMPT_VARIATION_REGISTRY[PromptMode.TSc]]
        input_path = tmp_path / "training_routes.sexpr.gz"
        output_path = tmp_path / "train_sequences.sexpr.gz"
        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            f.write(route.to_s_expr() + "\n")

        # 2. act
        summary = write_training_sequences(
            [route],
            variations=variations,
            output_path=output_path,
        )

        # 3. assert
        # --- assert sequence file content ---
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()

        # for each route: (3 perm strategies + 1 original) * (2 specs from TSe + 1 spec from TSc)
        # = 4 augmentations * 3 specs = 12 sequences
        assert len(lines) == 12

        assert summary.source_route_count == 1
        assert summary.total_sequences == 12
        assert summary.output_files["training_sequences"].path == output_path
        assert summary.output_files["training_sequences"].line_count == 12

    def test_write_evaluation_sequences_creates_correct_files_and_summary(
        self,
        tmp_path: Path,
        route_multi_level,
        route_one_level,
    ):
        # 1. arrange
        route1 = RouteNode.from_dict(route_multi_level)  # 2 SMs from fixture
        route2 = RouteNode.from_dict(route_one_level)  # 2 SMs from fixture
        input_routes = [route1, route2]

        variations = [PROMPT_VARIATION_REGISTRY[PromptMode.TL], PROMPT_VARIATION_REGISTRY[PromptMode.TSe]]
        output_dir = tmp_path
        output_prefix = "eval"

        # 2. act
        summary = write_evaluation_sequences(
            input_routes,
            output_dir=output_dir,
            output_prefix=output_prefix,
            variations=variations,
        )

        # 3. assert
        # --- assert file creation and content ---
        file_tl = output_dir / "eval-query-depth.sexpr.gz"
        file_tse = output_dir / "eval-query-leaves-each.sexpr.gz"
        assert file_tl.exists()
        assert file_tse.exists()

        with gzip.open(file_tl, "rt") as f:
            # no sm strategy = 1 sequence per route
            assert len(f.readlines()) == len(input_routes)
        with gzip.open(file_tse, "rt") as f:
            # sm-each = (2 + 2) sequences total
            assert len(f.readlines()) == len(route1.starting_materials) + len(route2.starting_materials)

        assert summary.source_route_count == 2
        assert summary.total_sequences == 6
        assert {key: file.line_count for key, file in summary.output_files.items()} == {
            "query-depth": 2,
            "query-leaves-each": 4,
        }
        assert summary.output_files["query-depth"].path == file_tl
        assert summary.output_files["query-leaves-each"].path == file_tse


@pytest.mark.unit
class TestRetrocastTrainingSetHelpers:
    @staticmethod
    def _make_route_record(*, target_smiles: str, split: str) -> dict[str, object]:
        return {
            "id": f"{split}-{target_smiles}",
            "split": split,
            "route": {
                "target": {
                    "smiles": target_smiles,
                    "inchikey": get_inchi_key(target_smiles),
                    "annotations": {},
                    "product_of": {
                        "reactants": [
                            {
                                "smiles": "C",
                                "inchikey": "VNWKTOKETHGBQD-UHFFFAOYSA-N",
                                "annotations": {},
                                "product_of": None,
                            },
                            {
                                "smiles": "O",
                                "inchikey": "XLYOFNOQVPJJNP-UHFFFAOYSA-N",
                                "annotations": {},
                                "product_of": None,
                            },
                        ],
                        "mapped_reaction_smiles": "C.O>>CO",
                        "template": None,
                        "reagents": None,
                        "solvents": None,
                        "annotations": {},
                    },
                },
                "annotations": {},
                "schema_version": "2",
            },
            "sources": [
                {
                    "dataset": "all",
                    "raw_index": 0,
                    "raw_route_hash": f"{split}-{target_smiles}-hash",
                    "patent_id": None,
                }
            ],
        }

    def test_write_training_sequences_from_retrocast_records(self, tmp_path: Path):
        input_path = tmp_path / "training.jsonl.gz"
        output_path = tmp_path / "training-augmented.sexpr.gz"
        records = [
            self._make_route_record(target_smiles="CO", split="training"),
            self._make_route_record(target_smiles="CCO", split="training"),
        ]

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        summary = write_training_sequences(
            stream_routes_from_retrocast_training_records(
                stream_retrocast_training_route_records(input_path),
                expected_split="training",
            ),
            variations=[PROMPT_VARIATION_REGISTRY[PromptMode.T]],
            output_path=output_path,
        )

        with gzip.open(output_path, "rt", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 8
        assert lines[0].startswith("<sos> (task")
        assert summary.source_route_count == 2
        assert summary.total_sequences == 8

        manifest_path = tmp_path / "training.manifest.json"
        write_manifest(
            manifest_path,
            action="test.prepare",
            source_files=[build_file_info(input_path, label="retrocast_route_records")],
            output_files={
                key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
                for key, file in summary.output_files.items()
            },
            parameters={
                "source_format": "retrocast-route-records-jsonl-gz",
                "source_split": "training",
            },
            statistics={
                "source_route_count": summary.source_route_count,
                "total_sequences": summary.total_sequences,
            },
        )

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["action"] == "test.prepare"
        assert manifest["parameters"]["source_split"] == "training"
        assert manifest["statistics"]["source_route_count"] == 2
        assert manifest["statistics"]["total_sequences"] == 8
        assert manifest["output_files"]["training_sequences"]["path"].endswith("training-augmented.sexpr.gz")

    def test_write_evaluation_sequences_from_retrocast_records(self, tmp_path: Path):
        input_path = tmp_path / "validation.jsonl.gz"
        output_dir = tmp_path / "validation-sequences"
        records = [
            self._make_route_record(target_smiles="CO", split="validation"),
            self._make_route_record(target_smiles="CCO", split="validation"),
        ]

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        summary = write_evaluation_sequences(
            stream_routes_from_retrocast_training_records(
                stream_retrocast_training_route_records(input_path),
                expected_split="validation",
            ),
            output_dir=output_dir,
            output_prefix="validation",
            variations=[PROMPT_VARIATION_REGISTRY[PromptMode.TL], PROMPT_VARIATION_REGISTRY[PromptMode.TSe]],
        )

        assert summary.source_route_count == 2
        assert summary.total_sequences == 6
        assert summary.output_files["query-depth"].line_count == 2
        assert summary.output_files["query-leaves-each"].line_count == 4
        assert (output_dir / "validation-query-depth.sexpr.gz").exists()
        assert (output_dir / "validation-query-leaves-each.sexpr.gz").exists()

    def test_stream_routes_from_retrocast_records_rejects_unexpected_split(self, tmp_path: Path):
        input_path = tmp_path / "training.jsonl.gz"
        records = [self._make_route_record(target_smiles="CO", split="validation")]

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        with pytest.raises(FileFormatError, match="expected split 'training' but found 'validation'"):
            list(
                stream_routes_from_retrocast_training_records(
                    stream_retrocast_training_route_records(input_path),
                    expected_split="training",
                )
            )

    def test_stream_primary_routes_from_benchmark(self, tmp_path: Path):
        input_path = tmp_path / "mkt-cnv-160.json.gz"
        route_a = self._make_route_record(target_smiles="CO", split="training")["route"]
        route_b = self._make_route_record(target_smiles="CCO", split="training")["route"]
        benchmark = {
            "name": "mkt-cnv-160",
            "description": "test benchmark",
            "stock_name": "buyables-stock",
            "targets": {
                "target-1": {
                    "id": "target-1",
                    "smiles": "CO",
                    "inchikey": "OKKJLVBELUTLKV-UHFFFAOYSA-N",
                    "annotations": {},
                    "acceptable_routes": [route_a],
                },
                "target-2": {
                    "id": "target-2",
                    "smiles": "CCO",
                    "inchikey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                    "annotations": {},
                    "acceptable_routes": [route_b],
                },
                "target-3": {
                    "id": "target-3",
                    "smiles": "O",
                    "inchikey": "XLYOFNOQVPJJNP-UHFFFAOYSA-N",
                    "annotations": {},
                    "acceptable_routes": [],
                },
            },
        }

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            json.dump(benchmark, f)

        routes = list(stream_primary_routes_from_benchmark(load_benchmark(input_path)))

        assert len(routes) == 2
        assert routes[0].smiles == "CO"
        assert routes[1].smiles == "CCO"


@pytest.mark.unit
class TestCreateVocabularyFromSequences:
    def create_dummy_seq_file(self, path: Path, sequences: list[str]):
        """helper to write a gzipped file with line-delimited sequences."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for seq in sequences:
                f.write(seq + "\n")

    def test_creates_vocabulary_and_metadata_correctly(self, tmp_path: Path, mocker: MockerFixture):
        # 1. arrange
        mock_torch_save = mocker.patch("torch.save")
        train_dir = tmp_path / "train"
        eval_dir = tmp_path / "eval"
        test_dir = tmp_path / "test"
        output_path = tmp_path / "vocab.yml"

        tokenizer = SExpressionTokenizer()
        train_seq = (
            "<sos> (task (spec (query (mol CO)) (stock buyables) (route_depth 1) (route_steps 1) "
            "(depth_class short) (steps_class medium) (required_leaves (mol C) (mol O)) "
            "(in_stock true) (blob opaque long)) "
            "(route (reaction (mol CO) (children (leaf (mol C)) (leaf (mol O)))))) <eos>"
        )
        test_seq = "<sos> (task (spec (query (mol N)))) <pad> <eos>"
        expected_train_len = len(tokenizer.tokenize(train_seq))
        expected_eval_len = len(tokenizer.tokenize("<sos> (task (spec (query (mol CCCO)))) <eos>"))
        expected_test_len = len(tokenizer.tokenize(test_seq))
        # ensure test_dir/n1 exists for the glob to find the file
        (test_dir / "n1").mkdir(parents=True, exist_ok=True)
        self.create_dummy_seq_file(train_dir / "train.sexpr.gz", [train_seq])
        self.create_dummy_seq_file(eval_dir / "val.sexpr.gz", ["<sos> (task (spec (query (mol CCCO)))) <eos>"])
        self.create_dummy_seq_file(test_dir / "n1" / "test.sexpr.gz", [test_seq])

        # 2. act
        create_vocabulary_from_sequences(
            train_seq_folder=train_dir,
            eval_seq_folder=eval_dir,
            test_seq_folder=test_dir,
            output_path=output_path,
            version=2.1,
            description="A Test Vocab",
        )

        # 3. assert
        assert output_path.exists()
        with output_path.open("r") as f:
            vocab_data = yaml.safe_load(f)

        assert vocab_data["version"] == 2.1
        assert vocab_data["metadata"]["max_sequence_length"] == max(expected_train_len, expected_test_len)
        vocab = vocab_data["vocab"]
        expected_tokens = set(tokenizer.tokenize(train_seq)) | set(tokenizer.tokenize(test_seq)) | {tokenizer.pad_token}
        assert set(vocab.keys()) == expected_tokens

        # check that torch.save was called for length files
        saved_calls = {c.args[1]: c.args[0] for c in mock_torch_save.call_args_list}
        train_lengths_path = (train_dir / "train.sexpr.gz").with_suffix("").with_suffix(".lengths.pt")
        assert train_lengths_path in saved_calls
        assert saved_calls[train_lengths_path].tolist() == [expected_train_len]

        assert saved_calls[train_dir / "train-seq-lens.pt"].tolist() == [expected_train_len]

        all_lens_tensor = saved_calls[train_dir / "all-seq-lens.pt"]
        assert sorted(all_lens_tensor.tolist()) == sorted([expected_train_len, expected_eval_len, expected_test_len])

    def test_raises_error_on_missing_special_token(self, tmp_path: Path):
        # 1. arrange
        train_dir = tmp_path / "train"
        self.create_dummy_seq_file(train_dir / "train.sexpr.gz", ["(task (spec (query (mol C))))"])
        # 2. act & 3. assert
        with pytest.raises(VocabularyError, match="Special tokens missing.*<sos>.*<eos>"):
            create_vocabulary_from_sequences(
                train_seq_folder=train_dir,
                eval_seq_folder=tmp_path / "eval",
                test_seq_folder=tmp_path / "test",
                output_path=tmp_path / "vocab.yml",
                version=1.0,
                description="test",
            )

    def test_allows_missing_structural_tokens_when_building_vocab(self, tmp_path: Path):
        train_dir = tmp_path / "train"
        eval_dir = tmp_path / "eval"
        test_dir = tmp_path / "test"
        output_path = tmp_path / "vocab.yml"

        minimal_seq = "<sos> (task (spec (query (mol C))) (route (leaf (mol C)))) <eos>"
        self.create_dummy_seq_file(train_dir / "train.sexpr.gz", [minimal_seq])
        self.create_dummy_seq_file(eval_dir / "val.sexpr.gz", [minimal_seq])
        (test_dir / "n1").mkdir(parents=True, exist_ok=True)
        self.create_dummy_seq_file(test_dir / "n1" / "test.sexpr.gz", [minimal_seq])

        create_vocabulary_from_sequences(
            train_seq_folder=train_dir,
            eval_seq_folder=eval_dir,
            test_seq_folder=test_dir,
            output_path=output_path,
            version=5.0,
            description="retrocast vocab",
        )

        with output_path.open("r") as f:
            vocab_data = yaml.safe_load(f)

        assert output_path.exists()
        assert set(SExpressionTokenizer.STRUCTURAL_TOKENS).issubset(vocab_data["vocab"])

    def test_scan_sequence_files_writes_lengths_and_counts_tokens(self, tmp_path: Path):
        seq_path = tmp_path / "extra.sexpr.gz"
        tokenizer = SExpressionTokenizer()
        sequences = [
            "<sos> (task (spec (query (mol CO))) (route (leaf (mol CO)))) <eos>",
            "<sos> (task (spec (query (mol CCO)) (route_depth 2)) (route (leaf (mol CCO)))) <eos>",
        ]
        self.create_dummy_seq_file(seq_path, sequences)

        summary = scan_sequence_files(paths=[seq_path], write_lengths=True)

        expected_lengths = [len(tokenizer.tokenize(seq)) for seq in sequences]
        assert summary.total_sequences == 2
        assert summary.total_tokens == sum(expected_lengths)
        assert summary.max_sequence_length == max(expected_lengths)
        assert seq_path.with_suffix("").with_suffix(".lengths.pt").exists()

    def test_scan_sequence_files_uses_consistent_lengths_path_for_plaintext_sequences(self, tmp_path: Path):
        seq_path = tmp_path / "extra.sexpr"
        tokenizer = SExpressionTokenizer()
        sequences = [
            "<sos> (task (spec (query (mol CO))) (route (leaf (mol CO)))) <eos>",
            "<sos> (task (spec (query (mol CCO)) (route_depth 2)) (route (leaf (mol CCO)))) <eos>",
        ]
        seq_path.write_text("\n".join(sequences) + "\n", encoding="utf-8")

        summary = scan_sequence_files(paths=[seq_path], write_lengths=True)

        expected_lengths = [len(tokenizer.tokenize(seq)) for seq in sequences]
        assert summary.total_sequences == 2
        assert summary.total_tokens == sum(expected_lengths)
        assert seq_path.with_suffix("").with_suffix(".lengths.pt").exists()


@pytest.mark.unit
class TestBucketing:
    @pytest.mark.parametrize(
        ("n", "m", "expected"),
        [(16, 8, 16), (17, 8, 24), (23, 8, 24), (24, 8, 24), (0, 8, 0), (15, 8, 16)],
    )
    def test_align_to_multiple(self, n, m, expected):
        assert align_to_multiple(n, m) == expected

    def test_choose_bucket_boundaries_basic(self):
        lengths = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=np.int32)
        expected = [40, 60, 80, 100]
        assert choose_bucket_boundaries(lengths, num_buckets=4) == expected

    def test_choose_bucket_boundaries_empty_input(self):
        assert choose_bucket_boundaries(np.array([], dtype=np.int32), 5) == []

    def test_create_bucket_boundaries_integration_and_manifest(self, tmp_path: Path):
        # 1. arrange
        lengths_file = tmp_path / "lengths.pt"
        torch.save(torch.from_numpy(np.arange(1, 101, dtype=np.int32)), lengths_file)
        expected_boundaries = [32, 64, 96, 104]
        num_head_buckets = 3
        num_tail_buckets = 2
        tail_split_percentile = 90.0

        # 2. act
        result = create_bucket_boundaries(
            lengths_file=lengths_file,
            tail_split_percentile=tail_split_percentile,
            num_head_buckets=num_head_buckets,
            num_tail_buckets=num_tail_buckets,
        )

        # 3. assert
        # check the returned boundaries
        assert result == expected_boundaries

        # check the manifest file was created and is correct
        manifest_path = lengths_file.parent / "bucketing.manifest.json"
        assert manifest_path.exists()

        manifest_text = manifest_path.read_text()
        assert '"suggested_boundaries": [32, 64, 96, 104]' in manifest_text

        with manifest_path.open("r") as f:
            manifest = json.load(f)

        assert manifest["parameters"]["num_head_buckets"] == num_head_buckets
        assert manifest["parameters"]["tail_split_percentile"] == tail_split_percentile
        assert manifest["summary"]["total_sequences"] == 100
        assert manifest["summary"]["tail_start_length"] == 90
        assert manifest["suggested_boundaries"] == expected_boundaries

        # check a sample from the distribution analysis
        first_boundary_analysis = manifest["distribution_analysis"][0]
        assert first_boundary_analysis["boundary"] == 32
        assert first_boundary_analysis["count"] == 32  # lengths 1 through 32
        assert first_boundary_analysis["percentage"] == 32.0
