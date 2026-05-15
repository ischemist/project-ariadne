import gzip
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pytest_mock import MockerFixture

from directmultistep.data.curation.utils import (
    align_to_multiple,
    choose_bucket_boundaries,
    convert_retrocast_benchmark_primary_routes_to_sexpr,
    create_bucket_boundaries,
    create_spec_variations,
    create_train_val_split,
    create_vocabulary_from_sequences,
    exclude_routes,
    pre_generate_evaluation_prompts,
    pre_generate_evaluation_sequences,
    pre_generate_retrocast_training_sequences,
    pre_generate_retrocast_validation_sequences,
    pre_generate_training_sequences,
    scan_sequence_files,
)
from directmultistep.data.io import (
    ContentHasher,
    build_file_info,
    calculate_file_sha256,
    sequence_lengths_path,
    write_manifest,
)
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY, PromptMode
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import ConfigurationError, VocabularyError
from directmultistep.types import RouteDict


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
class TestExcludeRoutes:
    @pytest.fixture
    def routes_for_filtering(self) -> list[RouteNode]:
        """provides a simple list of RouteNode objects for filtering tests."""
        return [
            RouteNode.from_s_expr("(leaf (mol A))"),
            RouteNode.from_s_expr("(leaf (mol B))"),
            RouteNode.from_s_expr("(leaf (mol C))"),
            RouteNode.from_s_expr("(leaf (mol D))"),
        ]

    @pytest.fixture
    def main_routes_file(self, tmp_path: Path, routes_for_filtering: list[RouteNode]) -> Path:
        """creates a gzipped s-expression file from a list of routes."""
        p = tmp_path / "main.sexpr.gz"
        with gzip.open(p, "wt") as f:
            for route in routes_for_filtering:
                f.write(route.to_s_expr() + "\n")
        return p

    def test_excludes_correct_routes(self, tmp_path: Path, main_routes_file: Path):
        # 1. arrange
        exclusion_file = tmp_path / "exclude.sexpr.gz"
        output_path = tmp_path / "filtered.sexpr.gz"
        with gzip.open(exclusion_file, "wt") as f:
            f.write(RouteNode.from_s_expr("(leaf (mol B))").to_s_expr() + "\n")
            f.write(RouteNode.from_s_expr("(leaf (mol D))").to_s_expr() + "\n")

        # 2. act
        exclude_routes(
            main_routes_path=main_routes_file,
            exclusion_paths=[exclusion_file],
            output_path=output_path,
        )

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            content = f.read()
        assert "(mol A)" in content
        assert "(mol C)" in content
        assert "(mol B)" not in content
        assert "(mol D)" not in content

    def test_enforces_uniqueness_by_default(self, tmp_path: Path):
        # 1. arrange
        main_path = tmp_path / "main_with_dupes.sexpr.gz"
        output_path = tmp_path / "filtered.sexpr.gz"
        with gzip.open(main_path, "wt") as f:
            f.write("(leaf (mol A))\n")
            f.write("(leaf (mol B))\n")
            f.write("(leaf (mol A))\n")

        # 2. act
        exclude_routes(main_routes_path=main_path, exclusion_paths=[], output_path=output_path)

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()
        assert len(lines) == 2
        assert lines[0].strip() == "(leaf (mol A))"
        assert lines[1].strip() == "(leaf (mol B))"

    def test_skips_uniqueness_when_disabled(self, tmp_path: Path):
        # 1. arrange
        main_path = tmp_path / "main_with_dupes.sexpr.gz"
        output_path = tmp_path / "filtered.sexpr.gz"
        with gzip.open(main_path, "wt") as f:
            f.write("(leaf (mol A))\n")
            f.write("(leaf (mol B))\n")
            f.write("(leaf (mol A))\n")

        # 2. act
        exclude_routes(
            main_routes_path=main_path,
            exclusion_paths=[],
            output_path=output_path,
            enforce_uniqueness=False,
        )

        # 3. assert
        with gzip.open(output_path, "rt") as f:
            lines = f.readlines()
        assert len(lines) == 3

    def test_raises_configuration_error_on_missing_exclusion_file(self, tmp_path: Path, main_routes_file: Path):
        # 1. arrange
        missing_path = tmp_path / "nonexistent.sexpr.gz"
        output_path = tmp_path / "output.sexpr.gz"

        # 2. act & 3. assert
        with pytest.raises(ConfigurationError, match="Exclusion file specified but could not be read"):
            exclude_routes(
                main_routes_path=main_routes_file,
                exclusion_paths=[missing_path],
                output_path=output_path,
            )


@pytest.mark.unit
class TestCreateTrainValSplit:
    def test_creates_versioned_dir_with_manifest_and_correct_files(self, tmp_path: Path):
        # 1. arrange
        routes = [RouteNode.from_s_expr(f"(leaf (mol {i}))") for i in range(20)]
        random.shuffle(routes)

        input_dir = tmp_path / "data" / "processed"
        input_dir.mkdir(parents=True)
        input_path = input_dir / "all.sexpr.gz"
        with gzip.open(input_path, "wt") as f:
            for r in routes:
                f.write(r.to_s_expr() + "\n")

        splits_root_dir = input_dir / "splits"

        # 2. act
        result_dir = create_train_val_split(
            input_path=input_path, splits_root_dir=splits_root_dir, train_frac=0.9, seed=123
        )

        # 3. assert
        assert result_dir.is_dir()
        assert result_dir.name.startswith("split_") and "seed123" in result_dir.name

        train_path = result_dir / "train.sexpr.gz"
        val_path = result_dir / "val.sexpr.gz"
        manifest_path = result_dir / "manifest.json"

        assert train_path.exists()
        assert val_path.exists()
        assert manifest_path.exists()

        with gzip.open(train_path, "rt") as f:
            assert len(f.readlines()) == 18
        with gzip.open(val_path, "rt") as f:
            assert len(f.readlines()) == 2

        with open(manifest_path) as f:
            manifest = json.load(f)

        assert manifest["parameters"]["seed"] == 123
        assert manifest["parameters"]["train_fraction"] == 0.9
        assert manifest["counts"]["total"] == 20
        assert manifest["counts"]["train"] == 18
        assert manifest["counts"]["validation"] == 2
        assert manifest["outputs"]["train_file_sha256"] == calculate_file_sha256(train_path)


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
class TestPreGenerateTrainingSequences:
    def test_generates_correct_sequences_and_summary(self, tmp_path: Path, route_multi_level: RouteDict):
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
        summary = pre_generate_training_sequences(
            input_routes_path=input_path,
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


@pytest.mark.unit
class TestPreGenerateEvaluationSequences:
    def test_creates_correct_files_and_summary(self, tmp_path: Path, route_multi_level, route_one_level):
        # 1. arrange
        route1 = RouteNode.from_dict(route_multi_level)  # 2 SMs from fixture
        route2 = RouteNode.from_dict(route_one_level)  # 2 SMs from fixture
        input_routes = [route1, route2]

        input_path = tmp_path / "val_routes.sexpr.gz"
        with gzip.open(input_path, "wt") as f:
            for r in input_routes:
                f.write(r.to_s_expr() + "\n")

        variations = [PROMPT_VARIATION_REGISTRY[PromptMode.TL], PROMPT_VARIATION_REGISTRY[PromptMode.TSe]]
        output_dir = tmp_path
        output_prefix = "eval"

        # 2. act
        summary = pre_generate_evaluation_sequences(
            input_routes_path=input_path,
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
class TestPreGenerateEvaluationPrompts:
    def test_creates_correct_files_and_manifest(self, tmp_path: Path, route_multi_level, route_one_level):
        # 1. arrange
        route1 = RouteNode.from_dict(route_multi_level)  # 2 SMs from fixture
        route2 = RouteNode.from_dict(route_one_level)  # 2 SMs from fixture
        input_routes = [route1, route2]

        input_path = tmp_path / "test_routes.sexpr.gz"
        with gzip.open(input_path, "wt") as f:
            for r in input_routes:
                f.write(r.to_s_expr() + "\n")

        variations = [PROMPT_VARIATION_REGISTRY[PromptMode.TL], PROMPT_VARIATION_REGISTRY[PromptMode.TSe]]
        output_dir = tmp_path
        output_prefix = "test"

        # 2. act
        pre_generate_evaluation_prompts(
            input_routes_path=input_path,
            output_dir=output_dir,
            output_prefix=output_prefix,
            variations=variations,
        )

        # 3. assert
        # --- assert file creation and content ---
        file_tl = output_dir / "test-query-depth.sexpr.gz"
        file_tse = output_dir / "test-query-leaves-each.sexpr.gz"
        assert file_tl.exists()
        assert file_tse.exists()

        with gzip.open(file_tl, "rt") as f:
            prompts_tl = f.readlines()
            # no sm strategy = 1 prompt per route
            assert len(prompts_tl) == len(input_routes)
            # verify prompts don't contain <sos> or route content (just the prompt prefix)
            for prompt in prompts_tl:
                assert "<sos>" not in prompt
                assert "reaction" not in prompt
                assert "children" not in prompt

        with gzip.open(file_tse, "rt") as f:
            prompts_tse = f.readlines()
            # sm-each = (2 + 2) prompts total
            assert len(prompts_tse) == len(route1.starting_materials) + len(route2.starting_materials)
            # verify prompts contain expected conditioning but not route structure
            for prompt in prompts_tse:
                assert "<sos>" not in prompt
                assert "reaction" not in prompt
                assert "children" not in prompt

        # --- assert manifest file ---
        manifest_path = output_dir / "test.manifest.json"
        assert manifest_path.exists()
        with manifest_path.open("r") as f:
            manifest = json.load(f)

        assert manifest["source_route_count"] == 2
        assert len(manifest["files"]) == 2

        file_info = {item["key"]: item for item in manifest["files"]}
        assert file_info["query-depth"]["prompt_count"] == 2
        assert file_info["query-leaves-each"]["prompt_count"] == 4
        assert file_info["query-depth"]["filename"] == "test-query-depth.sexpr.gz"


@pytest.mark.unit
class TestRetrocastTrainingSetHelpers:
    @staticmethod
    def _make_route_record(*, target_smiles: str, split: str) -> dict[str, object]:
        return {
            "id": f"{split}-{target_smiles}",
            "route": {
                "target": {
                    "smiles": target_smiles,
                    "inchikey": "OKKJLVBELUTLKV-UHFFFAOYSA-N",
                    "metadata": {},
                    "synthesis_step": {
                        "reactants": [
                            {
                                "smiles": "C",
                                "inchikey": "VNWKTOKETHGBQD-UHFFFAOYSA-N",
                                "metadata": {},
                                "synthesis_step": None,
                            },
                            {
                                "smiles": "O",
                                "inchikey": "XLYOFNOQVPJJNP-UHFFFAOYSA-N",
                                "metadata": {},
                                "synthesis_step": None,
                            },
                        ],
                        "mapped_smiles": "C.O>>CO",
                        "template": None,
                        "reagents": None,
                        "solvents": None,
                        "metadata": {},
                    },
                },
                "rank": 1,
                "metadata": {},
                "retrocast_version": "0.5.4.dev22",
            },
            "source": {
                "dataset": "all",
                "raw_indices": [0],
                "raw_route_hashes": [f"{split}-{target_smiles}-hash"],
                "patent_ids": [None],
            },
            "split": split,
        }

    def test_pre_generate_retrocast_training_sequences_writes_sequences_and_manifest(self, tmp_path: Path):
        input_path = tmp_path / "training.jsonl.gz"
        output_path = tmp_path / "training-augmented.sexpr.gz"
        records = [
            self._make_route_record(target_smiles="CO", split="training"),
            self._make_route_record(target_smiles="CCO", split="training"),
        ]

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        summary = pre_generate_retrocast_training_sequences(
            input_records_path=input_path,
            variations=[PROMPT_VARIATION_REGISTRY[PromptMode.T]],
            output_path=output_path,
        )

        with gzip.open(output_path, "rt", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 8
        assert lines[0].startswith("<sos> (task")
        assert summary.source_split == "training"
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
                "source_split": summary.source_split,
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

    def test_pre_generate_retrocast_validation_sequences_writes_variation_files(self, tmp_path: Path):
        input_path = tmp_path / "validation.jsonl.gz"
        output_dir = tmp_path / "validation-sequences"
        records = [
            self._make_route_record(target_smiles="CO", split="validation"),
            self._make_route_record(target_smiles="CCO", split="validation"),
        ]

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        summary = pre_generate_retrocast_validation_sequences(
            input_records_path=input_path,
            output_dir=output_dir,
            output_prefix="validation",
            variations=[PROMPT_VARIATION_REGISTRY[PromptMode.TL], PROMPT_VARIATION_REGISTRY[PromptMode.TSe]],
        )

        assert summary.source_split == "validation"
        assert summary.source_route_count == 2
        assert summary.total_sequences == 6
        assert summary.output_files["query-depth"].line_count == 2
        assert summary.output_files["query-leaves-each"].line_count == 4
        assert (output_dir / "validation-query-depth.sexpr.gz").exists()
        assert (output_dir / "validation-query-leaves-each.sexpr.gz").exists()

    def test_convert_retrocast_benchmark_primary_routes_to_sexpr_writes_routes_and_manifest(self, tmp_path: Path):
        input_path = tmp_path / "mkt-cnv-160.json.gz"
        output_path = tmp_path / "primary-routes.sexpr.gz"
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
                    "inchi_key": "OKKJLVBELUTLKV-UHFFFAOYSA-N",
                    "metadata": {},
                    "acceptable_routes": [route_a],
                },
                "target-2": {
                    "id": "target-2",
                    "smiles": "CCO",
                    "inchi_key": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                    "metadata": {},
                    "acceptable_routes": [route_b],
                },
                "target-3": {
                    "id": "target-3",
                    "smiles": "O",
                    "inchi_key": "XLYOFNOQVPJJNP-UHFFFAOYSA-N",
                    "metadata": {},
                    "acceptable_routes": [],
                },
            },
        }

        with gzip.open(input_path, "wt", encoding="utf-8") as f:
            json.dump(benchmark, f)

        summary = convert_retrocast_benchmark_primary_routes_to_sexpr(
            input_path=input_path,
            output_path=output_path,
        )

        with gzip.open(output_path, "rt", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 2
        assert "(reaction (mol CO)" in lines[0]
        assert "(reaction (mol CCO)" in lines[1]

        manifest_path = tmp_path / "benchmark.manifest.json"
        write_manifest(
            manifest_path,
            action="test.benchmark",
            source_files=[build_file_info(input_path, label="retrocast_benchmark")],
            output_files={
                "routes": build_file_info(
                    summary.output_file.path,
                    label="primary_routes",
                    content_sha256=summary.output_file.content_sha256,
                )
            },
            parameters={
                "benchmark_name": summary.benchmark_name,
                "stock_name": summary.stock_name,
            },
            statistics={
                "targets_total": summary.targets_total,
                "routes_written": summary.routes_written,
                "targets_skipped_without_primary_route": summary.targets_skipped_without_primary_route,
            },
        )

        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["parameters"]["benchmark_name"] == "mkt-cnv-160"
        assert manifest["statistics"]["targets_total"] == 3
        assert manifest["statistics"]["routes_written"] == 2
        assert manifest["statistics"]["targets_skipped_without_primary_route"] == 1
        assert manifest["output_files"]["routes"]["path"].endswith("primary-routes.sexpr.gz")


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
        train_lengths_path = sequence_lengths_path(train_dir / "train.sexpr.gz")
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
        assert sequence_lengths_path(seq_path).exists()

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
        assert sequence_lengths_path(seq_path).exists()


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
        expected = [10, 40, 60, 80, 100]
        assert choose_bucket_boundaries(lengths, num_buckets=4) == expected

    def test_choose_bucket_boundaries_empty_input(self):
        assert choose_bucket_boundaries(np.array([], dtype=np.int32), 5) == []

    def test_create_bucket_boundaries_integration_and_manifest(self, tmp_path: Path):
        # 1. arrange
        lengths_file = tmp_path / "lengths.pt"
        torch.save(torch.from_numpy(np.arange(1, 101, dtype=np.int32)), lengths_file)
        expected_boundaries = [8, 32, 64, 96, 104]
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

        with manifest_path.open("r") as f:
            manifest = json.load(f)

        assert manifest["parameters"]["num_head_buckets"] == num_head_buckets
        assert manifest["parameters"]["tail_split_percentile"] == tail_split_percentile
        assert manifest["summary"]["total_sequences"] == 100
        assert manifest["summary"]["tail_start_length"] == 90
        assert manifest["suggested_boundaries"] == expected_boundaries

        # check a sample from the distribution analysis
        first_boundary_analysis = manifest["distribution_analysis"][0]
        assert first_boundary_analysis["boundary"] == 8
        assert first_boundary_analysis["count"] == 8  # lengths 1 through 8
        assert first_boundary_analysis["percentage"] == 8.0
