"""
tests for directmultistep.evaluation.spec_generator module.

tests the generate_specs_from_benchmark function which converts retrocast
BenchmarkSet objects into DMS SynthesisSpec objects for model evaluation.
"""

from pathlib import Path

import pytest
import retrocast.io
from retrocast.models.benchmark import BenchmarkSet, BenchmarkTarget
from retrocast.models.chem import Molecule, ReactionStep, Route
from retrocast.typing import InchiKeyStr, SmilesStr

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.prompt import PromptMode
from directmultistep.evaluation.spec_generator import generate_specs_from_benchmark


@pytest.fixture(scope="module")
def real_benchmark(testing_data_path: Path) -> BenchmarkSet:
    """loads the real retrocast benchmark for testing."""
    return retrocast.io.load_benchmark(testing_data_path / "random-n5-50.json.gz")


@pytest.fixture
def minimal_benchmark() -> BenchmarkSet:
    """creates a minimal benchmark with controlled structure for precise testing."""
    # target with a 1-step route: CCO -> CC + O
    reactant_b = Molecule(
        smiles=SmilesStr("CC"),
        inchikey=InchiKeyStr("TEST-B"),
        synthesis_step=None,
    )
    reactant_c = Molecule(
        smiles=SmilesStr("O"),
        inchikey=InchiKeyStr("TEST-C"),
        synthesis_step=None,
    )

    target_mol = Molecule(
        smiles=SmilesStr("CCO"),
        inchikey=InchiKeyStr("TEST-A"),
        synthesis_step=ReactionStep(reactants=[reactant_b, reactant_c]),
    )

    route = Route(target=target_mol, rank=1)
    target_with_route = BenchmarkTarget(
        id="target-1",
        smiles=SmilesStr("CCO"),
        inchi_key=InchiKeyStr("TEST-A"),
        metadata={},
        acceptable_routes=[route],
    )

    # target without a route (for testing skip behavior)
    target_without_route = BenchmarkTarget(
        id="target-2",
        smiles=SmilesStr("CCC"),
        inchi_key=InchiKeyStr("TEST-B"),
        metadata={},
        acceptable_routes=[],
    )

    return BenchmarkSet(
        name="test-benchmark",
        description="minimal test benchmark",
        stock_name="test-stock",
        targets={"target-1": target_with_route, "target-2": target_without_route},
    )


# --- generate_specs_from_benchmark tests ---


@pytest.mark.unit
def test_generate_specs_mode_T_query_only(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.T

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # mode T doesn't require route info, so both targets should produce specs
    assert len(specs_with_ids) == 2

    # check that specs contain only query, no route depth or required leaves
    for spec, _target_id, _hint in specs_with_ids:
        assert spec.query is not None
        assert spec.route_depth is None
        assert spec.required_leaves is None


@pytest.mark.unit
def test_generate_specs_mode_T_hint_populated_for_targets_with_route(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.T

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # target-1 has a route → hint should be 1; target-2 has no route → hint should be None
    hints_by_id = {tid: hint for _, tid, hint in specs_with_ids}
    assert hints_by_id["target-1"] == 1
    assert hints_by_id["target-2"] is None


@pytest.mark.unit
def test_generate_specs_mode_TL_includes_length(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TL

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # mode TL requires route info, so only target-1 should produce a spec
    assert len(specs_with_ids) == 1

    spec, target_id, hint = specs_with_ids[0]
    assert target_id == "target-1"
    assert spec.query == "CCO"
    assert spec.route_depth == 1  # one-step route
    assert spec.required_leaves is None
    assert hint == 1  # hint matches route_depth when mode requires it


@pytest.mark.unit
def test_generate_specs_mode_TSd_uses_deepest_sm(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TSd

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    assert len(specs_with_ids) == 1

    spec, target_id, hint = specs_with_ids[0]
    assert target_id == "target-1"
    assert spec.route_depth is None  # TSd doesn't include length in prompt
    assert spec.required_leaves is not None
    assert len(spec.required_leaves) == 1  # only deepest
    assert hint == 1  # hint is always populated when route is available


@pytest.mark.unit
def test_generate_specs_mode_TLSd_includes_length_and_deepest_sm(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TLSd

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    assert len(specs_with_ids) == 1

    spec, target_id, hint = specs_with_ids[0]
    assert spec.route_depth == 1
    assert spec.required_leaves is not None
    assert len(spec.required_leaves) == 1
    assert hint == 1


@pytest.mark.unit
def test_generate_specs_mode_TSe_expands_to_each_sm(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TSe

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # target-1 has 2 starting materials (CC and O), so we get 2 specs
    assert len(specs_with_ids) == 2

    # each spec should have exactly one required_sm
    for spec, target_id, hint in specs_with_ids:
        assert target_id == "target-1"
        assert spec.query == "CCO"
        assert spec.required_leaves is not None
        assert len(spec.required_leaves) == 1
        assert hint == 1

    # the two specs should have different required leaves
    all_sms = {spec.required_leaves[0] for spec, _, _ in specs_with_ids if spec.required_leaves is not None}
    assert all_sms == {"CC", "O"}


@pytest.mark.unit
def test_generate_specs_mode_TLSe_includes_length_and_each_sm(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TLSe

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    assert len(specs_with_ids) == 2

    for spec, _, hint in specs_with_ids:
        assert spec.route_depth == 1
        assert spec.required_leaves is not None
        assert len(spec.required_leaves) == 1
        assert hint == 1


@pytest.mark.unit
def test_generate_specs_preserves_target_id(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.T

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    target_ids = {target_id for _, target_id, _ in specs_with_ids}
    assert target_ids == {"target-1", "target-2"}


@pytest.mark.unit
def test_generate_specs_skips_targets_without_route_when_required(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    # any mode that requires route info (length or SM)
    prompt_mode = PromptMode.TL

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # target-2 has no route, so it should be skipped
    target_ids = {target_id for _, target_id, _ in specs_with_ids}
    assert "target-2" not in target_ids
    assert "target-1" in target_ids


@pytest.mark.unit
def test_generate_specs_with_real_benchmark_mode_T(real_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.T

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(real_benchmark, prompt_mode)

    # 3. assert
    assert len(specs_with_ids) == 50  # all 50 targets
    for spec, target_id, hint in specs_with_ids:
        assert spec.query is not None
        assert target_id in real_benchmark.targets
        # real benchmark targets all have routes, so hints should be populated
        assert hint is not None
        assert hint >= 1


@pytest.mark.unit
def test_generate_specs_with_real_benchmark_mode_TLSe(real_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TLSe

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(real_benchmark, prompt_mode)

    # 3. assert
    # should have more specs than targets due to SM expansion
    assert len(specs_with_ids) >= 50

    for spec, target_id, hint in specs_with_ids:
        assert spec.route_depth is not None
        assert spec.required_leaves is not None
        assert len(spec.required_leaves) == 1
        assert target_id in real_benchmark.targets
        assert hint is not None


@pytest.mark.unit
def test_generate_specs_canonical_smiles(real_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.T

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(real_benchmark, prompt_mode)

    # 3. assert
    # verify that the query SMILES in specs match the benchmark (after canonicalization)
    for spec, target_id, _hint in specs_with_ids:
        benchmark_target = real_benchmark.targets[target_id]
        # the spec query should be canonical
        assert spec.query == canonicalize_smiles(benchmark_target.smiles)


@pytest.mark.unit
def test_generate_specs_mode_TSc_uses_combined_sms(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TSc

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # should produce exactly 1 spec (not N like EACH mode)
    assert len(specs_with_ids) == 1

    spec, target_id, hint = specs_with_ids[0]
    assert target_id == "target-1"
    assert spec.query == "CCO"
    assert spec.route_depth is None  # TSc doesn't include length in prompt
    assert spec.required_leaves is not None
    # should contain ALL starting materials (2 in this case: CC and O)
    assert len(spec.required_leaves) == 2
    assert set(spec.required_leaves) == {"CC", "O"}
    assert hint == 1


@pytest.mark.unit
def test_generate_specs_mode_TLSc_includes_length_and_combined_sms(minimal_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TLSc

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(minimal_benchmark, prompt_mode)

    # 3. assert
    # should produce exactly 1 spec (not N like EACH mode)
    assert len(specs_with_ids) == 1

    spec, target_id, hint = specs_with_ids[0]
    assert target_id == "target-1"
    assert spec.query == "CCO"
    assert spec.route_depth == 1  # TLSc includes length
    assert spec.required_leaves is not None
    # should contain ALL starting materials (2 in this case: CC and O)
    assert len(spec.required_leaves) == 2
    assert set(spec.required_leaves) == {"CC", "O"}
    assert hint == 1


@pytest.mark.unit
def test_generate_specs_with_real_benchmark_mode_TLSc(real_benchmark: BenchmarkSet):
    # 1. arrange
    prompt_mode = PromptMode.TLSc

    # 2. act
    specs_with_ids = generate_specs_from_benchmark(real_benchmark, prompt_mode)

    # 3. assert
    # should have exactly 50 specs (one per target), not more like TSe/TLSe
    assert len(specs_with_ids) == 50

    for spec, target_id, hint in specs_with_ids:
        assert target_id in real_benchmark.targets
        assert spec.route_depth is not None
        assert spec.required_leaves is not None
        # each spec should have multiple starting materials (combined, not just 1)
        assert len(spec.required_leaves) >= 1  # at least one SM
        assert hint is not None
