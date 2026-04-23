"""
unit tests for v2.1 prompt construction and parsing.
"""

import pytest

from directmultistep.data.prompt import (
    RouteComplexityBucket,
    SynthesisResult,
    SynthesisSpec,
    build_training_sequence,
    infer_spec_from_route,
    parse_synthesis_generation,
    parse_synthesis_spec,
)
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import InvalidSmilesError, RouteParsingError
from directmultistep.types import SmilesStr


def _make_one_step_route() -> RouteNode:
    return RouteNode(
        smiles=SmilesStr("CCO"),
        children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
    )


class TestSynthesisSpec:
    @pytest.mark.unit
    def test_from_str_canonicalizes_query_and_required_leaves(self):
        # 1. Arrange
        non_canonical_query = "OCC"
        non_canonical_leaves = ["C(C)C", "[Na+].[Cl-]"]

        # 2. Act
        spec = SynthesisSpec.from_str(query=non_canonical_query, required_leaves=non_canonical_leaves)

        # 3. Assert
        assert spec.query == "CCO"
        assert spec.required_leaves == ["CCC", "[Cl-].[Na+]"]

    @pytest.mark.unit
    def test_from_str_raises_on_invalid_query(self):
        # 1. Arrange
        invalid_query = "this is not a smiles"

        # 2. Act & 3. Assert
        with pytest.raises(InvalidSmilesError, match=f"Invalid SMILES string: {invalid_query}"):
            SynthesisSpec.from_str(query=invalid_query)

    @pytest.mark.unit
    def test_to_generation_prompt_basic(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(query="CCO")

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = "<sos> (task (spec (query (mol CCO))) (route (reaction (mol CCO) (children "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_all_supported_fields(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(
            query="CCO",
            route_depth=2,
            required_leaves=["CC", "O"],
            stock="buyables",
            route_steps=3,
            depth_class=RouteComplexityBucket.SHORT,
            steps_class=RouteComplexityBucket.SHORT,
        )

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = (
            "<sos> "
            "(task "
            "(spec "
            "(query (mol CCO)) "
            "(stock buyables) "
            "(route_depth 2) "
            "(route_steps 3) "
            "(depth_class short) "
            "(steps_class short) "
            "(required_leaves (mol CC) (mol O))) "
            "(route (reaction (mol CCO) (children "
        )
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_step(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(query="CCO", route_depth=2, required_leaves=["CC", "O"])

        # 2. Act
        result = spec.to_generation_prompt(cot_step="route_depth")

        # 3. Assert
        expected = "<sos> (task (spec (query (mol CCO)) (route_depth 2) (required_leaves (mol CC) (mol O)) (route_depth"
        assert result == expected

    @pytest.mark.unit
    def test_to_training_prefix_returns_rooted_spec_task(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(query="CCO", route_depth=2, required_leaves=["CC", "O"])

        # 2. Act
        result = spec.to_training_prefix()

        # 3. Assert
        expected = "<sos> (task (spec (query (mol CCO)) (route_depth 2) (required_leaves (mol CC) (mol O))))"
        assert result == expected

    @pytest.mark.unit
    def test_to_prompt_prefix_returns_rooted_spec_task_without_sos(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(query="CCO", route_depth=2, required_leaves=["CC", "O"])

        # 2. Act
        result = spec.to_prompt_prefix()

        # 3. Assert
        expected = "(task (spec (query (mol CCO)) (route_depth 2) (required_leaves (mol CC) (mol O))))"
        assert result == expected

    @pytest.mark.unit
    def test_validate_route_accepts_matching_route(self):
        # 1. Arrange
        route = _make_one_step_route()
        spec = SynthesisSpec.from_str(
            query="CCO",
            route_depth=1,
            route_steps=1,
            required_leaves=["CC", "O"],
            depth_class=RouteComplexityBucket.SHORT,
            steps_class=RouteComplexityBucket.SHORT,
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is True
        assert errors == []

    @pytest.mark.unit
    def test_validate_route_reports_new_field_names(self):
        # 1. Arrange
        route = _make_one_step_route()
        spec = SynthesisSpec.from_str(
            query="CCC",
            route_depth=2,
            route_steps=2,
            required_leaves=["N"],
            depth_class=RouteComplexityBucket.MEDIUM,
            steps_class=RouteComplexityBucket.MEDIUM,
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is False
        assert "route root 'CCO' != spec query 'CCC'" in errors
        assert "route depth 1 != spec depth 2" in errors
        assert "route steps 1 != spec steps 2" in errors
        assert "route missing required leaves: {'N'}" in errors


class TestPromptParsing:
    @pytest.mark.unit
    def test_build_training_sequence_writes_canonical_v21_task(self):
        # 1. Arrange
        route = _make_one_step_route()
        spec = SynthesisSpec.from_str(query="CCO", route_depth=1, required_leaves=["CC", "O"])

        # 2. Act
        result = build_training_sequence(route, spec)

        # 3. Assert
        expected = (
            "<sos> "
            "(task "
            "(spec (query (mol CCO)) (route_depth 1) (required_leaves (mol CC) (mol O))) "
            "(route (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))))) "
            "<eos>"
        )
        assert result == expected

    @pytest.mark.unit
    def test_infer_spec_from_route_extracts_query_depth_and_leaves(self):
        # 1. Arrange
        route = _make_one_step_route()

        # 2. Act
        result = infer_spec_from_route(route)

        # 3. Assert
        assert result.query == "CCO"
        assert result.route_depth == 1
        assert set(result.required_leaves or []) == {"CC", "O"}

    @pytest.mark.unit
    def test_parse_synthesis_generation_reads_canonical_task(self):
        # 1. Arrange
        generation = (
            "<sos> "
            "(task "
            "(spec (query (mol CCO)) (route_depth 1) (required_leaves (mol CC) (mol O)) (stock buyables)) "
            "(route (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))))) "
            "<eos>"
        )

        # 2. Act
        result = parse_synthesis_generation(generation)

        # 3. Assert
        assert isinstance(result, SynthesisResult)
        assert result.is_valid is True
        assert result.spec.query == "CCO"
        assert result.spec.route_depth == 1
        assert result.spec.required_leaves == ["CC", "O"]
        assert result.spec.stock == "buyables"
        assert result.route == _make_one_step_route()

    @pytest.mark.unit
    def test_parse_synthesis_generation_rejects_non_rooted_content(self):
        # 1. Arrange
        generation = "<sos> (query (mol CCO)) (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_synthesis_generation_rejects_invalid_route_depth(self):
        # 1. Arrange
        generation = (
            "<sos> "
            "(task "
            "(spec (query (mol CCO)) (route_depth invalid)) "
            "(route (reaction (mol CCO) (children (leaf (mol CC)))))) "
            "<eos>"
        )

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="invalid route_depth: invalid"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_synthesis_spec_reads_task_wrapper(self):
        # 1. Arrange
        spec_str = "(task (spec (query (mol CCO)) (route_depth 3) (required_leaves (mol CC) (mol O))))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.query == "CCO"
        assert result.route_depth == 3
        assert result.required_leaves == ["CC", "O"]

    @pytest.mark.unit
    def test_parse_synthesis_spec_reads_bare_spec_wrapper(self):
        # 1. Arrange
        spec_str = "(spec (query (mol OCC)) (required_leaves (mol C(C)C)))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.query == "CCO"
        assert result.required_leaves == ["CCC"]

    @pytest.mark.unit
    def test_parse_synthesis_spec_rejects_missing_query(self):
        # 1. Arrange
        spec_str = "(task (spec (route_depth 2)))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="missing required `query` in spec string"):
            parse_synthesis_spec(spec_str)

    @pytest.mark.unit
    def test_parse_synthesis_spec_rejects_unsupported_query_object(self):
        # 1. Arrange
        spec_str = "(spec (query (blob pharm_00017)))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unsupported query object type: blob"):
            parse_synthesis_spec(spec_str)
