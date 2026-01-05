"""
unit tests for prompt construction and parsing.
"""

import pytest

from directmultistep.data.prompt import (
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


class TestSynthesisSpec:
    """tests for SynthesisSpec class methods."""

    # --- from_str tests ---

    @pytest.mark.unit
    def test_from_str_canonicalizes_smiles(self):
        # 1. Arrange
        non_canonical_target = "OCC"
        non_canonical_reqs = ["C(C)C", "[Na+].[Cl-]"]

        # 2. Act
        spec = SynthesisSpec.from_str(target=non_canonical_target, required_sms=non_canonical_reqs)

        # 3. Assert
        assert spec.target == "CCO"
        assert spec.required_sms == ["CCC", "[Cl-].[Na+]"]

    @pytest.mark.unit
    def test_from_str_raises_on_invalid_target(self):
        # 1. Arrange
        invalid_smiles = "this is not a smiles"

        # 2. Act & Assert
        with pytest.raises(InvalidSmilesError, match=f"Invalid SMILES string: {invalid_smiles}"):
            SynthesisSpec.from_str(target=invalid_smiles)

    @pytest.mark.unit
    def test_from_str_raises_on_invalid_required_smiles(self):
        # 1. Arrange
        invalid_smiles = "also not a smiles"

        # 2. Act & Assert
        with pytest.raises(InvalidSmilesError, match=f"Invalid SMILES string: {invalid_smiles}"):
            SynthesisSpec.from_str(target="CCO", required_sms=["CCC", invalid_smiles])

    # --- to_generation_prompt tests ---

    @pytest.mark.unit
    def test_to_generation_prompt_basic(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = "<sos> (target CCO) (reaction (mol CCO) (children "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_route_length(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = "<sos> (target CCO) (route_length 2) (reaction (mol CCO) (children "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_required_sms(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = "<sos> (target CCO) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_full(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_generation_prompt()

        # 3. Assert
        expected = (
            "<sos> (target CCO) (route_length 2) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children "
        )
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_route_length(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        result = spec.to_generation_prompt(cot_step="route_length")

        # 3. Assert
        expected = "<sos> (target CCO) (route_length "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_required_sms(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        result = spec.to_generation_prompt(cot_step="required_sms")

        # 3. Assert
        expected = "<sos> (target CCO) (required_sms "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_and_existing_route_length(self):
        # 1. Arrange
        # even if route_length is already in spec, cot_step should prompt for it
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)

        # 2. Act
        result = spec.to_generation_prompt(cot_step="route_length")

        # 3. Assert
        # the spec's route_length should still be included in the prefix
        expected = "<sos> (target CCO) (route_length 2) (route_length "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_and_existing_required_sms(self):
        # 1. Arrange
        # even if required_sms is already in spec, cot_step should prompt for it
        spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_generation_prompt(cot_step="required_sms")

        # 3. Assert
        # the spec's required_sms should still be included in the prefix
        expected = "<sos> (target CCO) (required_sms (leaf CC) (leaf O)) (required_sms "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_cot_none_is_default(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)

        # 2. Act
        result_explicit_none = spec.to_generation_prompt(cot_step=None)
        result_default = spec.to_generation_prompt()

        # 3. Assert
        # cot_step=None should behave identically to the default (no cot_step argument)
        assert result_explicit_none == result_default
        expected = "<sos> (target CCO) (route_length 2) (reaction (mol CCO) (children "
        assert result_explicit_none == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_custom_field(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        # the implementation is general and should work with any field name
        result = spec.to_generation_prompt(cot_step="custom_field")

        # 3. Assert
        expected = "<sos> (target CCO) (custom_field "
        assert result == expected

    @pytest.mark.unit
    def test_to_generation_prompt_with_cot_full_spec(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_generation_prompt(cot_step="route_length")

        # 3. Assert
        # all metadata should be in prefix, then cot_step prompt
        expected = "<sos> (target CCO) (route_length 2) (required_sms (leaf CC) (leaf O)) (route_length "
        assert result == expected

    # --- to_training_prefix tests ---

    @pytest.mark.unit
    def test_to_training_prefix_basic(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        result = spec.to_training_prefix()

        # 3. Assert
        expected = "<sos> (target CCO)"
        assert result == expected

    @pytest.mark.unit
    def test_to_training_prefix_with_route_length(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)

        # 2. Act
        result = spec.to_training_prefix()

        # 3. Assert
        expected = "<sos> (target CCO) (route_length 2)"
        assert result == expected

    @pytest.mark.unit
    def test_to_training_prefix_with_required_sms(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_training_prefix()

        # 3. Assert
        expected = "<sos> (target CCO) (required_sms (leaf CC) (leaf O))"
        assert result == expected

    @pytest.mark.unit
    def test_to_training_prefix_full(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_training_prefix()

        # 3. Assert
        expected = "<sos> (target CCO) (route_length 2) (required_sms (leaf CC) (leaf O))"
        assert result == expected

    # --- to_prompt_prefix tests ---

    @pytest.mark.unit
    def test_to_prompt_prefix_basic(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")

        # 2. Act
        result = spec.to_prompt_prefix()

        # 3. Assert
        expected = "(target CCO)"
        assert result == expected

    @pytest.mark.unit
    def test_to_prompt_prefix_with_route_length(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)

        # 2. Act
        result = spec.to_prompt_prefix()

        # 3. Assert
        expected = "(target CCO) (route_length 2)"
        assert result == expected

    @pytest.mark.unit
    def test_to_prompt_prefix_with_required_sms(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_prompt_prefix()

        # 3. Assert
        expected = "(target CCO) (required_sms (leaf CC) (leaf O))"
        assert result == expected

    @pytest.mark.unit
    def test_to_prompt_prefix_full(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

        # 2. Act
        result = spec.to_prompt_prefix()

        # 3. Assert
        expected = "(target CCO) (route_length 2) (required_sms (leaf CC) (leaf O))"
        assert result == expected

    # --- validate_route tests ---

    @pytest.mark.unit
    def test_validate_route_valid(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])
        route = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is True
        assert not errors

    @pytest.mark.unit
    def test_validate_route_invalid_target(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO")
        route = RouteNode(smiles=SmilesStr("CC"), children=())

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is False
        assert errors == ["route target 'CC' != spec target 'CCO'"]

    @pytest.mark.unit
    def test_validate_route_invalid_length(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2)
        route = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is False
        assert errors == ["route length 1 != spec length 2"]

    @pytest.mark.unit
    def test_validate_route_invalid_sms(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O", "Cl"])
        route = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is False
        assert errors == ["route missing required SMs: {'Cl'}"]

    @pytest.mark.unit
    def test_validate_route_multiple_errors(self):
        # 1. Arrange
        spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "Cl"])
        route = RouteNode(
            smiles=SmilesStr("CC"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )

        # 2. Act
        is_valid, errors = spec.validate_route(route)

        # 3. Assert
        assert is_valid is False
        assert len(errors) == 3
        assert "route target 'CC' != spec target 'CCO'" in errors
        assert "route length 1 != spec length 2" in errors
        assert "route missing required SMs: {'Cl'}" in errors


class TestSequenceBuilding:
    """tests for sequence building functions."""

    @pytest.mark.unit
    def test_build_training_sequence(self):
        # 1. Arrange
        route = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )
        spec = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])

        # 2. Act
        result = build_training_sequence(route, spec)

        # 3. Assert
        expected = "<sos> (target CCO) (route_length 1) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
        assert result == expected

    @pytest.mark.unit
    def test_infer_spec_from_route(self):
        # 1. Arrange
        route = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(RouteNode(smiles=SmilesStr("CC"), children=()), RouteNode(smiles=SmilesStr("O"), children=())),
        )

        # 2. Act
        result = infer_spec_from_route(route)

        # 3. Assert
        expected = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])
        assert result == expected


class TestParseGeneration:
    """tests for parse_synthesis_generation function."""

    @pytest.mark.unit
    def test_parse_valid_generation(self):
        # 1. Arrange
        generation = "<sos> (target CCO) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"

        # 2. Act
        result = parse_synthesis_generation(generation)

        # 3. Assert
        assert isinstance(result, SynthesisResult)
        assert result.spec.target == "CCO"
        assert result.spec.required_sms == ["CC", "O"]
        assert result.route.smiles == "CCO"
        assert result.is_valid is True
        assert result.validation_errors == []

    @pytest.mark.unit
    def test_parse_invalid_smiles_in_spec(self):
        # 1. Arrange
        generation = "<sos> (target not-a-smiles) (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

        # 2. Act & Assert
        with pytest.raises(InvalidSmilesError, match="Invalid SMILES string"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_missing_target(self):
        # 1. Arrange
        generation = (
            "<sos> (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
        )

        # 2. Act & Assert
        with pytest.raises(RouteParsingError, match="missing required 'target' in generation"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_missing_route(self):
        # 1. Arrange
        generation = "<sos> (target CCO) (required_sms (mol CC) (mol O)) <eos>"

        # 2. Act & Assert
        with pytest.raises(RouteParsingError, match="missing route structure in generation"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_invalid_route_length(self):
        # 1. Arrange
        generation = "<sos> (target CCO) (route_length invalid) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"

        # 2. Act & Assert
        with pytest.raises(RouteParsingError, match="invalid route_length value: invalid"):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_invalid_route(self):
        # 1. Arrange
        generation = "<sos> (target CCO) (reaction not_a_list) <eos>"

        # 2. Act & Assert
        with pytest.raises(RouteParsingError):
            parse_synthesis_generation(generation)

    @pytest.mark.unit
    def test_parse_non_list_element(self):
        # 1. Arrange
        generation = "<sos> (target CCO) atom (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

        # 2. Act
        result = parse_synthesis_generation(generation)

        # 3. Assert
        # Should skip the "atom" and parse correctly
        assert result.spec.target == "CCO"
        assert result.route.smiles == "CCO"

    @pytest.mark.unit
    def test_parse_empty_list_element(self):
        # 1. Arrange
        generation = "<sos> (target CCO) () (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

        # 2. Act
        result = parse_synthesis_generation(generation)

        # 3. Assert
        # Should skip the empty list
        assert result.spec.target == "CCO"
        assert result.route.smiles == "CCO"

    @pytest.mark.unit
    def test_parse_non_atom_keyword(self):
        # 1. Arrange
        generation = "<sos> (target CCO) ((invalid)) (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

        # 2. Act
        result = parse_synthesis_generation(generation)

        # 3. Assert
        # Should skip the invalid keyword
        assert result.spec.target == "CCO"
        assert result.route.smiles == "CCO"


class TestParseSpec:
    """tests for parse_synthesis_spec function."""

    # --- basic parsing tests ---

    @pytest.mark.unit
    def test_parse_spec_target_only(self):
        # 1. Arrange
        spec_str = "(target CCO)"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"
        assert result.route_length is None
        assert result.required_sms is None

    @pytest.mark.unit
    def test_parse_spec_with_route_length(self):
        # 1. Arrange
        spec_str = "(target CCO) (route_length 3)"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"
        assert result.route_length == 3
        assert result.required_sms is None

    @pytest.mark.unit
    def test_parse_spec_with_required_sms(self):
        # 1. Arrange
        spec_str = "(target CCO) (required_sms (leaf CC) (leaf O))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"
        assert result.route_length is None
        assert result.required_sms == ["CC", "O"]

    @pytest.mark.unit
    def test_parse_spec_full(self):
        # 1. Arrange
        spec_str = "(target CCO) (route_length 2) (required_sms (leaf CC) (leaf O))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"
        assert result.route_length == 2
        assert result.required_sms == ["CC", "O"]

    # --- SMILES canonicalization tests ---

    @pytest.mark.unit
    def test_parse_spec_canonicalizes_target(self):
        # 1. Arrange
        spec_str = "(target OCC)"  # non-canonical ethanol

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"  # canonicalized

    @pytest.mark.unit
    def test_parse_spec_canonicalizes_required_sms(self):
        # 1. Arrange
        spec_str = "(target CCO) (required_sms (leaf C(C)C) (leaf [Na+].[Cl-]))"  # non-canonical

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.required_sms == ["CCC", "[Cl-].[Na+]"]  # canonicalized

    # --- error handling tests ---

    @pytest.mark.unit
    def test_parse_spec_missing_target(self):
        # 1. Arrange
        spec_str = "(route_length 3) (required_sms (leaf CC))"

        # 2. Act & Assert
        with pytest.raises(RouteParsingError, match="missing required 'target' in spec string"):
            parse_synthesis_spec(spec_str)

    @pytest.mark.unit
    def test_parse_spec_invalid_target_smiles(self):
        # 1. Arrange
        spec_str = "(target not-a-smiles)"

        # 2. Act & Assert
        with pytest.raises(InvalidSmilesError, match="Invalid SMILES string: not-a-smiles"):
            parse_synthesis_spec(spec_str)

    @pytest.mark.unit
    def test_parse_spec_invalid_required_sms_smiles(self):
        # 1. Arrange
        spec_str = "(target CCO) (required_sms (leaf CC) (leaf invalid-smiles))"

        # 2. Act & Assert
        with pytest.raises(InvalidSmilesError, match="Invalid SMILES string: invalid-smiles"):
            parse_synthesis_spec(spec_str)

    @pytest.mark.unit
    def test_parse_spec_invalid_route_length(self):
        # 1. Arrange
        spec_str = "(target CCO) (route_length not-an-int)"

        # 2. Act & Assert
        with pytest.raises(RouteParsingError, match="invalid route_length: not-an-int"):
            parse_synthesis_spec(spec_str)

    # --- edge case tests ---

    @pytest.mark.unit
    def test_parse_spec_with_extra_whitespace(self):
        # 1. Arrange
        spec_str = "  (target  CCO)   (route_length   2)  "

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "CCO"
        assert result.route_length == 2

    @pytest.mark.unit
    def test_parse_spec_backward_compat_mol_vs_leaf(self):
        # 1. Arrange
        # older format used (mol ) instead of (leaf )
        spec_str = "(target CCO) (required_sms (mol CC) (mol O))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.required_sms == ["CC", "O"]

    @pytest.mark.unit
    def test_parse_spec_empty_required_sms_list(self):
        # 1. Arrange
        spec_str = "(target CCO) (required_sms)"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        # empty required_sms list is normalized to None by SynthesisSpec.from_str
        assert result.target == "CCO"
        assert result.required_sms is None

    @pytest.mark.unit
    def test_parse_spec_mixed_leaf_and_mol(self):
        # 1. Arrange
        # test that both (mol ) and (leaf ) work in same list
        spec_str = "(target CCO) (required_sms (mol CC) (leaf O))"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.required_sms == ["CC", "O"]

    @pytest.mark.unit
    def test_parse_spec_multipart_smiles(self):
        # 1. Arrange
        # test parsing multi-atom SMILES that may be split across atoms in s-expression
        spec_str = "(target C C O)"  # spaces in SMILES

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        # should extract and concatenate all atoms after "target"
        assert result.target == "CCO"

    @pytest.mark.unit
    def test_parse_spec_complex_smiles(self):
        # 1. Arrange
        # test with more complex molecule
        spec_str = "(target c1ccccc1) (route_length 5)"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        assert result.target == "c1ccccc1"  # benzene
        assert result.route_length == 5

    @pytest.mark.unit
    def test_parse_spec_ignores_unknown_fields(self):
        # 1. Arrange
        spec_str = "(target CCO) (unknown_field foo) (route_length 2)"

        # 2. Act
        result = parse_synthesis_spec(spec_str)

        # 3. Assert
        # should ignore unknown fields and parse known ones
        assert result.target == "CCO"
        assert result.route_length == 2
        assert result.required_sms is None
