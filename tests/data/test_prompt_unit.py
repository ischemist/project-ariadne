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
)
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import InvalidSmilesError, RouteParsingError


@pytest.mark.unit
def test_synthesis_spec_from_strings_canonicalizes_smiles():
    # 1. Arrange
    non_canonical_target = "OCC"
    non_canonical_reqs = ["C(C)C", "[Na+].[Cl-]"]

    # 2. Act
    spec = SynthesisSpec.from_str(target=non_canonical_target, required_sms=non_canonical_reqs)

    # 3. Assert
    assert spec.target == "CCO"
    assert spec.required_sms == ["CCC", "[Cl-].[Na+]"]


@pytest.mark.unit
def test_synthesis_spec_from_strings_raises_on_invalid_target():
    # 1. Arrange
    invalid_smiles = "this is not a smiles"

    # 2. Act & Assert
    with pytest.raises(InvalidSmilesError, match=f"Invalid SMILES string: {invalid_smiles}"):
        SynthesisSpec.from_str(target=invalid_smiles)


@pytest.mark.unit
def test_synthesis_spec_from_strings_raises_on_invalid_required_smiles():
    # 1. Arrange
    invalid_smiles = "also not a smiles"

    # 2. Act & Assert
    with pytest.raises(InvalidSmilesError, match=f"Invalid SMILES string: {invalid_smiles}"):
        SynthesisSpec.from_str(target="CCO", required_sms=["CCC", invalid_smiles])


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_basic():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO")

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = "<sos> (target CCO) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_with_route_length():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2)

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = "<sos> (target CCO) (route_length 2) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_with_required_sms():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = "<sos> (target CCO) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_full():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = "<sos> (target CCO) (route_length 2) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_basic():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO")

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = "<sos> (target CCO)"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_with_route_length():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2)

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = "<sos> (target CCO) (route_length 2)"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_with_required_sms():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = "<sos> (target CCO) (required_sms (leaf CC) (leaf O))"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_full():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = "<sos> (target CCO) (route_length 2) (required_sms (leaf CC) (leaf O))"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_validate_route_valid():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is True
    assert not errors


@pytest.mark.unit
def test_synthesis_spec_validate_route_invalid_target():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO")
    route = RouteNode(smiles="CC", children=())

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is False
    assert errors == ["route target 'CC' != spec target 'CCO'"]


@pytest.mark.unit
def test_synthesis_spec_validate_route_invalid_length():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2)
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is False
    assert errors == ["route length 1 != spec length 2"]


@pytest.mark.unit
def test_synthesis_spec_validate_route_invalid_sms():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", required_sms=["CC", "O", "Cl"])
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is False
    assert errors == ["route missing required SMs: {'Cl'}"]


@pytest.mark.unit
def test_synthesis_spec_validate_route_multiple_errors():
    # 1. Arrange
    spec = SynthesisSpec.from_str(target="CCO", route_length=2, required_sms=["CC", "Cl"])
    route = RouteNode(
        smiles="CC",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is False
    assert len(errors) == 3
    assert "route target 'CC' != spec target 'CCO'" in errors
    assert "route length 1 != spec length 2" in errors
    assert "route missing required SMs: {'Cl'}" in errors


@pytest.mark.unit
def test_build_training_sequence():
    # 1. Arrange
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )
    spec = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])

    # 2. Act
    result = build_training_sequence(route, spec)

    # 3. Assert
    expected = "<sos> (target CCO) (route_length 1) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
    assert result == expected


@pytest.mark.unit
def test_infer_spec_from_route():
    # 1. Arrange
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    result = infer_spec_from_route(route)

    # 3. Assert
    expected = SynthesisSpec.from_str(target="CCO", route_length=1, required_sms=["CC", "O"])
    assert result == expected


@pytest.mark.unit
def test_parse_synthesis_generation_valid():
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
def test_parse_synthesis_generation_invalid_smiles_in_spec():
    # 1. Arrange
    generation = "<sos> (target not-a-smiles) (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

    # 2. Act & Assert
    with pytest.raises(InvalidSmilesError, match="Invalid SMILES string"):
        parse_synthesis_generation(generation)


@pytest.mark.unit
def test_parse_synthesis_generation_missing_target():
    # 1. Arrange
    generation = (
        "<sos> (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
    )

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="missing required 'target' in generation"):
        parse_synthesis_generation(generation)


@pytest.mark.unit
def test_parse_synthesis_generation_missing_route():
    # 1. Arrange
    generation = "<sos> (target CCO) (required_sms (mol CC) (mol O)) <eos>"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="missing route structure in generation"):
        parse_synthesis_generation(generation)


@pytest.mark.unit
def test_parse_synthesis_generation_invalid_route_length():
    # 1. Arrange
    generation = (
        "<sos> (target CCO) (route_length invalid) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
    )

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="invalid route_length value: invalid"):
        parse_synthesis_generation(generation)


@pytest.mark.unit
def test_parse_synthesis_generation_invalid_route():
    # 1. Arrange
    generation = "<sos> (target CCO) (reaction not_a_list) <eos>"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError):
        parse_synthesis_generation(generation)


@pytest.mark.unit
def test_parse_synthesis_generation_non_list_element():
    # 1. Arrange
    generation = "<sos> (target CCO) atom (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

    # 2. Act
    result = parse_synthesis_generation(generation)

    # 3. Assert
    # Should skip the "atom" and parse correctly
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"


@pytest.mark.unit
def test_parse_synthesis_generation_empty_list_element():
    # 1. Arrange
    generation = "<sos> (target CCO) () (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

    # 2. Act
    result = parse_synthesis_generation(generation)

    # 3. Assert
    # Should skip the empty list
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"


@pytest.mark.unit
def test_parse_synthesis_generation_non_atom_keyword():
    # 1. Arrange
    generation = "<sos> (target CCO) ((invalid)) (reaction (mol CCO) (children (leaf (mol CC)))) <eos>"

    # 2. Act
    result = parse_synthesis_generation(generation)

    # 3. Assert
    # Should skip the invalid keyword
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"
