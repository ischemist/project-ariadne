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
from directmultistep.data.tokenizer import Tokenizer
from directmultistep.exceptions import RouteParsingError


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_basic(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer)

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_with_route_length(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2)

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (route_length 2) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_with_required_sms(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_generation_prompt_full(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_generation_prompt()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (route_length 2) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children "
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_basic(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer)

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO)"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_with_route_length(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2)

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (route_length 2)"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_with_required_sms(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (required_sms (mol CC) (mol O))"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_to_training_prefix_full(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2, required_sms=["CC", "O"])

    # 2. Act
    result = spec.to_training_prefix()

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (route_length 2) (required_sms (mol CC) (mol O))"
    assert result == expected


@pytest.mark.unit
def test_synthesis_spec_validate_route_valid(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=1, required_sms=["CC", "O"])
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is True
    assert errors == []


@pytest.mark.unit
def test_synthesis_spec_validate_route_invalid_target(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer)
    route = RouteNode(smiles="CC", children=())

    # 2. Act
    is_valid, errors = spec.validate_route(route)

    # 3. Assert
    assert is_valid is False
    assert errors == ["route target 'CC' != spec target 'CCO'"]


@pytest.mark.unit
def test_synthesis_spec_validate_route_invalid_length(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2)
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
def test_synthesis_spec_validate_route_invalid_sms(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, required_sms=["CC", "O", "Cl"])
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
def test_synthesis_spec_validate_route_multiple_errors(tokenizer: Tokenizer):
    # 1. Arrange
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=2, required_sms=["CC", "Cl"])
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
def test_build_training_sequence(tokenizer: Tokenizer):
    # 1. Arrange
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )
    spec = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=1, required_sms=["CC", "O"])

    # 2. Act
    result = build_training_sequence(route, spec)

    # 3. Assert
    expected = f"{tokenizer.sos_token} (target CCO) (route_length 1) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) {tokenizer.eos_token}"
    assert result == expected


@pytest.mark.unit
def test_infer_spec_from_route(tokenizer: Tokenizer):
    # 1. Arrange
    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    # 2. Act
    result = infer_spec_from_route(route, tokenizer=tokenizer)

    # 3. Assert
    expected = SynthesisSpec(target="CCO", tokenizer=tokenizer, route_length=1, required_sms=["CC", "O"])
    assert result == expected


@pytest.mark.unit
def test_parse_synthesis_generation_valid(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (target CCO) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) {tokenizer.eos_token}"

    # 2. Act
    result = parse_synthesis_generation(generation, tokenizer=tokenizer)

    # 3. Assert
    assert isinstance(result, SynthesisResult)
    assert result.spec.target == "CCO"
    assert result.spec.required_sms == ["CC", "O"]
    assert result.route.smiles == "CCO"
    assert result.is_valid is True
    assert result.validation_errors == []


@pytest.mark.unit
def test_parse_synthesis_generation_missing_target(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) {tokenizer.eos_token}"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="missing required 'target' in generation"):
        parse_synthesis_generation(generation, tokenizer=tokenizer)


@pytest.mark.unit
def test_parse_synthesis_generation_missing_route(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (target CCO) (required_sms (mol CC) (mol O)) {tokenizer.eos_token}"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="missing route structure in generation"):
        parse_synthesis_generation(generation, tokenizer=tokenizer)


@pytest.mark.unit
def test_parse_synthesis_generation_invalid_route_length(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (target CCO) (route_length invalid) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) {tokenizer.eos_token}"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError, match="invalid route_length value: invalid"):
        parse_synthesis_generation(generation, tokenizer=tokenizer)


@pytest.mark.unit
def test_parse_synthesis_generation_invalid_route(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (target CCO) (reaction not_a_list) {tokenizer.eos_token}"

    # 2. Act & Assert
    with pytest.raises(RouteParsingError):
        parse_synthesis_generation(generation, tokenizer=tokenizer)


@pytest.mark.unit
def test_parse_synthesis_generation_non_list_element(tokenizer: Tokenizer):
    # 1. Arrange
    generation = (
        f"{tokenizer.sos_token} (target CCO) atom (reaction (mol CCO) (children (leaf (mol CC)))) {tokenizer.eos_token}"
    )

    # 2. Act
    result = parse_synthesis_generation(generation, tokenizer=tokenizer)

    # 3. Assert
    # Should skip the "atom" and parse correctly
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"


@pytest.mark.unit
def test_parse_synthesis_generation_empty_list_element(tokenizer: Tokenizer):
    # 1. Arrange
    generation = (
        f"{tokenizer.sos_token} (target CCO) () (reaction (mol CCO) (children (leaf (mol CC)))) {tokenizer.eos_token}"
    )

    # 2. Act
    result = parse_synthesis_generation(generation, tokenizer=tokenizer)

    # 3. Assert
    # Should skip the empty list
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"


@pytest.mark.unit
def test_parse_synthesis_generation_non_atom_keyword(tokenizer: Tokenizer):
    # 1. Arrange
    generation = f"{tokenizer.sos_token} (target CCO) ((invalid)) (reaction (mol CCO) (children (leaf (mol CC)))) {tokenizer.eos_token}"

    # 2. Act
    result = parse_synthesis_generation(generation, tokenizer=tokenizer)

    # 3. Assert
    # Should skip the invalid keyword
    assert result.spec.target == "CCO"
    assert result.route.smiles == "CCO"
