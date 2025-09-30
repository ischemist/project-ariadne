"""
Integration tests for data modules: sexpr, representation, tokenizer, prompt.

These tests verify round-trip conversions and interactions between modules.
"""

import pytest

from directmultistep.data.io import load_vocab_config
from directmultistep.data.prompt import (
    SynthesisResult,
    build_training_sequence,
    infer_spec_from_route,
    parse_synthesis_generation,
)
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.types import RouteDict


@pytest.fixture
def sexpr_tokenizer():
    vocab_config = load_vocab_config("v1_dms")
    return SExpressionTokenizer(vocab_config)


@pytest.mark.integration
def test_route_dict_to_routenode_to_sexpr_roundtrip(
    route_single_node: RouteDict,
    route_one_level: RouteDict,
    route_multi_level: RouteDict,
):
    """Test round-trip: RouteDict -> RouteNode -> s_expr -> RouteNode"""
    routes = [route_single_node, route_one_level, route_multi_level]

    for original_dict in routes:
        # Dict -> RouteNode
        route_node = RouteNode.from_dict(original_dict)

        # RouteNode -> s_expr
        s_expr = route_node.to_s_expr()

        # s_expr -> RouteNode
        parsed_node = RouteNode.from_s_expr(s_expr)

        # Verify round-trip
        assert parsed_node == route_node


@pytest.mark.integration
def test_routenode_to_sexpr_to_tokenizer_roundtrip(
    route_single_node: RouteDict,
    route_one_level: RouteDict,
    route_multi_level: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test round-trip: RouteNode -> s_expr -> tokenize -> detokenize -> RouteNode"""
    routes = [route_single_node, route_one_level, route_multi_level]

    for original_dict in routes:
        original_node = RouteNode.from_dict(original_dict)

        # RouteNode -> s_expr
        s_expr = original_node.to_s_expr()

        # s_expr -> tokenize -> detokenize
        tokens = sexpr_tokenizer._tokenize(s_expr)
        reconstructed_s_expr = sexpr_tokenizer._detokenize(tokens)

        # detokenized s_expr -> RouteNode
        parsed_node = RouteNode.from_s_expr(reconstructed_s_expr)

        # Verify round-trip
        assert parsed_node == original_node


@pytest.mark.integration
def test_routenode_to_spec_to_training_sequence_to_parse_roundtrip(
    route_single_node: RouteDict,
    route_one_level: RouteDict,
    route_multi_level: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test round-trip: RouteNode -> spec -> training sequence -> parse -> RouteNode"""
    routes = [route_single_node, route_one_level, route_multi_level]

    for original_dict in routes:
        original_node = RouteNode.from_dict(original_dict)

        # RouteNode -> spec
        spec = infer_spec_from_route(original_node, tokenizer=sexpr_tokenizer)

        # spec + RouteNode -> training sequence
        training_seq = build_training_sequence(original_node, spec)

        # training sequence -> SynthesisResult
        result = parse_synthesis_generation(training_seq, tokenizer=sexpr_tokenizer)

        # Verify the result
        assert isinstance(result, SynthesisResult)
        assert result.is_valid
        assert result.validation_errors == []
        assert result.route == original_node
        assert result.spec.target == original_node.smiles
        assert result.spec.route_length == original_node.route_length
        assert set(result.spec.available_sms or []) == set(original_node.starting_materials)


@pytest.mark.integration
def test_full_pipeline_roundtrip_with_tokenization(
    route_one_level: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test full pipeline: RouteDict -> RouteNode -> s_expr -> tokenize/detokenize -> RouteNode"""
    original_dict = route_one_level
    original_node = RouteNode.from_dict(original_dict)

    # RouteNode -> s_expr
    s_expr = original_node.to_s_expr()

    # s_expr -> tokenize/detokenize
    tokens = sexpr_tokenizer._tokenize(s_expr)
    reconstructed_s_expr = sexpr_tokenizer._detokenize(tokens)

    # reconstructed s_expr -> RouteNode
    parsed_node = RouteNode.from_s_expr(reconstructed_s_expr)

    # Verify round-trip
    assert parsed_node == original_node


@pytest.mark.integration
def test_prompt_inference_to_generation_parsing(
    route_one_level: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test inference prompt creation and completion parsing"""
    original_dict = route_one_level
    original_node = RouteNode.from_dict(original_dict)
    spec = infer_spec_from_route(original_node, tokenizer=sexpr_tokenizer)

    # Create inference prompt
    prompt = spec.to_inference_prompt()

    # Extract the children part from the route s_expr
    # route s_expr: (reaction (mol ...) (children ...))
    # We need the ... part after (children and before the last )
    route_s_expr = original_node.to_s_expr()
    # Find the children part
    children_start = route_s_expr.find("(children ") + len("(children ")
    children_part = route_s_expr[children_start:-1]  # remove the closing )

    # Simulate model completion: add children and close the reaction
    completion = prompt + children_part + f") {sexpr_tokenizer.eos_token}"

    # Parse the full generation
    result = parse_synthesis_generation(completion, tokenizer=sexpr_tokenizer)

    # Verify the result
    assert isinstance(result, SynthesisResult)
    assert result.is_valid
    assert result.validation_errors == []
    assert result.route == original_node
    assert result.spec.target == spec.target
    assert result.spec.route_length == spec.route_length
    assert set(result.spec.available_sms or []) == set(spec.available_sms or [])


@pytest.mark.integration
def test_complex_route_with_tokenization_and_prompts(
    route_multi_level: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test complex multi-level route through all modules"""
    original_dict = route_multi_level
    original_node = RouteNode.from_dict(original_dict)

    # 1. Convert to s_expr
    s_expr = original_node.to_s_expr()

    # 2. Tokenize and detokenize
    tokens = sexpr_tokenizer._tokenize(s_expr)
    reconstructed_s_expr = sexpr_tokenizer._detokenize(tokens)

    # 3. Parse back to RouteNode
    parsed_node = RouteNode.from_s_expr(reconstructed_s_expr)
    assert parsed_node == original_node

    # 4. Create spec and training sequence
    spec = infer_spec_from_route(original_node, tokenizer=sexpr_tokenizer)
    training_seq = build_training_sequence(original_node, spec)

    # 5. Parse training sequence
    result = parse_synthesis_generation(training_seq, tokenizer=sexpr_tokenizer)
    assert result.is_valid
    assert result.route == original_node
    assert result.spec == spec


@pytest.mark.integration
def test_pharma_routes_roundtrip(
    route_1step_aspirin: RouteDict,
    route_2step_vonoprazan1: RouteDict,
    route_4step_vonoprazan2: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test round-trip conversions with complex pharma routes to check for side effects with longer routes"""
    pharma_routes = [
        ("aspirin_1step", route_1step_aspirin),
        ("vonoprazan1_2step", route_2step_vonoprazan1),
        ("vonoprazan2_4step", route_4step_vonoprazan2),
    ]

    for route_name, original_dict in pharma_routes:
        # Dict -> RouteNode
        original_node = RouteNode.from_dict(original_dict)

        # RouteNode -> s_expr
        s_expr = original_node.to_s_expr()

        # s_expr -> tokenize/detokenize
        tokens = sexpr_tokenizer._tokenize(s_expr)
        reconstructed_s_expr = sexpr_tokenizer._detokenize(tokens)

        # detokenized s_expr -> RouteNode
        parsed_node = RouteNode.from_s_expr(reconstructed_s_expr)

        # Verify round-trip
        assert parsed_node == original_node, f"Round-trip failed for {route_name}"

        # Additional checks for complex routes
        assert parsed_node.smiles == original_node.smiles, f"Target SMILES mismatch for {route_name}"
        assert len(parsed_node.starting_materials) == len(original_node.starting_materials), (
            f"Starting materials count mismatch for {route_name}"
        )
        assert parsed_node.route_length == original_node.route_length, f"Route length mismatch for {route_name}"


@pytest.mark.integration
def test_pharma_routes_with_prompts(
    route_2step_vonoprazan1: RouteDict,
    route_4step_vonoprazan2: RouteDict,
    sexpr_tokenizer: SExpressionTokenizer,
):
    """Test prompt generation and parsing with complex pharma routes"""
    pharma_routes = [
        ("vonoprazan1_2step", route_2step_vonoprazan1),
        ("vonoprazan2_4step", route_4step_vonoprazan2),
    ]

    for route_name, original_dict in pharma_routes:
        original_node = RouteNode.from_dict(original_dict)

        # Create spec and training sequence
        spec = infer_spec_from_route(original_node, tokenizer=sexpr_tokenizer)
        training_seq = build_training_sequence(original_node, spec)

        # Parse training sequence
        result = parse_synthesis_generation(training_seq, tokenizer=sexpr_tokenizer)

        # Verify the result
        assert result.is_valid, f"Validation failed for {route_name}: {result.validation_errors}"
        assert result.route == original_node, f"Route mismatch for {route_name}"
        assert result.spec.target == original_node.smiles, f"Target mismatch for {route_name}"
        assert result.spec.route_length == original_node.route_length, f"Route length mismatch for {route_name}"
        assert set(result.spec.available_sms or []) == set(original_node.starting_materials), (
            f"Available SMs mismatch for {route_name}"
        )
