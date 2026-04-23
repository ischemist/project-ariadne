"""
example usage of synthesis route data processing pipeline.

demonstrates the complete workflow from loading routes to creating
training sequences and parsing model generations.
"""

import json
from pathlib import Path

from directmultistep.data.io import load_vocab_config
from directmultistep.data.prompt import (
    SynthesisResult,
    SynthesisSpec,
    build_training_sequence,
    infer_spec_from_route,
    parse_synthesis_generation,
)
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer


def load_example_routes() -> dict[str, RouteNode]:
    """load example routes from test data."""
    data_path = Path(__file__).parent.parent / "tests" / "testing_data" / "pharma_routes.json"
    with open(data_path) as f:
        raw_data = json.load(f)

    routes = {}
    for name, route_dict in raw_data.items():
        routes[name] = RouteNode.from_dict(route_dict)

    return routes


def demonstrate_route_analysis(name: str, route: RouteNode) -> None:
    """demonstrate route properties and conversions."""
    print(f"\n{'=' * 70}")
    print(f"Route: {name}")
    print(f"{'=' * 70}")

    print(f"\nQuery/root molecule: {route.smiles}")
    print(f"Route depth: {route.route_depth}")
    print(f"Starting materials: {route.starting_materials}")
    print(f"Number of starting materials: {len(route.starting_materials)}")

    print("\nS-expression representation:")
    sexpr = route.to_s_expr()
    print(f"  {sexpr[:100]}..." if len(sexpr) > 100 else f"  {sexpr}")


def demonstrate_spec_creation(route: RouteNode) -> SynthesisSpec:
    """demonstrate creating synthesis specifications."""
    print(f"\n{'-' * 70}")
    print("Creating Synthesis Specification")
    print(f"{'-' * 70}")

    spec = infer_spec_from_route(route)

    print("\nInferred specification:")
    print(f"  Query: {spec.query}")
    print(f"  Route depth: {spec.route_depth}")
    print(f"  Required leaves: {spec.required_leaves}")

    custom_spec = SynthesisSpec.from_str(query=route.smiles, route_depth=route.route_depth, required_leaves=None)

    print("\nCustom specification (no SM constraints):")
    print(f"  Query: {custom_spec.query}")
    print(f"  Route depth: {custom_spec.route_depth}")
    print(f"  Required leaves: {custom_spec.required_leaves}")

    return spec


def demonstrate_sequence_building(route: RouteNode, spec: SynthesisSpec) -> str:
    """demonstrate building training and inference sequences."""
    print(f"\n{'-' * 70}")
    print("Building Sequences")
    print(f"{'-' * 70}")

    training_seq = build_training_sequence(route, spec)
    print("\nTraining sequence (full):")
    print(f"  {training_seq[:150]}...")
    print(f"\nLength: {len(training_seq)} characters")

    inference_prompt = spec.to_generation_prompt()
    print("\nInference prompt (partial):")
    print(f"  {inference_prompt}")
    print("\nModel would complete from here →")

    return training_seq


def demonstrate_generation_parsing(training_seq: str) -> SynthesisResult:
    """demonstrate parsing a model-generated sequence."""
    print(f"\n{'-' * 70}")
    print("Parsing Model Generation")
    print(f"{'-' * 70}")

    print("\nSimulating model output (using training sequence as example):")
    print(f"  {training_seq[:150]}...")

    print(f"\n\nTraining seq: \n{training_seq}")

    result = parse_synthesis_generation(training_seq)

    print("\nParsed result:")
    print("  Specification:")
    print(f"    Query: {result.spec.query}")
    print(f"    Route depth: {result.spec.route_depth}")
    print(f"    Required leaves: {result.spec.required_leaves}")

    print("\n  Route:")
    print(f"    Query/root: {result.route.smiles}")
    print(f"    Depth: {result.route.route_depth}")
    print(f"    Starting materials: {result.route.starting_materials}")

    print("\n  Validation:")
    print(f"    Is valid: {result.is_valid}")
    if result.validation_errors:
        print(f"    Errors: {result.validation_errors}")
    else:
        print("    Errors: None")

    return result


def demonstrate_validation() -> None:
    """demonstrate constraint validation."""
    print(f"\n{'-' * 70}")
    print("Demonstrating Constraint Validation")
    print(f"{'-' * 70}")

    sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    route = RouteNode.from_s_expr(sexpr)

    print(f"\nRoute: {route.smiles}")
    print(f"  Uses SMs: {route.starting_materials}")

    spec_valid = SynthesisSpec.from_str(query="CCO", required_leaves=["CC", "O"])

    print("\nValidation against spec (required_leaves=['CC', 'O']):")
    is_valid, errors = spec_valid.validate_route(route)
    print(f"  Valid: {is_valid}")
    print(f"  Errors: {errors if errors else 'None'}")

    spec_invalid = SynthesisSpec.from_str(query="CCO", required_leaves=["CC", "CO"])

    print("\nValidation against spec (required_leaves=['CC', 'CO']):")
    is_valid, errors = spec_invalid.validate_route(route)
    print(f"  Valid: {is_valid}")
    print(f"  Errors: {errors}")

    spec_wrong_depth = SynthesisSpec.from_str(query="CCO", route_depth=2, required_leaves=["CC", "O"])

    print("\nValidation against spec (route_depth=2):")
    is_valid, errors = spec_wrong_depth.validate_route(route)
    print(f"  Valid: {is_valid}")
    print(f"  Errors: {errors}")


def main() -> None:
    """run all demonstrations."""
    print("\n" + "=" * 70)
    print(" SYNTHESIS ROUTE DATA PROCESSING - EXAMPLE USAGE")
    print("=" * 70)

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config("v2_1_sexp_dms"))

    routes = load_example_routes()
    print(f"\nLoaded {len(routes)} example routes: {list(routes.keys())}")

    route_name = "aspirin"
    route = routes[route_name]

    demonstrate_route_analysis(route_name, route)

    spec = demonstrate_spec_creation(route)

    training_seq = demonstrate_sequence_building(route, spec)

    demonstrate_generation_parsing(training_seq)

    demonstrate_validation()

    print(f"\n{'=' * 70}")
    print("Processing complete!")
    print("Demonstrated: route loading, analysis, spec creation, sequence building, and validation")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
