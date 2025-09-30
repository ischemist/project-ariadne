"""
sequence construction and parsing for synthesis route generation.

this module handles the conversion between RouteNode objects and the string
sequences used for training and inference with language models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from directmultistep.data.representation import RouteNode
from directmultistep.data.sexpr import Atom, SExpr
from directmultistep.data.sexpr import List as SExprList
from directmultistep.data.sexpr import parse as parse_sexpr
from directmultistep.exceptions import RouteParsingError

if TYPE_CHECKING:
    from directmultistep.data.tokenizer import Tokenizer


@dataclass
class SynthesisSpec:
    """
    specification for a retrosynthesis problem.

    defines the constraints and requirements for generating a synthesis route.
    """

    target: str
    tokenizer: Tokenizer
    route_length: int | None = None
    available_sms: list[str] | None = None

    def _build_prefix(self) -> str:
        """build common metadata prefix."""
        parts = [self.tokenizer.sos_token, f"(target {self.target})"]
        if self.route_length is not None:
            parts.append(f"(route_length {self.route_length})")
        if self.available_sms:
            sms_str = " ".join(f"(mol {sm})" for sm in self.available_sms)
            parts.append(f"(available_sms {sms_str})")
        return " ".join(parts)

    def to_inference_prompt(self) -> str:
        """
        build inference prompt for this synthesis problem.

        creates a partial sequence that the model will complete:
        <sos> (target T) [(route_length N)] [(available_sms ...)] (reaction (mol T) (children

        the model is expected to complete the children and close all parentheses.
        """
        prefix = self._build_prefix()
        return f"{prefix} (reaction (mol {self.target}) (children "

    def to_training_prefix(self) -> str:
        """
        build metadata prefix for training sequences.

        creates the specification portion without the route:
        <sos> (target T) [(route_length N)] [(available_sms ...)]

        this is combined with the route s-expression to create full training sequences.
        """
        return self._build_prefix()

    def validate_route(self, route: RouteNode) -> tuple[bool, list[str]]:
        """
        validate that a route satisfies this specification.

        checks:
        - target molecule matches route root
        - route length matches spec (if specified)
        - all leaf nodes are in available_sms (if specified)

        returns:
            (is_valid, list_of_error_messages)
        """
        errors = []

        if route.smiles != self.target:
            errors.append(f"route target '{route.smiles}' != spec target '{self.target}'")

        if self.route_length is not None and route.route_length != self.route_length:
            errors.append(f"route length {route.route_length} != spec length {self.route_length}")

        if self.available_sms is not None:
            route_sms = set(route.starting_materials)
            available = set(self.available_sms)
            invalid_sms = route_sms - available
            if invalid_sms:
                errors.append(f"route uses unavailable SMs: {invalid_sms}")

        return (len(errors) == 0, errors)


@dataclass
class SynthesisResult:
    """
    result of parsing a model-generated synthesis route.

    contains the parsed specification, route structure, and validation results.
    """

    spec: SynthesisSpec
    route: RouteNode
    is_valid: bool
    validation_errors: list[str]


def build_training_sequence(route: RouteNode, spec: SynthesisSpec) -> str:
    """
    build complete training sequence for language model.

    combines specification metadata with route structure:
    <sos> (target T) [(route_length N)] [(available_sms ...)] <route_sexpr> <eos>

    args:
        route: the synthesis route to encode
        spec: the problem specification

    returns:
        complete training sequence string
    """
    prefix = spec.to_training_prefix()
    route_sexpr = route.to_s_expr()
    return f"{prefix} {route_sexpr} {spec.tokenizer.eos_token}"


def infer_spec_from_route(route: RouteNode, *, tokenizer: Tokenizer) -> SynthesisSpec:
    """
    create a SynthesisSpec from a RouteNode by extracting metadata.

    useful for creating training data when specs aren't explicitly provided.
    extracts target, route length, and starting materials from the route.

    args:
        route: the synthesis route to analyze
        tokenizer: tokenizer for special tokens

    returns:
        specification with metadata extracted from route
    """
    return SynthesisSpec(
        target=route.smiles,
        tokenizer=tokenizer,
        route_length=route.route_length,
        available_sms=route.starting_materials,
    )


def _extract_smiles(elements: Sequence[SExpr]) -> str:
    """extract smiles string from list of atoms and lists."""
    smiles_parts = []
    for atom in elements:
        if isinstance(atom, Atom):
            smiles_parts.append(atom.value)
        elif isinstance(atom, SExprList):  # pragma: no cover (unreachable)
            smiles_parts.append(RouteNode._flatten_to_smiles(atom))
    return "".join(smiles_parts)


def parse_synthesis_generation(generation: str, *, tokenizer: Tokenizer) -> SynthesisResult:
    """
    parse and validate model-generated synthesis route.

    handles full generation string including:
    - special tokens (<sos>, <eos>)
    - metadata tags (target, route_length, available_sms)
    - route structure

    args:
        generation: complete model output string
        tokenizer: tokenizer for special tokens

    returns:
        SynthesisResult with parsed spec, route, and validation status

    raises:
        RouteParsingError: if generation is malformed
    """
    content = generation.strip()
    if content.startswith(tokenizer.sos_token):
        content = content[len(tokenizer.sos_token) :].strip()
    if content.endswith(tokenizer.eos_token):
        content = content[: -len(tokenizer.eos_token)].strip()

    tree = parse_sexpr(f"(root {content})")

    if not isinstance(tree, SExprList):  # pragma: no cover (unreachable)
        raise RouteParsingError("expected list at root")

    spec_dict: dict[str, str | int | list[str]] = {}
    route_tree: SExpr | None = None

    for element in tree.elements[1:]:
        if not isinstance(element, SExprList) or len(element.elements) == 0:
            continue

        keyword = element.elements[0]
        if not isinstance(keyword, Atom):
            continue

        if keyword.value == "target":
            if len(element.elements) >= 2:
                spec_dict["target"] = _extract_smiles(element.elements[1:])

        elif keyword.value == "route_length":
            if len(element.elements) >= 2 and isinstance(element.elements[1], Atom):
                try:
                    spec_dict["route_length"] = int(element.elements[1].value)
                except ValueError as e:
                    raise RouteParsingError(f"invalid route_length value: {element.elements[1].value}") from e

        elif keyword.value == "available_sms":
            sms = []
            for mol_expr in element.elements[1:]:
                if (
                    isinstance(mol_expr, SExprList)
                    and len(mol_expr.elements) >= 2
                    and isinstance(mol_expr.elements[0], Atom)
                    and mol_expr.elements[0].value == "mol"
                ):
                    sms.append(_extract_smiles(mol_expr.elements[1:]))
            spec_dict["available_sms"] = sms

        elif keyword.value in ("reaction", "leaf"):
            route_tree = element

    if "target" not in spec_dict:
        raise RouteParsingError("missing required 'target' in generation")

    if route_tree is None:
        raise RouteParsingError("missing route structure in generation")

    route_length = spec_dict.get("route_length")
    assert route_length is None or isinstance(route_length, int)
    available_sms = spec_dict.get("available_sms")
    assert available_sms is None or isinstance(available_sms, list)

    spec = SynthesisSpec(
        target=str(spec_dict["target"]),
        tokenizer=tokenizer,
        route_length=route_length,
        available_sms=available_sms,
    )
    route = RouteNode.from_s_expr_tree(route_tree)

    is_valid, errors = spec.validate_route(route)

    return SynthesisResult(spec=spec, route=route, is_valid=is_valid, validation_errors=errors)


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config
    from directmultistep.data.tokenizer import SExpressionTokenizer

    tokenizer = SExpressionTokenizer(load_vocab_config("v1_dms"))

    route = RouteNode(
        smiles="CCO",
        children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
    )

    spec = infer_spec_from_route(route, tokenizer=tokenizer)
    print(f"Spec: {spec}")
    print()

    training_seq = build_training_sequence(route, spec)
    print(f"Training sequence:\n{training_seq}")
    print()

    prompt = spec.to_inference_prompt()
    print(f"Inference prompt:\n{prompt}")
    print()

    generation = f"{tokenizer.sos_token} (target CCO) (available_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) {tokenizer.eos_token}"
    result = parse_synthesis_generation(generation, tokenizer=tokenizer)
    print("Parsed result:")
    print(f"  Spec: {result.spec}")
    print(f"  Route: {result.route}")
    print(f"  Valid: {result.is_valid}")
    print(f"  Errors: {result.validation_errors}")
