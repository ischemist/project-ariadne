"""
sequence construction and parsing for synthesis route generation.

this module handles the conversion between RouteNode objects and the string
sequences used for training and inference with language models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.representation import RouteNode
from directmultistep.data.sexpr import Atom, SExpr
from directmultistep.data.sexpr import List as SExprList
from directmultistep.data.sexpr import parse as parse_sexpr
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import SmilesStr


class SmStrategy(str, Enum):
    """defines how starting materials are used in a prompt."""

    NONE = "none"  # no starting materials
    DEEPEST = "deepest"  # use only the single deepest leaf node
    EACH = "each"  # expand to N prompts, one for each starting material
    COMBINED = "combined"  # include all starting materials in a single prompt


@dataclass(frozen=True, slots=True)
class PromptVariation:
    """a compositional definition of a prompt's conditioning information."""

    use_length: bool = False
    sm_strategy: SmStrategy = SmStrategy.NONE

    @property
    def key(self) -> str:
        """generates a descriptive key, e.g., 'target-length-sm-deepest'."""
        parts = ["target"]
        if self.use_length:
            parts.append("length")
        if self.sm_strategy != SmStrategy.NONE:
            parts.append(f"sm-{self.sm_strategy.value}")
        return "-".join(parts)


class PromptMode(str, Enum):
    """defines the different prompt conditioning modes for evaluation."""

    T = "T"
    TL = "TL"
    TSd = "TSd"
    TLSd = "TLSd"
    TSe = "TSe"
    TLSe = "TLSe"
    TSc = "TSc"
    TLSc = "TLSc"

    @property
    def requires_length(self) -> bool:
        """true if the prompt mode includes route length."""
        return "L" in self.value

    @property
    def sm_strategy(self) -> SmStrategy:
        """determines the starting material strategy for this mode."""
        if "Sd" in self.value:
            return SmStrategy.DEEPEST
        if "Se" in self.value:
            return SmStrategy.EACH
        if "Sc" in self.value:
            return SmStrategy.COMBINED
        return SmStrategy.NONE


PROMPT_VARIATION_REGISTRY: dict[PromptMode, PromptVariation] = {
    # simple variations
    PromptMode.T: PromptVariation(),
    PromptMode.TL: PromptVariation(use_length=True),
    # variations using the 'deepest' SM
    PromptMode.TSd: PromptVariation(sm_strategy=SmStrategy.DEEPEST),
    PromptMode.TLSd: PromptVariation(use_length=True, sm_strategy=SmStrategy.DEEPEST),
    # variations expanding for 'each' SM
    PromptMode.TSe: PromptVariation(sm_strategy=SmStrategy.EACH),
    PromptMode.TLSe: PromptVariation(use_length=True, sm_strategy=SmStrategy.EACH),
    # variations using a 'combined' list of all SMs
    PromptMode.TSc: PromptVariation(sm_strategy=SmStrategy.COMBINED),
    PromptMode.TLSc: PromptVariation(use_length=True, sm_strategy=SmStrategy.COMBINED),
}


@dataclass(frozen=True)
class SynthesisSpec:
    """
    specification for a retrosynthesis problem.

    defines the constraints and requirements for generating a synthesis route.
    uses s-expression format with special tokens from SExpressionTokenizer.
    """

    target: SmilesStr
    route_length: int | None = None
    required_sms: list[SmilesStr] | None = None

    @classmethod
    def from_str(
        cls,
        target: str,
        route_length: int | None = None,
        required_sms: list[str] | None = None,
    ) -> SynthesisSpec:
        """
        create a SynthesisSpec from raw string inputs, with validation.
        """
        canon_target = canonicalize_smiles(target)

        canon_reqs: list[SmilesStr] | None = None
        if required_sms:
            canon_reqs = [canonicalize_smiles(sm) for sm in required_sms]
        return cls(
            target=canon_target,
            route_length=route_length,
            required_sms=canon_reqs,
        )

    @classmethod
    def _from_canon_str(
        cls, target: SmilesStr, route_length: int | None = None, required_sms: list[SmilesStr] | None = None
    ) -> SynthesisSpec:
        """
        create a SynthesisSpec from canonical string inputs. An internal method for performance when constructing
        spec from canonicalized routes
        """
        return cls(
            target=target,
            route_length=route_length,
            required_sms=required_sms,
        )

    def _build_prefix(self, *, include_sos: bool = True) -> str:
        """build common metadata prefix.

        args:
            include_sos: if true, prepend the <sos> token to the prefix.
        """
        parts = []
        if include_sos:
            parts.append(SExpressionTokenizer.sos_token)
        parts.append(f"(target {self.target})")
        if self.route_length is not None:
            parts.append(f"(route_length {self.route_length})")
        if self.required_sms:
            sms_str = " ".join(f"(leaf {sm})" for sm in self.required_sms)
            parts.append(f"(required_sms {sms_str})")
        return " ".join(parts)

    def to_generation_prompt(self, cot_step: str | None = None) -> str:
        """
        build inference prompt for this synthesis problem.

        creates a partial sequence that the model will complete:
        <sos> (target T) [(route_length N)] [(required_sms ...)] (reaction (mol T) (children

        if cot_step is provided, it creates a "chain of thought" prompt that
        prompts the model for that piece of metadata first.

        args:
            cot_step: the name of the s-expression field to prompt for,
                      e.g., "route_length" or "required_sms".
                      if none, creates the standard generation prompt.


        the model is expected to complete the children and close all parentheses.
        """
        prefix = self._build_prefix()
        if cot_step is None:
            # standard prompt: model completes the children
            return f"{prefix} (reaction (mol {self.target}) (children "
        else:
            # generalized cot prompt: model must first generate the named field
            return f"{prefix} ({cot_step} "

    def to_training_prefix(self) -> str:
        """
        build metadata prefix for training sequences.

        creates the specification portion without the route:
        <sos> (target T) [(route_length N)] [(required_sms ...)]

        this is combined with the route s-expression to create full training sequences.
        """
        return self._build_prefix()

    def to_prompt_prefix(self) -> str:
        """
        build metadata prefix for prompts without SOS token.

        creates the specification portion for inference prompts:
        (target T) [(route_length N)] [(required_sms ...)]

        useful for creating prompt files for evaluation without special tokens.
        """
        return self._build_prefix(include_sos=False)

    def validate_route(self, route: RouteNode) -> tuple[bool, list[str]]:
        """
        validate that a route satisfies this specification.

        checks:
        - target molecule matches route root
        - route length matches spec (if specified)
        - all required_sms appear as leaf nodes (if specified)

        returns:
            (is_valid, list_of_error_messages)
        """
        errors = []

        if route.smiles != self.target:
            errors.append(f"route target '{route.smiles}' != spec target '{self.target}'")

        if self.route_length is not None and route.route_length != self.route_length:
            errors.append(f"route length {route.route_length} != spec length {self.route_length}")

        if self.required_sms is not None:
            route_sms = set(route.starting_materials)
            required = set(self.required_sms)
            missing_sms = required - route_sms
            if missing_sms:
                errors.append(f"route missing required SMs: {missing_sms}")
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
    <sos> (target T) [(route_length N)] [(required_sms ...)] <route_sexpr> <eos>

    args:
        route: the synthesis route to encode
        spec: the problem specification

    returns:
        complete training sequence string
    """
    prefix = spec.to_training_prefix()
    route_sexpr = route.to_s_expr()
    return f"{prefix} {route_sexpr} {SExpressionTokenizer.eos_token}"


def infer_spec_from_route(route: RouteNode) -> SynthesisSpec:
    """
    create a SynthesisSpec from a RouteNode by extracting metadata.

    useful for creating training data when specs aren't explicitly provided.
    extracts target, route length, and starting materials from the route.

    args:
        route: the synthesis route to analyze

    returns:
        specification with metadata extracted from route
    """
    return SynthesisSpec(
        target=route.smiles,
        route_length=route.route_length,
        required_sms=route.starting_materials,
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


def parse_synthesis_generation(generation: str) -> SynthesisResult:
    """
    parse and validate model-generated synthesis route.

    handles full generation string including:
    - special tokens (<sos>, <eos>)
    - metadata tags (target, route_length, required_sms)
    - route structure

    args:
        generation: complete model output string

    returns:
        SynthesisResult with parsed spec, route, and validation status

    raises:
        RouteParsingError: if generation is malformed
    """
    content = generation.strip()
    if content.startswith(SExpressionTokenizer.sos_token):
        content = content[len(SExpressionTokenizer.sos_token) :].strip()
    if content.endswith(SExpressionTokenizer.eos_token):
        content = content[: -len(SExpressionTokenizer.eos_token)].strip()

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

        elif keyword.value == "required_sms":
            sms = []
            for mol_expr in element.elements[1:]:
                if (
                    isinstance(mol_expr, SExprList)
                    and len(mol_expr.elements) >= 2
                    and isinstance(mol_expr.elements[0], Atom)
                    # prior to 2.0.0-alpha.5 required_sms had (mol ), but (leaf ) is more semantically correct
                    # so checking for (mol ) is backward compatibility
                    and mol_expr.elements[0].value in {"mol", "leaf"}
                ):
                    sms.append(_extract_smiles(mol_expr.elements[1:]))
            spec_dict["required_sms"] = sms

        elif keyword.value in ("reaction", "leaf"):
            route_tree = element

    if "target" not in spec_dict:
        raise RouteParsingError("missing required 'target' in generation")

    if route_tree is None:
        raise RouteParsingError("missing route structure in generation")

    route_length = spec_dict.get("route_length")
    assert route_length is None or isinstance(route_length, int)
    required_sms = spec_dict.get("required_sms")
    assert required_sms is None or isinstance(required_sms, list)

    spec = SynthesisSpec.from_str(
        target=str(spec_dict["target"]),
        route_length=route_length,
        required_sms=required_sms,
    )
    route = RouteNode.from_s_expr_tree(route_tree)

    is_valid, errors = spec.validate_route(route)

    return SynthesisResult(spec=spec, route=route, is_valid=is_valid, validation_errors=errors)


def parse_synthesis_spec(spec_str: str) -> SynthesisSpec:
    """
    parses a string containing only a synthesis specification s-expression
    into a SynthesisSpec object.

    args:
        spec_str: e.g., "(target CCO) (route_length 3)"

    returns:
        a validated SynthesisSpec object.

    raises:
        RouteParsingError: if the spec is malformed.
    """
    # wrap in a root list to ensure it's a valid top-level s-expression
    tree = parse_sexpr(f"(root {spec_str})")

    if not isinstance(tree, SExprList):  # pragma: no cover
        raise RouteParsingError("expected list at root of spec")

    spec_dict: dict[str, str | int | list[str]] = {}
    for element in tree.elements[1:]:
        if not isinstance(element, SExprList) or len(element.elements) < 2:
            continue

        keyword_atom = element.elements[0]
        if not isinstance(keyword_atom, Atom):
            continue
        keyword = keyword_atom.value

        if keyword == "target":
            spec_dict["target"] = _extract_smiles(element.elements[1:])
        elif keyword == "route_length":
            if isinstance(element.elements[1], Atom):
                try:
                    spec_dict["route_length"] = int(element.elements[1].value)
                except ValueError as e:
                    raise RouteParsingError(f"invalid route_length: {element.elements[1].value}") from e
        elif keyword == "required_sms":
            sms = []
            for mol_expr in element.elements[1:]:
                if (
                    isinstance(mol_expr, SExprList)
                    and len(mol_expr.elements) >= 2
                    and isinstance(mol_expr.elements[0], Atom)
                    and mol_expr.elements[0].value in {"mol", "leaf"}
                ):
                    sms.append(_extract_smiles(mol_expr.elements[1:]))
            spec_dict["required_sms"] = sms

    if "target" not in spec_dict:
        raise RouteParsingError("missing required 'target' in spec string")

    return SynthesisSpec.from_str(
        target=str(spec_dict["target"]),
        route_length=spec_dict.get("route_length"),  # type: ignore
        required_sms=spec_dict.get("required_sms"),  # type: ignore
    )


if __name__ == "__main__":
    sexp = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    route = RouteNode.from_s_expr(sexp)

    spec = infer_spec_from_route(route)
    print(f"Spec: {spec}")
    print()

    training_seq = build_training_sequence(route, spec)
    print(f"Training sequence:\n{training_seq}")
    print()

    prompt = spec.to_generation_prompt()
    print(f"Inference prompt:\n{prompt}")
    print()

    generation = "<sos> (target CCO) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
    result = parse_synthesis_generation(generation)
    print("Parsed result:")
    print(f"  Spec: {result.spec}")
    print(f"  Route: {result.route}")
    print(f"  Valid: {result.is_valid}")
    print(f"  Errors: {result.validation_errors}")
