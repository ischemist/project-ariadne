"""
sequence construction and parsing for synthesis route generation.

this module handles the conversion between RouteNode objects and the string
sequences used for training and inference with language models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import cast

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.representation import RouteNode
from directmultistep.data.sexpr import Atom, SExpr
from directmultistep.data.sexpr import List as SExprList
from directmultistep.data.sexpr import parse as parse_sexpr
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import SmilesStr


class SmStrategy(StrEnum):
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
        """generates a descriptive key, e.g., 'query-depth-leaves-deepest'."""
        parts = ["query"]
        if self.use_length:
            parts.append("depth")
        if self.sm_strategy != SmStrategy.NONE:
            parts.append(f"leaves-{self.sm_strategy.value}")
        return "-".join(parts)


class PromptMode(StrEnum):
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


class RouteComplexityBucket(StrEnum):
    """coarse complexity labels used by the v2.1 prompt spec."""

    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


@dataclass(frozen=True)
class SynthesisSpec:
    """
    specification for a retrosynthesis problem.

    defines the constraints and requirements for generating a synthesis route.
    uses the rooted `task/spec/route` s-expression format.
    """

    query: SmilesStr
    route_depth: int | None = None
    required_leaves: list[SmilesStr] | None = None
    stock: str | None = None
    route_steps: int | None = None
    depth_class: RouteComplexityBucket | None = None
    steps_class: RouteComplexityBucket | None = None

    @classmethod
    def from_str(
        cls,
        *,
        query: str,
        route_depth: int | None = None,
        required_leaves: list[str] | None = None,
        stock: str | None = None,
        route_steps: int | None = None,
        depth_class: RouteComplexityBucket | str | None = None,
        steps_class: RouteComplexityBucket | str | None = None,
    ) -> SynthesisSpec:
        """
        create a SynthesisSpec from raw string inputs, with validation.
        """
        canon_query = canonicalize_smiles(query)

        canon_required_leaves: list[SmilesStr] | None = None
        if required_leaves:
            canon_required_leaves = [canonicalize_smiles(sm) for sm in required_leaves]
        return cls(
            query=canon_query,
            route_depth=route_depth,
            required_leaves=canon_required_leaves,
            stock=stock,
            route_steps=route_steps,
            depth_class=cls._normalize_bucket(depth_class, field_name="depth_class"),
            steps_class=cls._normalize_bucket(steps_class, field_name="steps_class"),
        )

    @classmethod
    def _from_canon_str(
        cls,
        *,
        query: SmilesStr,
        route_depth: int | None = None,
        required_leaves: list[SmilesStr] | None = None,
        stock: str | None = None,
        route_steps: int | None = None,
        depth_class: RouteComplexityBucket | str | None = None,
        steps_class: RouteComplexityBucket | str | None = None,
    ) -> SynthesisSpec:
        """
        create a SynthesisSpec from canonical string inputs. An internal method for performance when constructing
        spec from canonicalized routes
        """
        return cls(
            query=query,
            route_depth=route_depth,
            required_leaves=required_leaves,
            stock=stock,
            route_steps=route_steps,
            depth_class=cls._normalize_bucket(depth_class, field_name="depth_class"),
            steps_class=cls._normalize_bucket(steps_class, field_name="steps_class"),
        )

    @classmethod
    def _normalize_bucket(
        cls,
        bucket: RouteComplexityBucket | str | None,
        *,
        field_name: str,
    ) -> RouteComplexityBucket | None:
        if bucket is None:
            return None
        if isinstance(bucket, RouteComplexityBucket):
            return bucket
        try:
            return RouteComplexityBucket(bucket)
        except ValueError as e:
            raise RouteParsingError(f"invalid {field_name}: {bucket}") from e

    def _build_spec_fields(self) -> list[str]:
        """build canonical `spec` children."""
        parts = [f"(query (mol {self.query}))"]
        if self.stock is not None:
            parts.append(f"(stock {self.stock})")
        if self.route_depth is not None:
            parts.append(f"(route_depth {self.route_depth})")
        if self.route_steps is not None:
            parts.append(f"(route_steps {self.route_steps})")
        if self.depth_class is not None:
            parts.append(f"(depth_class {self.depth_class.value})")
        if self.steps_class is not None:
            parts.append(f"(steps_class {self.steps_class.value})")
        if self.required_leaves:
            leaves_str = " ".join(f"(mol {smiles})" for smiles in self.required_leaves)
            parts.append(f"(required_leaves {leaves_str})")
        return parts

    def _build_spec_expr(self) -> str:
        """build the canonical `spec` wrapper."""
        spec_fields = " ".join(self._build_spec_fields())
        return f"(spec {spec_fields})"

    def to_training_prefix(self) -> str:
        """
        build the canonical task prefix for training files.

        this returns a rooted task containing only the prompt-side `spec`.
        """
        return f"{SExpressionTokenizer.sos_token} (task {self._build_spec_expr()})"

    def to_generation_prompt(self, cot_step: str | None = None) -> str:
        """
        build inference prompt for this synthesis problem.

        creates a partial sequence that the model will complete:
        <sos> (task (spec ...) (route (reaction (mol T) (children

        if cot_step is provided, it creates a "chain of thought" prompt that
        prompts the model for that piece of metadata first.

        args:
            cot_step: the name of the s-expression field to prompt for,
                      e.g., "route_depth" or "required_leaves".
                      if none, creates the standard generation prompt.


        the model is expected to complete the children and close all parentheses.
        """
        if cot_step is None:
            return (
                f"{SExpressionTokenizer.sos_token} "
                f"(task {self._build_spec_expr()} (route (reaction (mol {self.query}) (children "
            )

        parts = [SExpressionTokenizer.sos_token, "(task", "(spec", *self._build_spec_fields(), f"({cot_step}"]
        return " ".join(parts)

    def to_prompt_prefix(self) -> str:
        """
        build a rooted prompt specification without the SOS token.
        """
        return f"(task {self._build_spec_expr()})"

    def validate_route(self, route: RouteNode) -> tuple[bool, list[str]]:
        """
        validate that a route satisfies this specification.

        checks:
        - query molecule matches route root
        - route depth matches spec (if specified)
        - route step count matches spec (if specified)
        - bucket labels match default bucketization (if specified)
        - all required leaves appear as leaf nodes (if specified)

        returns:
            (is_valid, list_of_error_messages)
        """
        errors = []

        if route.smiles != self.query:
            errors.append(f"route root '{route.smiles}' != spec query '{self.query}'")

        if self.route_depth is not None and route.route_depth != self.route_depth:
            errors.append(f"route depth {route.route_depth} != spec depth {self.route_depth}")

        if self.route_steps is not None and route.route_steps != self.route_steps:
            errors.append(f"route steps {route.route_steps} != spec steps {self.route_steps}")

        if self.depth_class is not None and _bucketize_complexity(route.route_depth) != self.depth_class:
            errors.append(
                f"route depth class {_bucketize_complexity(route.route_depth).value} != spec depth class {self.depth_class.value}"
            )

        if self.steps_class is not None and _bucketize_complexity(route.route_steps) != self.steps_class:
            errors.append(
                f"route steps class {_bucketize_complexity(route.route_steps).value} != spec steps class {self.steps_class.value}"
            )

        if self.required_leaves is not None:
            route_sms = set(route.starting_materials)
            required = set(self.required_leaves)
            missing_sms = required - route_sms
            if missing_sms:
                errors.append(f"route missing required leaves: {missing_sms}")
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
    <sos> (task (spec ...) (route ...)) <eos>

    args:
        route: the synthesis route to encode
        spec: the problem specification

    returns:
        complete training sequence string
    """
    task_expr = f"(task {spec._build_spec_expr()} (route {route.to_s_expr()}))"
    return f"{SExpressionTokenizer.sos_token} {task_expr} {SExpressionTokenizer.eos_token}"


def infer_spec_from_route(route: RouteNode) -> SynthesisSpec:
    """
    create a SynthesisSpec from a RouteNode by extracting metadata.

    useful for creating training data when specs aren't explicitly provided.
    extracts the query, route depth, and required leaves from the route.

    args:
        route: the synthesis route to analyze

    returns:
        specification with metadata extracted from route
    """
    return SynthesisSpec._from_canon_str(
        query=route.smiles,
        route_depth=route.route_depth,
        required_leaves=route.starting_materials,
    )


def _bucketize_complexity(value: int) -> RouteComplexityBucket:
    """bucketize an integer route complexity using the default v2.1 policy."""
    if value <= 3:
        return RouteComplexityBucket.SHORT
    if value <= 6:
        return RouteComplexityBucket.MEDIUM
    return RouteComplexityBucket.LONG


@lru_cache(maxsize=131072)
def _canonicalize_smiles_cached(smiles: str) -> SmilesStr:
    return canonicalize_smiles(smiles)


def _strip_special_tokens(content: str) -> str:
    content = content.strip()
    if content.startswith(SExpressionTokenizer.sos_token):
        content = content[len(SExpressionTokenizer.sos_token) :].strip()
    if content.endswith(SExpressionTokenizer.eos_token):
        content = content[: -len(SExpressionTokenizer.eos_token)].strip()
    return content


def _extract_smiles(elements: Sequence[SExpr]) -> str:
    """extract smiles string from list of atoms and lists."""
    smiles_parts = []
    for atom in elements:
        if isinstance(atom, Atom):
            smiles_parts.append(atom.value)
        elif isinstance(atom, SExprList):  # pragma: no cover (unreachable)
            smiles_parts.append(RouteNode._flatten_to_smiles(atom))
    return "".join(smiles_parts)


def _get_keyword(expr: SExpr) -> str | None:
    """extract the leading keyword from a list expression."""
    if not isinstance(expr, SExprList) or not expr.elements:
        return None
    first_element = expr.elements[0]
    if not isinstance(first_element, Atom):
        return None
    return first_element.value


def _find_child_by_keyword(tree: SExprList, keyword: str) -> SExprList | None:
    """find a direct child list that starts with the requested keyword."""
    for child in tree.elements[1:]:
        if isinstance(child, SExprList) and _get_keyword(child) == keyword:
            return child
    return None


def _extract_named_wrapper(content: str, name: str, *, start_pos: int = 0) -> tuple[str, int]:
    marker = f"({name}"
    start = content.find(marker, start_pos)
    if start == -1:
        raise RouteParsingError(f"missing {name} structure in generation")

    depth = 0
    for idx in range(start, len(content)):
        char = content[idx]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return content[start : idx + 1], idx + 1

    raise RouteParsingError(f"unclosed {name} structure in generation")


def _extract_task_spec_and_route(content: str) -> tuple[str, str]:
    if not content.startswith("(task "):
        raise RouteParsingError("expected rooted `task` expression")

    spec_start = content.find("(spec ", len("(task "))
    if spec_start == -1:
        raise RouteParsingError("task missing `spec` wrapper")

    depth = 0
    idx = spec_start
    while idx < len(content):
        char = content[idx]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                spec_expr = content[spec_start : idx + 1]
                break
        idx += 1
    else:
        raise RouteParsingError("unclosed spec structure in generation")

    route_start = content.rfind("(route ")
    if route_start == -1:
        raise RouteParsingError("missing route structure in generation")
    if not content.endswith(")"):
        raise RouteParsingError("expected task closing parenthesis")

    route_expr = content[route_start:-1].strip()
    return spec_expr, route_expr


def _parse_identifier_field(field_tree: SExprList, *, field_name: str) -> str:
    """parse an opaque identifier field such as `(stock buyables)`."""
    if len(field_tree.elements) < 2 or not isinstance(field_tree.elements[1], Atom):
        raise RouteParsingError(f"invalid {field_name}: expected opaque identifier")
    return field_tree.elements[1].value


def _parse_integer_field(field_tree: SExprList, *, field_name: str) -> int:
    """parse an integer-valued prompt field."""
    if len(field_tree.elements) < 2 or not isinstance(field_tree.elements[1], Atom):
        raise RouteParsingError(f"invalid {field_name}: expected integer")
    try:
        return int(field_tree.elements[1].value)
    except ValueError as e:
        raise RouteParsingError(f"invalid {field_name}: {field_tree.elements[1].value}") from e


def _parse_query_field(field_tree: SExprList) -> str:
    """parse the canonical `(query (mol ...))` field."""
    if len(field_tree.elements) < 2 or not isinstance(field_tree.elements[1], SExprList):
        raise RouteParsingError("invalid query: expected `(query (mol ...))`")

    object_tree = field_tree.elements[1]
    object_keyword = _get_keyword(object_tree)
    if object_keyword != "mol":
        raise RouteParsingError(f"unsupported query object type: {object_keyword}")
    return _canonicalize_smiles_cached(_extract_smiles(object_tree.elements[1:]))


def _parse_required_leaves_field(field_tree: SExprList) -> list[SmilesStr]:
    """parse canonical required leaf payloads."""
    required_leaves: list[SmilesStr] = []
    for child in field_tree.elements[1:]:
        if not isinstance(child, SExprList):
            continue

        child_keyword = _get_keyword(child)
        if child_keyword == "mol":
            required_leaves.append(_canonicalize_smiles_cached(_extract_smiles(child.elements[1:])))

    return required_leaves


def _parse_spec_field(field_tree: SExprList, spec_dict: dict[str, object]) -> None:
    """parse one prompt-side field into the normalized spec dictionary."""
    keyword = _get_keyword(field_tree)
    if keyword is None:
        return

    if keyword == "query":
        spec_dict["query"] = _parse_query_field(field_tree)
    elif keyword == "route_depth":
        spec_dict["route_depth"] = _parse_integer_field(field_tree, field_name=keyword)
    elif keyword == "route_steps":
        spec_dict["route_steps"] = _parse_integer_field(field_tree, field_name=keyword)
    elif keyword == "stock":
        spec_dict["stock"] = _parse_identifier_field(field_tree, field_name=keyword)
    elif keyword == "depth_class":
        spec_dict["depth_class"] = _parse_identifier_field(field_tree, field_name=keyword)
    elif keyword == "steps_class":
        spec_dict["steps_class"] = _parse_identifier_field(field_tree, field_name=keyword)
    elif keyword == "required_leaves":
        spec_dict["required_leaves"] = _parse_required_leaves_field(field_tree)


def _parse_spec_tree(tree: SExprList) -> dict[str, object]:
    """parse a canonical `(spec ...)` tree into normalized spec fields."""
    if _get_keyword(tree) != "spec":
        raise RouteParsingError("expected `spec` wrapper")

    spec_dict: dict[str, object] = {}
    for child in tree.elements[1:]:
        if isinstance(child, SExprList):
            _parse_spec_field(child, spec_dict)
    return spec_dict


def _parse_route_wrapper(tree: SExprList) -> SExpr:
    """extract the route node from a canonical `(route node)` wrapper."""
    if _get_keyword(tree) != "route":
        raise RouteParsingError("expected `route` wrapper")
    if len(tree.elements) < 2 or not isinstance(tree.elements[1], SExprList):
        raise RouteParsingError("route wrapper missing route node")
    return tree.elements[1]


@lru_cache(maxsize=65536)
def _parse_spec_expr_cached(spec_expr: str) -> SynthesisSpec:
    spec_tree = parse_sexpr(spec_expr)
    if not isinstance(spec_tree, SExprList):  # pragma: no cover
        raise RouteParsingError("expected `spec` list")
    return _spec_from_dict(_parse_spec_tree(spec_tree))


@lru_cache(maxsize=32768)
def _parse_route_expr_cached(route_expr: str) -> RouteNode:
    route_tree = parse_sexpr(route_expr)
    if not isinstance(route_tree, SExprList):  # pragma: no cover
        raise RouteParsingError("expected `route` list")
    return RouteNode.from_s_expr_tree(_parse_route_wrapper(route_tree))


def _parse_generation_fast_path(content: str) -> tuple[SynthesisSpec, RouteNode]:
    spec_expr, route_expr = _extract_task_spec_and_route(content)
    return _parse_spec_expr_cached(spec_expr), _parse_route_expr_cached(route_expr)


def _parse_task_tree(tree: SExprList) -> tuple[dict[str, object], SExpr | None]:
    """parse a canonical rooted task."""
    if _get_keyword(tree) != "task":
        raise RouteParsingError("expected `task` wrapper")

    spec_tree = _find_child_by_keyword(tree, "spec")
    if spec_tree is None:
        raise RouteParsingError("task missing `spec` wrapper")

    route_tree = _find_child_by_keyword(tree, "route")
    normalized_spec = _parse_spec_tree(spec_tree)
    normalized_route = _parse_route_wrapper(route_tree) if route_tree is not None else None
    return normalized_spec, normalized_route


def _parse_generation_components(content: str) -> tuple[dict[str, object], SExpr | None]:
    """parse generation content in canonical top-level form."""
    tree = parse_sexpr(content)

    if not isinstance(tree, SExprList):  # pragma: no cover
        raise RouteParsingError("expected list at root")

    root_keyword = _get_keyword(tree)
    if root_keyword == "task":
        return _parse_task_tree(tree)
    if root_keyword == "spec":
        return _parse_spec_tree(tree), None
    raise RouteParsingError("expected rooted `task` or `spec` expression")


def _spec_from_dict(spec_dict: dict[str, object]) -> SynthesisSpec:
    """construct a validated spec from normalized parsed fields."""
    if "query" not in spec_dict:
        raise RouteParsingError("missing required `query` in generation")

    route_depth = spec_dict.get("route_depth")
    required_leaves_raw = spec_dict.get("required_leaves")
    route_steps = spec_dict.get("route_steps")
    stock = spec_dict.get("stock")
    depth_class = spec_dict.get("depth_class")
    steps_class = spec_dict.get("steps_class")

    assert route_depth is None or isinstance(route_depth, int)
    if required_leaves_raw is not None:
        if not isinstance(required_leaves_raw, list) or not all(isinstance(item, str) for item in required_leaves_raw):
            raise RouteParsingError("invalid required_leaves: expected list of strings")
        required_leaves = cast(list[SmilesStr], required_leaves_raw)
    else:
        required_leaves = None
    assert route_steps is None or isinstance(route_steps, int)
    assert stock is None or isinstance(stock, str)
    assert depth_class is None or isinstance(depth_class, str)
    assert steps_class is None or isinstance(steps_class, str)

    return SynthesisSpec._from_canon_str(
        query=cast(SmilesStr, spec_dict["query"]),
        route_depth=route_depth,
        required_leaves=required_leaves,
        stock=stock,
        route_steps=route_steps,
        depth_class=depth_class,
        steps_class=steps_class,
    )


def parse_synthesis_generation(generation: str) -> SynthesisResult:
    """
    parse and validate model-generated synthesis route.

    handles full generation string including:
    - special tokens (<sos>, <eos>)
    - canonical rooted `task/spec/route`

    args:
        generation: complete model output string

    returns:
        SynthesisResult with parsed spec, route, and validation status

    raises:
        RouteParsingError: if generation is malformed
    """
    content = _strip_special_tokens(generation)

    try:
        spec, route = _parse_generation_fast_path(content)
    except RouteParsingError as fast_path_error:
        spec_dict, route_tree = _parse_generation_components(content)
        if route_tree is None:
            raise RouteParsingError("missing route structure in generation") from fast_path_error

        spec = _spec_from_dict(spec_dict)
        route = RouteNode.from_s_expr_tree(route_tree)

    is_valid, errors = spec.validate_route(route)

    return SynthesisResult(spec=spec, route=route, is_valid=is_valid, validation_errors=errors)


def parse_synthesis_spec(spec_str: str) -> SynthesisSpec:
    """
    parses a string containing only a synthesis specification s-expression
    into a SynthesisSpec object.

    args:
        spec_str: e.g., "(task (spec (query (mol CCO)) (route_depth 3)))"

    returns:
        a validated SynthesisSpec object.

    raises:
        RouteParsingError: if the spec is malformed.
    """
    content = _strip_special_tokens(spec_str)

    spec_dict, _ = _parse_generation_components(content)
    return _spec_from_dict(spec_dict)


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

    generation = (
        "<sos> "
        "(task (spec (query (mol CCO)) (required_leaves (mol CC) (mol O))) "
        "(route (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))))) "
        "<eos>"
    )
    result = parse_synthesis_generation(generation)
    print("Parsed result:")
    print(f"  Spec: {result.spec}")
    print(f"  Route: {result.route}")
    print(f"  Valid: {result.is_valid}")
    print(f"  Errors: {result.validation_errors}")
