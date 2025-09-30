"""
generic s-expression parser for syntax-level parsing.

this module provides a pure syntactic parser that converts s-expression strings
into a generic abstract syntax tree (AST). it has no domain knowledge about
routes, molecules, or reactions.
"""

from __future__ import annotations

from dataclasses import dataclass

from directmultistep.exceptions import RouteParsingError


@dataclass(frozen=True)
class SExpr:
    """base class for s-expression AST nodes."""

    pass


@dataclass(frozen=True)
class Atom(SExpr):
    """atomic s-expression (leaf node in the AST)."""

    value: str


@dataclass(frozen=True)
class List(SExpr):
    """list s-expression (internal node with children)."""

    elements: tuple[SExpr, ...]


def parse(s: str) -> SExpr:
    """
    parse an s-expression string into a generic AST.

    handles both canonical format and tokenized format with spaces between chars.

    args:
        s: s-expression string like "(foo (bar baz))"

    returns:
        SExpr tree (either Atom or List)

    raises:
        RouteParsingError: if the s-expression is malformed
    """
    tokens = _tokenize(s)
    if not tokens:
        raise RouteParsingError("empty S-expression")

    expr, idx = _parse_expr(tokens, 0)
    if idx < len(tokens):
        raise RouteParsingError(f"unexpected tokens after complete S-expression: {tokens[idx:]}")
    return expr


def _tokenize(s: str) -> list[str]:
    """
    tokenize s-expression string into list of tokens.

    parentheses are separated, other tokens are split by whitespace.
    """
    processed = s.replace("(", " ( ").replace(")", " ) ")
    return [token for token in processed.split() if token]


def _parse_expr(tokens: list[str], idx: int) -> tuple[SExpr, int]:
    """
    parse a single s-expression starting at index idx.

    returns:
        (parsed expression, next index to continue parsing)
    """
    if idx >= len(tokens):
        raise RouteParsingError("unexpected end of S-expression")

    if tokens[idx] == "(":
        return _parse_list(tokens, idx)
    elif tokens[idx] == ")":
        raise RouteParsingError(f"unexpected closing parenthesis at position {idx}")
    else:
        return Atom(tokens[idx]), idx + 1


def _parse_list(tokens: list[str], idx: int) -> tuple[List, int]:
    """
    parse a list s-expression starting at index idx.

    assumes tokens[idx] is '('.
    """
    if idx >= len(tokens) or tokens[idx] != "(":
        raise RouteParsingError(f"expected '(' at position {idx}")

    idx += 1
    elements = []

    while idx < len(tokens) and tokens[idx] != ")":
        element, idx = _parse_expr(tokens, idx)
        elements.append(element)

    if idx >= len(tokens):
        raise RouteParsingError("unexpected end of S-expression, unclosed '('")

    idx += 1
    return List(tuple(elements)), idx


if __name__ == "__main__":
    test_cases = [
        "(leaf (mol C=O))",
        "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        "(foo bar baz)",
        "(a (b c) (d (e f)))",
    ]

    for test in test_cases:
        print(f"Input: {test}")
        result = parse(test)
        print(f"Result: {result}\n")
