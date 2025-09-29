"""
internal data representation for a synthesis route.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from directmultistep.exceptions import RouteParsingError
from directmultistep.types import LegacyRouteDict, RouteDict


@dataclass(frozen=True)
class RouteNode:
    """Immutable, recursive data structure for a synthesis route node."""

    smiles: str
    children: tuple[RouteNode, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: RouteDict | dict[str, Any]) -> RouteNode:
        """Construct RouteNode from dictionary with "smiles" and "children" keys."""
        try:
            return cls(
                smiles=data["smiles"],
                children=tuple(cls.from_dict(child) for child in data.get("children", [])),
            )
        except (KeyError, TypeError) as e:
            raise RouteParsingError(f"failed to parse route dictionary: {data}") from e

    @property
    def starting_materials(self) -> list[str]:
        """Return a list of SMILES for the starting materials (leaf nodes) in the route."""
        if not self.children:
            return [self.smiles]
        materials = []
        for child in self.children:
            materials.extend(child.starting_materials)
        return materials

    @property
    def route_length(self) -> int:
        """Return the length of the synthesis route (depth of the tree)."""
        if not self.children:
            return 0
        return 1 + max(child.route_length for child in self.children)

    def to_str_dict(self) -> str:
        """Return a string representation of the route as a dictionary."""
        return str(self._to_route_dict()).replace(" ", "")

    def _to_route_dict(self) -> LegacyRouteDict:
        """Return a legacy dictionary representation of the route."""
        res: LegacyRouteDict = {"smiles": self.smiles}
        if self.children:
            res["children"] = [child._to_route_dict() for child in self.children]
        return res

    def to_s_expr(self) -> str:
        """Return the S-expression representation of the route."""
        if not self.children:
            return f"(leaf (mol {self.smiles}))"
        children_str = " ".join(child.to_s_expr() for child in self.children)
        return f"(reaction (mol {self.smiles}) (children {children_str}))"

    @classmethod
    def from_s_expr(cls, s_expr: str) -> RouteNode:
        """
        Parse a RouteNode from an S-expression string.

        Handles both canonical format and tokenized format with spaces between chars.
        Uses recursive descent parsing with index tracking.
        """
        tokens = cls._tokenize_s_expr(s_expr)
        if not tokens:
            raise RouteParsingError("empty S-expression")

        node, idx = cls._parse_node(tokens, 0)
        if idx < len(tokens):
            raise RouteParsingError(f"unexpected tokens after complete S-expression: {tokens[idx:]}")
        return node

    @classmethod
    def _tokenize_s_expr(cls, s_expr: str) -> list[str]:
        """Tokenize S-expression into list of tokens."""
        processed = s_expr.replace("(", " ( ").replace(")", " ) ")
        return [token for token in processed.split() if token]

    @classmethod
    def _parse_node(cls, tokens: list[str], idx: int) -> tuple[RouteNode, int]:
        """
        Parse a node from tokens starting at index idx.
        Returns (node, next_index).
        """
        idx = cls._expect_token(tokens, idx, "(")

        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression")

        node_type = tokens[idx]
        idx += 1

        if node_type == "leaf":
            return cls._parse_leaf(tokens, idx)
        elif node_type == "reaction":
            return cls._parse_reaction(tokens, idx)
        else:
            raise RouteParsingError(f"unknown node type: {node_type}")

    @classmethod
    def _parse_leaf(cls, tokens: list[str], idx: int) -> tuple[RouteNode, int]:
        """Parse a leaf node."""
        smiles, idx = cls._parse_molecule(tokens, idx)
        idx = cls._expect_token(tokens, idx, ")")
        return cls(smiles=smiles, children=()), idx

    @classmethod
    def _parse_reaction(cls, tokens: list[str], idx: int) -> tuple[RouteNode, int]:
        """Parse a reaction node."""
        smiles, idx = cls._parse_molecule(tokens, idx)
        children, idx = cls._parse_children(tokens, idx)
        idx = cls._expect_token(tokens, idx, ")")
        return cls(smiles=smiles, children=tuple(children)), idx

    @classmethod
    def _parse_molecule(cls, tokens: list[str], idx: int) -> tuple[str, int]:
        """Parse (mol SMILES) and return SMILES string."""
        # Check for opening paren
        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression, expected '(' for molecule")
        if tokens[idx] != "(":
            # Better error message when mol keyword is missing
            raise RouteParsingError(f"expected 'mol' keyword in molecule expression, got: {tokens[idx]}")
        idx += 1

        # Check for 'mol' keyword
        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression, expected 'mol' keyword")
        if tokens[idx] != "mol":
            raise RouteParsingError(f"expected 'mol' keyword, got: {tokens[idx]}")
        idx += 1

        # Collect SMILES tokens with parenthesis balancing
        smiles_tokens = []
        paren_depth = 0

        while idx < len(tokens):
            token = tokens[idx]

            # Check for end of molecule expression
            if token == ")" and paren_depth == 0:
                break

            # Track parentheses in SMILES
            if token == "(":
                paren_depth += 1
            elif token == ")":
                paren_depth -= 1

            smiles_tokens.append(token)
            idx += 1

        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression in molecule")

        # Join tokens to form SMILES (handles both canonical and tokenized)
        smiles = "".join(smiles_tokens)
        idx = cls._expect_token(tokens, idx, ")")
        return smiles, idx

    @classmethod
    def _parse_children(cls, tokens: list[str], idx: int) -> tuple[list[RouteNode], int]:
        """Parse (children node1 node2 ...) and return list of child nodes."""
        # Check for opening paren
        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression, expected '(' for children")
        if tokens[idx] != "(":
            raise RouteParsingError("expected 'children' keyword, got end of reaction")
        idx += 1

        # Check for 'children' keyword
        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression, expected 'children' keyword")
        if tokens[idx] != "children":
            raise RouteParsingError(f"expected 'children' keyword, got: {tokens[idx]}")
        idx += 1

        children = []
        while idx < len(tokens) and tokens[idx] != ")":
            if tokens[idx] == "(":
                child, idx = cls._parse_node(tokens, idx)
                children.append(child)
            else:
                raise RouteParsingError(f"expected '(' or ')' in children, got: {tokens[idx]}")

        if idx >= len(tokens):
            raise RouteParsingError("unexpected end of S-expression in children")

        idx = cls._expect_token(tokens, idx, ")")
        return children, idx

    @classmethod
    def _expect_token(cls, tokens: list[str], idx: int, expected: str) -> int:
        """Check that token at idx matches expected, return idx+1."""
        if idx >= len(tokens):
            raise RouteParsingError(f"unexpected end of S-expression, expected '{expected}'")
        if tokens[idx] != expected:
            if expected == "mol":
                raise RouteParsingError(f"expected 'mol' keyword, got: {tokens[idx]}")
            elif expected == "children":
                raise RouteParsingError(f"expected 'children' keyword, got: {tokens[idx]}")
            else:
                raise RouteParsingError(f"expected '{expected}', got: {tokens[idx]}")
        return idx + 1


if __name__ == "__main__":
    # Example usage
    route_dict = {
        "smiles": "CCO",
        "children": [
            {"smiles": "CC", "children": []},
            {"smiles": "CO", "children": []},
        ],
    }
    route = RouteNode.from_dict(route_dict)
    print(route.to_str_dict())

    print(RouteNode.from_s_expr("( leaf ( mol C = O ) )"))
