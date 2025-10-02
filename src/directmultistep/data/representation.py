"""
internal data representation for a synthesis route.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.sexpr import Atom, List, SExpr
from directmultistep.data.sexpr import parse as parse_sexpr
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

    @classmethod
    def from_paroutes_dict(cls, data: dict[str, Any]) -> RouteNode:
        """
        Construct RouteNode from paroutes format dictionary.

        Paroutes format has explicit "type": "reaction" and "type": "mol" nodes.
        The reaction nodes are redundant tree search artifacts - we flatten them out.

        Structure: mol → reaction → [mol children] becomes RouteNode(mol_smiles, children=[...])
        """
        if not isinstance(data, dict):
            raise RouteParsingError(f"expected dict for paroutes data, got: {type(data).__name__}")

        node_type = data.get("type")
        if node_type == "mol":
            smiles = data.get("smiles", "")
            if not smiles:
                raise RouteParsingError("molecule node missing SMILES")

            children_data = data.get("children", [])

            # If no children, this is a leaf node
            if not children_data:
                return cls(smiles=smiles, children=())

            # If there are children, they should be reaction nodes (which we flatten)
            # Extract the actual reactants from within the reaction nodes
            children = []
            for child_data in children_data:
                if child_data.get("type") == "reaction":
                    # Flatten: skip the reaction node and process its children directly
                    reaction_children = child_data.get("children", [])
                    for reactant_data in reaction_children:
                        child_node = cls.from_paroutes_dict(reactant_data)
                        children.append(child_node)
                else:
                    # Shouldn't happen in valid paroutes format, but handle it
                    child_node = cls.from_paroutes_dict(child_data)
                    children.append(child_node)

            return cls(smiles=smiles, children=tuple(children))
        elif node_type == "reaction":
            # Reaction nodes should only be encountered as children of mol nodes
            # and should be flattened there. If we encounter one at top level, error.
            raise RouteParsingError("reaction node at unexpected position (should be child of mol node)")
        else:
            raise RouteParsingError(f"unknown paroutes node type: {node_type}")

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

    def get_deepest_leaf(self) -> str:
        """Return SMILES of one of the deepest leaf nodes (starting materials)."""
        if not self.children:
            return self.smiles

        # Find the maximum depth among children
        max_depth = max(child.route_length for child in self.children)
        # Get all children at maximum depth
        deepest_children = [child for child in self.children if child.route_length == max_depth]

        # Return SMILES of the first deepest child (could be randomized if needed)
        return deepest_children[0].get_deepest_leaf()

    def canonicalize(self) -> RouteNode:
        """Return a new RouteNode with all SMILES canonicalized."""
        canonical_smiles = canonicalize_smiles(self.smiles) if self.smiles else ""
        canonical_children = tuple(child.canonicalize() for child in self.children)
        return RouteNode(smiles=canonical_smiles, children=canonical_children)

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

        Delegates syntax parsing to sexpr module, then interprets the tree.
        """
        tree = parse_sexpr(s_expr)
        return cls.from_s_expr_tree(tree)

    @classmethod
    def from_s_expr_tree(cls, tree: SExpr) -> RouteNode:
        """
        Construct a RouteNode from a pre-parsed S-expression tree.

        This method interprets the semantic meaning of the tree structure.
        """
        if not isinstance(tree, List):
            raise RouteParsingError(f"expected List for node, got: {type(tree).__name__}")

        if len(tree.elements) == 0:
            raise RouteParsingError("empty node list")

        node_type = tree.elements[0]
        if not isinstance(node_type, Atom):
            raise RouteParsingError(f"expected Atom for node type, got: {type(node_type).__name__}")

        if node_type.value == "leaf":
            return cls._parse_leaf_tree(tree)
        elif node_type.value == "reaction":
            return cls._parse_reaction_tree(tree)
        else:
            raise RouteParsingError(f"unknown node type: {node_type.value}")

    @classmethod
    def _parse_leaf_tree(cls, tree: List) -> RouteNode:
        """Parse a leaf node from S-expression tree: (leaf (mol SMILES))"""
        if len(tree.elements) != 2:
            raise RouteParsingError(f"leaf node must have exactly 2 elements, got {len(tree.elements)}")

        smiles = cls._parse_molecule_tree(tree.elements[1])
        return cls(smiles=smiles, children=())

    @classmethod
    def _parse_reaction_tree(cls, tree: List) -> RouteNode:
        """Parse a reaction node from S-expression tree: (reaction (mol SMILES) (children ...))"""
        if len(tree.elements) != 3:
            raise RouteParsingError(f"reaction node must have exactly 3 elements, got {len(tree.elements)}")

        smiles = cls._parse_molecule_tree(tree.elements[1])
        children = cls._parse_children_tree(tree.elements[2])
        return cls(smiles=smiles, children=tuple(children))

    @classmethod
    def _parse_molecule_tree(cls, tree: SExpr) -> str:
        """Parse a molecule from S-expression tree: (mol SMILES)"""
        if not isinstance(tree, List):
            raise RouteParsingError("expected (mol ...) list for molecule, expected 'mol' keyword")

        if len(tree.elements) < 2:
            raise RouteParsingError("expected 'mol' keyword")

        keyword = tree.elements[0]
        if not isinstance(keyword, Atom) or keyword.value != "mol":
            raise RouteParsingError(f"expected 'mol' keyword, got: {keyword}")

        smiles_parts = []
        for element in tree.elements[1:]:
            smiles_parts.append(cls._flatten_to_smiles(element))

        return "".join(smiles_parts)

    @classmethod
    def _flatten_to_smiles(cls, tree: SExpr) -> str:
        """
        Flatten an SExpr tree to SMILES string.

        SMILES strings contain parentheses, which the generic parser treats as lists.
        This reconstructs the original SMILES by flattening the tree.
        """
        if isinstance(tree, Atom):
            return tree.value
        elif isinstance(tree, List):
            return "(" + "".join(cls._flatten_to_smiles(e) for e in tree.elements) + ")"
        else:
            raise RouteParsingError(f"unexpected SExpr type: {type(tree).__name__}")  # pragma: no cover (unreachable)

    @classmethod
    def _parse_children_tree(cls, tree: SExpr) -> list[RouteNode]:
        """Parse children from S-expression tree: (children node1 node2 ...)"""
        if not isinstance(tree, List):
            raise RouteParsingError(f"expected List for children, got: {type(tree).__name__}")

        if len(tree.elements) == 0:
            raise RouteParsingError("children list cannot be empty")

        keyword = tree.elements[0]
        if not isinstance(keyword, Atom) or keyword.value != "children":
            raise RouteParsingError(f"expected 'children' keyword, got: {keyword}")

        children = []
        for child_tree in tree.elements[1:]:
            children.append(cls.from_s_expr_tree(child_tree))

        return children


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
