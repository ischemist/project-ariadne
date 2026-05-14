"""
internal data representation for a synthesis route.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, ClassVar

from retrocast.models.chem import Molecule as RetrocastMolecule
from retrocast.models.chem import Route as RetrocastRoute

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.sexpr import Atom, List, SExpr
from directmultistep.data.sexpr import parse as parse_sexpr
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import RouteDict, RouteTreeDict, SmilesStr


class PermutationStrategy(Enum):
    """defines different ways to permute a route tree."""

    FULL = auto()  # shuffle nodes at every level (original implementation)
    ROOT_ONLY = auto()  # shuffle only the immediate children of the root
    DEEPEST_ONLY = auto()  # find the deepest node with >1 children and shuffle only them


@dataclass(frozen=True, slots=True)
class RouteNode:
    """Immutable, recursive data structure for a synthesis route node."""

    smiles: SmilesStr
    children: tuple[RouteNode, ...] = field(default_factory=tuple)

    _EQ_ASSUMES_CANONICAL: ClassVar[bool] = True

    def __hash__(self) -> int:
        """
        computes an order-agnostic hash for the route tree.

        warning: this method assumes all smiles strings are already canonicalized.
        if they are not, hash collisions or inequality can occur for chemically
        identical routes. call `.canonicalize()` before hashing.
        """
        # frozenset provides an order-independent hash of the children's hashes.
        child_hashes = frozenset(hash(child) for child in self.children)
        return hash((self.smiles, child_hashes))

    def __eq__(self, other: object) -> bool:
        """
        checks for semantic equality between two route trees.

        equality is defined as:
        1. having the same smiles string at the root.
        2. having a multiset of children that are semantically equal.

        warning: this method assumes all smiles strings are already canonicalized.
        if they are not, it will return false for chemically identical routes
        (e.g., RouteNode("cco") != RouteNode("occ")). for a safe comparison,
        always use `route1.canonicalize() == route2.canonicalize()`.
        """
        if not isinstance(other, RouteNode):
            return NotImplemented

        # quick exit if lengths differ
        if len(self.children) != len(other.children):
            return False

        # compare smiles directly (assumes canonical)
        if self._EQ_ASSUMES_CANONICAL:
            if self.smiles != other.smiles:
                return False
        else:
            if canonicalize_smiles(self.smiles) != canonicalize_smiles(other.smiles):
                return False

        # if both are leaves and smiles match, they are equal
        if not self.children:
            return True

        # the core logic: compare children as multisets.
        # Counter is O(N) and correctly handles duplicate children.
        # this relies on the recursive call to child.__eq__ and child.__hash__.
        return Counter(self.children) == Counter(other.children)

    @classmethod
    def from_dict(cls, data: RouteDict | dict[str, Any]) -> RouteNode:
        """Construct RouteNode from dictionary with "smiles" and "children" keys."""
        try:
            return cls(
                smiles=SmilesStr(data["smiles"]),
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
                    raise RouteParsingError(
                        f"expected reaction node as child of mol node, got type: {child_data.get('type')}"
                    )

            return cls(smiles=smiles, children=tuple(children))
        elif node_type == "reaction":
            # Reaction nodes should only be encountered as children of mol nodes
            # and should be flattened there. If we encounter one at top level, error.
            raise RouteParsingError("reaction node at unexpected position (should be child of mol node)")
        else:
            raise RouteParsingError(f"unknown paroutes node type: {node_type}")

    @property
    def starting_materials(self) -> list[SmilesStr]:
        """Return a list of SMILES for the starting materials (leaf nodes) in the route."""
        if not self.children:
            return [self.smiles]
        materials = []
        for child in self.children:
            materials.extend(child.starting_materials)
        return materials

    @property
    def route_depth(self) -> int:
        """Return the maximum root-to-leaf depth of the route tree."""
        if not self.children:
            return 0
        return 1 + max(child.route_depth for child in self.children)

    @property
    def route_steps(self) -> int:
        """Return the total number of reaction nodes in the route tree."""
        if not self.children:
            return 0
        return 1 + sum(child.route_steps for child in self.children)

    def get_deepest_leaf(self) -> SmilesStr:
        """
        return smiles of one of the deepest leaf nodes (starting materials).

        this is the public api that wraps the more efficient recursive helper.
        """
        _, smiles = self._find_deepest_leaf_recursive()
        return smiles

    def _find_deepest_leaf_recursive(self) -> tuple[int, SmilesStr]:
        """
        performs a single traversal to find the deepest leaf and its depth.

        returns:
            a tuple of (depth_from_this_node, smiles_of_deepest_leaf).
        """
        # base case: a leaf node has depth 0 from itself.
        if not self.children:
            return 0, self.smiles

        # recursive step: get the deepest leaf from all children subtrees.
        child_results = [child._find_deepest_leaf_recursive() for child in self.children]

        # find the child with the overall deepest leaf.
        max_child_depth, deepest_smiles = max(child_results, key=lambda item: item[0])

        # the depth from the current node is 1 + the max depth of its children.
        return 1 + max_child_depth, deepest_smiles

    def canonicalize(self) -> RouteNode:
        """Return a new RouteNode with all SMILES canonicalized."""
        canonical_smiles = canonicalize_smiles(self.smiles)
        canonical_children = tuple(child.canonicalize() for child in self.children)
        return RouteNode(smiles=canonical_smiles, children=canonical_children)

    def to_dict(self) -> RouteTreeDict:
        """Return a recursive dictionary representation of the route."""
        res: RouteTreeDict = {"smiles": self.smiles}
        if self.children:
            res["children"] = [child.to_dict() for child in self.children]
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
        if not isinstance(tree, List) or not tree.elements:
            raise RouteParsingError(f"expected non-empty List for node, got: {type(tree).__name__}")

        node_type = tree.elements[0]
        if not isinstance(node_type, Atom):
            raise RouteParsingError(f"expected Atom for node type, got: {type(node_type).__name__}")

        if node_type.value == "leaf":
            return cls._parse_leaf_tree(tree)
        if node_type.value == "reaction":
            return cls._parse_reaction_tree(tree)
        raise RouteParsingError(f"unknown node type: {node_type.value}")

    @classmethod
    def _find_node_by_keyword(cls, nodes: tuple[SExpr, ...], keyword: str) -> List | None:
        """Finds the first List node within a tuple of nodes that starts with the given keyword Atom."""
        for node in nodes:
            if (
                isinstance(node, List)
                and node.elements
                and isinstance(node.elements[0], Atom)
                and node.elements[0].value == keyword
            ):
                return node
        return None

    @classmethod
    def _parse_leaf_tree(cls, tree: List) -> RouteNode:
        """Parse a leaf node: (leaf (mol SMILES) [optional_other_nodes])"""
        mol_node = cls._find_keyword_node_with_fast_path(tree.elements, "mol", preferred_index=1)
        if not mol_node:
            raise RouteParsingError("leaf node missing (mol ...)")

        smiles = cls._parse_molecule_tree(mol_node)
        return cls(smiles=smiles, children=())

    @classmethod
    def _parse_reaction_tree(cls, tree: List) -> RouteNode:
        """Parse a reaction node: (reaction (mol SMILES) (children ...) [optional_other_nodes])"""
        mol_node = cls._find_keyword_node_with_fast_path(tree.elements, "mol", preferred_index=1)
        if not mol_node:
            raise RouteParsingError("reaction node missing (mol ...)")

        children_node = cls._find_keyword_node_with_fast_path(tree.elements, "children", preferred_index=2)
        if not children_node:
            raise RouteParsingError("reaction node missing (children ...)")

        smiles = cls._parse_molecule_tree(mol_node)
        children = cls._parse_children_tree(children_node)
        return cls(smiles=smiles, children=tuple(children))

    @classmethod
    def _parse_molecule_tree(cls, tree: SExpr) -> SmilesStr:
        """Parse a molecule from S-expression tree: (mol SMILES)"""
        if not isinstance(tree, List):
            raise RouteParsingError("expected (mol ...) list for molecule, expected 'mol' keyword")

        if len(tree.elements) < 2:
            raise RouteParsingError("expected 'mol' keyword")

        keyword = tree.elements[0]
        if not isinstance(keyword, Atom) or keyword.value != "mol":
            raise RouteParsingError(f"expected 'mol' keyword, got: {keyword}")

        smiles_parts: list[str] = []
        for element in tree.elements[1:]:
            cls._append_smiles_parts(element, smiles_parts)

        return SmilesStr("".join(smiles_parts))

    @classmethod
    def _flatten_to_smiles(cls, tree: SExpr) -> str:
        """
        Flatten an SExpr tree to SMILES string.

        SMILES strings contain parentheses, which the generic parser treats as lists.
        This reconstructs the original SMILES by flattening the tree.
        """
        parts: list[str] = []
        cls._append_smiles_parts(tree, parts)
        return "".join(parts)

    @classmethod
    def _append_smiles_parts(cls, tree: SExpr, parts: list[str]) -> None:
        if isinstance(tree, Atom):
            parts.append(tree.value)
            return
        if isinstance(tree, List):
            parts.append("(")
            for element in tree.elements:
                cls._append_smiles_parts(element, parts)
            parts.append(")")
            return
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

        return [cls.from_s_expr_tree(child_tree) for child_tree in tree.elements[1:]]

    @classmethod
    def _find_keyword_node_with_fast_path(
        cls,
        nodes: tuple[SExpr, ...],
        keyword: str,
        preferred_index: int,
    ) -> List | None:
        if preferred_index < len(nodes):
            candidate = nodes[preferred_index]
            if (
                isinstance(candidate, List)
                and candidate.elements
                and isinstance(candidate.elements[0], Atom)
                and candidate.elements[0].value == keyword
            ):
                return candidate
        return cls._find_node_by_keyword(nodes, keyword)

    def get_single_permutation(self, strategy: PermutationStrategy) -> RouteNode:
        """
        generates a single, deterministically permuted version of the route.

        uses a circular shift on children lists to ensure the permutation is different
        from the original if possible.
        """
        if strategy == PermutationStrategy.ROOT_ONLY:
            return self._permute_root_only()
        elif strategy == PermutationStrategy.FULL:
            return self._permute_full_recursive()
        elif strategy == PermutationStrategy.DEEPEST_ONLY:
            return self._permute_deepest_only()
        else:
            raise ValueError(f"unknown permutation strategy: {strategy}")  # pragma: no cover

    def _permute_root_only(self) -> RouteNode:
        """applies circular shift only to the immediate children of this node."""
        if len(self.children) <= 1:
            return self

        permuted_children = self.children[-1:] + self.children[:-1]
        return RouteNode(smiles=self.smiles, children=permuted_children)

    def _permute_full_recursive(self) -> RouteNode:
        """recursively applies circular shift to children at all levels."""
        if len(self.children) == 0:
            return self

        # 1. recursively permute all children
        recursively_permuted_children = [child._permute_full_recursive() for child in self.children]

        # 2. permute the list of children at the current level
        if len(recursively_permuted_children) > 1:
            permuted_children = tuple(recursively_permuted_children[-1:] + recursively_permuted_children[:-1])
        else:
            permuted_children = tuple(recursively_permuted_children)

        return RouteNode(smiles=self.smiles, children=permuted_children)

    def _permute_deepest_only(self) -> RouteNode:
        """finds the deepest level with >1 children and applies shift only there."""
        deepest_shuffle_depth = self._find_deepest_shuffle_depth()
        if deepest_shuffle_depth == -1:
            return self  # no nodes with > 1 child found

        return self._apply_permutation_at_depth(target_depth=deepest_shuffle_depth)

    def _find_deepest_shuffle_depth(self, current_depth: int = 0) -> int:
        """helper to find the maximum depth of a node with more than one child."""
        max_depth = -1
        if len(self.children) > 1:
            max_depth = current_depth

        for child in self.children:
            max_depth = max(max_depth, child._find_deepest_shuffle_depth(current_depth + 1))

        return max_depth

    def _apply_permutation_at_depth(self, target_depth: int, current_depth: int = 0) -> RouteNode:
        """recursively rebuilds the tree, applying permutation only at the target depth."""
        # recurse first, as the permutation is applied to the list of new children
        new_children = tuple(
            child._apply_permutation_at_depth(target_depth, current_depth + 1) for child in self.children
        )

        if current_depth == target_depth and len(self.children) > 1:
            permuted_children = new_children[-1:] + new_children[:-1]
            return RouteNode(smiles=self.smiles, children=permuted_children)
        else:
            return RouteNode(smiles=self.smiles, children=new_children)

    @classmethod
    def from_retrocast_route(cls, rc_route: RetrocastRoute) -> RouteNode:
        """
        constructs a RouteNode from a retrocast.models.chem.Route object.
        this acts as the translation layer between the two schemas.
        """
        return cls._from_rc_mol(rc_route.target)

    @classmethod
    def _from_rc_mol(cls, rc_mol: RetrocastMolecule) -> RouteNode:
        """
        recursively converts a retrocast Molecule into a dms RouteNode.
        """
        if rc_mol.is_leaf or not rc_mol.synthesis_step:
            return cls(smiles=SmilesStr(rc_mol.smiles), children=())

        children = tuple(cls._from_rc_mol(reactant) for reactant in rc_mol.synthesis_step.reactants)
        return cls(smiles=SmilesStr(rc_mol.smiles), children=children)


if __name__ == "__main__":
    route_dict = {
        "smiles": "CCO",
        "children": [
            {"smiles": "CC", "children": []},
            {"smiles": "CO", "children": []},
        ],
    }
    route = RouteNode.from_dict(route_dict)
    print(route.to_s_expr())

    print(RouteNode.from_s_expr("( leaf ( mol C = O ) )"))
