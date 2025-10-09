"""Unit tests for RouteNode paroutes-specific methods."""

import pytest

from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import RouteParsingError


class TestFromParoutesDict:
    """Test RouteNode.from_paroutes_dict method."""

    @pytest.mark.unit
    def test_molecule_node(self, paroutes_route_1):
        """Test parsing a molecule node with children (reaction nodes are flattened)."""
        # Find a molecule node that has children: CNc1nc(Cl)ncc1C(F)(F)F
        reaction = paroutes_route_1["children"][0]  # First reaction
        mol_node = reaction["children"][1]  # Second child of reaction
        route = RouteNode.from_paroutes_dict(mol_node)

        assert route.smiles == "CNc1nc(Cl)ncc1C(F)(F)F"
        # The reaction node is flattened, so we get 2 reactant children directly
        assert len(route.children) == 2  # CN and FC(F)(F)c1cnc(Cl)nc1Cl
        assert route.children[0].smiles == "CN"
        assert route.children[1].smiles == "FC(F)(F)c1cnc(Cl)nc1Cl"

    @pytest.mark.unit
    def test_reaction_node_at_top_level_raises_error(self):
        """Test that reaction nodes at top level raise an error."""
        reaction_node = {
            "type": "reaction",
            "smiles": "",
            "children": [{"type": "mol", "smiles": "CCO"}, {"type": "mol", "smiles": "CC"}],
        }

        with pytest.raises(RouteParsingError, match="reaction node at unexpected position"):
            RouteNode.from_paroutes_dict(reaction_node)

    @pytest.mark.unit
    def test_full_route_parsing(self, paroutes_route_1):
        """Test parsing a complete route from paroutes format."""
        route = RouteNode.from_paroutes_dict(paroutes_route_1)

        # Root should be the target molecule
        assert route.smiles == "CNc1nc(Nc2cnn3c2N(C)CC3)ncc1C(F)(F)F"
        # Reaction node is flattened, so we get 2 reactants directly
        assert len(route.children) == 2  # CN1CCn2ncc(N)c21 and CNc1nc(Cl)ncc1C(F)(F)F

        # First child should be a leaf molecule
        first_child = route.children[0]
        assert first_child.smiles == "CN1CCn2ncc(N)c21"
        assert len(first_child.children) == 0

        # Second child should be a molecule with its own reactants (flattened)
        second_child = route.children[1]
        assert second_child.smiles == "CNc1nc(Cl)ncc1C(F)(F)F"
        assert len(second_child.children) == 2  # CN and FC(F)(F)c1cnc(Cl)nc1Cl

    @pytest.mark.unit
    def test_nested_reaction_parsing(self, paroutes_route_1):
        """Test parsing nested reactions (all reaction nodes are flattened)."""
        route = RouteNode.from_paroutes_dict(paroutes_route_1)

        # Navigate to the molecule with nested reactants
        second_reactant = route.children[1]  # CNc1nc(Cl)ncc1C(F)(F)F

        # Its children are flattened reactants
        assert len(second_reactant.children) == 2  # CN and FC(F)(F)c1cnc(Cl)nc1Cl

        # Check the leaf nodes
        cn_node = second_reactant.children[0]
        assert cn_node.smiles == "CN"
        assert len(cn_node.children) == 0

        complex_node = second_reactant.children[1]
        assert complex_node.smiles == "FC(F)(F)c1cnc(Cl)nc1Cl"
        assert len(complex_node.children) == 0

    @pytest.mark.unit
    def test_invalid_node_type(self):
        """Test error handling for unknown node types."""
        invalid_data = {"type": "unknown", "smiles": "CCO"}

        with pytest.raises(RouteParsingError, match="unknown paroutes node type"):
            RouteNode.from_paroutes_dict(invalid_data)

    @pytest.mark.unit
    def test_missing_smiles_in_mol_node(self):
        """Test error handling for molecule node without SMILES."""
        mol_data = {"type": "mol", "in_stock": True}

        with pytest.raises(RouteParsingError, match="molecule node missing SMILES"):
            RouteNode.from_paroutes_dict(mol_data)

    @pytest.mark.unit
    def test_reaction_at_top_level(self):
        """Test error handling for reaction node at unexpected position."""
        reaction_data = {"type": "reaction", "smiles": "", "metadata": {}}

        with pytest.raises(RouteParsingError, match="reaction node at unexpected position"):
            RouteNode.from_paroutes_dict(reaction_data)

    @pytest.mark.unit
    def test_non_dict_input(self):
        """Test error handling for non-dict input."""
        with pytest.raises(RouteParsingError, match="expected dict for paroutes data"):
            RouteNode.from_paroutes_dict("not a dict")  # type: ignore

    @pytest.mark.unit
    def test_non_reaction_child_of_mol_node(self):
        """Test error handling when mol node has non-reaction child."""
        mol_data = {
            "type": "mol",
            "smiles": "CCO",
            "children": [{"type": "mol", "smiles": "CC"}],
        }

        with pytest.raises(RouteParsingError, match="expected reaction node as child of mol node"):
            RouteNode.from_paroutes_dict(mol_data)
