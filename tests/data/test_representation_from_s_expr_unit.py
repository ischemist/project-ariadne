"""
unit tests for RouteNode.from_s_expr method.
"""

import pytest

from directmultistep.data.representation import RouteNode
from directmultistep.data.sexpr import Atom, List
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import RouteDict


@pytest.mark.unit
def test_from_s_expr_leaf_canonical():
    # 1. Arrange
    s_expr = "(leaf (mol CCO))"
    expected = RouteNode(smiles="CCO", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_leaf_with_spaces():
    # 1. Arrange
    s_expr = " (  leaf   ( mol  CCO )  ) "
    expected = RouteNode(smiles="CCO", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_leaf_tokenized_format():
    # 1. Arrange - as from SExpressionTokenizer._detokenize
    s_expr = "( leaf ( mol C C O ) )"
    expected = RouteNode(smiles="CCO", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_reaction_one_level_canonical():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(smiles="CC", children=()),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_reaction_one_level_with_spaces():
    # 1. Arrange
    s_expr = " ( reaction  ( mol  CCO )  ( children  ( leaf ( mol CC ) ) ( leaf ( mol O ) ) ) ) "
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(smiles="CC", children=()),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_reaction_one_level_tokenized():
    # 1. Arrange - as from SExpressionTokenizer._detokenize
    s_expr = "( reaction ( mol C C O ) ( children ( leaf ( mol C C ) ) ( leaf ( mol O ) ) ) )"
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(smiles="CC", children=()),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_multi_level_canonical():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (reaction (mol CC) (children (leaf (mol C)))) (leaf (mol O))))"
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(
                smiles="CC",
                children=(RouteNode(smiles="C", children=()),),
            ),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_multi_level_tokenized():
    # 1. Arrange - as from SExpressionTokenizer._detokenize
    s_expr = "( reaction ( mol C C O ) ( children ( reaction ( mol C C ) ( children ( leaf ( mol C ) ) ) ) ( leaf ( mol O ) ) ) )"
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(
                smiles="CC",
                children=(RouteNode(smiles="C", children=()),),
            ),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_complex_smiles():
    # 1. Arrange - complex SMILES with parentheses and special chars
    s_expr = "(leaf (mol CC(=O)Cl))"
    expected = RouteNode(smiles="CC(=O)Cl", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_complex_smiles_tokenized():
    # 1. Arrange - complex SMILES split into chars
    s_expr = "( leaf ( mol C C ( = O ) C l ) )"
    expected = RouteNode(smiles="CC(=O)Cl", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_from_s_expr_invalid_missing_mol():
    # 1. Arrange
    s_expr = "(leaf CCO)"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'mol' keyword"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_missing_children():
    # 1. Arrange
    s_expr = "(reaction (mol CCO))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="reaction node must have exactly 3 elements"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_unknown_node_type():
    # 1. Arrange
    s_expr = "(unknown (mol CCO))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unknown node type"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_empty():
    # 1. Arrange
    s_expr = ""

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="empty S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_unbalanced_parens():
    # 1. Arrange
    s_expr = "(leaf (mol CCO)"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_roundtrip(route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict):
    # 1. Arrange
    nodes = [
        RouteNode.from_dict(route_single_node),
        RouteNode.from_dict(route_one_level),
        RouteNode.from_dict(route_multi_level),
    ]

    # 2. Act & 3. Assert
    for original_node in nodes:
        s_expr = original_node.to_s_expr()
        parsed_node = RouteNode.from_s_expr(s_expr)
        assert parsed_node == original_node


@pytest.mark.unit
def test_from_s_expr_vonoprazan_example():
    # 1. Arrange - example from s_expr_spec.md
    s_expr = """(reaction
      (mol CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1)
      (children
        (reaction
          (mol O=Cc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1)
          (children
            (leaf (mol O=Cc1c[nH]c(-c2ccccc2F)c1))
            (leaf (mol O=S(=O)(Cl)c1cccnc1))
          )
        )
        (leaf (mol CN))
      )
    )"""

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result.smiles == "CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1"
    assert len(result.children) == 2
    assert result.children[0].smiles == "O=Cc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1"
    assert result.children[1].smiles == "CN"
    assert len(result.children[0].children) == 2
    assert result.route_length == 2


@pytest.mark.unit
def test_from_s_expr_invalid_unexpected_tokens_after():
    # 1. Arrange
    s_expr = "(leaf (mol CCO)) extra"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_missing_closing_paren_reaction():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_unbalanced_smiles():
    # 1. Arrange
    s_expr = "(leaf (mol CC("

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_extra_tokens_in_children():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC)) extra))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected List for node, got: Atom"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_missing_opening_paren():
    # 1. Arrange
    s_expr = "leaf (mol CCO))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_missing_children_keyword():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) ( extra ))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'children' keyword"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_unexpected_end_in_children():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC)))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_missing_closing_paren_molecule():
    # 1. Arrange
    s_expr = "(leaf (mol CC"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_invalid_extra_closing_paren():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC)))))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_from_s_expr_tree_invalid_not_list():
    # 1. Arrange
    tree = Atom("invalid")

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected List for node, got: Atom"):
        RouteNode.from_s_expr_tree(tree)


@pytest.mark.unit
def test_from_s_expr_tree_invalid_empty_list():
    # 1. Arrange
    tree = List(elements=())

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="empty node list"):
        RouteNode.from_s_expr_tree(tree)


@pytest.mark.unit
def test_from_s_expr_tree_invalid_node_type_not_atom():
    # 1. Arrange
    tree = List(elements=(List(elements=(Atom("nested"),)), Atom("mol"), Atom("CCO")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected Atom for node type, got: List"):
        RouteNode.from_s_expr_tree(tree)


@pytest.mark.unit
def test_from_s_expr_tree_invalid_unknown_node_type():
    # 1. Arrange
    tree = List(elements=(Atom("unknown"), Atom("mol"), Atom("CCO")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unknown node type: unknown"):
        RouteNode.from_s_expr_tree(tree)


@pytest.mark.unit
def test_parse_leaf_tree_invalid_element_count():
    # 1. Arrange
    tree = List(elements=(Atom("leaf"),))  # Only 1 element

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="leaf node must have exactly 2 elements, got 1"):
        RouteNode._parse_leaf_tree(tree)


@pytest.mark.unit
def test_parse_leaf_tree_invalid_element_count_three():
    # 1. Arrange
    tree = List(elements=(Atom("leaf"), Atom("mol"), Atom("CCO"), Atom("extra")))  # 4 elements

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="leaf node must have exactly 2 elements, got 4"):
        RouteNode._parse_leaf_tree(tree)


@pytest.mark.unit
def test_parse_children_tree_invalid_not_list():
    # 1. Arrange
    tree = Atom("invalid")

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected List for children, got: Atom"):
        RouteNode._parse_children_tree(tree)


@pytest.mark.unit
def test_parse_children_tree_invalid_empty_list():
    # 1. Arrange
    tree = List(elements=())

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="children list cannot be empty"):
        RouteNode._parse_children_tree(tree)


@pytest.mark.unit
def test_parse_children_tree_invalid_keyword_not_atom():
    # 1. Arrange
    tree = List(elements=(List(elements=(Atom("nested"),)), Atom("child1")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'children' keyword, got:"):
        RouteNode._parse_children_tree(tree)


@pytest.mark.unit
def test_parse_children_tree_invalid_wrong_keyword():
    # 1. Arrange
    tree = List(elements=(Atom("wrong"), Atom("child1")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'children' keyword, got: Atom"):
        RouteNode._parse_children_tree(tree)


@pytest.mark.unit
def test_parse_molecule_tree_invalid_keyword_not_atom():
    # 1. Arrange
    tree = List(elements=(List(elements=(Atom("nested"),)), Atom("CCO")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'mol' keyword, got:"):
        RouteNode._parse_molecule_tree(tree)


@pytest.mark.unit
def test_parse_molecule_tree_invalid_wrong_keyword():
    # 1. Arrange
    tree = List(elements=(Atom("wrong"), Atom("CCO")))

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected 'mol' keyword, got: Atom"):
        RouteNode._parse_molecule_tree(tree)
