import pytest

from directmultistep.data.sexpr import (
    Atom,
    List,
    _parse_expr,
    _parse_list,
    parse,
)
from directmultistep.exceptions import RouteParsingError


@pytest.mark.unit
def test_parse_single_atom():
    # 1. Arrange
    s_expr = "foo"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, Atom)
    assert result.value == "foo"


@pytest.mark.unit
def test_parse_empty_list():
    # 1. Arrange
    s_expr = "()"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert result.elements == ()


@pytest.mark.unit
def test_parse_flat_list():
    # 1. Arrange
    s_expr = "(foo bar baz)"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert len(result.elements) == 3
    assert result.elements[0] == Atom("foo")
    assert result.elements[1] == Atom("bar")
    assert result.elements[2] == Atom("baz")


@pytest.mark.unit
def test_parse_nested_list():
    # 1. Arrange
    s_expr = "(a (b c) (d (e f)))"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert len(result.elements) == 3
    assert result.elements[0] == Atom("a")
    assert result.elements[1] == List((Atom("b"), Atom("c")))
    assert result.elements[2] == List((Atom("d"), List((Atom("e"), Atom("f")))))


@pytest.mark.unit
def test_parse_canonical_format_without_spaces():
    # 1. Arrange
    s_expr = "(leaf(mol C=O))"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert len(result.elements) == 2
    assert result.elements[0] == Atom("leaf")
    assert result.elements[1] == List((Atom("mol"), Atom("C=O")))


@pytest.mark.unit
def test_parse_tokenized_format_with_extra_spaces():
    # 1. Arrange
    s_expr = "  (  foo   bar  )  "

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert len(result.elements) == 2
    assert result.elements[0] == Atom("foo")
    assert result.elements[1] == Atom("bar")


@pytest.mark.unit
def test_parse_complex_nested_structure():
    # 1. Arrange
    s_expr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"

    # 2. Act
    result = parse(s_expr)

    # 3. Assert
    assert isinstance(result, List)
    assert len(result.elements) == 3
    assert result.elements[0] == Atom("reaction")
    assert result.elements[1] == List((Atom("mol"), Atom("CCO")))

    children = result.elements[2]
    assert isinstance(children, List)
    assert children.elements[0] == Atom("children")
    assert len(children.elements) == 3


@pytest.mark.unit
def test_parse_raises_on_empty_string():
    # 1. Arrange
    s_expr = ""

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="empty S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_whitespace_only():
    # 1. Arrange
    s_expr = "   "

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="empty S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_unclosed_parenthesis():
    # 1. Arrange
    s_expr = "(foo bar"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unclosed '\\('"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_unexpected_closing_parenthesis():
    # 1. Arrange
    s_expr = "foo)"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_unmatched_closing_parenthesis():
    # 1. Arrange
    s_expr = "(foo (bar)))"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_unexpected_closing_at_start():
    # 1. Arrange
    s_expr = ")"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected closing parenthesis"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_multiple_top_level_expressions():
    # 1. Arrange
    s_expr = "(foo) (bar)"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_raises_on_multiple_atoms():
    # 1. Arrange
    s_expr = "foo bar"

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
        parse(s_expr)


@pytest.mark.unit
def test_parse_expr_raises_on_empty_tokens():
    # 1. Arrange
    tokens = []
    idx = 0

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
        _parse_expr(tokens, idx)


@pytest.mark.unit
def test_parse_expr_raises_on_index_out_of_bounds():
    # 1. Arrange
    tokens = ["foo"]
    idx = 1

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
        _parse_expr(tokens, idx)


@pytest.mark.unit
def test_parse_expr_raises_on_unexpected_closing_paren():
    # 1. Arrange
    tokens = [")"]
    idx = 0

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected closing parenthesis"):
        _parse_expr(tokens, idx)


@pytest.mark.unit
def test_parse_list_raises_on_missing_opening_paren():
    # 1. Arrange
    tokens = ["foo", "bar"]
    idx = 0

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected '\\(' at position"):
        _parse_list(tokens, idx)


@pytest.mark.unit
def test_parse_list_raises_on_unclosed_list():
    # 1. Arrange
    tokens = ["(", "foo", "bar"]
    idx = 0

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
        _parse_list(tokens, idx)


@pytest.mark.unit
def test_parse_list_raises_on_index_out_of_bounds():
    # 1. Arrange
    tokens = ["(", "foo"]
    idx = 2

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError, match="expected '\\(' at position"):
        _parse_list(tokens, idx)
