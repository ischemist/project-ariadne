# Route Representation (`representation.py`)

## Purpose

Domain-specific data structure for synthesis routes. Interprets generic S-expression ASTs (from `sexpr.py`) into chemistry-aware `RouteNode` trees.

## Core Type: `RouteNode`

Immutable recursive tree representing a synthesis route:

```python
@dataclass(frozen=True)
class RouteNode:
    smiles: str                          # Product molecule
    children: tuple[RouteNode, ...] = () # Reactants (empty = leaf/starting material)
```

### Properties

- `starting_materials`: List of leaf node SMILES
- `route_length`: Tree depth (number of reaction steps)

## Parsing Pipeline

```
Text → sexpr.parse() → Generic AST → from_s_expr_tree() → RouteNode
     Stage 1: Syntax           Stage 2: Semantics
```

### Stage 2: Semantic Interpretation

`from_s_expr_tree()` validates and interprets the AST:

1. **Node type dispatch**: Check first element is `Atom("leaf")` or `Atom("reaction")`
2. **Structure validation**: 
   - `leaf` must have 2 elements: `(leaf (mol SMILES))`
   - `reaction` must have 3: `(reaction (mol SMILES) (children ...))`
3. **SMILES reconstruction**: `_flatten_to_smiles()` handles nested lists from parentheses in SMILES

### SMILES Flattening

Critical detail: SMILES like `CC(C)C` are parsed as nested lists by the generic parser:

```python
# Input: "(mol CC(C)C)"
# Generic parse: List(Atom("mol"), Atom("CC"), List(Atom("C")), Atom("C"))
# _flatten_to_smiles(): "CC(C)C"  ✓
```

## Example Usage

```python
# Parse from S-expression
route = RouteNode.from_s_expr(
    "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
)
# RouteNode(smiles="CCO", children=(
#   RouteNode(smiles="CC", children=()),
#   RouteNode(smiles="O", children=())
# ))

# Access properties
route.starting_materials  # ["CC", "O"]
route.route_length        # 1

# Convert back
route.to_s_expr()  # "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
```

## Design Rationale

### Why Two-Stage Parsing?

1. **Separation of concerns**: Syntax vs semantics
   - `sexpr.py` handles tokenization, parentheses matching
   - `representation.py` validates route structure, keywords, SMILES

2. **Better error messages**: 
   - Syntax error: "unexpected closing parenthesis at position 5"
   - Semantic error: "unknown node type: 'foo'"

3. **Extensibility**: Per spec section 5, future metadata like `(delta_e -25.7)` works automatically at syntax level; only this module needs semantic updates

4. **SMILES handling**: Generic parser doesn't need SMILES-aware tokenization; flattening logic isolated here

### Alternative Considered

Could have a single-pass parser that directly produces `RouteNode`. Rejected because:
- SMILES parentheses would require context-aware tokenization
- Harder to extend (every syntax change touches domain logic)
- Testing becomes coupled

## Related

- See `sexpr.py` for stage 1 parsing
- See `docs/s_expr_spec.md` for full grammar specification
