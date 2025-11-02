# directmultistep s-expression (dms-sexpr) format specification v1.0

this document specifies the s-expression format used to represent multi-step synthesis routes in the `directmultistep` project. this format is designed to be both human-readable and easily parsable, providing a robust, extensible, and unambiguous representation of a synthesis tree.

---

### 1. overview

a `dms-sexpr` string represents a single, recursive synthesis route. the entire route is a single s-expression, which is a text expression for a nested list. expressions are delimited by parentheses `()` and elements within an expression are separated by whitespace.

the fundamental building blocks are **nodes**. there are two types of nodes: `leaf` and `reaction`.

---

### 2. grammar (ebnf-like)

```
route      ::= node

node       ::= leaf | reaction

leaf       ::= "(" "leaf" molecule ")"
reaction   ::= "(" "reaction" molecule children ")"

molecule   ::= "(" "mol" smiles_string ")"
children   ::= "(" "children" node* ")"

smiles_string ::= <a valid SMILES string without whitespace>
```
*   `::=` means "is defined as"
*   `|` means "or"
*   `*` means "zero or more repetitions"

---

### 3. node types

#### 3.1 `leaf` node

a `leaf` node represents a terminal point in the synthesis tree, i.e., a starting material. it is the simplest node type.

**syntax:**
`(leaf (mol <SMILES>) )`

**components:**
-   `leaf`: a literal keyword identifying the node as a leaf.
-   `molecule`: a `molecule` expression containing the SMILES string of the starting material.

**example:**
a single starting material, carbon monoxide.
```
(leaf (mol C=O))
```

#### 3.2 `reaction` node

a `reaction` node represents an intermediate molecule in the synthesis tree that is itself the product of a reaction. it must contain one or more children nodes.

**syntax:**
`(reaction (mol <SMILES>) (children <node_1> <node_2> ... ) )`

**components:**
-   `reaction`: a literal keyword identifying the node as a reaction step.
-   `molecule`: a `molecule` expression containing the SMILES string of the product of this reaction step.
-   `children`: a `children` expression containing a sequence of one or more `node` expressions (which can be either `leaf` or further `reaction` nodes).

**example:**
a one-step reaction to produce acetic acid from acetyl chloride and water.
```
(reaction
  (mol CC(=O)O)
  (children
    (leaf (mol CC(=O)Cl))
    (leaf (mol O))
  )
)
```

---

### 4. comprehensive examples

#### example 1: a single, two-step linear synthesis

synthesis of chloroethane from ethane: `ethane -> chloroethane` (via chlorination).
`ethane` is a leaf. `chloroethane` is the product of a reaction.

```
(reaction
  (mol CCl)
  (children
    (leaf (mol CC))
    (leaf (mol ClCl))
  )
)
```
*this is a single `reaction` node, which is the root of the tree. its children are both `leaf` nodes.*

#### example 2: a multi-step, convergent synthesis (vonoprazan fragment)

this corresponds to the json example used in our tests.

**target:** `CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1`

```
(reaction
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
)
```

**breakdown of the structure:**
-   the root is a `reaction` node for the final product.
-   its `children` are:
    1.  another `reaction` node for the intermediate aldehyde. this is the "convergent" part of the synthesis, as this reactant is not a starting material.
    2.  a `leaf` node for methylamine (`CN`).
-   the intermediate `reaction` node itself has two `leaf` node children.

---

### 5. future extensions

this grammar is designed to be extensible. new, optional information can be added within the `reaction` node expression without breaking backwards compatibility.

for example, to add reaction-level metadata like `delta_e`, a new expression could be added:

**proposed extended syntax:**
`reaction   ::= "(" "reaction" metadata* molecule children ")"`
`metadata   ::= delta_e | template`
`delta_e    ::= "(" "delta_e" float_value ")"`

**example with extension:**
```
(reaction
  (delta_e -25.7)
  (mol CC(=O)O)
  (children ...)
)
```

any parser for v1.0 of the spec can be updated to optionally look for these new tags, while older parsers would simply ignore them if programmed defensively.

### 6. sequence construction for model training & inference

the `dms-sexpr` format defines the static structure of a route. for use with a language model, this structure must be linearized into a single sequence of tokens. this section defines the standard formats for constructing these sequences for various tasks.

all sequences begin with a start-of-sequence token (`<sos>`) and end with an end-of-sequence token (`<eos>`).

#### 6.1 unconditional generation (pre-training / fine-tuning)

this is the most basic format, used for teaching the model the fundamental grammar of retrosynthesis. the model is given the full route and its task is to predict the next token at every position (standard auto-regressive language modeling).

**format:**
`<sos> (target <SMILES>) <route> <eos>`

**components:**
-   `(target <SMILES>)`: a special tag at the beginning of the sequence that explicitly states the final product of the route. this anchors the generation.
-   `<route>`: the full `dms-sexpr` representation of the synthesis route, starting with a `reaction` node for the target molecule.

**example:**
```
<sos> (target CCl) (reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl)))) <eos>
```

#### 6.2 conditional generation (inference)

for inference, we provide the model with a "prompt" (a prefix of a sequence) and ask it to complete the rest. this is how we steer the generation to solve a specific problem.

**6.2.1 specifying a target molecule**

this is the most common inference task. we provide the target and ask for a route.

**prompt format:**
`<sos> (target <SMILES>) (reaction (mol <SMILES>) (children `

**model's task:**
the model's job is to generate the rest of the `children` expression, followed by the closing parentheses and the `<eos>` token. we "pre-fill" the beginning of the tree to give the model a clear starting point. this is better than just providing the target, as it directly prompts the model to start thinking about reactants.

**example prompt:**
```
<sos> (target CNCc1...c1) (reaction (mol CNCc1...c1) (children
```

**6.2.2 specifying a target and route length**

to constrain the generation to a specific number of steps, we add a `(route_length <int>)` tag to the prompt.

**prompt format:**
`<sos> (target <SMILES>) (route_length <N>) (reaction (mol <SMILES>) (children `

**model's task:**
the same as above, but the model should have learned during training that the presence of the `(route_length N)` tag correlates with generating a tree of depth `N`. this requires that the training data also includes this tag.

**example training sequence with length:**
```
<sos> (target CCl) (route_length 1) (reaction (mol CCl) (children ...)) <eos>
```
**example prompt with length:**
```
<sos> (target CNCc1...c1) (route_length 2) (reaction (mol CNCc1...c1) (children
```

**6.2.3 specifying target and available starting materials**

to require that specific starting materials must be used in the synthesis route, we add an `(required_sms ...)` tag.

**prompt format:**
`<sos> (target <SMILES>) (required_sms (leaf <SM_1>) (leaf <SM_2>) ...) (reaction (mol <SMILES>) (children `

**model's task:**
the model must generate a route where all SMILES strings in the `(required_sms ...)` list appear as `leaf` nodes somewhere in the tree list. this is a powerful constraint for ensuring specific building blocks are incorporated into the route. again, the model must be trained on sequences that include this tag to learn the behavior.

**example training sequence with available sms:**
```
<sos> (target CC(=O)OC1=CC=CC=C1C(=O)O) (route_length 1) (required_sms (leaf OC1=CC=CC=C1C(=O)O) (leaf CC(=O)Cl)) (reaction (mol CC(=O)OC1=CC=CC=C1C(=O)O) (children (leaf (mol OC1=CC=CC=C1C(=O)O)) (leaf (mol CC(=O)Cl)))) <eos>
```
*note: all molecules in the `required_sms` list MUST appear as leaves. The route may also use additional starting materials not in this list.*

**example prompt with available sms:**
```
<sos> (target C) (required_sms (leaf A) (leaf B) (leaf D)) (reaction (mol C) (children
```

---
### 7. vocabulary requirements

any tokenizer implementing this spec must have a vocabulary that includes:
-   standard SMILES characters (`C`, `O`, `(`, `=`, etc.)
-   parentheses: `(`, `)`
-   special keywords: `leaf`, `reaction`, `mol`, `children`, `target`, `route_length`, `required_sms`
-   special tokens: `<sos>`, `<eos>`, `<pad>`, `<unk>`

---
