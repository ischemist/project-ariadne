# directmultistep s-expression format specification v2.1

this document specifies the `dms-sexpr` format used to represent promptable retrosynthesis problems and multistep synthesis routes in `directmultistep`.

`v2.1` is the canonical wrapper-based format.

the full training or generation sample is one rooted s-expression:

```text
<sos> (task (spec ...) (route ...)) <eos>
```

the goals of `v2.1` are:

- keep prompt and route content under one explicit root
- keep object type explicit
- keep structural role explicit
- treat stock membership as a relation, not ontology
- leave room for future non-smiles query objects and optional sidecar outputs such as self-reports

---

## 1. design principles

`v2.1` follows five principles.

### 1.1 object type should be explicit

chemistry-bearing payloads should be wrapped in an explicit type expression.

examples:

- `(mol CCO)`
- `(blob pharm_00017)`

### 1.2 structural role should be explicit

the same molecular object can play different roles in different routes.

examples:

- query object in the prompt
- reaction product in the route tree
- leaf in one route but intermediate in another

because of this, role tags such as `leaf` and `reaction` should remain explicit in the route tree even when they are graph-theoretically redundant.

### 1.3 contextual properties should not be reified as ontology

labels such as "commercially available" are not intrinsic properties of molecules. they depend on:

- stock definition
- vendor universe
- time snapshot
- curation rules

therefore `v2.1` uses stock-relative relations such as `(in_stock buyables)` instead of pseudo-types such as `(commercially_available (mol ...))`.

### 1.4 query object and route root are not always the same thing

in standard retrosynthesis they usually coincide:

- the query is the requested molecule
- the route root is the same molecule

but future settings may not preserve this identity. for example:

- the query may be a learned pharmacophore blob
- the model may invent a molecular route root and then generate a route to it

for this reason `v2.1` uses `query` for the prompt object.

### 1.5 the full sample should be a real rooted tree

top-level wrappers are not just cosmetic.

they make it easier to:

- parse the full object without out-of-band context
- apply constrained decoding over named subtrees
- attach verifier- or rl-relevant logic to partial structures
- add future siblings such as `(self_report ...)` without muddling prompt fields with outputs

the canonical top-level wrappers are:

- `task`
- `spec`
- `route`

these are sufficient. adding more wrapper layers is not recommended unless a new subobject has genuinely different semantics.

---

## 2. high-level structure

a complete training or generation sequence has the form:

```text
<sos> <task> <eos>
```

where:

- `<task>` is one rooted s-expression
- `<task>` contains the problem specification and the route output

canonical layout:

```text
(task
  (spec
    (query ...)
    ...
  )
  (route
    ...
  )
)
```

optional additional siblings may later appear under `task`, but the canonical minimal form is:

```text
(task <spec> <route>)
```

---

## 3. grammar

the grammar below is intentionally conservative. it defines the core format plus a small number of optional fields already justified by existing or near-future use cases.

### 3.1 core grammar

```text
sequence          ::= "<sos>" task "<eos>"

task              ::= "(" "task" spec route task_annotation* ")"
spec              ::= "(" "spec" query stock? route_depth? route_steps? depth_class? steps_class? required_leaves? ")"
route             ::= "(" "route" node ")"

task_annotation   ::= self_report | metadata

query             ::= "(" "query" object ")"
stock             ::= "(" "stock" stock_id ")"
route_depth       ::= "(" "route_depth" integer ")"
route_steps       ::= "(" "route_steps" integer ")"
depth_class       ::= "(" "depth_class" bucket ")"
steps_class       ::= "(" "steps_class" bucket ")"
required_leaves   ::= "(" "required_leaves" molecular_object* ")"

node              ::= leaf | reaction
leaf              ::= "(" "leaf" molecular_object leaf_annotation* ")"
reaction          ::= "(" "reaction" molecular_object reaction_annotation* children ")"
children          ::= "(" "children" node+ ")"

object            ::= molecular_object | blob_object
molecular_object  ::= "(" "mol" smiles_string ")"
blob_object       ::= "(" "blob" blob_id ")"

leaf_annotation   ::= in_stock
reaction_annotation ::= metadata
in_stock          ::= "(" "in_stock" stock_id ")"

self_report       ::= "(" "self_report" self_report_field+ ")"
self_report_field ::= "(" self_report_key self_report_value ")"

self_report_key   ::= <opaque identifier without whitespace>
self_report_value ::= <opaque identifier without whitespace>

metadata          ::= extension point reserved for future annotations

bucket            ::= "short" | "medium" | "long"
integer           ::= <base-10 integer>
smiles_string     ::= <a valid smiles string without whitespace>
blob_id           ::= <an opaque identifier without whitespace>
stock_id          ::= <an opaque identifier without whitespace>
```

notes:

- route nodes currently require `molecular_object`, not general `object`
- this is deliberate: route trees still describe molecular synthesis
- `query` may later be non-molecular, but the generated route root remains molecular
- `self_report` is reserved but optional and should not be used casually without supervision and calibration

### 3.2 canonical route forms

leaf node:

```text
(leaf (mol C=O))
```

reaction node:

```text
(reaction (mol CC(=O)O) (children (leaf (mol CC(=O)Cl)) (leaf (mol O))))
```

annotated leaf:

```text
(leaf (mol CC(=O)Cl) (in_stock buyables))
```

### 3.3 canonical full sample form

minimal full sample:

```text
<sos>
(task
  (spec
    (query (mol CCl))
  )
  (route
    (reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))
  )
)
<eos>
```

---

## 4. semantics

### 4.1 `task`

`task` is the root object for one full example.

it exists to group:

- the planning problem definition
- the route output
- optional future sidecar outputs

`task` should be interpreted as "one complete planning instance", not as a route node.

### 4.2 `spec`

`spec` contains the prompt-side conditions for the planning problem.

it exists to separate:

- input conditions

from:

- generated route content
- optional sidecar outputs such as self-reports

this wrapper is useful both semantically and operationally:

- semantically, it distinguishes conditions from answers
- operationally, it makes constrained decoding and parser logic much cleaner

### 4.3 `route`

`route` wraps the synthesis tree output.

it exists to:

- make the top-level sample a real rooted tree
- distinguish the answer object from the specification object
- leave room for future siblings under `task`

`route` contains exactly one route-tree node, which is normally a `reaction` node at the root.

### 4.4 `query`

`query` is the prompt-side object that defines the planning problem.

examples:

- standard retrosynthesis: `(query (mol CC(=O)O))`
- future pharmacophore-conditioned setting: `(query (blob pharm_00017))`

for current retrosynthesis tasks, the query and the route root molecule are expected to match.

### 4.5 `stock`

`stock` identifies the inventory context against which leaves may be judged.

examples:

- `(stock buyables)`
- `(stock n5_ref_stock)`

important:

- `stock` is a task constraint
- it is not a route node
- it is not a property of a molecule independent of context

### 4.6 `required_leaves`

`required_leaves` lists molecular objects that must appear as leaf nodes somewhere in the generated route.

example:

```text
(required_leaves (mol OC1=CC=CC=C1C(=O)O) (mol CC(=O)Cl))
```

what is being constrained is leaf membership in the route tree.

why the contents are `(mol ...)` rather than `(leaf ...)`:

- `leaf` is a structural role, not a payload type
- metadata constraints should specify required objects
- the route tree itself determines whether those objects appear as leaves

`required_leaves` is appropriate for a small set of explicitly required building blocks.
it is not intended to enumerate large inventories with thousands of molecules.

### 4.7 `route_depth`

`route_depth` is the maximum root-to-leaf depth of the route tree.

example:

- one-step linear route has `route_depth = 1`
- convergent and linear routes can share the same depth while differing in total reaction count

### 4.8 `route_steps`

`route_steps` is the total number of executed reaction nodes in the route tree.

this is distinct from `route_depth`.

why this matters:

- `route_depth` measures planning horizon
- `route_steps` measures total synthetic workload

both may be useful prompt variables.

### 4.9 `depth_class` and `steps_class`

these are coarse route-complexity buckets.

examples:

- `(depth_class short)`
- `(steps_class medium)`

the intended use is to support softer conditioning than exact integer supervision.

an interpretable default bucketization is:

- `short`: `1-3`
- `medium`: `4-6`
- `long`: `7+`

this is a convention, not a grammar rule. datasets should record the actual bucketization policy used during preprocessing.

### 4.10 `in_stock`

`in_stock` is a relation between a leaf and a stock identifier.

example:

```text
(leaf (mol CC(=O)Cl) (in_stock buyables))
```

important:

- `in_stock` is optional
- it is relative to the `stock_id`
- it should be interpreted as supervision, annotation, verifier signal, or rl signal
- it should not be treated as timeless ontology

### 4.11 `self_report`

`self_report` is reserved for optional sidecar outputs such as calibrated confidence categories or novelty/support flags.

it is not part of the minimal core representation and should not be emitted unless:

- the prediction object is explicitly defined
- supervision exists
- calibration is evaluated separately

example of a future, still-optional form:

```text
(self_report (solv1_conf high) (support_conf low))
```

this field is kept outside `spec` and outside `route` because it is neither an input condition nor a route node.

---

## 5. examples

### 5.1 standard query-only training sequence

```text
<sos>
(task
  (spec
    (query (mol CCl))
  )
  (route
    (reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))
  )
)
<eos>
```

### 5.2 query with exact depth and required leaves

```text
<sos>
(task
  (spec
    (query (mol CC(=O)OC1=CC=CC=C1C(=O)O))
    (route_depth 1)
    (required_leaves (mol OC1=CC=CC=C1C(=O)O) (mol CC(=O)Cl))
  )
  (route
    (reaction
      (mol CC(=O)OC1=CC=CC=C1C(=O)O)
      (children
        (leaf (mol OC1=CC=CC=C1C(=O)O))
        (leaf (mol CC(=O)Cl))
      )
    )
  )
)
<eos>
```

### 5.3 query with stock context

```text
<sos>
(task
  (spec
    (query (mol CCl))
    (stock buyables)
  )
  (route
    (reaction
      (mol CCl)
      (children
        (leaf (mol CC) (in_stock buyables))
        (leaf (mol ClCl))
      )
    )
  )
)
<eos>
```

### 5.4 query with depth bucket

```text
<sos>
(task
  (spec
    (query (mol CNCc1...c1))
    (depth_class medium)
  )
  (route
    (reaction (mol CNCc1...c1) (children ...))
  )
)
<eos>
```

### 5.5 future non-molecular query object

```text
<sos>
(task
  (spec
    (query (blob pharm_00017))
    (stock buyables)
    (depth_class medium)
  )
  (route
    (reaction
      (mol CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1)
      (children ...)
    )
  )
)
<eos>
```

this example is intentionally speculative. the textual `blob` identifier is a handle, not the continuous payload itself. the continuous embedding would be supplied through external model plumbing.

---

## 6. inference prompt formats

the canonical inference prompt is:

```text
<sos> (task (spec ...) (route (reaction (mol <ROOT_SMILES>) (children
```

for standard retrosynthesis:

- `<ROOT_SMILES>` should match the molecular query payload

example:

```text
<sos> (task (spec (query (mol CNCc1...c1)) (route_depth 2)) (route (reaction (mol CNCc1...c1) (children
```

metadata-first prompting remains allowed.

example:

```text
<sos> (task (spec (query (mol CNCc1...c1)) (route_depth
```

however, metadata-first prompting is an inference strategy, not a separate grammar.

---

## 7. what `v2.1` deliberately does not do

### 7.1 it does not solve arbitrary custom inventory support in text alone

named stock identifiers such as `(stock buyables)` are useful and honest, but they do not by themselves solve arbitrary custom inventories with thousands of molecules.

for large inventories, additional machinery is still required, for example:

- fine-tuning on that inventory context
- inventory embeddings
- external membership oracles
- verifier or rl-style training

the spec should support those workflows, not pretend to replace them.

### 7.2 it does not encode chemical validity tiers directly

`v2.1` is about structural representation and prompt conditioning. it does not by itself solve:

- `solv-2`
- `solv-3`
- confidence calibration

those belong to modeling and evaluation layers above the serialization format.

### 7.3 it does not require `self_report`

`self_report` is reserved as a clean place for future side outputs, but it is not part of the minimal core task object.

---

## 8. vocabulary requirements

any tokenizer implementing `v2.1` must support:

- standard smiles characters
- parentheses: `(` and `)`
- special tokens: `<sos>`, `<eos>`, `<pad>`, `<unk>`
- wrapper keywords: `task`, `spec`, `route`
- route keywords: `leaf`, `reaction`, `children`, `mol`
- prompt keywords: `query`, `stock`, `route_depth`, `route_steps`, `depth_class`, `steps_class`, `required_leaves`
- relation keywords: `in_stock`
- object keywords: `blob`
- bucket values: `short`, `medium`, `long`

---

## 9. summary

`v2.1` makes the format explicit without making it baroque.

the key decisions are:

- `query` names the prompt object
- typed objects are explicit
- route-tree `leaf` stays
- `required_leaves` constrains route leaves
- `route_depth` is maximum root-to-leaf reaction depth
- `route_steps` is introduced as a separate concept
- `stock` and `in_stock` are stock-relative context, not ontology
- `blob` is reserved as a future query object type
- `task/spec/route` make the full sample a real rooted tree

that should be enough to fix current representation problems while leaving a sane foundation for future work.
