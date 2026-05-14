# parser and inference performance audit

date: `2026-05-14`

scope:

- whole-corpus s-expression parsing
- route materialization in [`src/directmultistep/data/representation.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/representation.py)
- actual inference entrypoint parsing via [`parse_synthesis_generation(...)`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/prompt.py:543)

corpus used:

- `data/processed/retrocast/paroutes/v2026-05-12/reaction-holdout-n1-n5/train-sequences-T-TL-TLSe-TSe/train-augmented.sexpr.gz`
- `4,601,896` sequences

the training file lines are full generations:

- `<sos> (task (spec ...) (route ...)) <eos>`

so benchmarks distinguish:

- generic full-task parsing
- route subtree extraction + `RouteNode` materialization
- route-only parsing on extracted route strings
- actual `parse_synthesis_generation(...)`

## code changes kept

- [`src/directmultistep/data/representation.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/representation.py:263)
  - fast-path lookup for canonical `mol` / `children` positions
  - `_parse_molecule_tree(...)` now appends into a shared parts buffer
  - `_flatten_to_smiles(...)` now uses `_append_smiles_parts(...)` instead of nested `join(...)` churn
  - `_parse_children_tree(...)` simplified
- [`src/directmultistep/data/prompt.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/prompt.py:409)
  - query smiles canonicalized once
  - required leaves canonicalized once
  - `_spec_from_dict(...)` now uses `_from_canon_str(...)`

## rejected experiments

these were tried and reverted after measurement:

- custom one-pass generic parser in `sexpr.py`
  - slower than the boring `replace/split` parser on real data
- direct route-specific parser for `RouteNode.from_s_expr(...)`
  - slower than generic parse + tree interpretation on real route strings

keep this here so we do not romanticize them later.

## whole-corpus timings

### loading only

before optimization pass:

- plain sequential load only: `1.95s` total, `0.423us/seq`
- gzip sequential load only: `2.04s` total, `0.442us/seq`

loading was basically noise compared with parsing.

### generic full-task parse

| metric | before | after | change |
| --- | ---: | ---: | ---: |
| total time | `138.34s` | `133.75s` | `3.3%` faster |
| time per sequence | `30.06us` | `29.07us` | `3.3%` faster |

### full route pipeline on full task strings

pipeline:

1. strip `<sos>` / `<eos>`
2. `sexpr.parse(...)` full task
3. find `(route ...)`
4. `RouteNode.from_s_expr_tree(...)`

| metric | before | after | change |
| --- | ---: | ---: | ---: |
| total time | `190.99s` | `181.51s` | `5.0%` faster |
| time per sequence | `41.50us` | `39.44us` | `5.0%` faster |

derived representation-side overhead:

- before: `11.44us/seq`
- after: `10.38us/seq`
- about `9.3%` faster

## route-only parse, apples-to-apples

sample:

- `100,000` extracted route strings

comparison vs checkpoint code:

| metric | before | after | change |
| --- | ---: | ---: | ---: |
| total time | `2.374s` | `2.163s` | `9.8%` faster |
| time per sequence | `23.74us` | `21.63us` | `9.8%` faster |

## actual inference entrypoint

entrypoint:

- [`parse_synthesis_generation(...)`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/prompt.py:543)

sample:

- `50,000` generations

progress across rounds:

| version | total time | time per sequence | change vs previous | change vs baseline |
| --- | ---: | ---: | ---: | ---: |
| baseline | `12.082s` | `241.65us` | - | - |
| round 1: remove redundant canonicalization | `7.887s` | `157.74us` | `34.7%` faster | `34.7%` faster |
| round 2: cache canonicalization in generation parsing | `2.030s` | `40.60us` | `74.3%` faster | `83.2%` faster |

round 1 was mostly from avoiding duplicate rdkit work in prompt/spec parsing.

round 2 added a local cache around smiles canonicalization for generation parsing and was extremely effective on augmented retrocast data.

50k-sample cache stats for round 2:

- `hits=82,169`
- `misses=3,723`
- hit rate: `95.7%`

## hotspot snapshots

### full route pipeline before optimization

whole-corpus split:

- generic `sexpr.py`: about `72%`
- `representation.py` route interpretation: about `28%`

100k cProfile highlights before optimization:

- `sexpr._parse_list`: `3.50s` self time
- `sexpr._parse_expr`: `1.98s`
- `representation._parse_molecule_tree`: `0.666s`
- `representation._flatten_to_smiles`: `0.639s`
- `representation._find_node_by_keyword`: `0.239s`

### parse_synthesis_generation after current optimization

20k cProfile highlights after optimization:

- `sexpr._parse_list`: `0.729s`
- `sexpr._parse_expr`: `0.413s`
- `representation._append_smiles_parts`: `0.288s`
- `prompt._parse_query_field`: `0.014s`
- `representation._parse_molecule_tree`: `0.099s`
- `prompt._parse_required_leaves_field`: no longer a top-level hotspot after caching

20k-sample cache stats in the profiler run:

- `hits=32,812`
- `misses=1,602`

current reading:

- generic `sexpr.py` is still the biggest single tax in full-task parsing
- route-tree materialization is now the next largest non-`sexpr` cost
- the remaining prompt-side parsing costs are much smaller after caching

## next target

the next round should focus specifically on `parse_synthesis_generation(...)`, not route-only parsing in isolation.

the likely profitable direction is:

1. avoid building a full generic task AST when we only need `spec` fields and the route subtree
2. preserve exact error behavior only where it matters
3. keep whole-corpus and entrypoint-level before/after numbers for every experiment
