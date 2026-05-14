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

status:

- current default code keeps only the general wins:
  - redundant canonicalization removal
  - local smiles canonicalization cache
  - representation-side tree/materialization cleanup
- the more aggressive `spec` / `route` substring extraction and parsed-subtree caches were benchmarked, documented below, and then reverted because they overfit augmented retrocast duplication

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

50k-sample progression:

| version | total time | time per sequence | change vs previous | change vs baseline |
| --- | ---: | ---: | ---: | ---: |
| baseline | `12.082s` | `241.65us` | - | - |
| round 1: remove redundant canonicalization | `7.887s` | `157.74us` | `34.7%` faster | `34.7%` faster |
| round 2: cache canonicalization in generation parsing | `2.030s` | `40.60us` | `74.3%` faster | `83.2%` faster |

200k-sample progression:

| version | time per sequence | change vs previous |
| --- | ---: | ---: |
| round 2: canonicalization cache only | `43.91us` | - |
| round 3 experiment: cached spec/route parse with fast task extraction | `18.23us` | `2.41x` faster |

round 1 was mostly from avoiding duplicate rdkit work in prompt/spec parsing.

round 2 added a local cache around smiles canonicalization for generation parsing and was extremely effective on augmented retrocast data.

after reverting round 3 and rerunning the current default code on a fresh 50k sample, the entrypoint measured `41.04us/seq`, which is consistent with the round-2 regime.

round 3 avoided whole-task AST parsing on the hot path. instead it:

1. strips special tokens
2. extracts `(spec ...)` and `(route ...)` directly from the canonical rooted task string
3. parses cached spec expressions and cached route expressions separately
4. falls back to the old full-task AST path only on malformed input

that experiment was later REMOVED from the default code path. it was fast, but the win depended heavily on augmented-data duplication:

- full generations: `24.6%` duplicates
- specs: `75.6%` duplicates
- routes: `89.9%` duplicates
- queries: `96.6%` duplicates

50k-sample cache stats for round 2:

- `hits=82,169`
- `misses=3,723`
- hit rate: `95.7%`

200k-sample cache stats for round 3:

- spec cache: `151,265` hits / `48,735` misses
- route cache: `179,771` hits / `20,229` misses
- smiles cache: `70,173` hits / `13,593` misses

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

### parse_synthesis_generation after reverted round 3 experiment

20k cProfile highlights after optimization:

- `prompt._extract_task_spec_and_route`: `0.172s`
- `sexpr._parse_list`: `0.106s`
- `sexpr._parse_expr`: `0.060s`
- `representation._append_smiles_parts`: `0.040s`
- `representation._parse_molecule_tree`: `0.011s`
- `prompt._parse_query_field`: `0.004s`
- `prompt._parse_required_leaves_field`: `0.004s`

20k-sample cache stats in the profiler run:

- spec cache: `15,062` hits / `4,938` misses
- route cache: `17,945` hits / `2,055` misses
- smiles cache: `6,893` hits / `1,602` misses

reading from that experiment:

- task-wrapper extraction is now the biggest pure-python local cost
- among actual parsing work, the remaining tax is mostly cache misses in `sexpr.py`
- route-tree materialization is now small but still measurable

## duplication profile on augmented retrocast data

50k sample:

- full generations: `24.6%` duplicates
- specs: `75.6%` duplicates
- routes: `89.9%` duplicates
- queries: `96.6%` duplicates

this is why spec/route-level caching helped so much on this corpus, and also why it was judged too non-general to keep as the default inference path before we have real generation logs.

## next target

the next round should focus specifically on `parse_synthesis_generation(...)`, not route-only parsing in isolation.

the likely profitable direction is:

1. only pursue another change if it either beats the current default `~41us/seq` path on real samples without relying on augmentation-specific duplication, or clearly justifies reintroducing a more specialized fast path
2. preserve exact error behavior on malformed input via fallback when practical
3. keep whole-corpus and entrypoint-level before/after numbers for every experiment

rejected follow-ups after round 3:

- full-generation cache
  - faster on duplicated retrocast samples (`~6.8%`), but too dataset-specific to be the default next move
- custom one-pass task extractor
  - slower than the accepted fast extractor
- parsed `spec` / `route` subtree caches as the default inference path
  - great on augmented retrocast, but reverted from the default code path until we can validate against real generation distributions
