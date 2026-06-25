# depth/cot experiment plan

## current read

plain tl rows do not teach `target -> route_depth` because the spec is masked from the ordinary lm loss. they teach `route | target, route_depth`. that is still useful, but it will only transfer to t prompts if the route-side distribution changes enough, or if we also include t/direct metadata rows.

so, yes: relax prompt masking, but only as an ablation. the default should be targeted prompt-side supervision on `(route_depth n)` / `(route_steps n)`, not full prompt lm. full prompt ce mostly teaches query-smiles reconstruction and syntax, which may be cheap but is not the core bug.

the prior logbook strongly suggests:

- oracle tl helps, so the generator can use correct depth.
- predicted depth and depth-mixed beams are not good enough yet.
- remaining-depth and route-local depth losses are learnable but did not transfer.
- direct query-to-depth rows were the first clear target-to-depth signal, but direct-only training damaged route generation.
- the likely useful region is route-heavy training with explicit direct metadata supervision and regular t-route gates.

## literature hooks

- direct route generation is a real baseline, not sci-fi: directmultistep trains transformers to generate full routes as strings and supports route-length/starting-material variants. <https://arxiv.org/abs/2405.13983>
- retrosynformer frames multistep synthesis as sequential decision modeling, which makes first-disconnection quality and route-level reward shaping natural objects. <https://pubs.rsc.org/en/content/articlehtml/2026/dd/d5dd00153f>
- scratchpad work says intermediate computation can help transformers, but only when the scratchpad is structurally aligned with the task. generic depth labels are probably too weak. <https://openreview.net/forum?id=iedYJm92o0a>
- pause-token and latent-cot work argues for extra computation before committing to the next token, but it has to be trained into the model. inference-only `(route_depth` prompting is unsurprisingly cope. <https://arxiv.org/abs/2310.02226> and <https://arxiv.org/abs/2412.06769>
- process supervision is the right analogy for route-local signals, but the previous remaining-depth runs show dense labels can still fail to transfer if the supervised process is not the bottleneck. <https://arxiv.org/abs/2305.20050>
- ordinal regression losses such as coral are relevant because depth/steps are ordered, not nominal. <https://arxiv.org/abs/1901.07884>
- beam-search optimization and minimum-risk training are the right family if token ce keeps preserving local likelihood while losing top-k route behavior. <https://aclanthology.org/D16-1137/> and <https://arxiv.org/abs/1512.02433>
- alphafold 2 is the useful analogy for intermediate losses, masked auxiliary prediction, recycling, confidence heads, and consistency constraints on pair representations. <https://doi.org/10.1038/s41586-021-03819-2>
- alphafold 3 is the useful analogy for multiscale denoising, confidence/ranking heads, hallucination reduction by cross-distillation, and stage-wise training. <https://doi.org/10.1038/s41586-024-07487-w>
- riccardo de santi's recent work is mostly about constrained/reward-guided flow adaptation, active expansion, and density control. translation: use verifiers/rewards to move the route distribution, not just supervised token ce. <https://www.riccardodesanti.com/> and <https://openreview.net/forum?id=XZuDFOh91e>
- the scholar id `twWX2LIAAAAJ` resolves afaict to andrew gordon wilson. relevant hooks are deep ensembles, mode connectivity, swag, and bayesian uncertainty. translation: multi-seed/checkpoint soups and uncertainty-guided beam allocation are not garnish; they are diagnostics for brittle depth learning. <https://cims.nyu.edu/~andrewgw/deepensembles/> and <https://arxiv.org/abs/1802.10026>

## implemented knobs

these are additive yaml sections in `TrainConfig`; old configs remain valid.

- `direct_spec_field_ce`: restores ce on spec field value tokens, including direct metadata-only rows.
- `prompt_ce`: low-weight ce on normally masked prompt tokens. use as a control; do not start here unless checking prompt-masking pathology.
- `route_prefix_ce`: extra ce on the first `n_tokens` after the route boundary. this upweights the root-disconnection region without touching the full tree.
- `numeric_spec_field_aux`: single-digit losses over candidate values for fields like `route_depth`; supports categorical ce, soft ordinal ce, expected-value mse, cumulative-threshold bce, and pairwise ordinal margin.

`scripts/training/prepare-depth-cot-run.py` can stamp all of these sections from cli flags.

## ten hypotheses

1. single-step rows barely helped because they were drowned. oversampling or bucket-restricted continuation should expose whether l=1 transfer exists at all.
2. tl underperforms because prompt values are masked. direct field ce should improve `p(route_depth | target)` faster than ordinary tl.
3. depth is ordered, not categorical. cumulative/ordinal/margin losses should help `2 < 3 < 4 < 5` even if categorical ce plateaus.
4. total route steps may be the better scalar than depth. steps encodes reaction count and may correlate with route complexity more smoothly.
5. root choice is the bottleneck. route-prefix ce should move t top-k more than whole-route depth losses if this is true.
6. full prompt unmasking may be neutral or harmful. if it helps, the old masking policy is too severe; if it hurts, targeted field losses were the correct exiguous intervention.
7. synthetic arithmetic may validate counting capacity without helping chemistry. useful as a sanity test, not as a mainline bet.
8. af2-style intermediate supervision suggests route-local self-consistency losses: predicted depth/steps should match parsed generated route depth/steps, but only after route quality is stable.
9. af3-style confidence/ranking suggests selecting among stochastic route samples by predicted validity/root correctness, then distilling the selected outputs back into sft.
10. de-santi-style constrained adaptation suggests sequential fine-tuning against verifier rewards: keep moving the route distribution under solvability/root-valid constraints instead of assuming supervised ce is enough.
11. wilson-style ensembles/mode connectivity suggest running paired seeds and checkpoint soups early. if depth learning is real, it should survive soup/ensemble averaging; if not, it is probably local memorization.

## aux loss menu

implemented now:

- direct spec-field ce: `ce(depth token | target/spec prefix)`.
- masked prompt ce: low-weight prompt reconstruction.
- route-prefix ce: overweight first route tokens/root setup.
- numeric categorical ce over legal values.
- soft ordinal ce with targets proportional to `exp(-|candidate - target| / tau)`.
- expected-value mse over `sum p(value) * value`.
- cumulative threshold bce: learn `depth > 1`, `depth > 2`, etc.
- pairwise ordinal margin: target logit should beat farther wrong values by larger margins.
- pairwise preference loss: dpo/hinge-style ranking for positive root candidates over failed roots.
- grouped minimum-risk loss: softmax over candidate routes per target, minimizing expected negative verifier reward.

planned/future if first wave is flat:

- root contrastive ranking: loss kernel exists in `icariadne.training.preference`; still needs generated failed-root pair artifacts.
- parsed-route consistency: corpus builder can emit `direct_depth`, `direct_steps`, and `direct_depth_steps` rows from any parsed route corpus.
- verifier minimum-risk training: offline loss kernel exists; online grpo already exists in `icariadne.rl`.
- confidence head/distillation: optional model head plus retrocast-corpus/head-only/rerank scripts are now in place; distillation back into sft is still future work.
- checkpoint soup/ensemble sweep: `scripts/training/soup-checkpoints.py` can average compatible checkpoints.

## first gpu wave

priority is to test whether single-step rows can move t performance when they are not drowned.

### corpus a: t parent plus oversampled n5 single-step rows

```bash
uv run scripts/curation/build-depth-cot-corpus.py \
  --base-sequence-file data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/trainval-sequences-T/training-augmented.sexpr.gz \
  --n5-reactions-dir data/retrocast/training/paroutes/v2026-06-05/n5-single-step-reactions \
  --output-dir data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/trainval-sequences-T-n5-ss-t-depth-steps-direct-x8 \
  --copy-base \
  --single-step-repeat 8 \
  --single-step-modes t depth steps depth_steps direct_depth direct_steps \
  --write-buckets
```

this creates six views of each single-step reaction:

- t: route-side root-disconnection transfer to t prompts.
- depth: old tl-style l=1 conditioning.
- steps: same idea but with total reaction count.
- depth_steps: both metadata fields.
- direct_depth/direct_steps: metadata-only rows whose numeric values receive loss through `direct_spec_field_ce`.

### run a1: direct ce, low-lr continuation from t-only reaction-holdout parent

```bash
uv run scripts/training/prepare-depth-cot-run.py \
  --template-run-folder r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
  --run-name r4-causal-24x3-0x0-256-tv-rea-T-n5-ss-t-depth-steps-direct-x8-cew20-from20b-muon-lr=3e-5 \
  --train-file trainval-sequences-T-n5-ss-t-depth-steps-direct-x8/training-augmented.sexpr.gz \
  --initial-weights-path data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3/training/checkpoints/tokens_19957859414 \
  --total-tokens 100000000 \
  --muon-lr 3e-5 \
  --adam-lr 3e-5 \
  --direct-field-ce-fields route_depth route_steps \
  --direct-field-ce-weight 20 \
  --numeric-field-aux-fields route_depth \
  --numeric-field-cumulative-bce-weight 0.25 \
  --numeric-field-pairwise-margin-weight 0.05 \
  --route-prefix-ce-weight 0.25 \
  --route-prefix-ce-n-tokens 32 \
  --write-evals
```

```bash
source scripts/training/set-cluster-env.sh
uv run accelerate launch --mixed_precision bf16 --dynamo_backend no --num_processes 1 \
  scripts/training/run-train.py \
  --run-folder r4-causal-24x3-0x0-256-tv-rea-T-n5-ss-t-depth-steps-direct-x8-cew20-from20b-muon-lr=3e-5
```

evaluate latest and every 25m continuation tokens:

```bash
uv run scripts/evaluation/run-bench.py \
  data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-n5-ss-t-depth-steps-direct-x8-cew20-from20b-muon-lr=3e-5/evaluations/rc-mkt-cnv-160-prompt=t.yaml \
  --device cuda:0
```

### immediate ablations

only run these if a1 preserves route quality through 25m tokens.

- a2: same corpus, no direct ce. isolates oversampled l=1 route-side transfer.
- a3: same corpus, direct ce weight 5. checks whether cew20 is too distorting.
- a4: repeat x2 and x16. establishes dose response instead of cargo-culting x8.
- a5: depth-only direct rows vs steps-only direct rows. tests whether route_steps is a better scalar than route_depth.
- a6: route-prefix ce only. tests root bottleneck pressure without numeric supervision.
- a7: numeric ordinal only. `cumulative_bce_weight=0.5`, no direct ce. tests whether ordinal pressure alone can teach depth order.
- a8: prompt ce low weight, `prompt_ce.weight=0.02`. control for prompt masking relaxation.
- a9: direct field ce on all prompts, not just direct rows. tests whether normal tl prompts need explicit value-token loss too.
- a10: two seeds for the best of a1/a6/a7. stop pretending one seed proves anything if the effect is small.

## gates

do not trust a run just because metadata loss goes down.

must report:

- regular `mkt-cnv-160` prompt=t top-1/top-10/top-50 vs parent.
- oracle tl on `mkt-cnv-160-depth`, scored both as depth-constrained and plain route reconstruction.
- route-valid/solv-0 movement, because posttraining can preserve top-k while damaging validity.
- root top-k if available in the retrocast report; the paper says root selection is the bottleneck.
- direct spec-field ce token count in metrics, to confirm direct rows are live.

kill criteria:

- if t top-10 drops by more than 2 points at 25m and direct-depth does not improve materially, stop that branch.
- if tl improves but t does not, keep it as evidence about conditioning but do not call it cot.
- if route_steps beats route_depth, pivot to steps-first experiments.

## eval optimization sweep

`mkt-cnv-160` with the 24-layer model is slow enough that eval settings are part of the experiment. generated eval configs now stamp `beam_search.batch_size=4` by default; override down if the gpu says no.

first profile static beam before doing model-side changes:

```bash
uv run scripts/evaluation/run-bench.py \
  data/logbooks/RUN/evaluations/rc-mkt-cnv-160-prompt=t.yaml \
  --device cuda:0 \
  --batch-size 4 \
  --profile-generation \
  --recalculate
```

summarize:

```bash
uv run scripts/evaluation/summarize-generation-profile.py \
  data/logbooks/RUN/evaluations/retrocast_export/2-raw/MODEL/rc-mkt-cnv-160-prompt=T/generation_profile.jsonl
```

then test fixed-cutoff dynamic beam as an eval optimization, not as a new architecture:

```bash
uv run scripts/evaluation/run-bench.py \
  data/logbooks/RUN/evaluations/rc-mkt-cnv-160-prompt=t.yaml \
  --device cuda:0 \
  --beam 50 \
  --batch-size 4 \
  --prune-after-tokens 48 \
  --continuation-beam 10 \
  --profile-generation
```

caveat: `beam=50-prune48-to10` only produces 10 final candidates. compare top-1/top-10, not top-50. if this preserves top-10 while reducing wall/memory, sweep `prune_after_tokens in {24, 48, 96}` and `continuation_beam in {10, 20}`. if top-10 falls, the root-prefix assumption is wrong or the cutoff is too early.

## second wave ideas

- root-action ce: upweight only the first root child headers, not whole subtrees. this is closer to the measured bottleneck than route depth.
- root contrastive: for the same target, rank the benchmark root children above roots sampled from failed beam outputs.
- minimum-risk continuation: sample/beam routes, score with retrocast, and update against top-k/solv loss instead of token ce.
- quiet scratchpad: train a hidden/direct field like `(route_plan (steps 3) (branching 2) ...)` but strip it at eval unless it beats t.
- pause tokens before the route wrapper. needs vocab/checkpoint expansion, so not wave one.
- synthetic tree arithmetic only as a sanity probe. if it works, it proves the model can learn counting; if it helps chemistry, i will be pleasantly surprised.
- daggger-ish root aggregation: decode roots from the current model, label viable ones with retrocast/reference overlap, then add corrective root rows.

## confidence-head fallback

use this if a normal sft continuation is neutral but the beam contains useful candidates that need better ordering.

```bash
uv run scripts/curation/build-confidence-corpus.py \
  --evaluation-path data/logbooks/RUN/evaluations/retrocast_export/4-scored/BENCH/MODEL/STOCK/evaluation.json.gz \
  --output-path data/confidence/RUN-BENCH-STOCK-confidence.jsonl.gz
```

```bash
uv run scripts/training/train-confidence-head.py \
  --template-run-folder r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
  --checkpoint data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3/training/checkpoints/tokens_19957859414 \
  --dataset data/confidence/RUN-BENCH-STOCK-confidence.jsonl.gz \
  --output-dir data/logbooks/RUN-confidence-head/training/checkpoints/tokens_19957859414 \
  --labels route_valid task_valid solv_0 matches_acceptable
```

```bash
uv run scripts/evaluation/rerank-confidence-evaluation.py \
  --evaluation-path data/logbooks/RUN/evaluations/retrocast_export/4-scored/BENCH/MODEL/STOCK/evaluation.json.gz \
  --template-run-folder r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
  --checkpoint data/logbooks/RUN-confidence-head/training/checkpoints/tokens_19957859414 \
  --output-dir data/logbooks/RUN-confidence-head/evaluations/rerank-BENCH-STOCK \
  --score-label solv_0
```

this does not change generator weights. it tests whether retrocast-labeled sequence confidence can rescue top-k ordering before we spend time distilling ranked candidates back into sft.

## current bet

most likely win is not "the model learns that 4 = 2 x 2" in any deep sense. more likely, oversampled single-step t rows improve root disconnection priors, while direct depth/steps rows become a weak calibration regularizer. if a real t top-k gain appears, it probably comes from the former.
