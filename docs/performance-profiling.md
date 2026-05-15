# Training Performance Summary

## Scope

This note summarizes what we measured for `scripts/training/run-train.py` on:

- config: `data/logbooks/r4-causal-12x3-0x0-256-TLSe-muon-lr=1e-3/config.yaml`
- GPU: `NVIDIA A100-SXM4-40GB`
- precision: `bf16`
- dataset root: `data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5`

The goal was to establish an honest eager baseline, identify the real bottleneck, and determine whether `torch.compile` improves cost-per-token enough to justify its startup tax.

## Dataset Scale

- sequences: `1,674,144`
- tokens: `510,643,212`
- average sequence length: `305.02`
- microbatches per epoch: `11,954`
- optimizer steps per epoch (`grad_accum=10`): `~1,195.4`
- configured run budget: `20B` tokens, about `39.17` epochs / `46,835` optimizer steps

## Bottom Line

- `fp32` is not viable on this config; it OOMs on longer buckets.
- `bf16` eager is the correct no-compile baseline.
- The dataloader is not the bottleneck.
- The model is already using efficient fused SDPA kernels; there is no obvious cheap attention-backend win in the current code path.
- `torch.compile` is worthwhile for long uninterrupted runs, but only after accounting for a large cold-start tax.
- The best compile setting tested so far is:
  - persistent Inductor cache on `/home/ubuntu/ischemist`
  - `torch.compile(mode="default", dynamic=None)` via `--torch-compile`

## Honest Speed

### Eager bf16

Measured behavior:

- bounded run: `39` optimizer steps in `73.27 s`
- end-to-end throughput in that short run: `~233k tokens/s`
- steady-state training rate: `~1.5-1.7 s/step`

Practical epoch-scale interpretation:

- no meaningful first-epoch tax beyond normal startup
- epoch time: `~30-34 min / epoch`

### Compile bf16

There are two relevant compile numbers:

1. Full-mix long-run behavior, which shows whether compile is worth it at all
2. Shorter controlled A/B runs, which identify the best compile settings

#### Full-mix long-run result

On the earlier forced-dynamic compile path (`dynamic=True`), the long run showed:

- first epoch after a truly cold launch: `~32.5 min / epoch`
- subsequent epochs in one uninterrupted run: `~21.9 min / epoch`

That established the important decision point: compile can beat eager over multi-epoch runs.

#### Current best compile setting

After moving the compile cache to persistent storage and benchmarking compile knobs, the current winner is:

- `mode="default"`
- `dynamic=None` (`--torch-compile-dynamic auto`; now the launcher default)

Controlled 200-step benchmark with isolated persistent caches:

- `dynamic=True`, `mode=default`
  - cold: `870.59 s` for `200` steps
  - warm: `329.57 s` for `200` steps
- `dynamic=auto`, `mode=default`
  - cold: `711.22 s` for `200` steps
  - warm: `255.23 s` for `200` steps

Equivalent 200-step rates for the current winner:

- cold: `3.56 s/step`, `~120.8k tokens/s`
- warm: `1.28 s/step`, `~336.7k tokens/s`

These 200-step runs are not a substitute for a full epoch timing pass, but they are good enough to say that `dynamic=auto` is materially better than the old forced-dynamic compile path:

- cold 200-step time improved by `~18.3%`
- warm 200-step time improved by `~22.6%`

## Bottleneck

The bottleneck is GPU compute, not input I/O.

Measured per microbatch in eager bf16:

- dataloader wait: `0.214 ms`
- H2D transfer: `0.126 ms`
- forward: `55.876 ms`
- backward: `110.757 ms`
- optimizer step: `~88 ms` on real update microsteps

Kernel-level profile:

- attention backward: `~26%`
- Muon optimizer step: `~23%`
- elementwise `mul`: `~17%`
- attention forward: `~12%`
- GEMM (`aten::mm`): `~9%`

What this means:

- data loading is already warm and cheap
- backward is about `2x` forward
- Muon is a real secondary hotspot
- attention matters, but the end-to-end bottleneck is broader than just attention

## What We Tried

### Batch shape sweep

The current batch shape is already reasonable.

- current: `140 x 10`
- tested alternatives:
  - `156 x 9`
  - `160 x 9`
  - `168 x 8`

Result:

- `140 x 10` was already competitive
- larger microbatches did not improve throughput
- the more aggressive shape crossed back into instability / OOM territory

### Compile settings

What worked:

- persistent compile cache
- `dynamic=auto`, `mode=default`

What did not:

- `mode="reduce-overhead"`
  - failed before step `1`
  - hit a CUDAGraph output-overwrite error during backward
- `mode="max-autotune-no-cudagraphs"`
  - too expensive on startup
  - did not finish the cold 200-step pass within `20+ min`

### Bucket merging

Merging buckets only looks defensible for very rare tail buckets.

Current dataset-wide padding overhead: `~9.55%`

Adjacent merge simulations:

- `512 + 544`
  - padded-token overhead: `+0.118%`
  - quadratic attention proxy: `+0.319%`
- `544 + 600`
  - padded-token overhead: `+0.190%`
  - quadratic attention proxy: `+0.559%`
- `512 + 544 + 600 -> 600`
  - padded-token overhead: `+0.514%`
  - quadratic attention proxy: `+1.484%`

Not recommended:

- `392 + 488`
  - padded-token overhead: `+3.682%`
  - quadratic attention proxy: `+8.324%`
- `600 + 1216`
  - padded-token overhead: `+2.291%`
  - quadratic attention proxy: `+10.686%`

## Recommendations

### Recommended launch path

```bash
source scripts/training/set-cluster-env.sh
uv run accelerate launch --num_processes 1 scripts/training/run-train.py \
    --run-folder r4-causal-12x3-0x0-256-TLSe-muon-lr=1e-3 \
    --torch-compile
```

### Why this is the current recommendation

- it uses the persistent cache on `/home/ubuntu/ischemist`
- it defaults compile dynamic mode to `auto`
- it preserves the current, already-competitive batch shape
- it avoids compile modes that were either unstable or too expensive

### What still needs a clean follow-up benchmark

The one remaining gap is a fresh epoch-scale timing pass on the new winning compile setting (`dynamic=auto`, persistent cache). The current evidence is already strong enough to prefer it, but the exact first-epoch and subsequent-epoch times should be re-measured directly on that final setting before treating those numbers as settled.
