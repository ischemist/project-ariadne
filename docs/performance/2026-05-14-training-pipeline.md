# training pipeline performance audit

date: `2026-05-14`

scope:

- cpu-side profiling before full training runs
- startup, dataset init, sampler init, `__getitem__`, collate, dataloader throughput
- some cuda-facing prep changes were made on laptop cpu, but not benchmarked on real cuda hardware yet

benchmark environment:

- local laptop cpu
- no cuda runs in this pass
- profiler helper: [`scripts/training/profile-training-pipeline.py`](/Users/morgunov/Developer/ischemist/project-ariadne/scripts/training/profile-training-pipeline.py)

dataset/config notes:

- real train lengths file had `4,601,896` sequences
- tokenizer vocab size was `74` (`max_id=73`)
- archived training configs still had `vocab_dim: 56`, which must be updated before real training/model-step runs

## code changes

- [`src/directmultistep/data/dataset.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/data/dataset.py)
  - reused indexed dataset file handles instead of reopening per `__getitem__`
  - added `.sexpr` -> `.sexpr.gz` fallback resolution
  - precomputed prompt lengths where available
  - single-allocation collate path returning `num_tokens`
  - vectorized `BucketSampler` with `numpy`
- [`src/directmultistep/training/runner.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/training/runner.py)
  - `persistent_workers=True` when workers are enabled
  - `pin_memory` only on cuda
- [`src/directmultistep/training/engine.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/training/engine.py)
  - `accelerator.autocast()`
  - `optimizer.zero_grad(set_to_none=True)`
  - fewer sync-heavy `.item()` calls
  - removed post-validation `torch.cuda.empty_cache()`
- [`src/directmultistep/model/components/decoder.py`](/Users/morgunov/Developer/ischemist/project-ariadne/src/directmultistep/model/components/decoder.py)
  - cached causal masks
  - cached position ids
  - bool attention masks

## measured results

### microbenchmarks

| component | before | after | change |
| --- | ---: | ---: | ---: |
| `BucketSampler` init on 4.6m lengths | `31.92s` | `0.19s` | `169x` faster |
| indexed dataset `__getitem__` (1024 random samples) | `36.61ms` | `30.54ms` | `16.6%` faster |
| collate, two `32`-example batches | `0.389ms` | `0.219ms` | `43.6%` faster |
| decoder mask-building proxy | baseline | optimized | `1.94x` faster |

### real data loader path

real train-augmented cold path:

- dataset inflate + index build + init: `4.88s`
- lengths load: `6.08ms`
- sampler init: `189.7ms`
- first batch, `num_workers=0`: `6.05ms`

steady-state dataloader:

- `num_workers=0`: `~8.96m tok/s`
- `num_workers=2`: `~10.52m tok/s`
- worker-spawn cost for `num_workers=2` first batch: `~1.42s`

### model-step proxy

archived `r3-causal-12x3-0x0-256`-shape cpu proxy, adjusted to the new vocab size:

- `~596ms/step` for a batch with `2224` tokens

## blockers found

- new tokenizer vocab: `74`
- old archived configs: `vocab_dim: 56`
- real v5 batches contained token ids up to `70`

that mismatch must be fixed before real training runs or cuda profiling, otherwise embedding lookup fails immediately.

## next recommended move

1. update training configs to `vocab_dim: 74`
2. rerun [`scripts/training/profile-training-pipeline.py`](/Users/morgunov/Developer/ischemist/project-ariadne/scripts/training/profile-training-pipeline.py) on a cuda machine with `--profile-model --device cuda:0`
3. only then resume `scripts/training/run-train.py`
