## performance notes

this folder is an append-only place for benchmark notes, profiler output summaries, and before/after numbers.

current notes:

- [`2026-05-14-training-pipeline.md`](/Users/morgunov/Developer/ischemist/project-ariadne/docs/performance/2026-05-14-training-pipeline.md)
  - cpu-side training pipeline audit before `scripts/training/run-train.py`
- [`2026-05-14-parser-inference.md`](/Users/morgunov/Developer/ischemist/project-ariadne/docs/performance/2026-05-14-parser-inference.md)
  - s-expression, route parsing, and `parse_synthesis_generation(...)` inference parsing audit
  - includes both kept general wins and reverted augmentation-specific experiments

conventions:

- prefer whole-corpus numbers when practical
- include sample size when not whole-corpus
- keep before/after values, not just claimed speedups
- note rejected experiments too, so we do not re-learn the same bad idea later
