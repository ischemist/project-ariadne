"""
build confidence-head jsonl data from a retrocast scored evaluation.

example:
    uv run scripts/curation/build-confidence-corpus.py \
        --evaluation-path data/logbooks/run/evaluations/retrocast_export/4-scored/eval/model/score=plain/evaluation.json.gz \
        --output-path data/confidence/run-candidates.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import retrocast.io
from retrocast.models.evaluation import CheckStatus, ScoredCandidate, Tier

from icariadne.data.prompt import SynthesisSpec, build_training_sequence
from icariadne.data.representation import RouteNode
from icariadne.types import SmilesStr

DEFAULT_LABELS = ("route_valid", "task_valid", "solv_0", "matches_acceptable")


def main() -> None:
    parser = argparse.ArgumentParser(description="build confidence-head dataset from retrocast evaluation output")
    parser.add_argument("--evaluation-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--labels", nargs="*", default=list(DEFAULT_LABELS), choices=DEFAULT_LABELS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_path.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output_path}. pass --overwrite to replace it.")

    evaluation = retrocast.io.load_evaluation(args.evaluation_path)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    skipped_without_route = 0
    label_totals = {label: 0 for label in args.labels}

    open_output = gzip.open if args.output_path.suffix == ".gz" else open
    with open_output(args.output_path, "wt", encoding="utf-8") as f:
        for target_id, target_result in evaluation.targets.items():
            for candidate in target_result.candidates:
                if candidate.route is None:
                    skipped_without_route += 1
                    continue

                route = RouteNode.from_retrocast_route(candidate.route)
                spec = SynthesisSpec._from_canon_str(query=SmilesStr(str(target_result.target.smiles)))
                labels = _labels_for_candidate(candidate, args.labels)
                row = {
                    "target_id": target_id,
                    "rank": candidate.rank,
                    "sequence": build_training_sequence(route, spec),
                    "labels": labels,
                }
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                total_rows += 1
                for label, value in labels.items():
                    label_totals[label] += int(value)

    manifest_path = args.output_path.with_suffix("").with_suffix(".manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "action": "scripts/curation/build-confidence-corpus.py",
                "evaluation_path": str(args.evaluation_path),
                "output_path": str(args.output_path),
                "labels": args.labels,
                "total_rows": total_rows,
                "skipped_without_route": skipped_without_route,
                "positive_counts": label_totals,
            },
            f,
            indent=2,
        )
        f.write("\n")

    print(f"wrote {args.output_path}")
    print(f"total rows: {total_rows}")
    print(f"skipped candidates without routes: {skipped_without_route}")
    print(f"positive counts: {label_totals}")


def _labels_for_candidate(candidate: ScoredCandidate, label_names: list[str]) -> dict[str, int]:
    route_valid = candidate.tier_result(Tier.ZERO).status == CheckStatus.PASS
    task_valid = candidate.constraints.status == CheckStatus.PASS
    values = {
        "route_valid": route_valid,
        "task_valid": task_valid,
        "solv_0": route_valid and task_valid,
        "matches_acceptable": bool(candidate.matches_acceptable),
    }
    return {label: int(values[label]) for label in label_names}


if __name__ == "__main__":
    main()
