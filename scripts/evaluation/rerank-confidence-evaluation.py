"""
rerank a retrocast-scored evaluation with an ariadne confidence head.

example:
    uv run scripts/evaluation/rerank-confidence-evaluation.py \
        --evaluation-path data/logbooks/run/evaluations/retrocast_export/4-scored/bench/model/stock/evaluation.json.gz \
        --template-run-folder r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
        --checkpoint data/logbooks/confidence-t-parent/training/checkpoints/tokens_19957859414 \
        --output-dir data/logbooks/confidence-t-parent/evaluations/rerank-mkt-cnv-160 \
        --score-label solv_0
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from functools import partial
from pathlib import Path

import retrocast.io
import torch
import yaml
from retrocast.models.evaluation import Evaluation
from retrocast.workflow.analyze import analyze
from safetensors.torch import load_file
from torch.utils.data import DataLoader

from icariadne.data.io import load_vocab_config
from icariadne.data.prompt import SynthesisSpec, build_training_sequence
from icariadne.data.representation import RouteNode
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.model import IcAriadneV2, create_model
from icariadne.model.config import ModelConfig
from icariadne.model.utils import load_compatible_state_dict
from icariadne.training.confidence import ConfidenceDatasetItem, collate_confidence_examples
from icariadne.types import SmilesStr

BASE_DIR = Path(__file__).resolve().parents[2]
LOGBOOK_ROOT = BASE_DIR / "data" / "logbooks"
DEFAULT_LABELS = ("route_valid", "task_valid", "solv_0", "matches_acceptable")


def main() -> None:
    parser = argparse.ArgumentParser(description="rerank retrocast candidates with an ariadne confidence head")
    parser.add_argument("--evaluation-path", type=Path, required=True)
    parser.add_argument("--template-run-folder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", nargs="*", default=list(DEFAULT_LABELS))
    parser.add_argument("--score-label", default="solv_0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 10, 20, 50])
    parser.add_argument("--prefix-depth", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    labels = tuple(args.labels)
    if args.score_label not in labels:
        raise ValueError(f"--score-label must be one of --labels. got {args.score_label!r} vs {labels!r}")
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output_dir}. pass --overwrite to replace it.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    template_run_folder = _resolve_run_folder(args.template_run_folder)
    model_config, vocab_name = _load_model_config(template_run_folder, labels)
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config(vocab_name))
    assert tokenizer.vocab is not None

    model = create_model(model_config)
    state_dict = load_file(args.checkpoint / "model.safetensors", device="cpu")
    missing_keys, unexpected_keys = load_compatible_state_dict(model, state_dict)
    if missing_keys:
        print("weights not loaded from checkpoint:", missing_keys)
    if unexpected_keys:
        print("checkpoint weights not used by model:", unexpected_keys)

    device = torch.device(args.device)
    model.to(device)
    model.eval()

    evaluation = retrocast.io.load_evaluation(args.evaluation_path)
    scored_rows = list(_candidate_rows(evaluation, tokenizer, labels))
    confidence_scores = _score_rows(
        model=model,
        rows=scored_rows,
        label_index=labels.index(args.score_label),
        batch_size=args.batch_size,
        pad_token_id=tokenizer.vocab[tokenizer.pad_token],
        tokenizer=tokenizer,
        device=device,
        pooling=model_config.confidence_head_pooling,
    )
    reranked = rerank_evaluation(evaluation, confidence_scores)
    baseline_report = analyze(evaluation, ks=args.top_k, prefix_depths=args.prefix_depth, n_boot=args.n_boot)
    reranked_report = analyze(reranked, ks=args.top_k, prefix_depths=args.prefix_depth, n_boot=args.n_boot)

    retrocast.io.save_evaluation(reranked, args.output_dir / "evaluation.json.gz")
    retrocast.io.save_analysis_report(baseline_report, args.output_dir / "baseline-analysis.json.gz")
    retrocast.io.save_analysis_report(reranked_report, args.output_dir / "reranked-analysis.json.gz")
    _write_scores(args.output_dir / "confidence-scores.jsonl", confidence_scores)
    _write_manifest(
        args.output_dir / "manifest.json",
        args=args,
        template_run_folder=template_run_folder,
        labels=labels,
        n_scored=len(scored_rows),
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
    )
    _print_metric_delta(baseline_report.metrics, reranked_report.metrics, args.top_k, evaluation.metric_label)


def rerank_evaluation(evaluation: Evaluation, scores: dict[tuple[str, int], float]) -> Evaluation:
    reranked_targets = {}
    for target_id, target_result in evaluation.targets.items():
        candidates = sorted(
            target_result.candidates,
            key=lambda candidate: (-scores.get((target_id, candidate.rank), -math.inf), candidate.rank),
        )
        reranked_targets[target_id] = target_result.model_copy(
            update={
                "candidates": [
                    candidate.model_copy(update={"rank": reranked_rank})
                    for reranked_rank, candidate in enumerate(candidates, start=1)
                ]
            }
        )
    return evaluation.model_copy(update={"targets": reranked_targets})


def _candidate_rows(
    evaluation: Evaluation,
    tokenizer: SExpressionTokenizer,
    labels: tuple[str, ...],
) -> Iterable[tuple[str, int, ConfidenceDatasetItem]]:
    for target_id, target_result in evaluation.targets.items():
        for candidate in target_result.candidates:
            if candidate.route is None:
                continue
            route = RouteNode.from_retrocast_route(candidate.route)
            spec = SynthesisSpec._from_canon_str(query=SmilesStr(str(target_result.target.smiles)))
            token_ids = tokenizer.encode(build_training_sequence(route, spec), add_special_tokens=False)
            yield (
                target_id,
                candidate.rank,
                {
                    "input_ids": torch.tensor(token_ids, dtype=torch.long),
                    "labels": torch.zeros(len(labels), dtype=torch.float32),
                },
            )


def _score_rows(
    *,
    model: IcAriadneV2,
    rows: list[tuple[str, int, ConfidenceDatasetItem]],
    label_index: int,
    batch_size: int,
    pad_token_id: int,
    tokenizer: SExpressionTokenizer,
    device: torch.device,
    pooling: str,
) -> dict[tuple[str, int], float]:
    if not rows:
        return {}
    ids = [(target_id, rank) for target_id, rank, _ in rows]
    dataset = _ConfidenceItemsDataset([item for _, _, item in rows])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(
            collate_confidence_examples,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
        ),
    )
    scores: dict[tuple[str, int], float] = {}
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            logits_BL = model.confidence_logits(
                input_ids_BL=batch["input_ids"].to(device),
                padding_mask_BL=batch["attention_mask"].to(device),
                prompt_lengths_B=batch["prompt_lengths"].to(device),
                pooling=pooling,
            )
            batch_scores = torch.sigmoid(logits_BL[:, label_index]).detach().cpu().tolist()
            for idx, score in enumerate(batch_scores):
                scores[ids[offset + idx]] = float(score)
            offset += len(batch_scores)
    return scores


class _ConfidenceItemsDataset(torch.utils.data.Dataset[ConfidenceDatasetItem]):
    def __init__(self, rows: list[ConfidenceDatasetItem]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> ConfidenceDatasetItem:
        return self.rows[index]


def _write_scores(path: Path, scores: dict[tuple[str, int], float]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for (target_id, rank), score in sorted(scores.items()):
            f.write(json.dumps({"target_id": target_id, "rank": rank, "confidence_score": score}) + "\n")


def _write_manifest(
    path: Path,
    *,
    args: argparse.Namespace,
    template_run_folder: Path,
    labels: tuple[str, ...],
    n_scored: int,
    missing_keys: list[str],
    unexpected_keys: list[str],
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "action": "scripts/evaluation/rerank-confidence-evaluation.py",
                "evaluation_path": str(args.evaluation_path),
                "template_run_folder": str(template_run_folder),
                "checkpoint": str(args.checkpoint),
                "labels": list(labels),
                "score_label": args.score_label,
                "n_scored_candidates": n_scored,
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
            },
            f,
            indent=2,
        )
        f.write("\n")


def _print_metric_delta(baseline: dict, reranked: dict, ks: list[int], metric_label: str) -> None:
    for k in ks:
        name = f"acceptable_reconstruction_top_{k}[{metric_label}]"
        if name not in baseline or name not in reranked:
            continue
        before = baseline[name].value
        after = reranked[name].value
        print(f"{name}: {before:.4f} -> {after:.4f} ({after - before:+.4f})")


def _resolve_run_folder(run_folder: Path) -> Path:
    if run_folder.is_absolute():
        return run_folder
    return LOGBOOK_ROOT / run_folder


def _load_model_config(run_folder: Path, labels: tuple[str, ...]) -> tuple[ModelConfig, str]:
    config_path = run_folder / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    model_config = ModelConfig.model_validate(config_dict["model"])
    model_config = model_config.model_copy(update={"confidence_head_labels": labels})
    return model_config, str(config_dict["data"]["vocab_name"])


if __name__ == "__main__":
    main()
