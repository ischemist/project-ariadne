import json

import pytest
import torch

from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.training.confidence import ConfidenceDataset, collate_confidence_examples, compute_confidence_loss
from tests.vocab import make_v21_vocab_config


@pytest.fixture
def sexpr_tokenizer() -> SExpressionTokenizer:
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(make_v21_vocab_config())
    return tokenizer


@pytest.mark.unit
def test_confidence_dataset_reads_jsonl_rows(tmp_path, sexpr_tokenizer: SExpressionTokenizer):
    path = tmp_path / "confidence.jsonl"
    path.write_text(
        json.dumps(
            {
                "sequence": "<sos> (task (spec (query (mol CCO))) (route (leaf (mol CCO)))) <eos>",
                "labels": {"route_valid": 1, "solv_0": 0},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = ConfidenceDataset(path, sexpr_tokenizer, ("route_valid", "solv_0"))

    assert len(dataset) == 1
    assert dataset[0]["input_ids"].dtype == torch.long
    assert dataset[0]["labels"].tolist() == [1.0, 0.0]


@pytest.mark.unit
def test_collate_confidence_examples_pads_and_tracks_prompt_length(sexpr_tokenizer: SExpressionTokenizer):
    first = torch.tensor(
        sexpr_tokenizer.encode("<sos> (task (spec (query (mol CCO))) (route (leaf (mol CCO)))) <eos>", False),
        dtype=torch.long,
    )
    second = torch.tensor(
        sexpr_tokenizer.encode(
            "<sos> (task (spec (query (mol CCO))) (route (reaction (mol CCO) (children (leaf (mol CC)))))) <eos>",
            False,
        ),
        dtype=torch.long,
    )

    batch = collate_confidence_examples(
        [
            {"input_ids": first, "labels": torch.tensor([1.0])},
            {"input_ids": second, "labels": torch.tensor([0.0])},
        ],
        pad_token_id=sexpr_tokenizer.pad_token_id,
        tokenizer=sexpr_tokenizer,
    )

    assert batch["input_ids"].shape == (2, second.size(0))
    assert batch["attention_mask"][0, first.size(0) :].sum().item() == 0
    assert batch["prompt_lengths"].tolist() == [
        sexpr_tokenizer.find_prompt_end_index(first.tolist()),
        sexpr_tokenizer.find_prompt_end_index(second.tolist()),
    ]


@pytest.mark.unit
def test_compute_confidence_loss_uses_bce_with_logits():
    logits_BL = torch.tensor([[0.0, 2.0], [-2.0, 0.5]])
    labels_BL = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    loss = compute_confidence_loss(logits_BL, labels_BL)

    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits_BL, labels_BL)
    assert torch.isclose(loss, expected)
