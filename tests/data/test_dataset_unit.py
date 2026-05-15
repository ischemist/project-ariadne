import gzip
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from directmultistep.data.dataset import (
    BucketSampler,
    DatasetItem,
    IndexedSequenceDataset,
    StreamedSequenceDataset,
    collate_synthesis_routes,
    ensure_uncompressed_sequence_file,
)

# --- fixtures for streaming dataset tests ---


@pytest.fixture
def gzipped_sequences_path(tmp_path: Path) -> str:
    """creates a temporary gzipped file with test sequences and returns its Path."""
    # arrange: define content, including an empty line and one with trailing whitespace
    content = [
        "(task (spec (query (mol C))))",
        "(task (spec (query (mol CC))) (route (leaf (mol CC))))",
        "",  # this line should be skipped
        "(task (spec (query (mol CCC))))  ",  # this should be stripped
    ]
    raw_text = "\n".join(content)

    # act: write to a gzipped file
    gz_path = tmp_path / "test_sequences.txt.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        f.write(raw_text)

    return str(gz_path)


@pytest.fixture
def valid_manifest_path(tmp_path: Path) -> Path:
    """creates a temporary manifest file with the expected key."""
    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"total_sequences": 1234}, f)
    return manifest_path


@pytest.fixture
def malformed_manifest_path(tmp_path: Path) -> Path:
    """creates a temporary manifest file that is missing the expected key."""
    manifest_path = tmp_path / "manifest_malformed.json"
    with open(manifest_path, "w") as f:
        json.dump({"some_other_key": 5678}, f)
    return manifest_path


@pytest.fixture
def uncompressed_sequences_path(tmp_path: Path) -> Path:
    """creates a temporary uncompressed text file and returns its path."""
    # arrange: define content, including an empty line and one with trailing whitespace
    content = [
        "(task (spec (query (mol C))))",  # line 0
        "(task (spec (query (mol CC))) (route (leaf (mol CC))))",  # line 1
        "",  # line 2, should be tokenized to empty tensor
        "(task (spec (query (mol CCC))))  ",  # line 3, should be stripped
    ]
    raw_text = "\n".join(content)

    # act: write to a plain text file
    txt_path = tmp_path / "test_sequences.txt"
    txt_path.write_text(raw_text, encoding="utf-8")

    return txt_path


class TestStreamedSequenceDataset:
    @pytest.mark.unit
    def test_streamed_dataset_yields_correct_sequences(self, gzipped_sequences_path, tokenizer):
        """verifies the dataset correctly reads, strips, tokenizes, and yields sequences."""
        # arrange
        dataset = StreamedSequenceDataset(data_path=gzipped_sequences_path, tokenizer=tokenizer)

        # expected tokenizations (without special tokens, as per implementation)
        expected_ids = [
            tokenizer.encode("(task (spec (query (mol C))))", add_special_tokens=False),
            tokenizer.encode("(task (spec (query (mol CC))) (route (leaf (mol CC))))", add_special_tokens=False),
            tokenizer.encode("(task (spec (query (mol CCC))))", add_special_tokens=False),  # whitespace stripped
        ]

        # act
        # consume the iterator to get all yielded items
        results = list(dataset)

        # assert
        assert len(results) == 3  # verifies the empty line was skipped
        assert torch.equal(results[0]["input_ids"], torch.tensor(expected_ids[0], dtype=torch.long))
        assert torch.equal(results[1]["input_ids"], torch.tensor(expected_ids[1], dtype=torch.long))
        assert torch.equal(results[2]["input_ids"], torch.tensor(expected_ids[2], dtype=torch.long))

    @pytest.mark.contract
    def test_streamed_dataset_item_contract(self, gzipped_sequences_path, tokenizer):
        """verifies the structure, shape, and dtype of a single streamed item."""
        # arrange
        dataset = StreamedSequenceDataset(data_path=gzipped_sequences_path, tokenizer=tokenizer)

        # act
        # get just the first item from the stream
        item = next(iter(dataset))
        input_ids_T = item["input_ids"]

        # assert
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert isinstance(input_ids_T, torch.Tensor)
        assert input_ids_T.ndim == 1
        assert input_ids_T.shape[0] > 0
        assert input_ids_T.dtype == torch.long


# --- tests for collate_synthesis_routes (refactored) ---


@pytest.mark.unit
@pytest.mark.parametrize(
    "bucket_boundaries_case",
    [
        "no_buckets",  # should pad to max length in the batch
        "pad_to_bucket",  # should pad to the next largest bucket boundary
        "exceeds_buckets",  # should pad to max length when it's > all boundaries
    ],
)
def test_collate_synthesis_routes_padding_and_prompts(tokenizer, bucket_boundaries_case):
    """
    verifies collate function correctly pads, creates masks, and identifies prompt lengths.
    """
    # 1. Arrange
    # two sequences, one short, one long, with different prompt lengths
    seq1_str = "<sos> (task (spec (query (mol C))) (route (leaf (mol C)))) <eos>"
    seq2_str = (
        "<sos> (task (spec (query (mol CCO)) (route_depth 1)) "
        "(route (reaction (mol CCO) (children (leaf (mol C)) (leaf (mol O)))))) <eos>"
    )

    ids1 = torch.tensor(tokenizer.encode(seq1_str, add_special_tokens=False))
    ids2 = torch.tensor(tokenizer.encode(seq2_str, add_special_tokens=False))
    uncollated_batch: list[DatasetItem] = [{"input_ids": ids1}, {"input_ids": ids2}]

    batch_max_len = max(ids1.size(0), ids2.size(0))

    # set up bucket boundaries based on the test case
    if bucket_boundaries_case == "no_buckets":
        bucket_boundaries = []
        expected_target_len = batch_max_len
    elif bucket_boundaries_case == "pad_to_bucket":
        bucket_boundaries = sorted([batch_max_len - 5, batch_max_len + 10, batch_max_len + 50])
        expected_target_len = batch_max_len + 10
    elif bucket_boundaries_case == "exceeds_buckets":
        bucket_boundaries = sorted([batch_max_len - 10, batch_max_len - 5])
        expected_target_len = batch_max_len
    else:  # pragma: no cover
        raise ValueError(f"invalid test case: {bucket_boundaries_case}")

    # manually calculate all expected values for assertion
    expected_prompt_lengths = torch.tensor(
        [
            tokenizer.find_prompt_end_index(ids1.tolist()),
            tokenizer.find_prompt_end_index(ids2.tolist()),
        ],
        dtype=torch.long,
    )

    pad_token_id = tokenizer.vocab[tokenizer.pad_token]

    padded_ids1 = torch.nn.functional.pad(ids1, (0, expected_target_len - ids1.size(0)), value=pad_token_id)
    padded_ids2 = torch.nn.functional.pad(ids2, (0, expected_target_len - ids2.size(0)), value=pad_token_id)
    expected_input_ids = torch.stack([padded_ids1, padded_ids2])

    mask1 = torch.ones_like(ids1, dtype=torch.bool)
    padded_mask1 = torch.nn.functional.pad(mask1, (0, expected_target_len - mask1.size(0)), value=False)
    mask2 = torch.ones_like(ids2, dtype=torch.bool)
    padded_mask2 = torch.nn.functional.pad(mask2, (0, expected_target_len - mask2.size(0)), value=False)
    expected_attention_mask = torch.stack([padded_mask1, padded_mask2])

    # 2. Act
    collated_batch = collate_synthesis_routes(
        uncollated_batch,
        pad_token_id=pad_token_id,
        tokenizer=tokenizer,
        bucket_boundaries=bucket_boundaries,
    )

    # 3. Assert
    assert "input_ids" in collated_batch
    assert "attention_mask" in collated_batch
    assert "prompt_lengths" in collated_batch

    assert collated_batch["input_ids"].shape[1] == expected_target_len
    assert torch.equal(collated_batch["input_ids"], expected_input_ids)
    assert torch.equal(collated_batch["attention_mask"], expected_attention_mask)
    assert torch.equal(collated_batch["prompt_lengths"], expected_prompt_lengths)

    # also check shapes and dtypes as a contract
    assert collated_batch["input_ids"].dtype == torch.long
    assert collated_batch["attention_mask"].dtype == torch.bool
    assert collated_batch["prompt_lengths"].dtype == torch.long
    assert collated_batch["prompt_lengths"].shape == (2,)


@pytest.mark.unit
def test_collate_synthesis_routes_sorts_bucket_boundaries_defensively(tokenizer):
    seq1_str = "<sos> (task (spec (query (mol C))) (route (leaf (mol C)))) <eos>"
    seq2_str = (
        "<sos> (task (spec (query (mol CCO)) (route_depth 1)) "
        "(route (reaction (mol CCO) (children (leaf (mol C)) (leaf (mol O)))))) <eos>"
    )
    ids1 = torch.tensor(tokenizer.encode(seq1_str, add_special_tokens=False))
    ids2 = torch.tensor(tokenizer.encode(seq2_str, add_special_tokens=False))
    batch_max_len = max(ids1.size(0), ids2.size(0))

    collated_batch = collate_synthesis_routes(
        [{"input_ids": ids1}, {"input_ids": ids2}],
        pad_token_id=tokenizer.vocab[tokenizer.pad_token],
        tokenizer=tokenizer,
        bucket_boundaries=[batch_max_len + 50, batch_max_len + 10, batch_max_len + 25],
    )

    assert collated_batch["input_ids"].shape[1] == batch_max_len + 10


@pytest.mark.unit
def test_streamed_dataset_len_from_valid_manifest(gzipped_sequences_path, tokenizer, valid_manifest_path):
    """verifies __len__ returns the correct number from a valid manifest."""
    # arrange
    dataset = StreamedSequenceDataset(
        data_path=gzipped_sequences_path, tokenizer=tokenizer, manifest_path=valid_manifest_path
    )
    expected_len = 1234

    # act
    result_len = len(dataset)

    # assert
    assert result_len == expected_len


@pytest.mark.unit
def test_streamed_dataset_len_from_statistics_manifest(gzipped_sequences_path, tokenizer, tmp_path: Path):
    """verifies __len__ also works with the shared curation manifest shape."""
    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"statistics": {"total_sequences": 4321}}, f)

    dataset = StreamedSequenceDataset(
        data_path=gzipped_sequences_path, tokenizer=tokenizer, manifest_path=manifest_path
    )

    assert len(dataset) == 4321


@pytest.mark.unit
def test_streamed_dataset_len_raises_type_error_without_manifest(gzipped_sequences_path, tokenizer):
    """verifies calling len() raises TypeError when no manifest is provided."""
    # arrange
    dataset = StreamedSequenceDataset(data_path=gzipped_sequences_path, tokenizer=tokenizer)

    # act & assert
    with pytest.raises(TypeError, match="this streamed dataset has no length"):
        len(dataset)


@pytest.mark.unit
def test_streamed_dataset_len_raises_type_error_with_malformed_manifest(
    gzipped_sequences_path, tokenizer, malformed_manifest_path
):
    """verifies calling len() raises TypeError when the manifest is invalid."""
    # arrange
    dataset = StreamedSequenceDataset(
        data_path=gzipped_sequences_path, tokenizer=tokenizer, manifest_path=malformed_manifest_path
    )

    # act & assert
    with pytest.raises(TypeError):
        len(dataset)


@pytest.mark.unit
def test_streamed_dataset_len_raises_type_error_with_nonexistent_manifest(gzipped_sequences_path, tokenizer):
    """verifies calling len() raises TypeError when the manifest path does not exist."""
    # arrange
    nonexistent_path = Path("/this/path/definitely/does/not/exist.json")
    dataset = StreamedSequenceDataset(
        data_path=gzipped_sequences_path, tokenizer=tokenizer, manifest_path=nonexistent_path
    )

    # act & assert
    with pytest.raises(TypeError):
        len(dataset)


class TestIndexedSequenceDataset:
    @pytest.mark.unit
    def test_ensure_uncompressed_sequence_file_materializes_plaintext_copy(self, tmp_path: Path):
        """verifies gzipped sequence files can be materialized into an uncompressed sibling."""
        gzipped_path = tmp_path / "fake.txt.gz"
        with gzip.open(gzipped_path, "wt", encoding="utf-8") as f:
            f.write("line one\nline two\n")

        result = ensure_uncompressed_sequence_file(gzipped_path)

        assert result == tmp_path / "fake.txt"
        assert result.read_text() == "line one\nline two\n"

    @pytest.mark.unit
    def test_ensure_uncompressed_sequence_file_refreshes_stale_plaintext_copy(self, tmp_path: Path):
        """verifies a stale plaintext sibling is regenerated when the source gzip is newer."""
        gzipped_path = tmp_path / "fake.txt.gz"
        with gzip.open(gzipped_path, "wt", encoding="utf-8") as f:
            f.write("old line\n")

        result = ensure_uncompressed_sequence_file(gzipped_path)
        assert result.read_text() == "old line\n"

        time.sleep(0.01)
        with gzip.open(gzipped_path, "wt", encoding="utf-8") as f:
            f.write("new line\n")

        refreshed = ensure_uncompressed_sequence_file(gzipped_path)

        assert refreshed == result
        assert refreshed.read_text() == "new line\n"

    @pytest.mark.unit
    def test_indexed_dataset_accepts_gzipped_file_by_materializing_plaintext_copy(self, tmp_path: Path, tokenizer):
        """verifies the dataset constructor can index gzipped files after inflating a sibling text file."""
        # arrange
        gzipped_path = tmp_path / "fake.txt.gz"
        with gzip.open(gzipped_path, "wt", encoding="utf-8") as f:
            f.write("(task (spec (query (mol C))))\n(task (spec (query (mol O))))\n")

        # act
        dataset = IndexedSequenceDataset(data_path=gzipped_path, tokenizer=tokenizer)

        # assert
        assert dataset.data_path == tmp_path / "fake.txt"
        assert dataset.index_path == tmp_path / "fake.idx.npy"
        assert len(dataset) == 2

    @pytest.mark.unit
    def test_indexed_dataset_builds_index_if_not_exists(self, uncompressed_sequences_path, tokenizer):
        """verifies that the index file is created on first instantiation."""
        # arrange
        index_path = uncompressed_sequences_path.with_suffix(".idx.npy")
        assert not index_path.exists()

        # act
        _ = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)

        # assert
        assert index_path.exists()
        assert index_path.is_file()

    @pytest.mark.unit
    def test_indexed_dataset_loads_existing_index_without_rebuilding(self, uncompressed_sequences_path, tokenizer):
        """verifies that an existing index is loaded and not rebuilt."""
        # arrange
        # create the real index first
        _ = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)

        # now, patch _build_index to fail if it's called
        with patch("directmultistep.data.dataset.IndexedSequenceDataset._build_index") as mock_build_index:
            mock_build_index.side_effect = AssertionError("_build_index was called unexpectedly")

            # act: instantiate the dataset again. this should load, not build.
            dataset = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)

            # assert
            assert mock_build_index.call_count == 0
            assert hasattr(dataset, "index")
            assert isinstance(dataset.index, np.ndarray)

    @pytest.mark.unit
    def test_indexed_dataset_len_is_correct(self, uncompressed_sequences_path, tokenizer):
        """verifies __len__ returns the correct number of lines."""
        # arrange
        dataset = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)
        expected_len = 4  # based on the content in the fixture

        # act
        result_len = len(dataset)

        # assert
        assert result_len == expected_len

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "idx, expected_text",
        [
            (0, "(task (spec (query (mol C))))"),
            (1, "(task (spec (query (mol CC))) (route (leaf (mol CC))))"),
            (2, ""),
            (3, "(task (spec (query (mol CCC))))"),  # whitespace should be stripped
        ],
    )
    def test_indexed_dataset_getitem_retrieves_correct_data(
        self, idx, expected_text, uncompressed_sequences_path, tokenizer
    ):
        """verifies that __getitem__ reads and tokenizes the correct line."""
        # arrange
        dataset = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)
        expected_ids = tokenizer.encode(expected_text, add_special_tokens=False)
        expected_tensor = torch.tensor(expected_ids, dtype=torch.long)

        # act
        item = dataset[idx]
        result_tensor = item["input_ids"]

        # assert
        assert torch.equal(result_tensor, expected_tensor)

    @pytest.mark.contract
    def test_indexed_dataset_getitem_contract(self, uncompressed_sequences_path, tokenizer):
        """verifies the structure, shape, and dtype of a single indexed item."""
        # arrange
        dataset = IndexedSequenceDataset(data_path=uncompressed_sequences_path, tokenizer=tokenizer)

        # act
        item = dataset[0]
        input_ids_T = item["input_ids"]

        # assert
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert isinstance(input_ids_T, torch.Tensor)
        assert input_ids_T.ndim == 1
        assert input_ids_T.shape[0] > 0
        assert input_ids_T.dtype == torch.long


@pytest.fixture
def sampler_config() -> dict:
    """provides a standard configuration for sampler tests."""
    return {
        "lengths": [10, 100, 12, 105, 50, 55, 200, 20],  # 8 items
        "bucket_boundaries": [20, 100, 250],
        "batch_size": 2,
        "seed": 42,
    }


class TestBucketSampler:
    @pytest.mark.unit
    def test_sampler_initialization_and_bucketing(self, sampler_config):
        """verifies that items are correctly assigned to buckets and batches are formed."""
        # 1. arrange
        # based on config:
        # bucket 20: [10, 12, 20] -> 2 batches (one with size 1)
        # bucket 100: [100, 50, 55] -> 2 batches (one with size 1)
        # bucket 250: [105, 200] -> 1 batch
        # total items: 8. batch_size: 2.
        # expected batches with drop_last=False: ceil(3/2) + ceil(3/2) + ceil(2/2) = 2 + 2 + 1 = 5
        # expected batches with drop_last=True: floor(3/2) + floor(3/2) + floor(2/2) = 1 + 1 + 1 = 3

        # 2. act
        sampler_no_drop = BucketSampler(**sampler_config, drop_last=False)
        sampler_drop = BucketSampler(**sampler_config, drop_last=True)

        # 3. assert
        assert len(sampler_no_drop) == 5
        assert len(sampler_drop) == 3

        # check that batches from drop=False contain all 8 unique indices
        all_indices = {idx for batch in sampler_no_drop.unshuffled_batches for idx in batch}
        assert all_indices == set(range(8))

    @pytest.mark.unit
    def test_sampler_is_reproducible_with_seed(self, sampler_config):
        """verifies that two samplers with the same seed produce the exact same batch order."""
        # 1. arrange: two samplers with identical configuration
        sampler1 = BucketSampler(**sampler_config)
        sampler2 = BucketSampler(**sampler_config)

        # 2. act: get the sequence of batches from both
        batches1 = list(sampler1)
        batches2 = list(sampler2)

        # 3. assert
        assert batches1 == batches2, "samplers with the same seed should be identical"

        # arrange: a third sampler with a different seed
        new_config = sampler_config.copy()
        new_config["seed"] = 13370
        sampler3 = BucketSampler(**new_config)
        # act: get its batches
        batches3 = list(sampler3)
        # assert
        assert batches1 != batches3, "samplers with different seeds should differ"

    @pytest.mark.unit
    def test_sampler_shuffles_between_epochs(self, sampler_config):
        """verifies that the order of batches is different in consecutive epochs."""
        # 1. arrange
        sampler = BucketSampler(**sampler_config)

        # 2. act
        epoch1_batches = list(sampler)  # this triggers the first __iter__ call
        epoch2_batches = list(sampler)  # this triggers the second __iter__ call

        # 3. assert
        assert len(epoch1_batches) == len(epoch2_batches)
        assert epoch1_batches != epoch2_batches, "batch order should be shuffled between epochs"
        # check that the *content* is the same, just in a different order
        assert sorted([tuple(sorted(b)) for b in epoch1_batches]) == sorted([tuple(sorted(b)) for b in epoch2_batches])

    @pytest.mark.unit
    def test_sampler_state_dict_resumes_correctly(self, sampler_config):
        """
        the MOST important test: verifies that loading state correctly reproduces the
        iterator's state for checkpointing.
        """
        # 1. arrange: create an original sampler, consume its first epoch
        sampler_orig = BucketSampler(**sampler_config)
        original_epoch_order = list(sampler_orig)  # advances sampler_orig.epoch to 1

        # 2. act: save the state
        state = sampler_orig.state_dict()

        # create a new sampler to resume into
        sampler_resumed = BucketSampler(**sampler_config)
        sampler_resumed.load_state_dict(state)

        # 3. assert: check state immediately after loading
        assert sampler_resumed.epoch == 1, "epoch should be restored correctly *before* iteration"

        # act again: consume the resumed sampler's iterator
        resumed_epoch_order = list(sampler_resumed)

        # assert again: check the state *after* iteration
        assert sampler_resumed.epoch == 2, "epoch should advance after the resumed iteration"

        # the key logic check: the resumed epoch's batch order is different from the first
        assert original_epoch_order != resumed_epoch_order

        # bonus check: ensure the resumed epoch itself is reproducible
        sampler_resumed_2 = BucketSampler(**sampler_config)
        sampler_resumed_2.load_state_dict(state)
        resumed_epoch_order_2 = list(sampler_resumed_2)
        assert resumed_epoch_order == resumed_epoch_order_2
