import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from directmultistep.data.dataset import (
    IndexedSequenceDataset,
    StreamedSequenceDataset,
    SynthesisRouteDataset,
    collate_synthesis_routes,
)
from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode

# --- fixtures for streaming dataset tests ---


@pytest.fixture
def gzipped_sequences_path(tmp_path: Path) -> str:
    """creates a temporary gzipped file with test sequences and returns its Path."""
    # arrange: define content, including an empty line and one with trailing whitespace
    content = [
        "(target C)",
        "(target CC) (reaction (mol CC))",
        "",  # this line should be skipped
        "(target CCC)  ",  # this should be stripped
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
        "(target C)",  # line 0
        "(target CC) (reaction (mol CC))",  # line 1
        "",  # line 2, should be tokenized to empty tensor
        "(target CCC)  ",  # line 3, should be stripped
    ]
    raw_text = "\n".join(content)

    # act: write to a plain text file
    txt_path = tmp_path / "test_sequences.txt"
    txt_path.write_text(raw_text, encoding="utf-8")

    return txt_path


# --- tests for SynthesisRouteDataset (refactored) ---


class TestSynthesisRouteDataset:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        "routes_to_use, expected_len",
        [
            ("no_routes", 0),
            ("route_single_node", 1),
            ("multiple_routes", 3),
        ],
        ids=["empty", "single_route", "multiple_routes"],
    )
    def test_synthesis_route_dataset_len(self, routes_to_use, expected_len, request):
        """tests that the dataset reports the correct length."""
        # arrange: dynamically get fixtures based on parameter name
        routes_dict = {
            "no_routes": [],
            "route_single_node": [RouteNode.from_dict(request.getfixturevalue("route_single_node"))],
            "multiple_routes": [
                RouteNode.from_dict(request.getfixturevalue("route_single_node")),
                RouteNode.from_dict(request.getfixturevalue("route_one_level")),
                RouteNode.from_dict(request.getfixturevalue("route_multi_level")),
            ],
        }
        routes = routes_dict[routes_to_use]
        tokenizer = request.getfixturevalue("tokenizer")
        dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

        # act
        result_len = len(dataset)

        # assert
        assert result_len == expected_len

    @pytest.mark.contract
    def test_synthesis_route_dataset_getitem_produces_valid_tensor(self, tokenizer, route_one_level):
        """verifies the structure, shape, and dtype of a single dataset item."""
        # arrange
        routes = [RouteNode.from_dict(route_one_level)]
        dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)
        vocab_size = len(tokenizer.vocab)

        # act
        item = dataset[0]
        input_ids_T = item["input_ids"]

        # assert
        assert isinstance(item, dict)
        assert "input_ids" in item
        assert input_ids_T.ndim == 1
        assert input_ids_T.shape[0] > 0
        assert input_ids_T.dtype == torch.long
        assert torch.all(input_ids_T < vocab_size) and torch.all(input_ids_T >= 0)

    @pytest.mark.unit
    def test_synthesis_route_dataset_custom_spec_fn_is_used(self, tokenizer, route_single_node):
        """ensures a custom spec_fn alters the output sequence as expected."""
        # arrange
        routes = [RouteNode.from_dict(route_single_node)]

        def custom_spec_fn(route: RouteNode) -> SynthesisSpec:
            # a spec so weird it could ONLY have come from this function
            return SynthesisSpec(target="C", route_length=999)

        dataset_default = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)
        dataset_custom = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer, spec_fn=custom_spec_fn)

        # act
        item_default = dataset_default[0]
        item_custom = dataset_custom[0]

        # assert
        assert not torch.equal(item_default["input_ids"], item_custom["input_ids"])


class TestStreamedSequenceDataset:
    @pytest.mark.unit
    def test_streamed_dataset_yields_correct_sequences(self, gzipped_sequences_path, tokenizer):
        """verifies the dataset correctly reads, strips, tokenizes, and yields sequences."""
        # arrange
        dataset = StreamedSequenceDataset(data_path=gzipped_sequences_path, tokenizer=tokenizer)

        # expected tokenizations (without special tokens, as per implementation)
        expected_ids = [
            tokenizer.encode("(target C)", add_special_tokens=False),
            tokenizer.encode("(target CC) (reaction (mol CC))", add_special_tokens=False),
            tokenizer.encode("(target CCC)", add_special_tokens=False),  # whitespace stripped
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
    "batch_uncollated, expected_shape, expected_ids, expected_mask",
    [
        (
            [{"input_ids": torch.tensor([1, 2, 3])}],  # single item
            (1, 3),
            torch.tensor([[1, 2, 3]]),
            torch.tensor([[1, 1, 1]]),
        ),
        (
            [{"input_ids": torch.tensor([1, 2])}, {"input_ids": torch.tensor([3, 4, 5, 6])}],  # different lengths
            (2, 4),
            torch.tensor([[1, 2, 99, 99], [3, 4, 5, 6]]),  # 99 is a placeholder for pad_id
            torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]),
        ),
        (
            [{"input_ids": torch.tensor([1, 2, 3])}, {"input_ids": torch.tensor([4, 5, 6])}],  # same length
            (2, 3),
            torch.tensor([[1, 2, 3], [4, 5, 6]]),
            torch.tensor([[1, 1, 1], [1, 1, 1]]),
        ),
    ],
    ids=["single_item", "different_lengths", "same_length"],
)
def test_collate_fn(batch_uncollated, expected_shape, expected_ids, expected_mask, tokenizer):
    """tests padding, masking, shape, and dtype of the collate function."""
    # arrange
    pad_id = tokenizer.vocab[tokenizer.pad_token]
    # replace placeholder with actual pad_id
    expected_ids[expected_ids == 99] = pad_id

    # act
    batch_collated = collate_synthesis_routes(batch_uncollated, pad_id)
    input_ids_BT = batch_collated["input_ids"]
    attention_mask_BT = batch_collated["attention_mask"]

    # assert
    assert "input_ids" in batch_collated and "attention_mask" in batch_collated
    assert input_ids_BT.shape == expected_shape
    assert attention_mask_BT.shape == expected_shape
    assert input_ids_BT.dtype == torch.long
    assert attention_mask_BT.dtype == torch.bool
    assert torch.equal(input_ids_BT, expected_ids)
    assert torch.equal(attention_mask_BT, expected_mask)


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
    def test_indexed_dataset_raises_error_on_gzipped_file(self, tmp_path: Path, tokenizer):
        """verifies the dataset constructor rejects compressed files."""
        # arrange
        gzipped_path = tmp_path / "fake.txt.gz"
        gzipped_path.touch()

        # act & assert
        with pytest.raises(ValueError, match="requires an uncompressed text file"):
            _ = IndexedSequenceDataset(data_path=gzipped_path, tokenizer=tokenizer)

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
            (0, "(target C)"),
            (1, "(target CC) (reaction (mol CC))"),
            (2, ""),
            (3, "(target CCC)"),  # whitespace should be stripped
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
