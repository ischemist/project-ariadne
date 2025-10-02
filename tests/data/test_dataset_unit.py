import pytest
import torch

from directmultistep.data.dataset import SynthesisRouteDataset, collate_synthesis_routes
from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode


@pytest.mark.unit
def test_dataset_length(tokenizer, route_single_node, route_one_level):
    routes = [RouteNode.from_dict(route_single_node), RouteNode.from_dict(route_one_level)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    assert len(dataset) == 2


@pytest.mark.unit
def test_dataset_empty_routes_list(tokenizer):
    dataset = SynthesisRouteDataset(routes=[], tokenizer=tokenizer)

    assert len(dataset) == 0


@pytest.mark.unit
def test_dataset_single_route(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    assert len(dataset) == 1


@pytest.mark.unit
def test_getitem_returns_dict_with_input_ids(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item = dataset[0]

    assert isinstance(item, dict)
    assert "input_ids" in item


@pytest.mark.contract
def test_getitem_output_shape_is_1d(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item = dataset[0]
    input_ids_T = item["input_ids"]

    assert input_ids_T.ndim == 1
    assert input_ids_T.shape[0] > 0


@pytest.mark.contract
def test_getitem_output_dtype_is_long(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item = dataset[0]
    input_ids_T = item["input_ids"]

    assert input_ids_T.dtype == torch.long


@pytest.mark.unit
def test_different_routes_produce_different_sequences(tokenizer, route_single_node, route_one_level):
    routes = [RouteNode.from_dict(route_single_node), RouteNode.from_dict(route_one_level)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item_0 = dataset[0]
    item_1 = dataset[1]

    assert not torch.equal(item_0["input_ids"], item_1["input_ids"])


@pytest.mark.unit
def test_same_route_produces_same_sequence_on_repeated_access(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item_1 = dataset[0]
    item_2 = dataset[0]

    assert torch.equal(item_1["input_ids"], item_2["input_ids"])


@pytest.mark.unit
def test_dataset_preserves_route_order(tokenizer, route_single_node, route_one_level, route_multi_level):
    routes = [
        RouteNode.from_dict(route_single_node),
        RouteNode.from_dict(route_one_level),
        RouteNode.from_dict(route_multi_level),
    ]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item_0 = dataset[0]
    item_1 = dataset[1]
    item_2 = dataset[2]

    assert len(item_0["input_ids"]) < len(item_1["input_ids"])
    assert len(item_1["input_ids"]) < len(item_2["input_ids"])


@pytest.mark.unit
def test_dataset_with_custom_spec_fn(tokenizer, route_single_node):
    def custom_spec_fn(route: RouteNode) -> SynthesisSpec:
        return SynthesisSpec(target=route.smiles, route_length=None, required_sms=None)

    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer, spec_fn=custom_spec_fn)

    item = dataset[0]

    assert "input_ids" in item
    assert item["input_ids"].shape[0] > 0


@pytest.mark.unit
def test_custom_spec_fn_produces_different_output(tokenizer, route_one_level):
    def custom_spec_fn(route: RouteNode) -> SynthesisSpec:
        return SynthesisSpec(target=route.smiles, route_length=None, required_sms=None)

    routes = [RouteNode.from_dict(route_one_level)]

    dataset_default = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)
    dataset_custom = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer, spec_fn=custom_spec_fn)

    item_default = dataset_default[0]
    item_custom = dataset_custom[0]

    assert not torch.equal(item_default["input_ids"], item_custom["input_ids"])


@pytest.mark.unit
def test_custom_spec_fn_is_actually_called(tokenizer, route_single_node):
    call_count = 0

    def counting_spec_fn(route: RouteNode) -> SynthesisSpec:
        nonlocal call_count
        call_count += 1
        return SynthesisSpec(target=route.smiles)

    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer, spec_fn=counting_spec_fn)

    _ = dataset[0]

    assert call_count == 1


@pytest.mark.unit
def test_dataset_out_of_range_index_raises_error(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    with pytest.raises(IndexError):
        _ = dataset[10]


@pytest.mark.unit
def test_dataset_negative_index_works(tokenizer, route_single_node, route_one_level):
    routes = [RouteNode.from_dict(route_single_node), RouteNode.from_dict(route_one_level)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item_last = dataset[-1]
    item_1 = dataset[1]

    assert torch.equal(item_last["input_ids"], item_1["input_ids"])


@pytest.mark.unit
def test_collate_fn_single_sequence(tokenizer):
    input_ids_T = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    batch = [{"input_ids": input_ids_T}]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert "input_ids" in result
    assert "attention_mask" in result


@pytest.mark.contract
def test_collate_fn_output_shape_single_item(tokenizer):
    input_ids_T = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    batch = [{"input_ids": input_ids_T}]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    input_ids_BT = result["input_ids"]
    attention_mask_BT = result["attention_mask"]

    assert input_ids_BT.shape == (1, 5)
    assert attention_mask_BT.shape == (1, 5)


@pytest.mark.contract
def test_collate_fn_output_dtype(tokenizer):
    input_ids_T = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    batch = [{"input_ids": input_ids_T}]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert result["input_ids"].dtype == torch.long
    assert result["attention_mask"].dtype == torch.long


@pytest.mark.unit
def test_collate_fn_multiple_sequences_same_length(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"input_ids": torch.tensor([4, 5, 6], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    input_ids_BT = result["input_ids"]
    attention_mask_BT = result["attention_mask"]

    assert input_ids_BT.shape == (2, 3)
    assert attention_mask_BT.shape == (2, 3)
    assert torch.all(attention_mask_BT == 1)


@pytest.mark.unit
def test_collate_fn_multiple_sequences_different_lengths(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2], dtype=torch.long)},
        {"input_ids": torch.tensor([3, 4, 5, 6], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    input_ids_BT = result["input_ids"]
    attention_mask_BT = result["attention_mask"]

    assert input_ids_BT.shape == (2, 4)
    assert attention_mask_BT.shape == (2, 4)


@pytest.mark.unit
def test_collate_fn_padding_is_zero(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2], dtype=torch.long)},
        {"input_ids": torch.tensor([3, 4, 5, 6], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    input_ids_BT = result["input_ids"]

    assert input_ids_BT[0, 0] == 1
    assert input_ids_BT[0, 1] == 2
    # Updated to expect pad_token_id (2) instead of 0, as 0 is <sos>
    assert input_ids_BT[0, 2] == 2
    assert input_ids_BT[0, 3] == 2


@pytest.mark.unit
def test_collate_fn_attention_mask_correctness(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2], dtype=torch.long)},
        {"input_ids": torch.tensor([3, 4, 5, 6], dtype=torch.long)},
        {"input_ids": torch.tensor([7], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    attention_mask_BT = result["attention_mask"]

    assert torch.equal(attention_mask_BT[0], torch.tensor([1, 1, 0, 0], dtype=torch.long))
    assert torch.equal(attention_mask_BT[1], torch.tensor([1, 1, 1, 1], dtype=torch.long))
    assert torch.equal(attention_mask_BT[2], torch.tensor([1, 0, 0, 0], dtype=torch.long))


@pytest.mark.unit
def test_collate_fn_mask_ones_correspond_to_real_tokens(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2], dtype=torch.long)},
        {"input_ids": torch.tensor([3, 4, 5, 6], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    attention_mask_BT = result["attention_mask"]

    for i in range(len(batch)):
        original_len = batch[i]["input_ids"].shape[0]
        assert torch.sum(attention_mask_BT[i]) == original_len
        assert torch.all(attention_mask_BT[i, :original_len] == 1)
        assert torch.all(attention_mask_BT[i, original_len:] == 0)


@pytest.mark.unit
def test_collate_fn_preserves_sequence_content(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"input_ids": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])
    input_ids_BT = result["input_ids"]

    assert torch.equal(input_ids_BT[0, :3], torch.tensor([1, 2, 3], dtype=torch.long))
    assert torch.equal(input_ids_BT[1, :2], torch.tensor([4, 5], dtype=torch.long))


@pytest.mark.contract
def test_collate_fn_output_is_2d(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"input_ids": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert result["input_ids"].ndim == 2
    assert result["attention_mask"].ndim == 2


@pytest.mark.unit
def test_collate_fn_batch_size_matches_input(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"input_ids": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)},
        {"input_ids": torch.tensor([9, 10], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert result["input_ids"].shape[0] == 3
    assert result["attention_mask"].shape[0] == 3


@pytest.mark.unit
def test_collate_fn_max_length_is_longest_sequence(tokenizer):
    batch = [
        {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)},
        {"input_ids": torch.tensor([4, 5, 6, 7, 8], dtype=torch.long)},
        {"input_ids": torch.tensor([9, 10], dtype=torch.long)},
    ]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert result["input_ids"].shape[1] == 5
    assert result["attention_mask"].shape[1] == 5


@pytest.mark.integration
def test_dataset_integration_with_real_tokenizer_and_routes(tokenizer, route_1step_aspirin, route_2step_vonoprazan1):
    route_aspirin = RouteNode.from_dict(route_1step_aspirin)
    route_vonoprazan = RouteNode.from_dict(route_2step_vonoprazan1)
    routes = [route_aspirin, route_vonoprazan]

    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item_0 = dataset[0]
    item_1 = dataset[1]

    assert item_0["input_ids"].shape[0] > 0
    assert item_1["input_ids"].shape[0] > 0
    assert not torch.equal(item_0["input_ids"], item_1["input_ids"])


@pytest.mark.integration
def test_dataset_produces_valid_token_ids(tokenizer, route_single_node):
    routes = [RouteNode.from_dict(route_single_node)]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    item = dataset[0]
    input_ids_T = item["input_ids"]
    vocab_size = len(tokenizer.vocab)

    assert torch.all(input_ids_T >= 0)
    assert torch.all(input_ids_T < vocab_size)


@pytest.mark.integration
def test_collate_fn_with_real_dataset_batch(tokenizer, route_single_node, route_one_level, route_multi_level):
    routes = [
        RouteNode.from_dict(route_single_node),
        RouteNode.from_dict(route_one_level),
        RouteNode.from_dict(route_multi_level),
    ]
    dataset = SynthesisRouteDataset(routes=routes, tokenizer=tokenizer)

    batch = [dataset[0], dataset[1], dataset[2]]

    result = collate_synthesis_routes(batch, tokenizer.vocab[tokenizer.pad_token])

    assert result["input_ids"].shape[0] == 3
    assert result["attention_mask"].shape[0] == 3
    assert result["input_ids"].shape[1] == result["attention_mask"].shape[1]
