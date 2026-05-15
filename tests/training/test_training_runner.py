import pytest
import torch

from icariadne.exceptions import ConfigurationError
from icariadne.training.runner import TrainRuntimeOptions, build_torch_compile_kwargs, resolve_train_bucket_subset


@pytest.mark.unit
def test_resolve_train_bucket_subset_filters_to_requested_buckets():
    lengths = torch.tensor([100, 210, 230, 250, 290, 320, 350, 400], dtype=torch.long)
    bucket_boundaries = [208, 240, 264, 288, 312, 344, 392, 488]

    keep_indices, allowed_boundaries = resolve_train_bucket_subset(lengths, bucket_boundaries, (312, 344))

    assert allowed_boundaries == [312, 344]
    assert keep_indices.tolist() == [4, 5]


@pytest.mark.unit
def test_resolve_train_bucket_subset_raises_on_unknown_boundary():
    lengths = torch.tensor([100, 210, 230], dtype=torch.long)
    bucket_boundaries = [208, 240, 264]

    with pytest.raises(ConfigurationError, match="allowed_train_bucket_boundaries"):
        resolve_train_bucket_subset(lengths, bucket_boundaries, (312,))


@pytest.mark.unit
def test_build_torch_compile_kwargs_preserves_runtime_settings():
    runtime_options = TrainRuntimeOptions(
        enable_torch_compile=True,
        torch_compile_mode="reduce-overhead",
        torch_compile_dynamic=None,
        torch_compile_fullgraph=True,
    )

    kwargs = build_torch_compile_kwargs(runtime_options)

    assert kwargs == {
        "dynamic": None,
        "mode": "reduce-overhead",
        "fullgraph": True,
    }
