import json
from pathlib import Path

import pytest
import torch

from directmultistep.data.io import load_vocab_config
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer, Tokenizer
from directmultistep.types import RouteDict

type Tensor = torch.Tensor
data_dir = Path(__file__).resolve().parent / "testing_data"
all_routes = json.loads((data_dir / "pharma_routes.json").read_text())
simple_routes = json.loads((data_dir / "simple_routes.json").read_text())
paroutes_ex = json.loads((data_dir / "paroutes_ex.json").read_text())


@pytest.fixture(scope="session")  # session scope bc this path never changes
def testing_data_path() -> Path:
    """provides the path to the directory containing test data files."""
    return Path(__file__).resolve().parent / "testing_data"


@pytest.fixture(scope="session")  # session scope bc this path never changes
def golden_tensors_path() -> Path:
    """provides the path to the directory containing test data files."""
    return Path(__file__).resolve().parent / "testing_data" / "golden-tensors"


@pytest.fixture
def route_1step_aspirin() -> RouteDict:
    return all_routes["aspirin"]


@pytest.fixture
def route_2step_vonoprazan1() -> RouteDict:
    return all_routes["vonoprazan-1"]


@pytest.fixture
def route_4step_vonoprazan2() -> RouteDict:
    return all_routes["vonoprazan-2"]


@pytest.fixture
def route_single_node() -> RouteDict:
    return simple_routes["single_node"]


@pytest.fixture
def route_one_level() -> RouteDict:
    return simple_routes["one_level"]


@pytest.fixture
def route_multi_level() -> RouteDict:
    return simple_routes["multi_level"]


@pytest.fixture
def tokenizer() -> Tokenizer:
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config("v2_sexp_dms"))
    return tokenizer


@pytest.fixture
def paroutes_route_1() -> dict:
    """First paroutes example route."""
    return paroutes_ex[0]


@pytest.fixture
def paroutes_route_2() -> dict:
    """Second paroutes example route."""
    return paroutes_ex[1]


@pytest.fixture
def paroutes_routes() -> list[dict]:
    """All paroutes example routes."""
    return paroutes_ex


@pytest.fixture(scope="session")
def decoder_config() -> dict:
    """a small, fast config for a vanilla transformer decoder."""
    return {
        "vocab_dim": 32,
        "hid_dim": 16,
        "n_layers": 2,
        "n_heads": 2,
        "ff_mult": 4,
        "ff_activation": "gelu",
        "dropout": 0.0,
        "attn_bias": False,
        "context_window": 2048,
        "use_abs_pos": False,
    }


@pytest.fixture(scope="session")
def moe_decoder_config(decoder_config: dict) -> dict:
    """a small, fast config for an moe transformer decoder."""
    config = decoder_config.copy()
    config.update(
        {
            "n_experts": 4,
            "top_k": 2,
        }
    )
    return config


@pytest.fixture(scope="session")
def dummy_input() -> tuple[Tensor, Tensor]:
    """provides a fixed, small input_ids tensor and a corresponding padding mask."""
    torch.manual_seed(42)

    # arrange
    B, L = 2, 7
    input_ids_BL = torch.randint(0, 32, (B, L), dtype=torch.long)

    # create a padding mask where the last two tokens of the first sample are masked
    padding_mask_BL = torch.ones_like(input_ids_BL, dtype=torch.bool)
    padding_mask_BL[0, -2:] = 0

    return input_ids_BL, padding_mask_BL


@pytest.fixture
def root_only_permutable_route() -> RouteNode:
    """a route with 3 children at the root, ideal for testing ROOT_ONLY strategy."""
    s_expr = "(reaction (mol root) (children (leaf (mol a)) (leaf (mol b)) (leaf (mol c))))"
    return RouteNode.from_s_expr(s_expr)


@pytest.fixture
def deep_permutable_route() -> RouteNode:
    """an unbalanced route with shuffle points at the root and at depth=1."""
    s_expr = "(reaction (mol root) (children (reaction (mol L1A) (children (leaf (mol L2A)) (leaf (mol L2B)))) (leaf (mol L1B))))"
    return RouteNode.from_s_expr(s_expr)
