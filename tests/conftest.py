import json
from pathlib import Path

import pytest

from directmultistep.data.io import load_vocab_config
from directmultistep.data.tokenizer import SExpressionTokenizer, Tokenizer
from directmultistep.types import RouteDict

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
