import argparse
import importlib.util
from pathlib import Path

import pytest


def load_run_train_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "training" / "run-train.py"
    spec = importlib.util.spec_from_file_location("run_train_script", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_parse_torch_compile_dynamic_rejects_none_alias():
    run_train = load_run_train_module()

    with pytest.raises(argparse.ArgumentTypeError, match="true, false, auto"):
        run_train.parse_torch_compile_dynamic("none")
