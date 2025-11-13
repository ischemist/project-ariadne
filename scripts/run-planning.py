"""
Usage:
    uv run scripts/run-planning.py
"""

from pathlib import Path

import yaml

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner
from directmultistep.training.utils import find_latest_checkpoint

base_dir = Path(__file__).resolve().parent


def main() -> None:
    """
    user-facing script to run the synthesis planner on a single target.
    edit the configuration variables in this function to run a prediction.
    """
    # --- configuration ---
    # path to the top-level directory of your training run.
    # this dir should contain the config.yaml and a checkpoints/ subdir.
    # LOGBOOK_DIR = Path("data/logbooks/r2-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/")
    # CHECKPOINT_TOKENS: str | int = "18400300614"

    LOGBOOK_DIR = Path("data/logbooks/r2-causal-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-4/")
    CHECKPOINT_TOKENS: str | int = "3700270285"

    # LOGBOOK_DIR = Path("data/logbooks/r2-causal-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=3e-4/")
    # CHECKPOINT_TOKENS: str | int = "1500368800"

    # LOGBOOK_DIR = Path("data/logbooks/r2-causal-68x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-4/")
    # CHECKPOINT_TOKENS: str | int = "500217974"
    # which checkpoint to use. "latest" finds the highest step number automatically.

    # beam search parameters.
    BEAM_SIZE = 10
    MAX_NEW_TOKENS = 1024
    LENGTH_PENALTY = 0.5

    # define the synthesis problem here.
    spec = SynthesisSpec.from_str(
        # target="O=C=NC(=O)c1cc(F)c(F)c(OCF)c1F",  # aspirin
        # route_length=5,  # 1,
        # required_sms=["CC(=O)OC(C)=O"],
        # target="CC(=O)OC",
        # target="O=C(c1ccc(NS(=O)(=O)c2cccc3cccnc23)cc1)N1CCN(CC2CC2)CC1",
        # route_length=3,
        # required_sms=["CCOC(=O)c1ccc(N)cc1"],
        target="O=S(=O)(NCc1ccnc2ccccc12)c1ccc(Cc2ccccc2)cc1"
    )
    # --- end configuration ---

    print(f"using training run: {LOGBOOK_DIR}")

    # 1. resolve checkpoint path
    checkpoints_root = LOGBOOK_DIR / "training" / "checkpoints"
    if CHECKPOINT_TOKENS == "latest":
        print("resolving latest checkpoint...")
        checkpoint_path = find_latest_checkpoint(checkpoints_root)
        if checkpoint_path is None:
            raise FileNotFoundError(f"no checkpoints found in {checkpoints_root}")
    else:
        checkpoint_path = checkpoints_root / f"tokens_{CHECKPOINT_TOKENS}"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    print(f"using checkpoint: {checkpoint_path.name}")

    # 2. load model configuration
    config_path = LOGBOOK_DIR / "config.yaml"
    print(f"loading model config from: {config_path}")
    with open(config_path) as f:
        train_config_dict = yaml.safe_load(f)
    model_config = ModelConfig.model_validate(train_config_dict["model"])

    # 3. initialize planner
    print("initializing synthesis planner...")
    print(f"{model_config.use_prefix_lm=}")
    planner = SynthesisPlanner(checkpoint_path=checkpoint_path, model_config=model_config, device="cpu")
    print("planner ready.")

    # 4. run prediction
    print("\n" + "=" * 50)
    print(f"planning for target: {spec.target}")
    print(f"with spec:\n{spec.to_generation_prompt()}")
    print("=" * 50 + "\n")

    # this assumes your planner's `predict` method returns a list of `RouteNode`s
    # after parsing, validation, and filtering, just like in your eval runner.
    predicted_routes = planner.predict(
        specification=spec,
        stock=None,
        beam_size=BEAM_SIZE,
        max_new_tokens=MAX_NEW_TOKENS,
        length_penalty=LENGTH_PENALTY,
        show_pbar=True,
        cot_step="route_length",
    )

    # 5. display results
    if not predicted_routes:
        print("--- no valid routes found. ---")
    else:
        print(f"--- found {len(predicted_routes)} valid routes ---")
        for i, route in enumerate(predicted_routes):
            # assuming RouteNode has a to_sexpr() method
            print(f"\n--- rank {i + 1} ---")
            # print(route.to_s_expr())
            print(route.to_dict())

    print("\n... done.")


if __name__ == "__main__":
    main()
