"""
generates evaluation prompt files from n1 and n5 test routes.

creates prompt-only files (without SOS token or full sequences) for each test set,
with one file per prompt variation. useful for creating evaluation inputs without
special tokens.

usage:
    uv run scripts/curation/4-prepare-test-prompts.py
"""

from pathlib import Path

from directmultistep.data.curation.utils import pre_generate_evaluation_prompts
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY
from directmultistep.exceptions import FileIOError
from directmultistep.logging import logger


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    test_routes_dir = base_dir / "data" / "processed" / "paroutes"
    test_output_dir = test_routes_dir / "test_prompts"

    test_files = [
        ("n1-routes-canon.sexpr.gz", "n1"),
        ("n1-50-routes-canon.sexpr.gz", "n1-50"),
        ("n1-500-routes-canon.sexpr.gz", "n1-500"),
        ("n5-routes-canon.sexpr.gz", "n5"),
        ("n5-50-routes-canon.sexpr.gz", "n5-50"),
        ("n5-500-routes-canon.sexpr.gz", "n5-500"),
    ]
    eval_variations = [PROMPT_VARIATION_REGISTRY[k] for k in ["T", "TL", "TSd", "TLSd"]]

    for filename, prefix in test_files:
        input_path = test_routes_dir / filename
        output_subdir = test_output_dir / prefix

        if not input_path.exists():
            logger.error(f"test file not found: {input_path}")
            continue

        try:
            pre_generate_evaluation_prompts(
                input_routes_path=input_path, output_dir=output_subdir, output_prefix=prefix, variations=eval_variations
            )
            logger.info(f"evaluation prompt generation complete for {prefix}.")

        except FileIOError as e:
            logger.error(f"failed to generate prompts for {prefix}: {e}")


if __name__ == "__main__":
    main()
