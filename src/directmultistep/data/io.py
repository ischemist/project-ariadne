import gzip
from collections.abc import Generator
from importlib import resources
from pathlib import Path

import yaml
from pydantic import ValidationError

from directmultistep.configs import VocabConfig
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import ConfigurationError, DMSException, FileIOError
from directmultistep.logging import logger
from directmultistep.types import SmilesStr


def _normalize_sexpr_base_path(file_path: str | Path) -> Path:
    path = Path(file_path)
    if path.suffix == ".gz":
        return path.with_suffix("")
    return path


def sexpr_manifest_path(file_path: str | Path) -> Path:
    """returns the canonical manifest sidecar path for a `.sexpr` or `.sexpr.gz` file."""
    return _normalize_sexpr_base_path(file_path).with_suffix(".manifest.json")


def sequence_lengths_path(file_path: str | Path) -> Path:
    """returns the canonical `.sexpr.lengths` sidecar path for a sequence file."""
    return _normalize_sexpr_base_path(file_path).with_suffix(".sexpr.lengths")


def load_vocab_config(version: str) -> VocabConfig:
    """
    loads and validates a vocabulary configuration file bundled with the package.
    """
    resource_path = f"{version}_vocab.yaml"
    try:
        with resources.files("directmultistep.assets.vocabulary").joinpath(resource_path).open("r") as f:
            raw_config = yaml.safe_load(f)
            # here is the magic: parse the raw dict into our validated pydantic model
            return VocabConfig.model_validate(raw_config)

    except FileNotFoundError as e:
        raise ConfigurationError(f"vocab config '{resource_path}' not found.") from e
    except ValidationError as e:
        # pydantic raises a ValidationError with beautiful, human-readable error messages
        raise ConfigurationError(f"vocab config '{resource_path}' is invalid:\n{e}") from e


def load_routes_from_sexpr(file_path: str | Path) -> list[RouteNode]:
    """loads a list of RouteNode objects from a line-delimited s-expression file."""
    return list(stream_routes_from_sexpr(file_path))


def stream_routes_from_sexpr(file_path: str | Path) -> Generator[RouteNode]:
    """streams RouteNode objects from a line-delimited s-expression file."""
    file_path = Path(file_path)
    _open = gzip.open if file_path.suffix == ".gz" else open

    try:
        with _open(file_path, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                sexpr = line.strip()
                if not sexpr:
                    continue
                try:
                    yield RouteNode.from_s_expr(sexpr)
                except Exception as e:
                    # raising here is better bc the caller can decide to log/skip
                    raise DMSException(f"Failed to parse route on line {i}: {sexpr}") from e
    except FileNotFoundError as e:
        raise FileIOError(f"File not found: {file_path}") from e
    except DMSException:
        raise
    except Exception as e:
        raise DMSException(f"Unexpected error streaming from {file_path}") from e


def stream_sequence_from_sexpr(file_path: str | Path) -> Generator[str]:
    """streams RouteNode objects from a line-delimited s-expression file."""
    file_path = Path(file_path)
    _open = gzip.open if file_path.suffix == ".gz" else open

    try:
        with _open(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                sexpr = line.strip()
                if not sexpr:
                    continue
                yield sexpr
    except FileNotFoundError as e:
        raise FileIOError(f"File not found: {file_path}") from e
    except Exception as e:
        raise DMSException(f"Unexpected error streaming from {file_path}") from e


def load_stock(path: Path, skip_header: bool = False) -> set[SmilesStr]:
    """
    loads a chemical stock from a file with one smiles per line.
    this function ASSUMES the stock file is already canonicalized for performance.
    """
    logger.warning("loading stock without canonicalization. ensure stock file is pre-canonicalized.")
    with open(path) as f:
        if skip_header:
            next(f)
        return {SmilesStr(line.strip()) for line in f if line.strip()}


if __name__ == "__main__":
    print(load_vocab_config("v2_1_sexp_dms"))
