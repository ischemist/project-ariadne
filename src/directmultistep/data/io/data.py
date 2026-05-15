from collections.abc import Iterator
from importlib import resources
from pathlib import Path

import yaml
from pydantic import ValidationError

from directmultistep.configs import VocabConfig
from directmultistep.data.io.blob import iter_text_lines
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import ConfigurationError, DMSException, FileFormatError, RouteParsingError
from directmultistep.logging import logger
from directmultistep.types import SmilesStr


def _normalize_sexpr_base_path(file_path: str | Path) -> Path:
    path = Path(file_path)
    if path.suffix == ".gz":
        return path.with_suffix("")
    return path


def sexpr_manifest_path(file_path: str | Path) -> Path:
    """return the canonical manifest sidecar path for a `.sexpr` or `.sexpr.gz` file."""
    return _normalize_sexpr_base_path(file_path).with_suffix(".manifest.json")


def sequence_lengths_path(file_path: str | Path) -> Path:
    """return the canonical `.sexpr.lengths` sidecar path for a sequence file."""
    return _normalize_sexpr_base_path(file_path).with_suffix(".sexpr.lengths")


def load_vocab_config(version: str) -> VocabConfig:
    """load and validate a bundled vocabulary configuration."""
    resource_path = f"{version}_vocab.yaml"
    try:
        with (
            resources.files("directmultistep.assets.vocabulary")
            .joinpath(resource_path)
            .open("r", encoding="utf-8") as f
        ):
            raw_config = yaml.safe_load(f)
            return VocabConfig.model_validate(raw_config)
    except FileNotFoundError as e:
        raise ConfigurationError(
            f"vocab config '{resource_path}' not found.",
            code="config.vocab_not_found",
            context={"resource_path": resource_path, "version": version},
        ) from e
    except ValidationError as e:
        raise ConfigurationError(
            f"vocab config '{resource_path}' is invalid:\n{e}",
            code="config.vocab_invalid",
            context={"resource_path": resource_path, "version": version},
        ) from e


def load_routes_from_sexpr(file_path: str | Path) -> list[RouteNode]:
    """load RouteNode objects from a line-delimited s-expression file."""
    return list(stream_routes_from_sexpr(file_path))


def stream_routes_from_sexpr(file_path: str | Path) -> Iterator[RouteNode]:
    """stream RouteNode objects from a line-delimited s-expression file."""
    file_path = Path(file_path)
    for line_number, sexpr in enumerate(iter_text_lines(file_path), start=1):
        sexpr = sexpr.strip()
        if not sexpr:
            continue
        try:
            yield RouteNode.from_s_expr(sexpr)
        except RouteParsingError as e:
            raise FileFormatError(
                f"failed to parse route on line {line_number}: {sexpr}",
                code="io.route_parse_failed",
                context={"path": str(file_path), "line_number": line_number, "sexpr": sexpr},
            ) from e
        except DMSException as e:
            raise FileFormatError(
                f"failed to parse route on line {line_number}: {sexpr}",
                code="io.route_parse_failed",
                context={
                    "path": str(file_path),
                    "line_number": line_number,
                    "sexpr": sexpr,
                    "cause_code": e.code,
                },
            ) from e


def stream_sequence_from_sexpr(file_path: str | Path) -> Iterator[str]:
    """stream raw s-expression lines from a line-delimited sequence file."""
    for sexpr in iter_text_lines(file_path):
        sexpr = sexpr.strip()
        if sexpr:
            yield sexpr


def load_stock(path: Path, skip_header: bool = False) -> set[SmilesStr]:
    """
    load a chemical stock from a file with one smiles per line.
    this function ASSUMES the stock file is already canonicalized for performance.
    """
    logger.warning("loading stock without canonicalization. ensure stock file is pre-canonicalized.")
    with open(path, encoding="utf-8") as f:
        if skip_header:
            next(f)
        return {SmilesStr(line.strip()) for line in f if line.strip()}
