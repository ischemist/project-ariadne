"""processing functions for paroutes data."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tqdm import tqdm

from directmultistep.data.io import load_json, save_lines
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException, FileFormatError, FileIOError
from directmultistep.logging import logger


def _extract_patent_ids_from_paroutes_dict(route_data: dict[str, Any]) -> set[str]:
    """
    recursively traverses a raw paroutes dictionary to find all unique patent ids.
    """
    patent_ids = set()

    node_type = route_data.get("type")

    # patent ids are only in 'reaction' nodes
    if node_type == "reaction":
        reaction_id = route_data.get("metadata", {}).get("ID")
        if reaction_id:
            patent_id = reaction_id.split(";")[0]
            patent_ids.add(patent_id)

    # recurse into children, regardless of node type
    for child in route_data.get("children", []):
        patent_ids.update(_extract_patent_ids_from_paroutes_dict(child))

    return patent_ids


def process_paroutes_file(input_path: str | Path, output_path: str | Path, require_single_patent: bool = False) -> None:
    """
    Process a paroutes JSON file by:
    1. Loading the JSON data
    2. Converting each route to RouteNode format
    3. Canonicalizing all SMILES
    4. Saving as S-expressions with gzip compression

    Args:
        input_path: Path to input JSON file (may be .gz compressed)
        output_path: Path to output S-expression file (.gz will be added if not present)
        require_single_patent: If True, only processes routes where all reactions
                               share a single patent ID.

    Raises:
        FileIOError: If file cannot be read or written
        FileFormatError: If file content is invalid
        DMSException: If processing fails
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Ensure output has .gz extension
    if output_path.suffix != ".gz":
        output_path = output_path.with_suffix(output_path.suffix + ".gz")

    try:
        data = load_json(input_path)

        if not isinstance(data, list):
            raise FileFormatError(
                f"Expected list of routes, got {type(data).__name__}",
                code="io.paroutes_invalid_top_level",
                context={"input_path": str(input_path), "actual_type": type(data).__name__},
            )

        mixed_patent_count, no_patent_count = 0, 0
        kept_count = 0

        def _iter_processed_routes() -> Iterator[str]:
            nonlocal mixed_patent_count, no_patent_count, kept_count
            for index, route_data in tqdm(
                enumerate(data),
                total=len(data),
                desc="Processing routes",
                unit="route",
                dynamic_ncols=True,
            ):
                if require_single_patent:
                    patent_ids = _extract_patent_ids_from_paroutes_dict(route_data)
                    if len(patent_ids) > 1:
                        mixed_patent_count += 1
                        continue
                    if len(patent_ids) == 0:
                        no_patent_count += 1
                        continue
                try:
                    route = RouteNode.from_paroutes_dict(route_data)
                    kept_count += 1
                    yield route.canonicalize().to_s_expr()
                except Exception as e:
                    logger.warning(f"Failed to process route {index}: {e}")

        if require_single_patent:
            save_lines(_iter_processed_routes(), output_path)
            logger.info(f"Kept {kept_count} single-patent routes.")
            logger.info(f"Discarded {mixed_patent_count} routes with mixed patents.")
            logger.info(f"Discarded {no_patent_count} routes with no patent info.")
        else:
            save_lines(_iter_processed_routes(), output_path)

    except FileIOError as e:
        if e.code == "io.not_found":
            raise FileIOError(
                f"Input file not found: {input_path}",
                code="io.not_found",
                context={"path": str(input_path)},
            ) from e
        raise
    except FileFormatError as e:
        if e.code == "io.json_invalid":
            raise FileFormatError(
                f"Invalid JSON in {input_path}: {e}",
                code="io.json_invalid",
                context={"path": str(input_path)},
            ) from e
        raise
    except DMSException:
        raise
    except Exception as e:
        raise DMSException(
            f"Unexpected error processing {input_path}: {e}",
            code="paroutes.processing_failed",
            context={"input_path": str(input_path), "output_path": str(output_path)},
        ) from e
