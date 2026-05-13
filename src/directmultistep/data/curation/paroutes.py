"""Processing functions for paroutes data."""

import gzip
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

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
        # Load JSON data (handle both compressed and uncompressed)
        if input_path.suffix == ".gz":
            with gzip.open(input_path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(input_path, encoding="utf-8") as f:
                data = json.load(f)

        if not isinstance(data, list):
            raise FileFormatError(
                f"Expected list of routes, got {type(data).__name__}",
                code="io.paroutes_invalid_top_level",
                context={"input_path": str(input_path), "actual_type": type(data).__name__},
            )

        processed_routes = []
        mixed_patent_count, no_patent_count = 0, 0
        for i, route_data in tqdm(
            enumerate(data), total=len(data), desc="Processing routes", unit="route", dynamic_ncols=True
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
                # Convert from paroutes format to RouteNode
                route = RouteNode.from_paroutes_dict(route_data)

                # Canonicalize all SMILES
                canonical_route = route.canonicalize()

                # Convert to S-expression
                sexpr = canonical_route.to_s_expr()
                processed_routes.append(sexpr)

            except Exception as e:
                logger.warning(f"Failed to process route {i}: {e}")

        if require_single_patent:
            logger.info(f"Kept {len(processed_routes)} single-patent routes.")
            logger.info(f"Discarded {mixed_patent_count} routes with mixed patents.")
            logger.info(f"Discarded {no_patent_count} routes with no patent info.")
        # Save as compressed S-expressions
        with gzip.open(output_path, "wt", encoding="utf-8") as f:
            for sexpr in processed_routes:
                f.write(sexpr + "\n")

    except FileNotFoundError as e:
        raise FileIOError(
            f"Input file not found: {input_path}",
            code="io.not_found",
            context={"path": str(input_path)},
        ) from e
    except json.JSONDecodeError as e:
        raise FileFormatError(
            f"Invalid JSON in {input_path}: {e}",
            code="io.json_invalid",
            context={"path": str(input_path)},
        ) from e
    except (FileIOError, FileFormatError):
        raise
    except Exception as e:
        raise DMSException(
            f"Unexpected error processing {input_path}: {e}",
            code="paroutes.processing_failed",
            context={"input_path": str(input_path), "output_path": str(output_path)},
        ) from e
