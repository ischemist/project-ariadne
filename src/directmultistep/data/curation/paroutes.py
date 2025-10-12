"""Processing functions for paroutes data."""

import gzip
import json
from pathlib import Path

from tqdm import tqdm

from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException, FileFormatError, FileIOError
from directmultistep.logging import logger


def process_paroutes_file(input_path: str | Path, output_path: str | Path) -> None:
    """
    Process a paroutes JSON file by:
    1. Loading the JSON data
    2. Converting each route to RouteNode format
    3. Canonicalizing all SMILES
    4. Saving as S-expressions with gzip compression

    Args:
        input_path: Path to input JSON file (may be .gz compressed)
        output_path: Path to output S-expression file (.gz will be added if not present)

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
            raise FileFormatError(f"Expected list of routes, got {type(data).__name__}")

        processed_routes = []
        for i, route_data in tqdm(
            enumerate(data), total=len(data), desc="Processing routes", unit="route", dynamic_ncols=True
        ):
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

        # Save as compressed S-expressions
        with gzip.open(output_path, "wt", encoding="utf-8") as f:
            for sexpr in processed_routes:
                f.write(sexpr + "\n")

    except FileNotFoundError as e:
        raise FileIOError(f"Input file not found: {input_path}") from e
    except json.JSONDecodeError as e:
        raise FileFormatError(f"Invalid JSON in {input_path}: {e}") from e
    except (FileIOError, FileFormatError):
        raise
    except Exception as e:
        raise DMSException(f"Unexpected error processing {input_path}: {e}") from e
