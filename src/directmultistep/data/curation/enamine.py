from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

from directmultistep.chem import canonicalize_smiles
from directmultistep.data.io import stream_text_lines
from directmultistep.exceptions import FileFormatError, FileIOError
from directmultistep.logging import logger

# Define the expected columns based on the example
COLUMNS = [
    "smiles", "id", "MW", "HAC", "sLogP", "HBA", "HBD", "RotBonds", "FSP3", "TPSA", "QED", "lead-like",
    "350/3_lead-like", "fragments", "strict_fragments", "PPI_modulators", "natural_product-like", "Type", "InChiKey"
]  # fmt:skip


@dataclass
class EnamineRecord:
    smiles: str
    reac_id: str
    bb_id1: str
    bb_id2: str
    type: str
    mol_id: str


def parse_enamine_line(line: str) -> EnamineRecord | None:
    """
    Parse a single line from the Enamine TSV file.

    Args:
        line: A tab-separated line from the file.

    Returns:
        EnamineRecord if parsing succeeds, None if line is malformed or skipped.
    """
    parts = line.strip().split("\t")
    if len(parts) != len(COLUMNS):
        logger.warning(f"Skipping malformed line: expected {len(COLUMNS)} columns, got {len(parts)}")
        return None

    data = dict(zip(COLUMNS, parts, strict=True))
    smiles = data["smiles"]
    mol_id = data["id"]
    record_type = data["Type"]

    # Validate id and type consistency (case-insensitive)
    if mol_id[0].lower() != record_type.lower():
        logger.warning(
            f"Mismatch between id and Type for {mol_id}: id starts with '{mol_id[0]}', Type is '{record_type}'"
        )

    # Extract BB ids: last two non-empty parts
    id_parts = [part for part in mol_id.split("_") if part]
    if len(id_parts) < 3:
        logger.warning(f"Invalid id format for {mol_id}: not enough parts")
        return None
    reac_id = id_parts[1]
    bb_id1 = id_parts[-2]
    bb_id2 = id_parts[-1]

    return EnamineRecord(smiles, reac_id, bb_id1, bb_id2, record_type, mol_id)


def process_enamine_file(
    file_path: str | Path,
    canonicalize: bool = False,
    limit: int | None = None,
) -> Generator[EnamineRecord]:
    """
    Process the Enamine file and yield records for memory efficiency.

    Args:
        file_path: Path to the Enamine TSV file (supports bz2).
        canonicalize: Whether to canonicalize SMILES.
        limit: Maximum number of records to process (None for all).

    Yields:
        EnamineRecord objects.
    """
    path = Path(file_path)

    if path.suffix != ".bz2":
        raise FileFormatError(
            f"Enamine file must be bz2 compressed, got: {file_path}",
            code="io.compression_required",
            context={"path": file_path, "required_suffix": ".bz2"},
        )

    count = 0
    try:
        for line_number, line in enumerate(stream_text_lines(path), start=1):
            if line_number == 1:
                continue
            record = parse_enamine_line(line)
            if record is None:
                continue
            if canonicalize:
                record.smiles = canonicalize_smiles(record.smiles)
            yield record
            count += 1
            if limit is not None and count >= limit:
                break
    except FileIOError as e:
        if e.code in {"io.not_found", "io.read_failed"}:
            raise
        raise FileIOError(
            f"Failed to read Enamine file: {file_path}",
            code="io.read_failed",
            context={"path": file_path},
        ) from e
