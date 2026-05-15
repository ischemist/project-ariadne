import gzip
from collections.abc import Iterable, Iterator
from io import TextIOWrapper
from pathlib import Path

from directmultistep.exceptions import FileIOError


def iter_text_lines(path: str | Path) -> Iterator[str]:
    """stream text lines from plain or gzipped files without trailing newlines."""
    file_path = Path(path)
    opener = gzip.open if file_path.suffix == ".gz" else open

    try:
        with opener(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")
    except FileNotFoundError as e:
        raise FileIOError(
            f"file not found: {file_path}",
            code="io.not_found",
            context={"path": str(file_path)},
        ) from e
    except OSError as e:
        raise FileIOError(
            f"unexpected error reading from {file_path}",
            code="io.read_failed",
            context={"path": str(file_path)},
        ) from e

def save_lines_gz(lines: Iterable[str], path: str | Path) -> int:
    """write newline-delimited text lines to a deterministic gzip file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    line_count = 0
    try:
        with (
            file_path.open("wb") as raw_file,
            gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0) as gzip_file,
            TextIOWrapper(gzip_file, encoding="utf-8") as text_file,
        ):
            for line in lines:
                text_file.write(line)
                text_file.write("\n")
                line_count += 1
    except OSError as e:
        raise FileIOError(
            f"unexpected error writing to {file_path}",
            code="io.write_failed",
            context={"path": str(file_path)},
        ) from e
    return line_count
