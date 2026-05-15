import bz2
import gzip
import json
from collections.abc import Iterable, Iterator
from io import TextIOWrapper
from pathlib import Path
from typing import Any, TextIO

import yaml

from directmultistep.exceptions import FileFormatError, FileIOError


def _open_text_reader(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    if path.suffix == ".bz2":
        return bz2.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def stream_text_lines(path: str | Path) -> Iterator[str]:
    """stream text lines from plain, gzipped, or bz2-compressed files."""
    file_path = Path(path)
    try:
        with _open_text_reader(file_path) as f:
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


def load_text(path: str | Path) -> str:
    """load a full text blob from plain, gzipped, or bz2-compressed files."""
    file_path = Path(path)
    try:
        with _open_text_reader(file_path) as f:
            return f.read()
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


def save_text(text: str, path: str | Path) -> None:
    """save a full text blob, using deterministic gzip when writing `.gz` files."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if file_path.suffix == ".gz":
            with (
                file_path.open("wb") as raw_file,
                gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0) as gzip_file,
                TextIOWrapper(gzip_file, encoding="utf-8") as text_file,
            ):
                text_file.write(text)
            return

        if file_path.suffix == ".bz2":
            with bz2.open(file_path, "wt", encoding="utf-8") as f:
                f.write(text)
            return

        with file_path.open("w", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        raise FileIOError(
            f"unexpected error writing to {file_path}",
            code="io.write_failed",
            context={"path": str(file_path)},
        ) from e


def load_json(path: str | Path) -> Any:
    """load json from plain, gzipped, or bz2-compressed files."""
    file_path = Path(path)
    try:
        return json.loads(load_text(file_path))
    except json.JSONDecodeError as e:
        raise FileFormatError(
            f"invalid json in {file_path}: {e}",
            code="io.json_invalid",
            context={"path": str(file_path)},
        ) from e


def save_json(
    data: Any,
    path: str | Path,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> None:
    """save json to plain, gzipped, or bz2-compressed files."""
    text = json.dumps(data, indent=indent, sort_keys=sort_keys)
    if indent is not None:
        text += "\n"
    save_text(text, path)


def load_yaml(path: str | Path) -> Any:
    """load yaml from plain, gzipped, or bz2-compressed files."""
    file_path = Path(path)
    try:
        return yaml.safe_load(load_text(file_path))
    except yaml.YAMLError as e:
        raise FileFormatError(
            f"invalid yaml in {file_path}: {e}",
            code="io.yaml_invalid",
            context={"path": str(file_path)},
        ) from e


def save_yaml(
    data: Any,
    path: str | Path,
    *,
    sort_keys: bool = False,
) -> None:
    """save yaml to plain, gzipped, or bz2-compressed files."""
    text = yaml.safe_dump(data, sort_keys=sort_keys, allow_unicode=False)
    save_text(text, path)


def stream_jsonl(path: str | Path, *, skip_empty: bool = True) -> Iterator[Any]:
    """stream newline-delimited json rows from plain, gzipped, or bz2-compressed files."""
    file_path = Path(path)
    for line_number, line in enumerate(stream_text_lines(file_path), start=1):
        if not line.strip():
            if skip_empty:
                continue
            raise FileFormatError(
                f"empty jsonl row {line_number} in {file_path}",
                code="io.jsonl_empty_row",
                context={"path": str(file_path), "line_number": line_number},
            )
        try:
            yield json.loads(line)
        except json.JSONDecodeError as e:
            raise FileFormatError(
                f"invalid jsonl row {line_number} in {file_path}: {e}",
                code="io.jsonl_invalid",
                context={"path": str(file_path), "line_number": line_number},
            ) from e


def load_jsonl(path: str | Path, *, skip_empty: bool = True) -> list[Any]:
    """load newline-delimited json rows into memory."""
    return list(stream_jsonl(path, skip_empty=skip_empty))


def save_jsonl(rows: Iterable[Any], path: str | Path) -> int:
    """save newline-delimited json rows, using deterministic gzip for `.gz` outputs."""
    payload_lines = (json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows)
    return save_lines(payload_lines, path)


def load_lines(path: str | Path) -> list[str]:
    """load newline-delimited text into memory."""
    return list(stream_text_lines(path))


def save_lines(lines: Iterable[str], path: str | Path) -> int:
    """save newline-delimited text, using deterministic gzip for `.gz` outputs."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    line_count = 0
    try:
        if file_path.suffix == ".gz":
            with (
                file_path.open("wb") as raw_file,
                gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0) as gzip_file,
                TextIOWrapper(gzip_file, encoding="utf-8") as text_file,
            ):
                for line in lines:
                    text_file.write(line)
                    text_file.write("\n")
                    line_count += 1
            return line_count

        if file_path.suffix == ".bz2":
            with bz2.open(file_path, "wt", encoding="utf-8") as f:
                for line in lines:
                    f.write(line)
                    f.write("\n")
                    line_count += 1
            return line_count

        with file_path.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(line)
                f.write("\n")
                line_count += 1
        return line_count
    except OSError as e:
        raise FileIOError(
            f"unexpected error writing to {file_path}",
            code="io.write_failed",
            context={"path": str(file_path)},
        ) from e


def save_lines_gz(lines: Iterable[str], path: str | Path) -> int:
    """backward-compatible alias for deterministic gzip line writing."""
    return save_lines(lines, path)
