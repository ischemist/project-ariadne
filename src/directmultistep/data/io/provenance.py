import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class FileInfo:
    path: str
    sha256: str
    label: str | None = None
    content_sha256: str | None = None

    def to_manifest_dict(self) -> dict[str, str]:
        manifest_dict = {
            "path": self.path,
            "sha256": self.sha256,
        }
        if self.label is not None:
            manifest_dict["label"] = self.label
        if self.content_sha256 is not None:
            manifest_dict["content_sha256"] = self.content_sha256
        return manifest_dict


class ContentHasher:
    """calculate a deterministic, order-dependent hash of streaming text content."""

    def __init__(self) -> None:
        self._hasher = hashlib.sha256()

    def update(self, line: str) -> None:
        line_hash = hashlib.sha256(line.encode("utf-8")).digest()
        self._hasher.update(line_hash)

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


def calculate_file_sha256(path: str | Path) -> str:
    """calculate a file sha256 hash in chunks."""
    file_path = Path(path)
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def to_repo_relative_str(path: str | Path) -> str:
    """return a repo-relative path string when possible, else an absolute path."""
    resolved_path = Path(path).resolve()
    try:
        return str(resolved_path.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved_path)


def build_file_info(
    path: str | Path,
    *,
    label: str | None = None,
    content_sha256: str | None = None,
) -> FileInfo:
    file_path = Path(path)
    return FileInfo(
        path=to_repo_relative_str(file_path),
        sha256=calculate_file_sha256(file_path),
        label=label,
        content_sha256=content_sha256,
    )


def write_manifest(
    manifest_path: str | Path,
    *,
    action: str,
    source_files: list[FileInfo],
    output_files: Mapping[str, FileInfo],
    parameters: dict[str, Any] | None = None,
    statistics: dict[str, Any] | None = None,
) -> Path:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(),
        "action": action,
        "parameters": parameters or {},
        "source_files": [file_info.to_manifest_dict() for file_info in source_files],
        "output_files": {label: file_info.to_manifest_dict() for label, file_info in output_files.items()},
        "statistics": statistics or {},
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path
