from dataclasses import dataclass
from pathlib import Path

from directmultistep.data.io import ContentHasher


@dataclass(frozen=True)
class GeneratedTextFileSummary:
    path: Path
    line_count: int
    content_sha256: str


def summarize_text_output(path: Path, *, line_count: int, hasher: ContentHasher) -> GeneratedTextFileSummary:
    return GeneratedTextFileSummary(
        path=path,
        line_count=line_count,
        content_sha256=hasher.hexdigest(),
    )
