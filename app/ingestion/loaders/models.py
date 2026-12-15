"""Serializable extraction results and shared input policies."""
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal
from app.config import settings

class ExtractionError(RuntimeError):
    """Safe, actionable extraction failure suitable for CLI output."""


@dataclass
class ExtractionWarning:
    code: str
    message: str
    location: int | None = None
    incomplete: bool = False

@dataclass
class DocumentBlock:
    text: str
    kind: str = "paragraph"
    page: int | None = None
    slide: int | None = None
    heading_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class ParsedDocument:
    source_path: str
    media_type: str
    parser_name: str
    parser_version: str = ""
    blocks: list[DocumentBlock] = field(default_factory=list)
    warnings: list[ExtractionWarning] = field(default_factory=list)
    status: Literal["success", "partial", "empty", "failed"] = "success"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks if b.text.strip())

    def finish(self) -> "ParsedDocument":
        if not self.text.strip():
            self.status = "empty"
        elif any(w.incomplete for w in self.warnings):
            self.status = "partial"
        return self

    def to_dict(self) -> dict:
        return asdict(self)

def parser_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"

def validate_input(file_path: str) -> Path:
    path = Path(file_path)
    if not path.is_file():
        raise ValueError("Input must be a regular file")
    if path.stat().st_size > settings.INGESTION_MAX_BYTES:
        raise ValueError("Input exceeds INGESTION_MAX_BYTES")
    return path

def read_text(file_path: str, *, encoding: str | None = None) -> tuple[str, list[ExtractionWarning]]:
    path = validate_input(file_path)
    with path.open("rb") as stream:
        data = stream.read(settings.INGESTION_MAX_BYTES + 1)
    if len(data) > settings.INGESTION_MAX_BYTES:
        raise ValueError("Input exceeds INGESTION_MAX_BYTES")
    warnings = []
    try:
        text = data.decode(encoding or settings.INGESTION_TEXT_ENCODING, errors="strict")
    except UnicodeDecodeError:
        fallback = settings.INGESTION_FALLBACK_ENCODING
        if not fallback:
            raise ValueError("Invalid text encoding; configure INGESTION_FALLBACK_ENCODING explicitly") from None
        text = data.decode(fallback, errors="strict")
        warnings.append(ExtractionWarning("fallback_encoding", f"Decoded with configured {fallback} fallback"))
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if any(ord(c) < 32 and c not in "\n\t\f" for c in text):
        raise ValueError("Input contains binary/control characters")
    return text, warnings
