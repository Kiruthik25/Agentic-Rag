"""Strict, bounded text extraction preserving indentation."""
from platform import python_version

from app.ingestion.loaders.models import DocumentBlock, ParsedDocument, read_text

def load_text(file_path: str) -> ParsedDocument:
    text, warnings = read_text(file_path)
    return ParsedDocument(file_path, "text/plain", "python-text", python_version(), blocks=[DocumentBlock(text)], warnings=warnings).finish()

def parse_text(file_path: str) -> str:
    """Compatibility adapter for callers expecting a string."""
    return load_text(file_path).text
