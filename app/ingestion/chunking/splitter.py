"""Paragraph-aware splitting with a hard character limit."""
import re
from dataclasses import asdict
from app.ingestion.loaders.models import ParsedDocument

def chunk_text(text: str, chunk_size: int = 1500) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    chunks: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        rest = paragraph.strip()
        pieces = []
        while len(rest) > chunk_size:
            window = rest[:chunk_size]
            boundaries = [m.end() for m in re.finditer(r"[.!?](?=\s)", window)]
            cut = boundaries[-1] if boundaries else max(window.rfind(" "), window.rfind("\n"))
            if cut <= 0:
                cut = chunk_size
            pieces.append(rest[:cut].strip())
            rest = rest[cut:].lstrip()
        if rest:
            pieces.append(rest)
        for piece in pieces:
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) > chunk_size:
                if current:
                    chunks.append(current)
                current = piece
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks

def chunk_document(document: ParsedDocument, chunk_size: int = 1500) -> list[dict]:
    output = []
    for index, block in enumerate(document.blocks):
        metadata = asdict(block)
        metadata.pop("text")
        for text in chunk_text(block.text, chunk_size):
            output.append({"text": text, "block_index": index, **metadata})
    return output
