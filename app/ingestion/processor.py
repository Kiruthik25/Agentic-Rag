"""Parse, validate, chunk and replace documents in Qdrant."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import uuid

import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.ingestion.chunking.splitter import chunk_document
from app.ingestion.loaders import LOADERS, load_document_bounded
from app.ingestion.loaders.models import ExtractionError

PROCESSED_DATA_DIR = "processed_data"
qdrant_client = None


def get_client() -> QdrantClient:
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
    return qdrant_client


def embed_texts(texts: list[str]) -> list[list[float]]:
    from app.services.retrieval.embedding import embed_texts as embed
    return embed(texts)


def get_embedding_dim() -> int:
    from app.services.retrieval.embedding import get_embedding_dim as dimension
    return dimension()


@dataclass
class FileOutcome:
    filename: str
    status: str
    chunks: int = 0
    message: str = ""


def _safe_relative(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Output names must be relative paths without traversal")
    return path


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    folder = Path(PROCESSED_DATA_DIR) / _safe_relative(source_type)
    dest = folder / (_safe_relative(filename).as_posix() + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Atomic file replacement prevents truncated JSON on interruption.
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as stream:
            temp_name = stream.name
            json.dump(data, stream, ensure_ascii=False, indent=2)
        Path(temp_name).replace(dest)
    finally:
        if temp_name:
            Path(temp_name).unlink(missing_ok=True)
    return str(dest)


def process_file(file_path: str, filename: str, source_type: str) -> FileOutcome:
    if Path(file_path).suffix.lower() not in LOADERS:
        return FileOutcome(filename, "skipped", message="Unsupported format")
    try:
        _safe_relative(source_type)
        _safe_relative(filename)
        with logfire.span("Processing File", file=filename, source=source_type):
            document = load_document_bounded(file_path)
            if document.status in {"empty", "failed"}:
                return FileOutcome(filename, document.status, message="No usable extracted text; previous index retained")
            if document.status == "partial" and not settings.INGESTION_ALLOW_PARTIAL:
                return FileOutcome(filename, "failed", message="Partial extraction rejected; previous index retained. Warnings: " + ", ".join(sorted({w.code for w in document.warnings})))
            records = chunk_document(document, settings.INGESTION_CHUNK_SIZE)
            chunks = [record["text"] for record in records]
            if not chunks:
                return FileOutcome(filename, "empty", message="No usable chunks")
            embeddings = embed_texts(chunks)
            if len(embeddings) != len(chunks):
                raise ValueError("Embedding count does not match chunk count")
            document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_type}/{Path(filename).as_posix()}"))
            generation = hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            points = []
            for index, (record, vector) in enumerate(zip(records, embeddings)):
                points.append(models.PointStruct(
                    id=str(uuid.uuid5(uuid.UUID(document_id), f"{generation}:{index}")),
                    vector=vector,
                    payload={**record, "source": filename, "source_type": source_type,
                             "document_id": document_id, "generation": generation,
                             "extraction_status": document.status, "parser_name": document.parser_name,
                             "parser_version": document.parser_version,
                             "extraction_warnings": [asdict(w) for w in document.warnings]},
                ))
            client = get_client()
            for start in range(0, len(points), 64):
                client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points[start:start + 64], wait=True)
            # Delete obsolete generations only after the complete new generation exists.
            client.delete(collection_name=settings.QDRANT_COLLECTION,
                          points_selector=models.FilterSelector(filter=models.Filter(
                              must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
                              must_not=[models.FieldCondition(key="generation", match=models.MatchValue(value=generation))],
                          )), wait=True)
            saved = {"filename": filename, "source_type": source_type, "document_id": document_id,
                     "generation": generation, "chunks": chunks, "chunk_metadata": records,
                     "document": document.to_dict(), "indexed_points": len(points)}
            save_processed_locally(saved, source_type, filename)
            return FileOutcome(filename, document.status, len(points))
    except Exception as exc:
        # Do not log arbitrary parser/SDK messages that can contain credentials.
        logfire.error("Document ingestion failed", filename=filename, error_type=type(exc).__name__)
        if isinstance(exc, (ExtractionError, TimeoutError)):
            message = str(exc)
        else:
            message = f"Ingestion failed ({type(exc).__name__}); check extraction policy, configuration and services"
        return FileOutcome(filename, "failed", message=message)


def process_directory(dir_path: str, source_type: str) -> list[FileOutcome]:
    root = Path(dir_path)
    return [process_file(str(path), path.relative_to(root).as_posix(), source_type)
            for path in sorted(root.rglob("*")) if path.is_file() and not path.is_symlink()]


def _source_type(name: str) -> str:
    return "true" if "true" in name.lower() else "noisy" if "noisy" in name.lower() else name


def run_universal_ingestion(base_dir: str, explicit_source_type: str | None = None,
                            wipe: bool = False) -> list[FileOutcome]:
    root = Path(base_dir)
    if not root.is_dir():
        raise ValueError("Input path must be a directory")
    if settings.INGESTION_CHUNK_SIZE <= 0:
        raise ValueError("INGESTION_CHUNK_SIZE must be positive")
    client = get_client()
    if wipe and client.collection_exists(settings.QDRANT_COLLECTION):
        client.delete_collection(settings.QDRANT_COLLECTION)
    if not client.collection_exists(settings.QDRANT_COLLECTION):
        client.create_collection(collection_name=settings.QDRANT_COLLECTION,
                                 vectors_config=models.VectorParams(size=get_embedding_dim(), distance=models.Distance.COSINE))
    outcomes = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root)
        # Keep paths relative to the CLI root so same-name files cannot collide.
        source = explicit_source_type or _source_type(relative.parts[0] if len(relative.parts) > 1 else root.name)
        outcomes.append(process_file(str(path), relative.as_posix(), source))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="DATA")
    parser.add_argument("source_type", nargs="?")
    parser.add_argument("--wipe", action="store_true", help="Intentionally delete and recreate the collection")
    args = parser.parse_args(argv)
    try:
        outcomes = run_universal_ingestion(args.directory, args.source_type, args.wipe)
    except Exception as exc:
        print(f"Ingestion failed ({type(exc).__name__}); check input path, configuration and services")
        return 1
    for outcome in outcomes:
        print(json.dumps(asdict(outcome)))
    counts = Counter(outcome.status for outcome in outcomes)
    print(json.dumps({"summary": dict(counts), "indexed_chunks": sum(o.chunks for o in outcomes)}))
    return 1 if any(counts[s] for s in ("failed", "partial", "empty")) else 0


if __name__ == "__main__":
    raise SystemExit(main())
