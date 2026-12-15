"""Lazy format dispatch and process-isolated parsing for the ingestion CLI."""
import importlib
import multiprocessing
from multiprocessing.connection import Connection
from pathlib import Path

from app.config import settings
from app.ingestion.loaders.models import ExtractionError, ParsedDocument, validate_input

LOADERS = {
    ".pdf": ("pdf", "load_pdf"),
    ".html": ("html", "load_html"),
    ".htm": ("html", "load_html"),
    ".txt": ("text", "load_text"),
    ".docx": ("office", "load_office"),
    ".pptx": ("office", "load_office"),
}


def load_document(file_path: str) -> ParsedDocument:
    """In-process API; use load_document_bounded for untrusted inputs."""
    validate_input(file_path)
    try:
        module, function = LOADERS[Path(file_path).suffix.lower()]
    except KeyError:
        raise ValueError("Unsupported document format") from None
    loader = getattr(importlib.import_module(f"app.ingestion.loaders.{module}"), function)
    return loader(file_path)


def _worker(file_path: str, connection: Connection) -> None:
    try:
        connection.send((True, load_document(file_path)))
    except Exception as exc:
        # Include no document contents/passwords from parser exceptions.
        safe_messages = {
            "HTML extraction requires beautifulsoup4", "PDF extraction requires pypdf",
            "DOCX extraction requires python-docx>=1.2", "PPTX extraction requires python-pptx>=1.0",
            "Invalid text encoding; configure INGESTION_FALLBACK_ENCODING explicitly",
            "Input contains binary/control characters", "Input exceeds INGESTION_MAX_BYTES",
            "Expanded Office archive exceeds resource limit", "PDF exceeds INGESTION_MAX_PAGES",
            "Presentation exceeds INGESTION_MAX_PAGES", "PDF password is missing or incorrect",
            "Unsupported document format",
        }
        message = str(exc) if str(exc) in safe_messages else f"Extraction failed ({type(exc).__name__}); check format, encoding, dependencies and configured limits"
        connection.send((False, message))
    finally:
        connection.close()


def load_document_bounded(file_path: str) -> ParsedDocument:
    validate_input(file_path)
    if settings.INGESTION_TIMEOUT <= 0:
        raise ValueError("INGESTION_TIMEOUT must be positive")
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(file_path, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(settings.INGESTION_TIMEOUT):
            raise TimeoutError("Extraction exceeded INGESTION_TIMEOUT")
        try:
            success, result = receiver.recv()
        except EOFError:
            raise RuntimeError("Extraction worker exited unexpectedly") from None
        if not success:
            raise ExtractionError(result)
        return result
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
