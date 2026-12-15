"""Page-preserving PDF extraction with optional, bounded OCR."""
from app.config import settings
from app.ingestion.loaders.models import DocumentBlock, ExtractionWarning, ParsedDocument, parser_version, validate_input


def _ocr_page(file_path: str, index: int) -> str:
    try:
        import pypdfium2
        import pytesseract
    except ImportError:
        raise RuntimeError("OCR requires requirements-ocr.txt and the Tesseract executable") from None
    with pypdfium2.PdfDocument(file_path, password=settings.INGESTION_PDF_PASSWORD) as document:
        page = document[index]
        try:
            width, height = page.get_size()
            if width * height * 4 > settings.INGESTION_OCR_MAX_PIXELS:
                raise ValueError("OCR render exceeds INGESTION_OCR_MAX_PIXELS")
            bitmap = page.render(scale=2)
            try:
                image = bitmap.to_pil()
                try:
                    return pytesseract.image_to_string(image, lang=settings.INGESTION_OCR_LANGUAGE, timeout=settings.INGESTION_OCR_TIMEOUT)
                finally:
                    image.close()
            finally:
                bitmap.close()
        finally:
            page.close()


def load_pdf(file_path: str) -> ParsedDocument:
    validate_input(file_path)
    try:
        from pypdf import PdfReader
    except ImportError:
        raise RuntimeError("PDF extraction requires pypdf") from None
    result = ParsedDocument(file_path, "application/pdf", "pypdf", parser_version("pypdf"))
    pages: list[DocumentBlock] = []
    primary_failed = False
    # Keep exceptions sanitized: parser exceptions may contain supplied passwords.
    with open(file_path, "rb") as stream:
        try:
            reader = PdfReader(stream)
            if reader.is_encrypted and not reader.decrypt(settings.INGESTION_PDF_PASSWORD or ""):
                raise ValueError("PDF password is missing or incorrect")
            if len(reader.pages) > settings.INGESTION_MAX_PAGES:
                raise ValueError("PDF exceeds INGESTION_MAX_PAGES")
            for number, page in enumerate(reader.pages, 1):
                text = ""
                try:
                    text = page.extract_text() or ""
                except Exception:
                    result.warnings.append(ExtractionWarning("primary_page_failed", "Primary page extraction failed; trying fallback", number))
                pages.append(DocumentBlock(text, "page", page=number, metadata={"parser": "pypdf", "parser_version": result.parser_version}))
        except ValueError as exc:
            if str(exc) in {"PDF password is missing or incorrect", "PDF exceeds INGESTION_MAX_PAGES"}:
                raise
            primary_failed = True
        except Exception:
            primary_failed = True
    if primary_failed:
        result.warnings.append(ExtractionWarning("primary_document_failed", "Primary PDF parser failed; trying fallback"))
        pages = []
    missing = primary_failed or any(not page.text.strip() for page in pages)
    if missing:
        try:
            import pdfplumber
            with pdfplumber.open(file_path, password=settings.INGESTION_PDF_PASSWORD) as document:
                if len(document.pages) > settings.INGESTION_MAX_PAGES:
                    raise ValueError("PDF exceeds INGESTION_MAX_PAGES")
                if not pages:
                    pages = [DocumentBlock("", "page", page=i + 1) for i in range(len(document.pages))]
                for index, block in enumerate(pages):
                    if block.text.strip():
                        continue
                    try:
                        page = document.pages[index]
                        block.text = page.extract_text() or ""
                        block.metadata = {"parser": "pdfplumber", "parser_version": parser_version("pdfplumber"), "has_images": bool(page.images)}
                    except Exception:
                        result.warnings.append(ExtractionWarning("fallback_page_failed", "Fallback page extraction failed", index + 1))
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc) == "PDF exceeds INGESTION_MAX_PAGES":
                raise
            result.warnings.append(ExtractionWarning("fallback_failed", "Fallback PDF parser failed", incomplete=not pages))
    for index, block in enumerate(pages):
        if block.text.strip():
            # Detect one common symptom; this is not a full layout-quality score.
            if "\ufffd" in block.text:
                result.warnings.append(ExtractionWarning("damaged_text", "Replacement characters found in extracted page", index + 1, True))
            continue
        if settings.INGESTION_OCR_ENABLED:
            try:
                block.text = _ocr_page(file_path, index)
                block.metadata = {"parser": "tesseract", "language": settings.INGESTION_OCR_LANGUAGE}
            except Exception:
                result.warnings.append(ExtractionWarning("ocr_failed", "OCR failed; check optional dependencies, language packs and resource limits", index + 1))
        if not block.text.strip():
            # A blank result does not prove a blank source page.
            result.warnings.append(ExtractionWarning("missing_page_text", "No usable page text; page may be blank, scanned or unreadable", index + 1, True))
    result.blocks = pages
    result.metadata["page_count"] = len(pages)
    return result.finish()


def parse_pdf(file_path: str) -> str:
    return load_pdf(file_path).text
