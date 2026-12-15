"""Explicit Office parsers with ordered blocks and documented content policies."""
from pathlib import Path
from zipfile import ZipFile
from app.config import settings
from app.ingestion.loaders.models import DocumentBlock, ExtractionWarning, ParsedDocument, parser_version, validate_input


def _check_archive(path: Path) -> None:
    with ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > settings.INGESTION_MAX_BYTES * 4:
            raise ValueError("Expanded Office archive exceeds resource limit")


def load_office(file_path: str) -> ParsedDocument:
    path = validate_input(file_path)
    _check_archive(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _load_docx(file_path)
    if suffix == ".pptx":
        return _load_pptx(file_path)
    raise ValueError("Supported Office formats are .docx and .pptx")


def _load_docx(file_path: str) -> ParsedDocument:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        raise RuntimeError("DOCX extraction requires python-docx>=1.2") from None
    document = Document(file_path)
    result = ParsedDocument(file_path, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "python-docx", parser_version("python-docx"))
    headings = []
    for element in document.element.body:
        if element.tag.endswith("}p"):
            paragraph = Paragraph(element, document)
            text = paragraph.text
            style = paragraph.style.name if paragraph.style else ""
            kind = "paragraph"
            if style.startswith("Heading"):
                kind = "heading"
                try:
                    level = int(style.split()[-1])
                except ValueError:
                    level = 1
                headings = headings[:level - 1] + [text]
            if text.strip():
                result.blocks.append(DocumentBlock(text, kind, heading_path=list(headings)))
        elif element.tag.endswith("}tbl"):
            rows = [[cell.text for cell in row.cells] for row in Table(element, document).rows]
            result.blocks.append(DocumentBlock("\n".join(" | ".join(row) for row in rows), "table", heading_path=list(headings), metadata={"rows": rows}))
    # Explicit body-only policy: these exclusions make the result partial.
    excluded = []
    for name, query in [("tracked changes", ".//w:ins | .//w:del"), ("images", ".//w:drawing | .//w:pict"), ("comments", ".//w:commentRangeStart"), ("text boxes", ".//w:txbxContent")]:
        if document.element.xpath(query):
            excluded.append(name)
    for section in document.sections:
        for part in (section.header, section.footer, section.first_page_header, section.first_page_footer, section.even_page_header, section.even_page_footer):
            if any(p.text.strip() for p in part.paragraphs) or part.tables:
                excluded.append("headers/footers")
    if excluded:
        result.warnings.append(ExtractionWarning("office_excluded_content", "Body-only policy excludes: " + ", ".join(sorted(set(excluded))), incomplete=True))
    result.metadata["policy"] = "Body paragraphs and tables; no pagination, images, comments, revisions or headers/footers"
    return result.finish()


def _load_pptx(file_path: str) -> ParsedDocument:
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError:
        raise RuntimeError("PPTX extraction requires python-pptx>=1.0") from None
    presentation = Presentation(file_path)
    if len(presentation.slides) > settings.INGESTION_MAX_PAGES:
        raise ValueError("Presentation exceeds INGESTION_MAX_PAGES")
    result = ParsedDocument(file_path, "application/vnd.openxmlformats-officedocument.presentationml.presentation", "python-pptx", parser_version("python-pptx"))
    for number, slide in enumerate(presentation.slides, 1):
        title = slide.shapes.title.text if slide.shapes.title else ""
        def extract(shapes) -> None:
            for shape in shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                    extract(shape.shapes)
                elif shape.has_table:
                    rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                    result.blocks.append(DocumentBlock("\n".join(" | ".join(row) for row in rows), "table", slide=number, heading_path=[title] if title else [], metadata={"rows": rows}))
                elif shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        if paragraph.text.strip():
                            result.blocks.append(DocumentBlock(paragraph.text, "heading" if shape == slide.shapes.title else "paragraph", slide=number, heading_path=[title] if title else [], metadata={"list_level": paragraph.level}))
                elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE or getattr(shape, "has_chart", False):
                    result.warnings.append(ExtractionWarning("office_visual_content", "Image/chart text is not extracted", number, True))
        extract(slide.shapes)
        if slide.has_notes_slide:
            frame = slide.notes_slide.notes_text_frame
            if frame and frame.text.strip():
                result.blocks.append(DocumentBlock(frame.text, "notes", slide=number, heading_path=[title] if title else []))
    result.metadata["policy"] = "Shape order, grouped text, tables and speaker notes; no image/chart OCR or comments"
    with ZipFile(file_path) as archive:
        if any(name.startswith("ppt/comments/") for name in archive.namelist()):
            result.warnings.append(ExtractionWarning("office_comments", "PowerPoint comments are excluded", incomplete=True))
    return result.finish()


def parse_office(file_path: str) -> str:
    return load_office(file_path).text
