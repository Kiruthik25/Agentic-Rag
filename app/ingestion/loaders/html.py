"""Static HTML extraction; never executes scripts or fetches remote resources."""
import re
from app.config import settings
from app.ingestion.loaders.models import DocumentBlock, ParsedDocument, parser_version, read_text, validate_input


def load_html(file_path: str) -> ParsedDocument:
    try:
        from bs4 import BeautifulSoup, NavigableString, Tag
    except ImportError:
        raise RuntimeError("HTML extraction requires beautifulsoup4") from None
    path = validate_input(file_path)
    with path.open("rb") as stream:
        prefix = stream.read(8192)
    declared = re.search(br'<meta[^>]+charset\s*=\s*[\"\']?([a-zA-Z0-9_-]+)', prefix, re.I)
    text, warnings = read_text(file_path, encoding=declared.group(1).decode('ascii') if declared else None)
    soup = BeautifulSoup(text, "html.parser")
    result = ParsedDocument(file_path, "text/html", "beautifulsoup4", parser_version("beautifulsoup4"), warnings=warnings)
    result.metadata["title"] = soup.title.get_text(" ", strip=True) if soup.title else ""
    for node in soup.select("script, style, meta, head, template, [hidden], [aria-hidden='true']"):
        node.decompose()
    if settings.INGESTION_HTML_FILTER_BOILERPLATE:
        for node in soup.select("nav, footer, aside, [role='navigation'], [role='banner'], [role='contentinfo']"):
            node.decompose()
    for node in soup.find_all(style=True):
        style = re.sub(r"\s", "", node.get("style", "")).lower()
        if "display:none" in style or "visibility:hidden" in style:
            node.decompose()
    for image in soup.find_all("img"):
        image.replace_with(image.get("alt", ""))
    root = soup.find("main") or soup.find("article") or soup.body or soup
    if not root.get_text(strip=True):
        root = soup.body or soup
    headings: list[str] = []
    block_tags = {"p", "div", "section", "article", "main", "ul", "ol", "li", "pre", "blockquote", "table", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br"}

    def emit(nodes: list, kind: str = "paragraph") -> None:
        value = "".join(str(n) if isinstance(n, NavigableString) else n.get_text("", strip=False) for n in nodes)
        value = value.strip() if kind == "code" else re.sub(r"\s+", " ", value).strip()
        if value:
            links = [{"text": a.get_text(" ", strip=True), "href": a["href"]} for n in nodes if isinstance(n, Tag) for a in ([n] if n.name == "a" and n.has_attr("href") else n.find_all("a", href=True))]
            result.blocks.append(DocumentBlock(value, kind, heading_path=list(headings), metadata={"links": links}))

    def visit(node) -> None:
        nonlocal headings
        if isinstance(node, NavigableString):
            emit([node])
            return
        if node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(node.name[1])
            headings = headings[:level - 1] + [node.get_text(" ", strip=True)]
            emit([node], "heading")
            return
        if node.name == "table":
            rows = [[cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False)] for row in node.find_all("tr")]
            rows = [row for row in rows if row]
            if rows:
                result.blocks.append(DocumentBlock("\n".join(" | ".join(row) for row in rows), "table", heading_path=list(headings), metadata={"rows": rows}))
            return
        if node.name == "pre":
            emit([node], "code")
            return
        pending = []
        for child in node.children:
            if isinstance(child, Tag) and child.name in block_tags:
                emit(pending, "list_item" if node.name == "li" else "paragraph")
                pending = []
                visit(child)
            else:
                pending.append(child)
        emit(pending, "list_item" if node.name == "li" else "paragraph")
    visit(root)
    return result.finish()


def parse_html(file_path: str) -> str:
    return load_html(file_path).text
