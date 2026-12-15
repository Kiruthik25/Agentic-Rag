"""Keep source locations attached after the existing text-only reranker."""
from collections import defaultdict, deque


def format_ranked_sources(documents: list[dict], ranked_texts: list[str]) -> list[str]:
    by_text = defaultdict(deque)
    for document in documents:
        by_text[document['content']].append(document)
    formatted = []
    for text in ranked_texts:
        matches = by_text[text]
        document = matches.popleft() if matches else {}
        location = [str(document.get('source', 'Unknown'))]
        for key in ('page', 'slide'):
            if document.get(key) is not None:
                location.append(f"{key} {document[key]}")
        if document.get('heading_path'):
            location.append(' > '.join(document['heading_path']))
        status = document.get('extraction_status')
        warning_codes = sorted({w['code'] for w in document.get('extraction_warnings', []) if 'code' in w})
        completeness = f"\nEXTRACTION: {status}" if status else ''
        if warning_codes:
            completeness += '; warnings: ' + ', '.join(warning_codes)
        formatted.append(f"SOURCE: {'; '.join(location)}{completeness}\nCONTENT: {text}")
    return formatted
