import unittest
from app.services.retrieval.citations import format_ranked_sources


class CitationTests(unittest.TestCase):
    def test_reordering_and_duplicate_text_keep_locations(self):
        sources = [
            {'content': 'same', 'source': 'first.pdf', 'page': 2},
            {'content': 'other', 'source': 'slides.pptx', 'slide': 3, 'heading_path': ['Guide'], 'extraction_status': 'partial', 'extraction_warnings': [{'code': 'office_visual_content'}]},
            {'content': 'same', 'source': 'second.pdf', 'page': 4},
        ]
        formatted = format_ranked_sources(sources, ['other', 'same', 'same'])
        self.assertIn('slides.pptx; slide 3; Guide', formatted[0])
        self.assertIn('EXTRACTION: partial; warnings: office_visual_content', formatted[0])
        self.assertIn('first.pdf; page 2', formatted[1])
        self.assertIn('second.pdf; page 4', formatted[2])

    def test_legacy_or_unmatched_text(self):
        self.assertIn('SOURCE: Unknown', format_ranked_sources([], ['text'])[0])
        self.assertIn('CONTENT: text', format_ranked_sources([{'source': 'a', 'content': 'text'}], ['text'])[0])
