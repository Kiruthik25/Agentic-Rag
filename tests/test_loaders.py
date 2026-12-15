"""Offline parser regressions using generated documents and isolated mocks."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.config import settings
from app.ingestion.chunking.splitter import chunk_document, chunk_text
from app.ingestion.loaders import load_document_bounded
from app.ingestion.loaders.html import load_html
from app.ingestion.loaders.models import DocumentBlock, ParsedDocument
from app.ingestion.loaders.office import load_office
from app.ingestion.loaders.pdf import load_pdf
from app.ingestion.loaders.text import load_text


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, content):
        path = self.root / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return str(path)

    def test_text_bom_and_newlines(self):
        doc = load_text(self.write('a.txt', b'\xef\xbb\xbfA\r\n\r\n  indented\r'))
        self.assertEqual(doc.text, 'A\n\n  indented\n')

    def test_invalid_encoding_is_explicit(self):
        path = self.write('a.txt', b'caf\xe9')
        with patch.object(settings, 'INGESTION_FALLBACK_ENCODING', None):
            with self.assertRaisesRegex(ValueError, 'encoding'):
                load_text(path)
        with patch.object(settings, 'INGESTION_FALLBACK_ENCODING', 'latin-1'):
            doc = load_text(path)
        self.assertEqual(doc.text, 'café')
        self.assertEqual(doc.warnings[0].code, 'fallback_encoding')

    def test_empty_binary_and_size(self):
        self.assertEqual(load_text(self.write('empty.txt', '')).status, 'empty')
        with self.assertRaisesRegex(ValueError, 'binary'):
            load_text(self.write('binary.txt', b'abc\x00def'))
        with patch.object(settings, 'INGESTION_MAX_BYTES', 3):
            with self.assertRaisesRegex(ValueError, 'MAX_BYTES'):
                load_text(self.write('large.txt', '1234'))

    def test_html_structure_and_metadata(self):
        doc = load_html(self.write('a.html', '''<html><head><title>Guide</title></head>
        <body><nav>Navigation</nav><main><h1>Setup</h1>
        <p>Hello <b>world</b>. <a href="/guide">Read guide</a>.</p><p>Next paragraph.</p>
        <img alt="Architecture diagram"><table><tr><th>Key</th><th>Value</th></tr>
        <tr><td>A</td><td>B</td></tr></table><script>bad()</script>
        <div hidden>secret</div><noscript><p>Fallback content</p></noscript></main></body></html>'''))
        self.assertIn('Hello world. Read guide.', doc.text)
        self.assertIn('\n\nNext paragraph.', doc.text)
        self.assertIn('Architecture diagram', doc.text)
        self.assertIn('Fallback content', doc.text)
        for excluded in ['Navigation', 'bad()', 'secret']:
            self.assertNotIn(excluded, doc.text)
        table = next(b for b in doc.blocks if b.kind == 'table')
        self.assertEqual(table.metadata['rows'], [['Key', 'Value'], ['A', 'B']])
        paragraph = next(b for b in doc.blocks if 'Hello' in b.text)
        self.assertEqual(paragraph.heading_path, ['Setup'])
        self.assertEqual(paragraph.metadata['links'][0]['href'], '/guide')
        self.assertEqual(doc.metadata['title'], 'Guide')

    def test_html_declared_encoding_and_filter_toggle(self):
        path = self.write('a.html', b'<meta charset="windows-1252"><nav>Menu</nav><p>caf\xe9</p>')
        with patch.object(settings, 'INGESTION_HTML_FILTER_BOILERPLATE', False):
            self.assertIn('Menu', load_html(path).text)
        self.assertIn('café', load_html(path).text)

    def test_chunk_limits_and_metadata(self):
        for content in ['x' * 4000, 'Sentence one. ' * 700, 'A' * 750 + '\n\n' + 'B' * 750]:
            chunks = chunk_text(content, 1500)
            self.assertTrue(chunks)
            self.assertTrue(all(0 < len(c) <= 1500 for c in chunks))
            self.assertEqual(''.join(''.join(chunks).split()), ''.join(content.split()))
        with self.assertRaises(ValueError):
            chunk_text('a', 0)
        doc = ParsedDocument('x', 'text/plain', 'test', blocks=[DocumentBlock('a' * 2000, page=2)])
        self.assertTrue(all(c['page'] == 2 for c in chunk_document(doc)))

    def _pdf_mocks(self, values, recovered):
        path = self.write('a.pdf', b'placeholder')
        reader = MagicMock()
        reader.is_encrypted = False
        pages = []
        for value in values:
            page = MagicMock()
            if isinstance(value, Exception):
                page.extract_text.side_effect = value
            else:
                page.extract_text.return_value = value
            pages.append(page)
        reader.pages = pages
        fallback = MagicMock()
        fallback.pages = []
        for value in recovered:
            page = MagicMock()
            page.images = []
            if isinstance(value, Exception):
                page.extract_text.side_effect = value
            else:
                page.extract_text.return_value = value
            fallback.pages.append(page)
        self.reader = reader
        self.addCleanup(patch.stopall)
        patch('pypdf.PdfReader', return_value=reader).start()
        opened = patch('pdfplumber.open').start()
        opened.return_value.__enter__.return_value = fallback
        return path

    def test_pdf_page_order(self):
        doc = load_pdf(self._pdf_mocks(['one', '', 'three'], ['one', 'two', 'three']))
        self.assertEqual(doc.text, 'one\n\ntwo\n\nthree')
        self.assertEqual([b.page for b in doc.blocks], [1, 2, 3])
        self.assertEqual(doc.blocks[1].metadata['parser'], 'pdfplumber')

    def test_pdf_page_failures_continue(self):
        doc = load_pdf(self._pdf_mocks(['one', RuntimeError(), ''], ['one', RuntimeError(), 'three']))
        self.assertEqual(doc.status, 'partial')
        self.assertIn('three', doc.text)
        self.assertTrue(any(w.code == 'missing_page_text' and w.location == 2 for w in doc.warnings))

    def test_pdf_primary_failure_fallback(self):
        path = self._pdf_mocks([], ['recovered'])
        with patch('pypdf.PdfReader', side_effect=RuntimeError('broken')):
            self.assertEqual(load_pdf(path).text, 'recovered')

    def test_pdf_encrypted_and_limit(self):
        path = self._pdf_mocks(['a'], ['a'])
        self.reader.is_encrypted = True
        self.reader.decrypt.return_value = 0
        with self.assertRaisesRegex(ValueError, 'password'):
            load_pdf(path)
        self.reader.is_encrypted = False
        with patch.object(settings, 'INGESTION_MAX_PAGES', 0):
            with self.assertRaisesRegex(ValueError, 'MAX_PAGES'):
                load_pdf(path)

    def test_ocr_success_and_failure(self):
        path = self._pdf_mocks([''], [''])
        with patch.object(settings, 'INGESTION_OCR_ENABLED', True):
            with patch('app.ingestion.loaders.pdf._ocr_page', return_value='scanned text'):
                self.assertEqual(load_pdf(path).text, 'scanned text')
            with patch('app.ingestion.loaders.pdf._ocr_page', side_effect=RuntimeError()):
                self.assertTrue(any(w.code == 'ocr_failed' for w in load_pdf(path).warnings))

    def test_real_pdf_text_and_encryption(self):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
        path = self.root / 'real.pdf'
        writer = PdfWriter()
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        content = DecodedStreamObject()
        content.set_data(b'BT /F1 12 Tf 20 200 Td (Real PDF text) Tj ET')
        page[NameObject('/Contents')] = writer._add_object(content)
        writer.write(path)
        self.assertIn('Real PDF text', load_pdf(str(path)).text)
        encrypted = PdfWriter()
        encrypted.append(PdfReader(path))
        encrypted.encrypt('test-password')
        encrypted.write(self.root / 'encrypted.pdf')
        with patch.object(settings, 'INGESTION_PDF_PASSWORD', 'test-password'):
            self.assertIn('Real PDF text', load_pdf(str(self.root / 'encrypted.pdf')).text)

    def test_real_docx_order_tables_and_exclusions(self):
        from docx import Document
        doc = Document()
        doc.add_heading('Setup', 1)
        doc.add_paragraph('Before table')
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = 'Key'
        table.cell(0, 1).text = 'Value'
        table.cell(1, 0).text = 'A'
        table.cell(1, 1).text = 'B'
        doc.add_paragraph('After table')
        doc.sections[0].header.paragraphs[0].text = 'Excluded header'
        path = self.root / 'sample.docx'
        doc.save(path)
        parsed = load_office(str(path))
        self.assertLess(parsed.text.index('Before table'), parsed.text.index('Key | Value'))
        self.assertLess(parsed.text.index('A | B'), parsed.text.index('After table'))
        self.assertEqual(parsed.blocks[-1].heading_path, ['Setup'])
        self.assertEqual(parsed.status, 'partial')
        self.assertNotIn('Excluded header', parsed.text)

    def test_real_pptx_notes_and_tables(self):
        from pptx import Presentation
        from pptx.util import Inches
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = 'Slide title'
        slide.placeholders[1].text = 'Body'
        slide.notes_slide.notes_text_frame.text = 'Speaker note'
        table = slide.shapes.add_table(1, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
        table.cell(0, 0).text = 'Key'
        table.cell(0, 1).text = 'Value'
        path = self.root / 'sample.pptx'
        presentation.save(path)
        parsed = load_office(str(path))
        self.assertIn('Speaker note', parsed.text)
        self.assertIn('Key | Value', parsed.text)
        self.assertTrue(all(b.slide == 1 for b in parsed.blocks))

    def test_office_corruption_and_missing_dependency(self):
        with self.assertRaises(Exception):
            load_office(self.write('bad.docx', b'not a zip'))
        from docx import Document
        path = self.root / 'valid.docx'
        Document().save(path)
        with patch.dict('sys.modules', {'docx': None}):
            with self.assertRaisesRegex(RuntimeError, 'python-docx'):
                load_office(str(path))

    def test_process_boundary_and_timeout(self):
        path = self.write('a.txt', 'Process boundary text')
        self.assertEqual(load_document_bounded(path).text, 'Process boundary text')
        with patch.object(settings, 'INGESTION_TIMEOUT', 0.000001):
            with self.assertRaises(TimeoutError):
                load_document_bounded(path)


if __name__ == '__main__':
    unittest.main()
