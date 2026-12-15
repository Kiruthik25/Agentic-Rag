"""Ingestion integration tests; Qdrant stays in memory and embeddings are mocked."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qdrant_client import QdrantClient, models
from app.config import settings
from app.ingestion import processor
from app.ingestion.loaders.models import DocumentBlock, ExtractionWarning, ParsedDocument


class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'a.txt'
        self.path.write_text('content')
        self.client = QdrantClient(':memory:')
        self.addCleanup(self.client.close)
        self.client.create_collection(settings.QDRANT_COLLECTION, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        for target, value in [('qdrant_client', self.client), ('PROCESSED_DATA_DIR', str(self.root / 'processed'))]:
            patcher = patch.object(processor, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(processor, 'embed_texts', side_effect=lambda chunks: [[1.0, 0.0] for _ in chunks])
        self.embed = patcher.start()
        self.addCleanup(patcher.stop)

    def doc(self, text='text'):
        return ParsedDocument(str(self.path), 'text/plain', 'test', blocks=[DocumentBlock(text, page=3, heading_path=['Guide'])])

    def count(self):
        return self.client.count(settings.QDRANT_COLLECTION, exact=True).count

    def ingest(self, document):
        with patch.object(processor, 'load_document_bounded', return_value=document):
            return processor.process_file(str(self.path), 'a.txt', 'true')

    def test_reingestion_removes_old_chunks_and_preserves_metadata(self):
        with patch.object(settings, 'INGESTION_CHUNK_SIZE', 5):
            self.assertEqual(self.ingest(self.doc('abcdefghij')).chunks, 2)
            first_ids = {p.id for p in self.client.scroll(settings.QDRANT_COLLECTION)[0]}
            self.ingest(self.doc('abcdefghij'))
            self.assertEqual(self.count(), 2)
            self.assertEqual(first_ids, {p.id for p in self.client.scroll(settings.QDRANT_COLLECTION)[0]})
            self.ingest(self.doc('short'))
            self.assertEqual(self.count(), 1)
        point = self.client.scroll(settings.QDRANT_COLLECTION)[0][0]
        self.assertEqual(point.payload['page'], 3)
        self.assertEqual(point.payload['heading_path'], ['Guide'])
        import json
        saved = json.loads((self.root / 'processed/true/a.txt.json').read_text())
        self.assertEqual(len(saved['chunks']), self.count())
        self.assertEqual(saved['chunk_metadata'][0]['page'], 3)

    def test_bad_embeddings_retain_previous_document(self):
        self.ingest(self.doc('original'))
        self.embed.side_effect = lambda chunks: []
        self.assertEqual(self.ingest(self.doc('replacement')).status, 'failed')
        self.assertEqual(self.count(), 1)
        self.assertEqual(self.client.scroll(settings.QDRANT_COLLECTION)[0][0].payload['text'], 'original')

    def test_partial_policy_and_empty(self):
        doc = self.doc()
        doc.warnings = [ExtractionWarning('missing', 'Missing page', 2, True)]
        doc.finish()
        with patch.object(settings, 'INGESTION_ALLOW_PARTIAL', False):
            self.assertEqual(self.ingest(doc).status, 'failed')
            self.assertEqual(self.count(), 0)
        with patch.object(settings, 'INGESTION_ALLOW_PARTIAL', True):
            self.assertEqual(self.ingest(doc).status, 'partial')
            self.assertEqual(self.count(), 1)
        self.assertEqual(self.ingest(self.doc('').finish()).status, 'empty')
        self.assertEqual(self.count(), 1)

    def test_same_names_do_not_collide(self):
        with patch.object(processor, 'load_document_bounded', return_value=self.doc()):
            for name in ['folder1/a.txt', 'folder2/a.txt']:
                self.assertEqual(processor.process_file(str(self.path), name, 'true').status, 'success')
        self.assertEqual(self.count(), 2)

    def test_recursive_root_files_and_explicit_source(self):
        nested = self.root / 'true_data/deeper'
        nested.mkdir(parents=True)
        (nested / 'a.txt').write_text('nested')
        with patch.object(processor, 'process_file', side_effect=lambda path, name, source: processor.FileOutcome(name, source)) as mocked:
            outcomes = processor.run_universal_ingestion(str(self.root), 'custom')
        self.assertEqual({o.filename for o in outcomes}, {'a.txt', 'true_data/deeper/a.txt'})
        self.assertTrue(all(call.args[2] == 'custom' for call in mocked.call_args_list))

    def test_output_traversal_rejected(self):
        with self.assertRaises(ValueError):
            processor.save_processed_locally({}, '../escape', 'x')

    def test_cli_summaries_and_exit_status(self):
        for status, code in [('success', 0), ('partial', 1), ('empty', 1), ('failed', 1), ('skipped', 0)]:
            with patch.object(processor, 'run_universal_ingestion', return_value=[processor.FileOutcome('a.txt', status)]):
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(processor.main(['DATA']), code)
                self.assertIn('summary', output.getvalue())


if __name__ == '__main__':
    unittest.main()
