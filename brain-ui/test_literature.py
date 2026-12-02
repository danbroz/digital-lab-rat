# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Local source browsing, metadata minimization and durable report provenance."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import literature
import server


MODEL = 'GlobalDevelopmentalDelayModel.py'


class LiteratureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / literature.CORPUS_FILES[MODEL]
        self.data = {'disorder': 'Global Developmental Delay', 'paper_count': 2000,
            'generated_at': '2026-10-12T12:30:00', 'schema_version': 2,
            'retrieval': {'method': 'Local relevance search.', 'limitations': ['Search relevance is not study quality.'],
                'index_path': '/private/research/index', 'selected_tier_counts': {'condition_specific': 600, 'mechanistic_context': 1400}},
            'papers': [{'title': f'Developmental circuitry study {index}', 'authors': [{'display_name': 'Test Researcher'}],
                'abstract': 'Full local abstract must never be returned by the public service.',
                'year': 2020 + index % 5, 'venue': 'Example Journal', 'doi': f'10.1234/example.{index}',
                'download_url': 'https://example.org/paper/' + str(index), 'openalex_id': 'https://openalex.org/W' + str(index),
                'rank': index, 'retrieval_score': 1 / index,
                'evidence_tier': 'condition_specific' if index <= 600 else 'mechanistic_context',
                'retrieval_evidence': [{'query': 'private index query', 'query_rank': index}]}
                for index in range(1, 2001)]}
        self.source.write_text(json.dumps(self.data), encoding='utf-8')
        self.expected_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        patcher = patch.object(literature, 'LITERATURE_DIR', self.directory)
        patcher.start(); self.addCleanup(patcher.stop)
        literature._read.cache_clear(); self.addCleanup(literature._read.cache_clear)
        self.client = server.app.test_client()

    def test_all_2000_metadata_rows_can_be_browsed_and_searched(self):
        ranks = []
        for page in range(1, 21):
            response = self.client.get('/api/literature', query_string={'model': MODEL, 'page': page, 'page_size': 100})
            self.assertEqual(response.status_code, 200)
            body = response.json
            self.assertEqual(body['total_pages'], 20)
            self.assertEqual(body['total_matches'], 2000)
            ranks.extend(row['rank'] for row in body['papers'])
        self.assertEqual(ranks, list(range(1, 2001)))
        result = self.client.get('/api/literature', query_string={'model': MODEL, 'q': 'example.999'}).json
        self.assertEqual(result['total_matches'], 1)
        self.assertEqual(result['papers'][0]['rank'], 999)
        self.assertEqual(result['papers'][0]['doi'], 'https://doi.org/10.1234/example.999')
        context = self.client.get('/api/literature', query_string={'model': MODEL, 'q': 'mechanistic context'}).json
        self.assertEqual(context['total_matches'], 1400)
        empty = self.client.get('/api/literature', query_string={'model': MODEL, 'q': 'not in any record'}).json
        self.assertEqual(empty['papers'], [])
        self.assertEqual(empty['total_pages'], 1)

    def test_public_download_has_original_hash_and_excludes_abstracts_and_local_paths(self):
        response = self.client.get('/api/literature/download', query_string={'model': MODEL})
        self.assertEqual(response.status_code, 200)
        self.assertIn('attachment;', response.headers['Content-Disposition'])
        data = response.json
        self.assertEqual(data['summary']['source_file_sha256'], self.expected_hash)
        self.assertEqual(data['summary']['tier_counts'], {'condition_specific': 600, 'mechanistic_context': 1400})
        self.assertEqual(len(data['papers']), 2000)
        for forbidden in ('"abstract":', 'Full local abstract must never', 'index_path', '/private', 'retrieval_evidence', 'private index query'):
            self.assertNotIn(forbidden, response.get_data(as_text=True))
        staged = self.directory / 'metadata.json'
        staged.write_text(json.dumps(data), encoding='utf-8')
        self.assertEqual(literature.build_public_catalog(staged), data)
        self.assertNotEqual(hashlib.sha256(staged.read_bytes()).hexdigest(), self.expected_hash)

    def test_allowlist_and_bounded_queries_prevent_path_or_unlimited_requests(self):
        with patch.object(Path, 'stat', side_effect=AssertionError('Unexpected path access')):
            for model in ('../../etc/passwd', str(self.source), 'unmapped.py', ''):
                self.assertEqual(self.client.get('/api/literature', query_string={'model': model}).status_code, 404)
        for args in ({'page_size': 0}, {'page_size': 101}, {'page': 0}, {'page': 1001}, {'page': 'many'}, {'q': 'x' * 201}):
            response = self.client.get('/api/literature', query_string={'model': MODEL, **args})
            self.assertEqual(response.status_code, 400)
            self.assertNotIn(str(self.directory), response.get_data(as_text=True))
        self.source.unlink()
        response = self.client.get('/api/literature', query_string={'model': MODEL})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(str(self.directory), response.get_data(as_text=True))

    def test_relevance_tiers_and_unsafe_links_are_checked(self):
        self.data['papers'][0]['title'] = 'Behavior in <scp>Witteveen–Kolk</scp> syndrome &amp; learning at p < 0.05'
        self.data['papers'][0]['doi'] = 'javascript:alert(1)'
        self.data['papers'][0]['download_url'] = 'file:///private/path'
        self.source.write_text(json.dumps(self.data), encoding='utf-8')
        public = literature.build_public_catalog(self.source)
        self.assertEqual(public['papers'][0]['title'], 'Behavior in Witteveen–Kolk syndrome & learning at p < 0.05')
        self.assertEqual(public['papers'][0]['source_url'], 'https://openalex.org/W1')
        # A malformed DOI is not transformed into an apparently valid link.
        self.assertEqual(public['papers'][0]['doi'], '')
        self.data['papers'][0]['evidence_tier'] = 'proven'
        self.source.write_text(json.dumps(self.data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unreviewed relevance tier'):
            literature.build_public_catalog(self.source)

    def test_run_snapshots_summary_and_all_exports_survive_catalog_removal(self):
        fixture = {'model': 'Global Developmental Delay', 'model_id': MODEL, 'source': 'Comp-Neuro-code/' + MODEL,
            'source_sha256': 'a' * 64, 'parameters': {'developmental_load': .5}, 'mode': 'Numerical',
            'description': 'Fixture model interpretation.', 'sections': [{'name': 'Symptoms', 'rows': [{'name': 'Delay', 'value': .25}]}]}
        chapter = {'title': 'Global Developmental Delay', 'source_file': 'chapters/154_global_developmental_delay.md',
            'references': ['Verified selected chapter reference.'], 'matched': True}
        entry = {'id': MODEL, 'parameters': [{'key': 'developmental_load', 'name': 'Developmental Load'}]}
        process = SimpleNamespace(returncode=0, stdout=json.dumps(fixture))
        with patch.dict(os.environ, {'BRAIN_REPORT_BUCKET': '', 'BRAIN_REPORT_DIR': str(self.directory / 'reports')}), \
                patch.object(server, 'catalog', return_value=[entry]), patch.object(server, 'get_chapter', return_value=chapter), \
                patch.object(server, 'get_source', return_value={'source': fixture['source'], 'source_sha256': fixture['source_sha256'], 'content': 'class FixtureModel:\n    pass\n'}), \
                patch.object(server.subprocess, 'run', return_value=process):
            response = self.client.post('/api/run', json={'model': MODEL, 'parameters': {'developmental_load': .5}},
                headers={'X-Run-Token': server.TOKEN})
            self.assertEqual(response.status_code, 200)
            result = response.json
            self.assertEqual(result['literature']['source_file_sha256'], self.expected_hash)
            self.assertTrue(result['literature']['download_url'].startswith('http://localhost/'))
            self.source.unlink()
            with patch.object(server, 'summary_for_model', side_effect=AssertionError('Export reloaded current corpus')):
                for format in ('txt', 'md', 'pdf'):
                    export = self.client.get('/api/download/' + result['id'], query_string={'format': format})
                    self.assertEqual(export.status_code, 200)
                    if format == 'pdf':
                        from pypdf import PdfReader
                        text = '\n'.join(page.extract_text() for page in PdfReader(io.BytesIO(export.data)).pages)
                    else:
                        text = export.get_data(as_text=True)
                    self.assertIn('Retrieved literature', text)
                    self.assertNotIn(self.expected_hash, text)
                    self.assertIn('Source metadata JSON:', text)
                    self.assertIn(chapter['references'][0], text)
                    self.assertNotIn('Developmental circuitry study 1000', text)
            without = dict(result); without.pop('literature')
            self.assertNotIn('Retrieved literature', server.report_text(without))


if __name__ == '__main__':
    unittest.main(verbosity=2)
