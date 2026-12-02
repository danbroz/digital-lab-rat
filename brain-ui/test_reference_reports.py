# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Saved reference reports must reproduce the completed comparison across all four formats."""
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pypdf import PdfReader

import reference
import report_store
import server


class ReferenceReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.storage.cleanup)
        environment = patch.dict(os.environ, {'BRAIN_REPORT_BUCKET': '', 'BRAIN_REPORT_DIR': cls.storage.name})
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.client = server.app.test_client()
        cls.params = {'chronic_stress_load': 0.8234567890123456, 'social_support': 0.25}
        cls.model = 'Acute-Stress-Disorder.py'
        response = cls.post(cls.params, cls.model, True)
        if response.status_code != 200:
            raise AssertionError(response.json)
        cls.completed = response.json

    @classmethod
    def post(cls, parameters, model, save):
        return cls.client.post('/api/reference/run', headers={'X-Run-Token': server.TOKEN},
                               json={'parameters': parameters, 'model': model, 'save_report': save})

    def test_json_is_a_durable_snapshot_of_the_complete_run(self):
        self.assertEqual(set(self.completed['downloads']), {'md', 'txt', 'pdf', 'json'})
        url = self.completed['downloads']['json']
        with patch.object(server, 'run_reference', side_effect=AssertionError('Unexpected recomputation')), \
                patch.object(server, 'reference_catalog', side_effect=AssertionError('Reading new inputs')):
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/json')
        data = response.json
        self.assertEqual(data, report_store.ReportStore(directory=self.storage.name).load_report(self.completed['id']))
        self.assertEqual(data['scenario_overrides'], self.params)
        self.assertNotIn('_report_context', data)
        self.assertNotIn('reference_parameters', self.completed)
        self.assertEqual(len(data['reference_parameters']), 872)
        self.assertEqual(data['reference_parameters']['social_support'], 0.5)
        for key, value in self.completed.items():
            self.assertEqual(data[key], value, key)
        self.assertEqual(data['selected_model_metadata']['id'], self.model)
        self.assertTrue(data['selected_model_metadata']['description'])
        self.assertEqual(len(data['models']), 155)
        self.assertEqual(len(data['circuit']['time_ms']), 61)
        for name in ('reference.py', 'reference_circuit.py', 'engine.py'):
            expected = hashlib.sha256((server.ROOT / name).read_bytes()).hexdigest()
            self.assertEqual(data['implementation_sources']['brain-ui/' + name], expected)

    def test_text_and_markdown_include_exact_settings_comparisons_and_trace(self):
        data = self.client.get(self.completed['downloads']['json']).json
        for fmt, mime in (('txt', 'text/plain'), ('md', 'text/markdown')):
            response = self.client.get(self.completed['downloads'][fmt])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, mime)
            self.assertIn('attachment;', response.headers['Content-Disposition'])
            self.assertIn('reference-brain-' + data['id'][:8] + '.' + fmt, response.headers['Content-Disposition'])
            self.assertIn('noindex', response.headers['X-Robots-Tag'])
            text = response.get_data(as_text=True)
            self.assertIn(str(self.params['chronic_stress_load']), text)
            self.assertIn('3,812 outputs', text)
            self.assertIn(datetime.fromisoformat(data['generated']).strftime('%Y-%m-%d %H:%M UTC'), text)
            self.assertIn(data['notice'], text)
            self.assertIn('Cortical pulse samples', text)
            for model in data['models']:
                self.assertIn(model['source'], text)
                self.assertIn(model['source_sha256'], text)
            for section in data['detail']['sections']:
                for row in section['rows']:
                    self.assertIn(row['key'], text)
            for key, val in data['reference_parameters'].items():
                if val:
                    self.assertIn(key, text)
            for trace in ('excitatory', 'inhibitory'):
                for profile in ('scenario', 'reference'):
                    self.assertIn(str(data['circuit'][profile][trace][-1]), text)
            if fmt == 'md':
                self.assertIn('## Model comparisons', text)
                self.assertIn('| Model / source / SHA-256 |', text)

    def test_pdf_contains_complete_pages_and_the_first_page_comparison(self):
        with patch.object(server, 'get_source', side_effect=AssertionError('Reading changed source')), \
                patch.object(server, 'run_reference', side_effect=AssertionError('Recomputing model')):
            response = self.client.get(self.completed['downloads']['pdf'])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/pdf')
        reader = PdfReader(io.BytesIO(response.data))
        pages = [page.extract_text() for page in reader.pages]
        self.assertEqual(reader.metadata.author, 'Digital Lab Rat')
        self.assertGreater(len(pages), 2)
        for label in ('Acute Stress Disorder', '3,812 outputs', 'Cortical pulse response', 'Excitatory population',
                      'Inhibitory population', 'Time (ms)', 'Pulse 75 to 125 ms', 'Reference peak', 'Scenario peak'):
            self.assertIn(label, pages[0])
        for index, text in enumerate(pages, 1):
            self.assertIn('Page ' + str(index), text)
        self.assertIn('Implementation sources', '\n'.join(pages))
        self.assertIn('Cortical pulse samples', '\n'.join(pages))
        self.assertIn('Model / source / SHA-256', '\n'.join(pages))

    def test_all_report_formats_preserve_the_original_source_bytes(self):
        urls = self.completed['downloads']
        report = self.client.get(urls['json']).json
        bundle = report['source_bundle']
        self.assertEqual(bundle['status'], 'captured')
        self.assertFalse(bundle['unavailable'])
        self.assertNotIn('source_bundle', self.completed)
        sources = {item['source']: item for item in bundle['files']}
        self.assertEqual(len(sources), len(bundle['files']))
        support_files = {'brain-ui/' + name for name in (
            'definitions.py', 'dsm.py', 'dsm_categories.json', 'term_definitions.json')}
        recorded = {**report['implementation_sources'],
                    **{model['source']: model['source_sha256'] for model in report['models']}}
        self.assertEqual(set(sources), set(recorded) | support_files | {'LICENSE', 'LICENSING.md'})
        listings = [self.client.get(urls[fmt]).data for fmt in ('txt', 'md')]
        pdf = PdfReader(io.BytesIO(self.client.get(urls['pdf']).data))
        with ZipFile(io.BytesIO(pdf.attachments['simulation-source.zip'][0])) as archive:
            self.assertEqual(set(archive.namelist()), set(sources) | {'run-inputs.json'})
            for path, source in sources.items():
                expected = (server.ROOT.parent / path).read_bytes()
                digest = hashlib.sha256(expected).hexdigest()
                self.assertEqual(source['source_sha256'], digest, path)
                if path in recorded:
                    self.assertEqual(recorded[path], digest, path)
                self.assertTrue(source['content'].encode('utf-8') == expected, path)
                self.assertTrue(archive.read(path) == expected, path)
                for listing in listings:
                    self.assertTrue(expected in listing, path)

    def test_pdf_archive_replays_the_saved_comparison_on_its_own(self):
        response = self.client.get(self.completed['downloads']['pdf'])
        attachment = PdfReader(io.BytesIO(response.data)).attachments['simulation-source.zip'][0]
        with tempfile.TemporaryDirectory() as directory, ZipFile(io.BytesIO(attachment)) as archive:
            # Force imports to use only the extracted files and installed third-party packages.
            archive.extractall(directory)
            inputs = json.loads((Path(directory) / 'run-inputs.json').read_text())
            self.assertEqual(inputs, {'parameters': self.params, 'model': self.model})
            script = ("import json, sys\n"
                      "sys.path.insert(0, 'brain-ui')\n"
                      "from reference import run_reference\n"
                      "with open('run-inputs.json') as saved: inputs = json.load(saved)\n"
                      "print(json.dumps(run_reference(inputs['parameters'], inputs['model'])))")
            result = subprocess.run([sys.executable, '-I', '-B', '-c', script], cwd=directory,
                                    capture_output=True, text=True, timeout=90, check=True)
        replay = json.loads(result.stdout)
        for key in ('counts', 'circuit', 'detail', 'models', 'changed_inputs'):
            self.assertEqual(replay[key], self.completed[key], key)

    def test_older_report_recovers_only_matching_source_revisions(self):
        url = self.completed['downloads']['json']
        legacy = self.client.get(url).json
        legacy.pop('source_bundle')
        missing = legacy['models'][0]
        missing['source_sha256'] = '0' * 64
        with patch.object(server, 'load_report', return_value=legacy):
            response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        recovered = response.json['source_bundle']
        self.assertEqual(recovered['status'], 'partial')
        available = {item['source']: item for item in recovered['files']}
        unavailable = {item['source']: item for item in recovered['unavailable']}
        self.assertNotIn(missing['source'], available)
        self.assertNotIn('content', unavailable[missing['source']])
        self.assertEqual(unavailable[missing['source']]['source_sha256'], '0' * 64)
        other = legacy['models'][1]
        self.assertEqual(available[other['source']]['source_sha256'], other['source_sha256'])

    def test_subsequent_model_selection_gets_a_separate_id_without_mutating_original(self):
        original = self.client.get(self.completed['downloads']['json']).get_data()
        with patch.object(reference, 'catalog', wraps=reference.catalog) as catalog, \
                patch.object(reference, 'pulse_comparison', wraps=reference.pulse_comparison) as pulse, \
                patch.object(server, 'catalog', side_effect=AssertionError('Rereading selected source')):
            response = self.post(self.params, 'tobacco_use_disorder_model.py', True)
        catalog.assert_called_once()
        pulse.assert_called_once()
        self.assertEqual(response.status_code, 200)
        self.assertNotEqual(response.json['id'], self.completed['id'])
        other = self.client.get(response.json['downloads']['json']).json
        self.assertEqual(other['scenario_overrides'], self.params)
        self.assertEqual(other['detail']['id'], 'tobacco_use_disorder_model.py')
        self.assertEqual(self.client.get(self.completed['downloads']['json']).get_data(), original)

    def test_numerical_requests_do_not_write_and_failure_returns_no_links(self):
        with patch.object(server, 'save_report', side_effect=RuntimeError('private path')) as save:
            response = self.post({}, None, False)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn('downloads', response.json)
            save.assert_not_called()
            response = self.post({}, None, True)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn('downloads', response.json)
            self.assertNotIn('private path', response.get_data(as_text=True))
        for bad in ('true', 1, None, {}):
            self.assertEqual(self.post({}, None, bad).status_code, 400)
        forged = self.client.post('/api/reference/run', headers={'X-Run-Token': server.TOKEN},
                                  json={'parameters': {}, 'save_report': True, 'counts': {'outputs': 5}})
        self.assertEqual(forged.status_code, 400)

    def test_missing_report_and_legacy_format_behavior(self):
        self.assertEqual(self.client.get('/api/download/' + 'x' * 24 + '?format=json').status_code, 404)
        legacy = {'model': 'Original disorder report', 'id': 'y' * 24}
        with patch.object(server, 'load_report', return_value=legacy):
            self.assertEqual(self.client.get('/api/download/' + legacy['id'] + '?format=json').status_code, 400)


if __name__ == '__main__':
    unittest.main()
