# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Canonical-domain migration preserves old reports and same-origin API tabs."""
import copy
import hashlib
import io
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pypdf import PdfReader

import server


CANONICAL = 'https://digitallabrat.com'
ALIASES = ('neuroworkbench.com', 'www.neuroworkbench.com', 'www.digitallabrat.com')
RUN_HOST = 'neuroworkbench-661855742222.us-west1.run.app'
REPORT_ID = 'a' * 24


def saved_report():
    code = 'class SavedModel:\n    def simulate(self):\n        return 0.123456\n'
    digest = hashlib.sha256(code.encode()).hexdigest()
    return {'model': 'Saved migration model', 'source': 'Comp-Neuro-code/SavedModel.py',
        'source_sha256': digest, 'generated': '2026-10-12T00:00:00+00:00',
        'mode': 'Numerical simulation', 'parameters': {'input': .5},
        'description': 'Original stored interpretation.',
        'sections': [{'name': 'Results', 'rows': [{'name': 'Saved value', 'value': .123456}]}],
        'chapter': {'title': 'Saved disorder', 'matched': True,
            'content': '# Saved disorder\n\nOriginal chapter text survives the domain move.\n',
            'references': ['Original cited source.']},
        'source_code': {'source': 'Comp-Neuro-code/SavedModel.py',
            'source_sha256': digest, 'content': code}}


class RebrandRedirectTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        environment = patch.dict(os.environ, {'BRAIN_CANONICAL_REDIRECTS': '1'})
        environment.start()
        self.addCleanup(environment.stop)

    def test_alias_get_and_head_redirect_to_fixed_https_apex(self):
        for hostname in ALIASES:
            for method in ('GET', 'HEAD'):
                with self.subTest(hostname=hostname, method=method):
                    response = self.client.open('/', method=method, base_url='https://' + hostname)
                    self.assertEqual(response.status_code, 308)
                    self.assertEqual(response.headers['Location'], CANONICAL + '/')
                    self.assertIn("frame-ancestors 'none'", response.headers['Content-Security-Policy'])
                    if method == 'HEAD':
                        self.assertEqual(response.data, b'')

    def test_preserves_encoded_path_query_order_and_existing_report_urls(self):
        path = '/future%20route/%2Fsegment?next=https%3A%2F%2Fevil.example%2Fx&token=a%2Bb&repeat=1&repeat=2'
        response = self.client.get(path, base_url='https://neuroworkbench.com')
        self.assertEqual(response.status_code, 308)
        self.assertEqual(response.headers['Location'], CANONICAL + path)
        for fmt in ('txt', 'md', 'pdf'):
            with patch.object(server, 'load_report', side_effect=AssertionError('Redirect read storage.')):
                response = self.client.get('/api/download/' + REPORT_ID + '?format=' + fmt,
                    base_url='https://neuroworkbench.com')
            self.assertEqual(response.headers['Location'], CANONICAL + '/api/download/' + REPORT_ID + '?format=' + fmt)
            self.assertEqual(response.headers['X-Robots-Tag'], 'noindex, nofollow, noarchive')

    def test_disabled_gate_canonical_local_and_run_hosts_do_not_redirect(self):
        with patch.dict(os.environ, {'BRAIN_CANONICAL_REDIRECTS': '0'}):
            response = self.client.get('/', base_url='https://neuroworkbench.com')
            self.assertEqual(response.status_code, 200)
            self.assertNotIn('Location', response.headers)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.client.get('/', base_url='https://neuroworkbench.com').status_code, 200)
        for origin in (CANONICAL, 'http://localhost', 'http://127.0.0.1:8765',
                       'https://' + RUN_HOST, 'https://www.digitallabrat.com.attacker.example'):
            with self.subTest(origin=origin):
                response = self.client.get('/', base_url=origin)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn('Location', response.headers)

    def test_host_is_case_insensitive_and_forwarded_host_is_untrusted(self):
        response = self.client.get('/', base_url='https://NEUROWORKBENCH.COM:443',
            headers={'X-Forwarded-Host': 'attacker.example'})
        self.assertEqual(response.headers['Location'], CANONICAL + '/')
        response = self.client.get('/', base_url=CANONICAL,
            headers={'X-Forwarded-Host': 'neuroworkbench.com'})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('Location', response.headers)

    def test_health_never_redirects_or_loads_model_or_report_data(self):
        with patch.object(server, 'catalog', side_effect=AssertionError('Probe loaded model.')), \
                patch.object(server, 'load_report', side_effect=AssertionError('Probe loaded storage.')):
            for hostname in ALIASES:
                for path in ('/healthz', '/api/healthz'):
                    for method in ('GET', 'HEAD'):
                        response = self.client.open(path, method=method, base_url='https://' + hostname)
                        self.assertEqual(response.status_code, 200)
                        self.assertNotIn('Location', response.headers)

    def test_old_tab_api_reads_remain_same_origin(self):
        entry = {'id': 'SavedModel.py'}
        with patch.object(server, 'catalog', return_value=[entry]), \
                patch.object(server, 'get_chapter', return_value={'title': 'Saved disorder'}), \
                patch.object(server, 'get_source', return_value={'content': 'class SavedModel: pass'}), \
                patch.object(server, 'summary_for_model', return_value=None), \
                patch.object(server, 'search_catalog', return_value={'papers': []}), \
                patch.object(server, 'catalog_for_model', return_value={'disorder': 'Saved disorder', 'papers': []}):
            for path in ('/api/models', '/api/chapter?model=SavedModel.py', '/api/source?model=SavedModel.py',
                         '/api/literature?model=SavedModel.py', '/api/literature/download?model=SavedModel.py'):
                for method in ('GET', 'HEAD'):
                    response = self.client.open(path, method=method, base_url='https://neuroworkbench.com')
                    self.assertEqual(response.status_code, 200, path)
                    self.assertNotIn('Location', response.headers)

    def test_post_keeps_original_protocol_and_same_origin_boundary(self):
        self.assertEqual(server.TOKEN, 'neuroworkbench-v1')
        for hostname in ALIASES:
            origin = 'https://' + hostname
            headers = {'X-Run-Token': server.TOKEN, 'Origin': origin}
            response = self.client.post('/api/run', data='{}', content_type='text/plain',
                base_url=origin, headers=headers)
            self.assertEqual(response.status_code, 415)
            self.assertNotIn('Location', response.headers)
            response = self.client.post('/api/run', data='{}', content_type='application/json',
                base_url=origin, headers={**headers, 'Origin': 'https://attacker.example'})
            self.assertEqual(response.status_code, 403)
            self.assertNotIn('Access-Control-Allow-Origin', response.headers)
        response = self.client.open('/', method='OPTIONS', base_url='https://neuroworkbench.com')
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('Location', response.headers)

    def test_migrated_downloads_reuse_stored_chapter_and_source_in_all_formats(self):
        result = saved_report()
        original = copy.deepcopy(result)
        with patch.object(server, 'load_report', return_value=result) as load, \
                patch.object(server, 'get_source', side_effect=AssertionError('Export reloaded code.')), \
                patch.object(server, 'get_chapter', side_effect=AssertionError('Export reloaded chapter.')):
            for fmt in ('txt', 'md', 'pdf'):
                response = self.client.get('/api/download/' + REPORT_ID + '?format=' + fmt, base_url=CANONICAL)
                self.assertEqual(response.status_code, 200)
                self.assertIn('.' + fmt, response.headers['Content-Disposition'])
                if fmt == 'pdf':
                    reader = PdfReader(io.BytesIO(response.data))
                    text = '\n'.join(page.extract_text() for page in reader.pages)
                    self.assertEqual(reader.metadata.author, 'Digital Lab Rat')
                else:
                    text = response.text
                    self.assertIn(result['source_code']['content'].rstrip('\n'), text)
                self.assertIn('Digital Lab Rat', text)
                self.assertNotIn('NeuroWorkbench', text)
                self.assertIn('Original chapter text survives the domain move.', text)
                self.assertIn('return 0.123456', text)
                self.assertNotIn(result['source_sha256'], text)
                for label in ('Source file:', 'Source SHA256:', 'Chapter file:', 'Model file:'):
                    self.assertNotIn(label, text)
        self.assertEqual(load.call_count, 3)
        self.assertTrue(all(call.args == (REPORT_ID,) for call in load.call_args_list))
        self.assertEqual(result, original)

    def test_new_production_report_links_are_canonical_and_local_links_stay_local(self):
        numeric = saved_report()
        numeric.pop('chapter')
        source = numeric.pop('source_code')
        summary = {'catalog_url': '/api/literature?model=SavedModel.py',
            'download_url': '/api/literature/download?model=SavedModel.py'}
        entry = {'id': 'SavedModel.py', 'parameters': [{'key': 'input', 'name': 'Input'}]}
        with patch.object(server, 'catalog', return_value=[entry]), \
                patch.object(server, 'get_chapter', return_value=saved_report()['chapter']), \
                patch.object(server, 'get_source', return_value=source), \
                patch.object(server, 'summary_for_model', return_value=summary), \
                patch.object(server.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout=json.dumps(numeric))), \
                patch.object(server, 'save_report'):
            for origin in (CANONICAL, 'https://neuroworkbench.com', 'https://' + RUN_HOST, 'http://localhost:8876'):
                response = self.client.post('/api/run', base_url=origin,
                    json={'model': entry['id'], 'parameters': {'input': .5}},
                    headers={'X-Run-Token': server.TOKEN, 'Origin': origin})
                self.assertEqual(response.status_code, 200, origin)
                expected = origin if origin.startswith('http://localhost') else CANONICAL
                self.assertEqual(response.json['literature']['catalog_url'], expected + summary['catalog_url'])
                self.assertEqual(response.json['literature']['download_url'], expected + summary['download_url'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
