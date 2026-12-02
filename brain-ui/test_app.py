# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end local HTTP checks for real execution and downloadable reports."""
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch
from werkzeug.serving import make_server

import chapters
import server


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report_directory = tempfile.TemporaryDirectory()
        cls.environment = patch.dict(os.environ, {'BRAIN_REPORT_BUCKET': '',
                                                 'BRAIN_REPORT_DIR': cls.report_directory.name})
        cls.environment.start()
        # Keep HTTP and child-process tests independent of optional chapter manuscripts.
        fixture_dir = Path(cls.report_directory.name) / 'chapters'
        fixture_dir.mkdir()
        for model, title in {
            'Bipolar-I-Disorder.py': 'Bipolar I Disorder',
            'Acute-Stress-Disorder.py': 'Acute Stress Disorder',
            'adjustment-disorder.py': 'Adjustment Disorders',
            'HoardingDisorderModel.py': 'Hoarding Disorder',
        }.items():
            filename = chapters.CHAPTER_FILES[model]
            number = int(filename.split('_', 1)[0])
            (fixture_dir / filename).write_text(
                f'# Chapter {number}: {title}\n\nExample chapter for report testing.\n\n'
                '## References\n\n1. Example citation for the chapter fixture.\n', encoding='utf-8')
        cls.enterClassContext(patch.object(chapters, 'CHAPTER_DIR', fixture_dir))
        cls.enterClassContext(patch.dict(os.environ, {'BRAIN_CHAPTER_DIR': str(fixture_dir)}))

        cls.httpd = make_server('127.0.0.1', 0, server.app, threaded=True)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.httpd.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        cls.environment.stop()
        cls.report_directory.cleanup()

    def get(self, path):
        return urlopen(self.base + path, timeout=15)

    def post(self, data, token=None, extra_headers=None):
        headers = {'Content-Type': 'application/json', 'X-Run-Token': token or server.TOKEN}
        headers.update(extra_headers or {})
        request = Request(self.base + '/api/run', data=json.dumps(data).encode(),
                          headers=headers)
        return urlopen(request, timeout=20)

    def model_request(self):
        with self.get('/api/models') as response:
            entry = next(m for m in json.load(response)['models'] if m['id'] == 'Bipolar-I-Disorder.py')
        return {'model': entry['id'], 'parameters': {p['key']: p['default'] for p in entry['parameters']}}

    def test_both_workbenches_load_shared_definition_bubbles(self):
        help_script = '/static/term-help.js'
        with self.get(help_script) as response:
            self.assertEqual(response.headers.get_content_type(), 'application/javascript')
        pages = {'/': ['app.js'], '/reference-brain': ['reference-circuit.js', 'reference.js']}
        for path, scripts in pages.items():
            with self.subTest(path=path), self.get(path) as response:
                html = response.read().decode()
                shared = html.index(f'src="{help_script}" defer')
                for script in scripts:
                    self.assertLess(shared, html.index(f'src="/static/{script}" defer'))

    def test_real_model_run_and_three_exports(self):
        with self.get('/api/models') as response:
            payload = json.load(response)
        entry = next(m for m in payload['models'] if m['id'] == 'Bipolar-I-Disorder.py')
        request = {'model': entry['id'], 'parameters': {p['key']: p['default'] for p in entry['parameters']}}
        with self.post(request, payload['token']) as response:
            result = json.load(response)
        self.assertTrue(result['sections'])
        self.assertTrue(result['chapter']['matched'])
        self.assertTrue(result['chapter']['references'])
        expected = result['sections'][0]['rows'][0]
        with self.get(f"/api/download/{result['id']}?format=json") as response:
            self.assertEqual(response.headers.get_content_type(), 'application/json')
            self.assertEqual(json.load(response), result)
        self.assertEqual(result['report_type'], 'disorder-simulation-v1')
        self.assertEqual(result['comparison']['basis'], 'source_defaults')
        for fmt in ('txt', 'md', 'pdf'):
            with self.get(f"/api/download/{result['id']}?format={fmt}") as response:
                data = response.read()
                self.assertIn(f'.{fmt}', response.headers['Content-Disposition'])
            if fmt == 'pdf':
                self.assertTrue(data.startswith(b'%PDF-'))
                try:
                    from pypdf import PdfReader
                except ImportError:
                    from PyPDF2 import PdfReader
                pages = PdfReader(io.BytesIO(data)).pages
                extracted = '\n'.join(page.extract_text() for page in pages)
                self.assertIn('Bipolar I Disorder', extracted)
                self.assertIn('Digital Lab Rat', extracted)
                self.assertNotIn('NeuroWorkbench', extracted)
                self.assertIn(f"{expected['value']:.6f}", extracted)
                self.assertIn('Chapter and sources', extracted)
                self.assertGreater(len(pages), 1)
            else:
                extracted = data.decode('utf-8')
                self.assertIn('Digital Lab Rat', extracted)
                self.assertIn(f"{expected['value']:.6f}", extracted)
                self.assertNotIn('Source SHA256:', extracted)
                self.assertIn(result['chapter']['references'][0], extracted)

    def test_chapter_before_run_and_unknown_model(self):
        with self.get('/api/chapter?model=Acute-Stress-Disorder.py') as response:
            chapter = json.load(response)
        self.assertTrue(chapter['matched'])
        self.assertIn('Acute Stress', chapter['title'])
        with self.assertRaises(HTTPError) as raised:
            self.get('/api/chapter?model=../../etc/passwd')
        self.assertEqual(raised.exception.code, 404)

    def test_model_default_comparison_exports_one_immutable_snapshot(self):
        client = server.app.test_client()
        headers = {'X-Run-Token': server.TOKEN}
        model = 'Acute-Stress-Disorder.py'
        result = client.post('/api/model-comparison', headers=headers, json={'model': model})
        self.assertEqual(result.status_code, 200, result.json)
        view = result.json
        self.assertEqual(view['model_id'], model)
        self.assertEqual(view['report_type'], 'model-default-reference-v1')
        self.assertGreater(view['summary']['changed_outputs'], 0)
        self.assertNotIn('source_bundle', view)
        # Downloading uses the saved comparison even if the live model changes later.
        with patch.object(server, 'compare_model_defaults', side_effect=AssertionError('unexpected run')), \
             patch.object(server, 'reference_source_bundle', side_effect=AssertionError('unexpected source read')):
            report = client.get(view['downloads']['json']).json
            self.assertEqual({key: report[key] for key in view}, view)
            sources = report['source_bundle']['files']
            self.assertEqual([file['source'] for file in sources if file['kind'] == 'model'], [view['source']])
            for fmt, mime in {'txt': 'text/plain', 'md': 'text/markdown', 'pdf': 'application/pdf'}.items():
                with self.subTest(fmt=fmt):
                    download = client.get(view['downloads'][fmt])
                    self.assertEqual(download.status_code, 200)
                    self.assertEqual(download.mimetype, mime)
                    self.assertIn('-defaults-vs-reference-', download.headers['Content-Disposition'])
                    if fmt == 'pdf':
                        self.assertTrue(download.data.startswith(b'%PDF-'))
                    else:
                        self.assertIn(view['model'], download.text)
                        self.assertIn(view['source_sha256'], download.text)

    def test_model_comparison_accepts_only_a_selected_model_and_releases_capacity(self):
        client = server.app.test_client()
        headers = {'X-Run-Token': server.TOKEN}
        endpoint = '/api/model-comparison'
        selection = {'model': 'Acute-Stress-Disorder.py'}
        self.assertEqual(client.post(endpoint, json=selection).status_code, 403)
        for payload in ({}, {**selection, 'parameters': {}}, {'model': 'unavailable-model'}, {'model': []}):
            self.assertEqual(client.post(endpoint, json=payload, headers=headers).status_code, 400)
        capacity = threading.BoundedSemaphore(1)
        with patch.object(server, 'CAPACITY', capacity), patch.object(server, 'save_report', side_effect=OSError):
            self.assertEqual(client.post(endpoint, json=selection, headers=headers).status_code, 503)
            self.assertTrue(capacity.acquire(blocking=False))
            self.assertEqual(client.post(endpoint, json=selection, headers=headers).status_code, 429)
            capacity.release()

    def test_time_course_saves_the_sampled_run_for_all_downloads(self):
        client = server.app.test_client()
        model = 'Acute-Stress-Disorder.py'
        target = {'trauma_exposure': 0.8, 'biological_vulnerability': 0.3, 'psychosocial_support': 0.6}
        payload = {'model': model, 'duration_days': 3, 'ramp_days': 12, 'parameters': target}
        response = client.post('/api/model-comparison', headers={'X-Run-Token': server.TOKEN}, json=payload)
        self.assertEqual(response.status_code, 200, response.json.get('error'))
        view = response.json
        course = view['time_course']
        self.assertEqual(course['days'], [0, 1, 2, 3])
        self.assertEqual(course['target'], 'editor_inputs')
        self.assertEqual(len(course['series']), view['summary']['total_outputs'])
        with patch.object(server, 'compare_model_timecourse', side_effect=AssertionError('unexpected rerun')):
            for fmt, url in view['downloads'].items():
                with self.subTest(fmt=fmt):
                    downloaded = client.get(url)
                    self.assertEqual(downloaded.status_code, 200)
                    self.assertIn('-time-course-3d-', downloaded.headers['Content-Disposition'])
                    if fmt == 'json':
                        self.assertEqual(downloaded.json['time_course'], course)
                        self.assertEqual(downloaded.json['id'], view['id'])
                        code = next(f for f in downloaded.json['source_bundle']['files']
                                    if f['source'] == 'brain-ui/reference.py')
                        self.assertIn('def compare_model_timecourse(', code['content'])

    def test_time_course_rejects_incomplete_or_out_of_range_schedules_without_saving(self):
        client = server.app.test_client()
        headers = {'X-Run-Token': server.TOKEN}
        spec = {'model': 'Acute-Stress-Disorder.py', 'duration_days': 7, 'ramp_days': 14}
        invalid = [{'model': spec['model'], 'duration_days': 7}, {'model': spec['model'], 'ramp_days': 2},
                   {**spec, 'duration_days': 0}, {**spec, 'ramp_days': 366},
                   {**spec, 'duration_days': True}, {**spec, 'ramp_days': 1.5},
                   {**spec, 'parameters': None}, {**spec, 'parameters': {'trauma_exposure': 0.1}}]
        with patch.object(server, 'save_report') as save:
            for data in invalid:
                with self.subTest(data=data):
                    self.assertEqual(client.post('/api/model-comparison', headers=headers, json=data).status_code, 400)
            save.assert_not_called()

    def test_repaired_disorders_run_and_export_with_matching_chapters(self):
        with self.get('/api/models') as response:
            models = {entry['id']: entry for entry in json.load(response)['models']}
        for filename, chapter_number in (
            ('Acute-Stress-Disorder.py', 52),
            ('adjustment-disorder.py', 53),
            ('HoardingDisorderModel.py', 44),
        ):
            with self.subTest(model=filename):
                entry = models[filename]
                self.assertTrue(entry['available'])
                parameters = {p['key']: p['default'] for p in entry['parameters']}
                with self.post({'model': filename, 'parameters': parameters}) as response:
                    result = json.load(response)
                with self.get('/api/chapter?model=' + filename) as response:
                    self.assertEqual(json.load(response)['chapter_number'], chapter_number)
                self.assertTrue(result['chapter']['matched'])
                self.assertTrue(result['sections'])
                for fmt in ('txt', 'md', 'pdf'):
                    with self.get(f"/api/download/{result['id']}?format={fmt}") as response:
                        content = response.read()
                    if fmt == 'pdf':
                        self.assertTrue(content.startswith(b'%PDF-'))
                        self.assertTrue(content.rstrip().endswith(b'%%EOF'))
                    else:
                        text = content.decode('utf-8')
                        self.assertIn(result['model'], text)
                        self.assertIn(result['chapter']['references'][0], text)
                        self.assertIn('not empirically fitted', text.lower())
                        self.assertIn(result['metadata']['version'], text)

    def test_token_and_invalid_inputs_are_rejected(self):
        with self.assertRaises(HTTPError) as raised:
            self.post({'model': 'Bipolar-I-Disorder.py', 'parameters': {}}, 'wrong-token')
        self.assertEqual(raised.exception.code, 403)
        with self.assertRaises(HTTPError) as raised:
            self.post({'model': 'Bipolar-I-Disorder.py', 'parameters': {}})
        self.assertEqual(raised.exception.code, 400)
        with self.assertRaises(HTTPError) as raised:
            self.get('/api/download/missing?format=pdf')
        self.assertEqual(raised.exception.code, 404)

    def test_security_headers_health_and_request_boundary(self):
        with patch.object(server, 'catalog', side_effect=AssertionError('Health loaded models.')):
            for health_path in ('/healthz', '/api/healthz'):
                with self.get(health_path) as response:
                    self.assertEqual(json.load(response), {'status': 'ok'})
                    self.assertEqual(response.headers['Cache-Control'], 'no-store')
                    self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')
                    self.assertIn("frame-ancestors 'none'", response.headers['Content-Security-Policy'])
                    self.assertIsNone(response.headers.get('Access-Control-Allow-Origin'))
        for headers, status in (({'Origin': 'https://another-site.example'}, 403),
                                ({'Origin': 'null'}, 403),
                                ({'Content-Type': 'text/plain'}, 415)):
            with self.subTest(headers=headers):
                with self.assertRaises(HTTPError) as raised:
                    self.post({'model': 'Bipolar-I-Disorder.py', 'parameters': {}}, extra_headers=headers)
                self.assertEqual(raised.exception.code, status)
                self.assertIsNone(raised.exception.headers.get('Access-Control-Allow-Origin'))
        # Accept the browser's same-origin header after the HTTPS proxy.
        with self.post(self.model_request(), extra_headers={
            'Origin': self.base.replace('http:', 'https:'), 'X-Forwarded-Proto': 'https'
        }) as response:
            self.assertEqual(response.status, 200)

    def test_storage_failure_never_claims_success_or_leaks_details(self):
        with patch.object(server, 'save_report', side_effect=RuntimeError('private storage credential')):
            with self.assertRaises(HTTPError) as raised:
                self.post(self.model_request())
        self.assertEqual(raised.exception.code, 503)
        response = json.load(raised.exception)
        self.assertNotIn('id', response)
        self.assertNotIn('private storage credential', response['error'])
        with patch.object(server, 'load_report', side_effect=RuntimeError('private storage credential')):
            with self.assertRaises(HTTPError) as raised:
                self.get('/api/download/' + 'a' * 24)
        self.assertEqual(raised.exception.code, 503)
        self.assertNotIn('private storage credential', json.load(raised.exception)['error'])

    def test_existing_page_and_three_downloads_survive_process_restart(self):
        environment = os.environ.copy()
        script = str(Path(server.__file__).resolve())

        def start_process():
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            process = subprocess.Popen([sys.executable, script, '--port', str(port)], env=environment,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base = f'http://127.0.0.1:{port}'
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    self.fail('Restart-test HTTP process exited before startup.')
                try:
                    with urlopen(base + '/healthz', timeout=.2):
                        return process, base
                except OSError:
                    time.sleep(.05)
            process.terminate()
            process.wait(timeout=5)
            self.fail('Restart-test HTTP process did not become ready.')

        def stop_process(process):
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

        def post_to(base, payload, token):
            request = Request(base + '/api/run', data=json.dumps(payload).encode(),
                              headers={'Content-Type': 'application/json', 'X-Run-Token': token})
            with urlopen(request, timeout=20) as response:
                return json.load(response)

        process, base = start_process()
        try:
            with urlopen(base + '/api/models', timeout=15) as response:
                token = json.load(response)['token']
            payload = self.model_request()
            result = post_to(base, payload, token)
        finally:
            stop_process(process)
        process, base = start_process()
        try:
            with urlopen(base + '/api/models', timeout=15) as response:
                self.assertEqual(json.load(response)['token'], token)
            # The open page's original marker still works after the old process is gone.
            self.assertTrue(post_to(base, payload, token)['sections'])
            for fmt in ('txt', 'md', 'pdf'):
                with self.subTest(format=fmt):
                    with urlopen(base + f"/api/download/{result['id']}?format={fmt}", timeout=15) as response:
                        content = response.read()
                        self.assertIn('.' + fmt, response.headers['Content-Disposition'])
                    if fmt == 'pdf':
                        self.assertTrue(content.startswith(b'%PDF-'))
                        self.assertTrue(content.rstrip().endswith(b'%%EOF'))
                    else:
                        text = content.decode('utf-8')
                        self.assertIn(result['generated'], text)
                        self.assertNotIn('Source SHA256:', text)
                        self.assertIn(result['chapter']['references'][0], text)
        finally:
            stop_process(process)


if __name__ == '__main__':
    unittest.main()
