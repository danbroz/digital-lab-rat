# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Check read-only landing previews, native study observations, and saved report provenance."""
from io import BytesIO
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pypdf import PdfReader
import reference
import server
from study_timelines import studies_for, selected_study, study_catalog


class StudyTimelineTests(unittest.TestCase):
    model = 'AlcoholUseDisorderModel.py'
    study_id = 'nesarc-alcohol-remission'

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict(os.environ, {'BRAIN_REPORT_BUCKET': '', 'BRAIN_REPORT_DIR': directory.name})
        env.start()
        self.addCleanup(env.stop)
        self.client = server.app.test_client()

    def post(self, **fields):
        return self.client.post('/api/model-comparison', json=fields, headers={'X-Run-Token': server.TOKEN})

    def test_all_model_options_are_scoped_chronological_and_cited(self):
        for model, records in study_catalog().items():
            for record in records:
                with self.subTest(model=model, study=record['id']):
                    self.assertIn(model, record['model_ids'])
                    self.assertIs(selected_study(model, record['id']), record)
                    self.assertTrue(record['points'] or record['windows'])
                    self.assertTrue(record['url'].startswith('https://'))
                    self.assertTrue(record['citation'] and record['locator'] and record['time_origin'])
                    times = [p['time'] for p in record['points']]
                    self.assertEqual(times, sorted(set(times)))
        self.assertEqual(studies_for('HoardingDisorderModel.py.py'), studies_for('HoardingDisorderModel.py'))

    def test_directory_lists_no_substitute_for_unsupported_models_and_rejects_mismatches(self):
        unsupported = next(m for m, studies in study_catalog().items() if not studies_for(m))
        query = self.client.get('/api/model-studies', query_string={'model': unsupported})
        self.assertEqual(query.json, {'model_id': unsupported, 'studies': []})
        self.assertEqual(self.client.get('/api/model-studies?model=missing').status_code, 404)
        for payload in [dict(model=unsupported, study_id=self.study_id),
                        dict(model=self.model, study_id='arbitrary'),
                        dict(model=self.model, study_id=self.study_id, duration_days=10, ramp_days=4),
                        dict(model=self.model, study_id=self.study_id, parameters={}),
                        dict(model=self.model, study_id={'points': []})]:
            with self.subTest(payload=payload):
                self.assertEqual(self.post(**payload).status_code, 400)

    def test_default_preview_matches_daily_model_and_leaves_report_store_untouched(self):
        with patch.object(server, 'save_report', side_effect=AssertionError('Preview attempted to save a report')):
            result = self.client.get('/api/model-time-preview', query_string={'model': self.model}).json
            self.assertEqual(result, reference.compare_model_timecourse(self.model, 30, 14))
            self.assertNotIn('id', result)
            self.assertNotIn('downloads', result)
            self.assertEqual(self.client.get('/api/model-time-preview?model=missing').status_code, 404)

    def test_two_directional_event_illustration_and_range_only_timelines(self):
        sections = [{'key': 's', 'rows': [{'key': 'a', 'reference': .2, 'value': .8}]}]
        for rule, weights in [('affected', [0, .25, 1]), ('remaining', [1, .75, 0])]:
            study = {'event_weight': rule, 'points': [{'value': x} for x in [0, 25, 100]]}
            projection = reference.study_projection(sections, study)
            self.assertEqual(projection['weights'], weights)
            for w, value in zip(weights, projection['series'][0]['values'], strict=True):
                self.assertAlmostEqual(value, .2 + w * .6)
        response = self.post(model='Cannabis-Withdrawal.py', study_id='budney-cannabis-abstinence')
        self.assertEqual(response.status_code, 200)
        result = response.json
        self.assertNotIn('study_projection', result)
        self.assertNotIn('time_course', result)
        s = result['study_course']
        self.assertEqual(s['points'], [])
        self.assertEqual((s['windows'][0]['start'], s['windows'][0]['end']), (1, 3))
        self.assertIn(s['windows'][0]['label'], self.client.get(result['downloads']['txt']).text)

    def test_saved_study_and_source_are_recoverable_in_all_four_formats(self):
        response = self.post(model=self.model, study_id=self.study_id)
        self.assertEqual(response.status_code, 200)
        result = response.json
        study = result['study_course']
        self.assertEqual(study['points'], [{'time': 1, 'value': 3}, {'time': 10, 'value': 37.4}])
        self.assertEqual(result['study_projection']['weights'], [0.97, 0.626])
        exports = {fmt: self.client.get(url) for fmt, url in result['downloads'].items()}
        self.assertEqual(set(exports), {'pdf', 'txt', 'md', 'json'})
        for downloaded in exports.values():
            self.assertEqual(downloaded.status_code, 200)
            self.assertIn('published-study', downloaded.headers['Content-Disposition'])
        saved = exports['json'].json
        self.assertEqual(saved['study_course'], study)
        self.assertEqual(saved['study_projection'], result['study_projection'])
        source = next(f for f in saved['source_bundle']['files'] if f['source'] == saved['source'])
        for fmt in ('txt', 'md'):
            body = exports[fmt].text
            for value in (study['citation'], study['url'], study['locator'], study['limitations'],
                          '37.4', 'Study-weighted model', source['content']):
                self.assertIn(value, body)
        doc = PdfReader(BytesIO(exports['pdf'].data))
        text = ' '.join(' '.join(page.extract_text().split()) for page in doc.pages)
        self.assertIn(study['title'], text)
        self.assertIn('37.4', text)
        self.assertIn(study['url'], [a.get_object().get('/A', {}).get('/URI')
                                    for page in doc.pages for a in page.get('/Annots', [])])
        with ZipFile(BytesIO(doc.attachments['simulation-source.zip'][0])) as archive:
            self.assertEqual(archive.read(source['source']), source['content'].encode())
            self.assertEqual(json.loads(archive.read('run-inputs.json'))['study_id'], self.study_id)
            self.assertEqual(json.loads(archive.read('published-study.json')),
                             {key: result[key] for key in ('study_course', 'study_projection')})
            self.assertNotIn('time-course.json', archive.namelist())


if __name__ == '__main__':
    unittest.main()
