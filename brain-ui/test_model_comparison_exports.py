# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Single-model comparison tables preserve profile direction, source content and keys."""
from hashlib import sha256
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from pypdf import PdfReader

from comparison_reports import pdf_report, text_report


class ComparisonExportTests(unittest.TestCase):
    def setUp(self):
        source = 'def simulate(β=0.5):\r\n    return β\r\n'
        digest = sha256(source.encode()).hexdigest()
        path = 'Comp-Neuro-code/example.py'
        self.report = {
            'model': 'Example model', 'model_id': 'example.py', 'source': path, 'source_sha256': digest,
            'category': {'name': 'Example chapter'}, 'method': 'Both profiles use the same equations.',
            'summary': {'total_outputs': 3, 'changed_outputs': 2, 'max_abs_delta': .5},
            'inputs': [{'key': 'level', 'name': 'Input level', 'origin': 'Source example', 'definition': '負荷 β.',
                        'default_value': .75, 'reference': .25, 'delta': .5}],
            'sections': [{'name': 'Output values', 'definition': 'Comparisons of model outputs.', 'rows': [
                {'name': 'Excitation', 'key': 'ex', 'definition': 'Response.', 'reference': .25, 'value': .75, 'delta': .5},
                {'name': 'Inhibition', 'key': 'inh', 'definition': 'A < B | C.', 'reference': .75, 'value': .625, 'delta': -.125},
                {'name': 'Reserve', 'key': 'res', 'reference': .5, 'value': .5, 'delta': -0.0},
            ]}],
            'id': 'comparison-id', 'generated': '2026-11-30T20:10:34+00:00',
            'source_bundle': {'status': 'captured', 'files': [{'source': path, 'kind': 'model', 'title': 'Example',
                             'source_sha256': digest, 'content': source}]},
        }

    def test_plain_text_and_markdown_keep_values_in_order_and_explain_each_sign(self):
        for markdown in (False, True):
            body = text_report(self.report, markdown)
            for snippet in ['Neurotypical reference', 'Model default', 'Input level', 'Source example', 'Excitation',
                            'Inhibition', 'Reserve', '+0.5', '-0.125', 'Higher', 'Lower', 'Unchanged',
                            self.report['source_sha256'], self.report['source_bundle']['files'][0]['content']]:
                self.assertIn(snippet, body)
            self.assertNotIn('-0 · Unchanged', body)
        md = text_report(self.report, True)
        self.assertIn('| 0.75 | 0.625 | **-0.125** · Lower |', md)
        self.assertIn(r'A &lt; B \| C.', md)

    def test_pdf_keeps_signed_values_and_embeds_exact_source_and_profiles(self):
        doc = PdfReader(BytesIO(pdf_report(self.report)))
        text = '\n'.join(pg.extract_text() for pg in doc.pages)
        for snippet in ['Example model', '負荷 β.', 'Source example', '+0.5', '-0.125', 'Higher', 'Lower',
                        'Unchanged', self.report['source_sha256']]:
            self.assertIn(snippet, text)
        zipped = ZipFile(BytesIO(doc.attachments['simulation-source.zip'][0]))
        self.assertEqual(zipped.read(self.report['source']), self.report['source_bundle']['files'][0]['content'].encode())
        self.assertEqual(json.loads(zipped.read('run-inputs.json')), {
            'model': 'example.py', 'reference_parameters': {'level': .25}, 'default_parameters': {'level': .75}})
        self.assertNotIn('time-course.json', zipped.namelist())
        self.assertNotIn('Simulated time course', text)

    def _short_editor_run(self):
        self.report['sections'][0]['key'] = 'outputs'
        self.report['inputs'][0].update(target_value=.9, default_value=.9, origin='Editor input',
                                        library_default_value=.75, library_default_origin='Source example')
        self.report['time_course'] = {
            'duration_days': 2, 'ramp_days': 4, 'target': 'editor_inputs', 'days': [0, 1, 2],
            'method': 'The inputs progress linearly to their target on day four.',
            'series': [
                {'section_key': 'outputs', 'key': 'ex', 'reference': .25, 'values': [.25, .28, .31]},
                {'section_key': 'outputs', 'key': 'inh', 'reference': .75, 'values': [.75, .125, .70]},
                {'section_key': 'outputs', 'key': 'res', 'reference': .5, 'values': [.5, .5, .5]},
            ]}

    def test_short_editor_time_course_has_all_samples_and_distinguishes_full_target(self):
        self._short_editor_run()
        for markdown in (False, True):
            text = text_report(self.report, markdown)
            for expected in ['Editor inputs and neurotypical reference', '50% of the way', '2 of 3 outputs differ',
                             '4-day linear transition', 'Editor target', 'Target origin · Editor input',
                             'Library starting value · 0.75', 'Daily output samples', 'compare_model_timecourse']:
                self.assertIn(expected, text)
            sections = text.partition('Daily output samples')[2]
            sep = ' | ' if markdown else '  |  '
            for series in self.report['time_course']['series']:
                chunk = sections.partition('Output key · ' + series['key'])[2].split('Output key · ')[0]
                for day, sample in enumerate(series['values']):
                    self.assertIn(sep.join([str(day), str(series['reference']), str(sample)]) + sep, chunk)
            self.assertIn(sep.join(['0.25', '0.31', '+0.06', '0.75']), text)

    def test_pdf_has_observed_peak_chart_final_day_table_and_replayable_schedule(self):
        self._short_editor_run()
        doc = PdfReader(BytesIO(pdf_report(self.report)))
        text = '\n'.join(pg.extract_text() for pg in doc.pages)
        for expected in ['Output values · Inhibition', '0.625, first observed on day 1',
                         'Fixed reference', 'Simulated day', 'Outputs at the final sampled day', 'time-course.json',
                         'Day 2', 'Full target', '0.31', '+0.06', '50% of the way']:
            self.assertIn(expected, text)
        archive = ZipFile(BytesIO(doc.attachments['simulation-source.zip'][0]))
        self.assertEqual(json.loads(archive.read('time-course.json')), self.report['time_course'])
        settings = json.loads(archive.read('run-inputs.json'))
        self.assertEqual(settings, {'model': 'example.py', 'reference_parameters': {'level': .25},
                                    'target_parameters': {'level': .9}, 'target': 'editor_inputs',
                                    'duration_days': 2, 'ramp_days': 4})

    def test_flat_365_day_course_retains_last_sample_and_default_target(self):
        self._short_editor_run()
        course = self.report['time_course']
        course.update(days=list(range(366)), duration_days=365, ramp_days=10, target='model_defaults')
        for trace in course['series']:
            trace['values'] = [trace['reference']] * 366
        pdf = PdfReader(BytesIO(pdf_report(self.report)))
        content = '\n'.join(p.extract_text() for p in pdf.pages)
        for expected in ['All sampled outputs coincide', 'Model-default target', 'Day 365']:
            self.assertIn(expected, content)
        self.assertIn('365  |  0.75  |  0.75  |  0', text_report(self.report))
