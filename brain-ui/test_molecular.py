# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Molecular experiments keep measured target engagement and hypothetical outputs reproducible."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from pypdf import PdfReader

import molecular
import server


class MolecularTests(unittest.TestCase):
    model = 'major_depressive_disorder_model.py'
    pair = 'escitalopram-sert'
    study = 'arakawa-2016-escitalopram-10'

    def setUp(self):
        self.client = server.app.test_client()
        self.settings = {'model': self.model, 'pair': self.pair, 'study': self.study, 'coupling': .25}

    def test_measured_hours_and_conservative_pathway_perturbation(self):
        result = molecular.experiment(*molecular.parse_settings(self.settings))
        self.assertEqual([p['time'] for p in result['study']['points']], [4, 24, 48])
        self.assertEqual([p['value'] for p in result['study']['points']], [69.1, 65.7, 52.8])
        self.assertEqual(result['study']['time_unit'], 'hours')
        lines = {r['key']: r for r in result['sensitivity']['series']}
        direct = lines['serotonergic_dysregulation']
        other = lines['noradrenergic_dysregulation']
        downstream = lines['gaba_glutamate_imbalance']
        for i, p in enumerate(result['study']['points']):
            shift = .25 * p['value'] / 100
            # The source rounds its reported scores to four decimal places.
            self.assertAlmostEqual(direct['values'][i], direct['baseline'] + shift, delta=.0001)
            self.assertEqual(other['values'][i], other['baseline'])
            # The original depression equation weights the serotonin pathway by 0.10.
            self.assertAlmostEqual(downstream['values'][i], downstream['baseline'] + .1 * shift, delta=.0001)
        zero = molecular.experiment(self.model, self.pair, self.study, 0)
        for row in zero['sensitivity']['series']:
            self.assertEqual(row['values'], [row['baseline']] * 3)
            self.assertEqual(row['reference'], lines[row['key']]['reference'])

    def test_supported_equation_representations_clipping_and_reference(self):
        samples = [('schizophrenia_siibra_scaffold.py', 'risperidone-d2'),
                   ('PrematureEjaculationModel.py', 'sertraline-sert'),
                   ('adjustment-disorder.py', 'escitalopram-sert')]
        for model, pair in samples:
            with self.subTest(model=model):
                result = molecular.experiment(*molecular.parse_settings({'model': model, 'pair': pair, 'coupling': -1}))
                row = result['sensitivity']['series'][0]
                self.assertEqual(row['key'], result['mapping']['node'])
                for y, p in zip(row['values'], result['study']['points'], strict=True):
                    self.assertAlmostEqual(y, max(0, row['baseline'] - p['value'] / 100))
                if pair == 'risperidone-d2':
                    self.assertTrue(all('visit' in p for p in result['study']['points']))

    def test_replay_benchmarks_reference_frozen_coordinates_and_prepared_files(self):
        for pair in molecular.evidence()['pairs']:
            with self.subTest(pair=pair):
                data = self.client.get('/api/molecular-replay', query_string={'pair': pair})
                self.assertEqual(data.status_code, 200)
                self.assertEqual(data.mimetype, 'application/zip')
                with ZipFile(BytesIO(data.data)) as z:
                    record = json.loads(z.read('published-result.json'))
                    self.assertTrue(set(record['replay_files']).issubset(z.namelist()))
                    for name in ('LICENSE', 'LICENSING.md'):
                        self.assertEqual(z.read(name), (molecular.ROOT.parent / name).read_bytes())
                    for path, digest in record['input_sha256'].items():
                        self.assertEqual(hashlib.sha256(z.read(path)).hexdigest(), digest)
                    self.assertEqual(len(record['structure']['atoms']), len(record['docking']['predicted_xyz']))
                    self.assertGreater(record['docking']['rmsd_angstrom'], 0)

    def test_invalid_context_or_settings_cannot_create_reports(self):
        path = '/api/molecular-report'
        self.assertEqual(self.client.post(path, json=self.settings).status_code, 403)
        token = {'X-Run-Token': server.TOKEN}
        with patch.object(server, 'save_report', side_effect=AssertionError('invalid request persisted')):
            for changes in ({'coupling': True}, {'coupling': 1.01}, {'coupling': '0.5'}, {'study': 'unrelated'},
                            {'pair': 'risperidone-unknown'}, {'model': '../server.py'}, {'parameters': {}}):
                response = self.client.post(path, json=self.settings | changes, headers=token)
                self.assertEqual(response.status_code, 400, changes)
            for value in ('NaN', 'inf', '-2', 'x'):
                self.assertEqual(self.client.get('/api/molecular-experiment',
                                 query_string=self.settings | {'coupling': value}).status_code, 400)
            self.assertEqual(self.client.get('/api/molecular-replay?pair=../server.py').status_code, 404)
            picker = self.client.get('/api/molecular-targets?model=Bipolar-I-Disorder.py').json
            self.assertEqual({p['id'] for p in picker['pairs']}, set(molecular.BENCHMARKS))
            self.assertTrue(all(not p['mapped'] for p in picker['pairs']))
            self.assertEqual({m['id'] for m in picker['models']},
                             {m['id'] for m in molecular.catalog() if m['available'] and not m.get('duplicate_of')})
            alias = 'HoardingDisorderModel.py.py'
            self.assertEqual(molecular.molecular_targets(alias)['pairs'],
                             molecular.molecular_targets('HoardingDisorderModel.py')['pairs'])
            replay = molecular.experiment(*molecular.parse_settings({'model': alias, 'pair': 'paroxetine-sert'}))
            self.assertEqual(replay['model_id'], alias)
            # Loading an experiment is a read-only operation.
            self.assertEqual(self.client.get('/api/molecular-experiment', query_string=self.settings).status_code, 200)

    def test_benchmark_on_an_unmapped_model_keeps_measured_visits_and_independent_inputs(self):
        args = {'compound': 'escitalopram', 'target': 'sert', 'model': 'Bipolar-I-Disorder.py'}
        get = lambda settings: self.client.get('/api/molecular-experiment', query_string=settings)
        base = get(args).json
        self.assertEqual(base['binding']['pdb_id'], '5I71')
        self.assertEqual(base['study']['points'][0]['time'], 4)
        self.assertIsNone(base['mapping'])
        self.assertIsNone(base['manual'])
        param = base['inputs'][0]
        params = args | {'input_key': param['id'], 'input_value': 1 if param['default'] < .5 else 0}
        scenario = get(params).json
        self.assertEqual(scenario['study'], base['study'])
        self.assertEqual(scenario['manual']['input_value'], params['input_value'])
        rows = scenario['baseline_outputs']
        self.assertEqual([r['reference'] for r in rows], [r['reference'] for r in base['baseline_outputs']])
        self.assertTrue(any(r['baseline'] != r['scenario'] for r in rows))
        for invalid in ({'target': 'nonexistent-target'}, {'pair': 'paroxetine-sert'},
                        {'input_key': param['id']}, {'input_value': .3}, {'input_key': param['id'], 'input_value': 2}):
            self.assertEqual(get(args | invalid).status_code, 400)

    def test_empty_pair_and_inactive_assay_have_different_saved_evidence(self):
        _, compounds, targets, interactions = molecular.compound_catalog()
        compound = 'sertraline'
        unknown = next(t for t in targets if (compound, t) not in interactions and t != 'sert')
        inactive = next(k for k, row in interactions.items() if row['status'] == 'measured_inactive')
        for (c, t), status in [((compound, unknown), 'unreported'), (inactive, 'measured_inactive')]:
            args = {'model': 'Bipolar-I-Disorder.py', 'compound': c, 'target': t}
            row = self.client.get('/api/molecular-experiment', query_string=args).json
            self.assertEqual(row['affinity']['status'], status)
            self.assertEqual(bool(row['affinity']['observations']), status == 'measured_inactive')
            self.assertTrue(row['baseline_outputs'])
            self.assertIsNone(row['study'])
            self.assertIsNone(row['binding'])
            self.assertIsNone(row['manual'])
            bundle = molecular.capture_files(row)
            src = next(f for f in bundle['files'] if f['source'] == 'brain-ui/molecular_catalog/catalog.json')
            snapshot = json.loads(src['content'])
            self.assertEqual(snapshot['compounds'][0]['id'], c)
            self.assertEqual(snapshot['targets'][0]['id'], t)
            self.assertEqual(len(snapshot['interactions']), int(status == 'measured_inactive'))

    def test_docking_download_with_reproducible_build_timestamps(self):
        original = molecular.ROOT / 'molecular_binding'
        with tempfile.TemporaryDirectory() as scratch:
            prepared = Path(scratch) / 'brain-ui' / 'molecular_binding'
            for name in ('LICENSING.md', 'LICENSE'):
                shutil.copyfile(molecular.ROOT.parent / name, Path(scratch) / name)
            for name in [*molecular.binding(self.pair)['replay_files'], self.pair + '.json']:
                dest = prepared / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original / name, dest)
                os.utime(dest, (0, 0))
            with patch.object(molecular, 'ROOT', prepared.parent):
                response = self.client.get('/api/molecular-replay', query_string={'pair': self.pair})
            self.assertEqual(response.status_code, 200)
            with ZipFile(BytesIO(response.data)) as z:
                self.assertEqual(z.read('published-result.json'), (original / (self.pair + '.json')).read_bytes())

    def test_saved_exports_keep_every_sources_url_measurement_and_replay(self):
        with tempfile.TemporaryDirectory() as store, patch.dict(os.environ, {'BRAIN_REPORT_BUCKET': '', 'BRAIN_REPORT_DIR': store}):
            result = self.client.post('/api/molecular-report', json=self.settings, headers={'X-Run-Token': server.TOKEN})
            self.assertEqual(result.status_code, 200)
            links = result.json['downloads']
            exports = {k: self.client.get(url) for k, url in links.items()}
            self.assertEqual(set(exports), {'json', 'md', 'txt', 'pdf'})
            self.assertTrue(all(r.status_code == 200 for r in exports.values()))
            saved = exports['json'].json
            self.assertEqual(saved['id'], result.json['id'])
            self.assertEqual(saved['sensitivity']['coupling'], .25)
            urls = {s['url'] for section in ('binding', 'study', 'mapping') for s in saved[section]['sources']}
            doc = PdfReader(BytesIO(exports['pdf'].data))
            clickable = {a.get_object().get('/A', {}).get('/URI') for p in doc.pages for a in p.get('/Annots', [])}
            self.assertTrue(urls.issubset(clickable), urls - clickable)
            for fmt in ('txt', 'md'):
                body = exports[fmt].text
                for url in urls:
                    self.assertIn(url, body)
                self.assertIn('69.1', body)
                for file in saved['source_bundle']['files']:
                    self.assertIn(file['content'], body)
            with ZipFile(BytesIO(doc.attachments['simulation-source.zip'][0])) as z:
                for file in saved['source_bundle']['files']:
                    self.assertEqual(hashlib.sha256(z.read(file['source'])).hexdigest(), file['source_sha256'])


if __name__ == '__main__':
    unittest.main()
