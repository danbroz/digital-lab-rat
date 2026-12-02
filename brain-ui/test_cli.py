# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Run the public CLI from outside the checkout, using the packaged model catalog."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


COMMAND = Path(__file__).resolve().parents[1] / 'digital-lab-rat'
DEPRESSION = 'major_depressive_disorder_model.py'
BIPOLAR = 'Bipolar-I-Disorder.py'


class BatchCliTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def invoke(self, *args, stdin=None):
        env = {**os.environ, 'NEUROWORKBENCH_PYTHON': sys.executable}
        return subprocess.run(
            [str(COMMAND), *args], cwd=self.work, env=env, text=True,
            input=stdin, capture_output=True, timeout=90, check=False,
        )

    def run_json(self, *options):
        process = self.invoke('run', *options, '--format', 'json')
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_cross_product_deduplicates_and_preserves_measured_visit_units(self):
        batch = self.run_json(
            '--model', DEPRESSION, BIPOLAR, '--model', DEPRESSION,
            '--compound', 'escitalopram', 'risperidone', '--compound', 'escitalopram',
            '--target', 'sert', 'd2', '--target', 'sert',
            '--days', '5', '--ramp-days', '2', '--step-days', '3', '--coupling', '0.25',
        )
        models = batch['models']
        self.assertCountEqual([m['id'] for m in models], [DEPRESSION, BIPOLAR])
        for model in models:
            with self.subTest(model=model['id']):
                self.assertEqual(model['schedule']['days'], [0, 3, 5])
                self.assertEqual(model['reference_course']['days'], [0, 3, 5])
                results = model['experiments']
                by_pair = {(r['compound'], r['target']): r for r in results}
                self.assertEqual(len(results), 4)
                self.assertEqual(set(by_pair), {(c, t) for c in ('escitalopram', 'risperidone')
                                                for t in ('sert', 'd2')})
                study = by_pair['escitalopram', 'sert']['study']
                self.assertEqual(study['time_unit'], 'hours')
                self.assertEqual([(p['time'], p['value']) for p in study['points']],
                                 [(4, 69.1), (24, 65.7), (48, 52.8)])
                if model['id'] == DEPRESSION:
                    sensitized = by_pair['escitalopram', 'sert']['sensitivity']['series']
                    direct = next(s for s in sensitized if s['key'] == 'serotonergic_dysregulation')
                    for score, measurement in zip(direct['values'], study['points'], strict=True):
                        self.assertAlmostEqual(score, direct['baseline'] + .25 * measurement['value'] / 100,
                                               delta=.00011)
                ordinal = by_pair['risperidone', 'd2']['study']
                self.assertEqual(ordinal['time_unit'], 'study visit')
                self.assertEqual([p['time'] for p in ordinal['points']], [1, 2])
                self.assertTrue(all(p['visit'] for p in ordinal['points']))
                self.assertIsNone(by_pair['escitalopram', 'd2']['study'])
                # Coupling acts only at the observed molecular visits. Daily model inputs
                # have no assumed drug changes in this run.
                for row in model['schedule']['outputs']:
                    for values in row['values'].values():
                        self.assertEqual(values, [row['baseline']] * 3)

    def test_assumed_combined_effect_clamps_input_and_reruns_original_equation(self):
        scenario = self.run_json(
            '--model', DEPRESSION, '--compound', 'escitalopram', 'sertraline', '--target', 'sert',
            '--combine', '--effect', 'escitalopram:monoamine_treatment_support=+0.6',
            '--effect', 'sertraline:monoamine_treatment_support=+0.6',
            '--days', '2', '--ramp-days', '2', '--step-days', '1',
        )['models'][0]['schedule']
        self.assertEqual(scenario['days'], [0, 1, 2])
        trace = next(r for r in scenario['outputs'] if r['key'] == 'serotonergic_dysregulation')
        # Depression assigns this input a -0.30 coefficient and a disorder default of 0.20.
        baseline = trace['baseline']
        for drug in ('escitalopram', 'sertraline'):
            for i, delta in enumerate((0, 0.3, 0.6)):
                self.assertAlmostEqual(trace['values'][drug][i], baseline - .30 * delta, delta=.00011)
        self.assertAlmostEqual(trace['combined'][-1], baseline - .30 * (1 - .2), delta=.00011)
        self.assertEqual(trace['combined'][0], baseline)

    def test_unknown_interaction_and_step_longer_than_run(self):
        batch = self.run_json(
            '--model', BIPOLAR, '--compound', 'sertraline', '--target', 'uniprot-q8tdx5',
            '--days', '1', '--step-days', '10',
        )
        model = batch['models'][0]
        self.assertEqual(model['schedule']['days'], [0, 1])
        result, = model['experiments']
        self.assertEqual(result['affinity']['status'], 'unreported')
        self.assertIsNone(result['study'])
        self.assertTrue(model['schedule']['outputs'])

    def test_omitting_target_includes_documented_pairs_and_compounds_without_records(self):
        batch = self.run_json(
            '--model', BIPOLAR, '--compound', 'gtop-ligand-3930', 'adrafinil', '--days', '1',
        )
        results = batch['models'][0]['experiments']
        register = json.loads((COMMAND.parent / 'brain-ui/molecular_catalog/catalog.json').read_bytes())
        for compound in ('gtop-ligand-3930', 'adrafinil'):
            entries = [r['target'] for r in results if r['compound'] == compound]
            documented = [r['target'] for r in register['interactions'] if r['compound'] == compound]
            self.assertCountEqual(entries, documented or [None])

    def test_model_scoped_effect_only_changes_selected_model_in_saved_batch(self):
        target = self.work / 'batch.json'
        process = self.invoke(
            'run', '--model', DEPRESSION, BIPOLAR, '--compound', 'escitalopram', '--target', 'sert',
            '--effect', DEPRESSION + ':escitalopram:monoamine_treatment_support=+0.2',
            '--days', '2', '--ramp-days', '2', '--format', 'json', '--output', str(target),
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        results = json.loads(target.read_text(encoding='utf-8'))
        for model in results['models']:
            outputs = model['schedule']['outputs']
            changed = any(r['values']['escitalopram'][-1] != r['baseline'] for r in outputs)
            self.assertEqual(changed, model['id'] == DEPRESSION)

    def test_interactive_batch_produces_json_and_keeps_prompts_on_stderr(self):
        answers = ['Major Depressive Disorder', '', 'escitalopram', 'sertraline', '', 'SERT', '',
                   '6', '2', '4', 'y', '1=.4', '', '0', '-']
        process = self.invoke('interactive', stdin='\n'.join(answers) + '\n')
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn('compound', process.stderr.lower())
        schedule = json.loads(process.stdout)['models'][0]['schedule']
        self.assertEqual(schedule['days'], [0, 4, 6])
        self.assertTrue(all('combined' in row for row in schedule['outputs']))
        self.assertTrue(all(row['combined'] == row['values']['escitalopram'] for row in schedule['outputs']))

    def test_invalid_batch_preserves_existing_output_and_writes_no_partial_json(self):
        output = self.work / 'results.json'
        output.write_text('previous successful run\n', encoding='utf-8')
        for invalid in (
            ['--days', '0'],
            ['--step-days', '0'],
            ['--compound', 'no-such-catalog-drug'],
            ['--target', 'no-such-target'],
            ['--compound', 'PEA'],
            ['--effect', 'escitalopram:not_a_parameter=0.1'],
            ['--combine', '--effect', 'escitalopram:monoamine_treatment_support=0.2'],
        ):
            with self.subTest(invalid=invalid):
                result = self.invoke(
                    'run', '--model', DEPRESSION, '--compound', 'escitalopram', 'sertraline',
                    '--target', 'sert', '--output', str(output), '--overwrite', '--format', 'json', *invalid,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn('Traceback', result.stderr)
                self.assertEqual(output.read_text(encoding='utf-8'), 'previous successful run\n')
                if invalid == ['--compound', 'PEA']:
                    self.assertIn('gtop-ligand-', result.stderr)


if __name__ == '__main__':
    unittest.main()
