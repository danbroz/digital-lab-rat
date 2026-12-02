# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""A model's starting profile and reference must use the same model and output identity."""
import ast
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import engine
import reference


def outputs(sections):
    return {(s['key'], row['key']): row['value']
            for s in sections if s['key'] != 'inputs' for row in s['rows']}


class DefaultReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [m for m in engine.catalog() if m['available']]
        cls.controls = {p['key']: p for p in reference.reference_catalog()['parameters']}

    def test_every_model_matches_its_legacy_default_and_reference_runs_by_source_key(self):
        origins = set()
        for model in self.models:
            with self.subTest(model=model['id']):
                result = reference.compare_model_defaults(model['id'])
                self.assertEqual(result['report_type'], 'model-default-reference-v1')
                self.assertEqual(result['source_sha256'], model['source_sha256'])
                self.assertEqual((result['source'], result['model_id']), (model['source'], model['id']))
                profile = {p['key']: p['default'] for p in model['parameters']}
                refs = {key: self.controls[key]['reference'] for key in profile}
                self.assertEqual([i['key'] for i in result['inputs']], list(profile))
                for item, p in zip(result['inputs'], model['parameters']):
                    key = item['key']
                    origins.add(item['origin'])
                    self.assertEqual((item['default_value'], item['reference'], item['delta'], item['origin']),
                                     (profile[key], refs[key], profile[key] - refs[key], p['origin']))
                    self.assertEqual(item['reference_basis'], self.controls[key]['reference_basis'])
                    self.assertEqual(item['definition'], p['definition'])
                default = outputs(engine.run(model['id'], profile)['sections'])
                baseline = outputs(engine.run(model['id'], refs)['sections'])
                rows = {(s['key'], r['key']): r for s in result['sections'] for r in s['rows']}
                self.assertTrue(all(s['key'] != 'inputs' for s in result['sections']))
                self.assertEqual(rows.keys(), default.keys())
                self.assertEqual(rows.keys(), baseline.keys())
                for key, r in rows.items():
                    self.assertEqual((r['value'], r['reference'], r['delta']),
                                     (default[key], baseline[key], default[key] - baseline[key]))
                differences = [default[k] - baseline[k] for k in default]
                self.assertEqual(result['summary'], {'total_outputs': len(differences),
                    'changed_outputs': sum(d != 0 for d in differences), 'max_abs_delta': max(map(abs, differences))})
        self.assertEqual(len(self.models), 156)
        self.assertTrue({'Model default', 'Source example'} <= origins)

    def test_reference_workbench_parity_and_only_the_one_requested_model_is_executed(self):
        selected = 'Agoraphobia.py'
        model = next(m for m in self.models if m['id'] == selected)
        defaults = {p['key']: p['default'] for p in model['parameters']}
        workbench = reference.run_reference(defaults, selected)
        with patch.object(reference, 'numerical_sections', wraps=engine.numerical_sections) as numerical:
            comparison = reference.compare_model_defaults(selected)
        self.assertTrue(numerical.call_args_list)
        self.assertTrue(all(call.args[0] == selected for call in numerical.call_args_list))
        self.assertEqual(comparison['sections'], workbench['detail']['sections'])
        expected_summary = next(m for m in workbench['models'] if m['id'] == selected)
        self.assertEqual(comparison['summary'], {k: expected_summary[k] for k in comparison['summary']})

    def test_available_file_alias_retains_its_source_identity(self):
        duplicate = next(m for m in self.models if m.get('duplicate_of'))
        alias = reference.compare_model_defaults(duplicate['id'])
        canonical = reference.compare_model_defaults(duplicate['duplicate_of'])
        self.assertEqual(alias['model_id'], duplicate['id'])
        self.assertEqual(alias['source'], duplicate['source'])
        for key in ('source_sha256', 'inputs', 'sections', 'summary'):
            self.assertEqual(alias[key], canonical[key])

    def test_mixed_origins_and_all_zero_changes_are_preserved(self):
        # All shipped inputs currently have source values. Exercise the original
        # catalog's fallback for a required input with no example value.
        source = """class Example:
    def simulate(self, cognitive_reserve, trauma_exposure, psychosocial_support=0.5):
        return {'inputs': {'cognitive_reserve': cognitive_reserve},
                'symptoms': {'reexperiencing': trauma_exposure, 'impaired_adaptation': cognitive_reserve}}

if __name__ == '__main__':
    Example().simulate(trauma_exposure=0.0, cognitive_reserve=external_value)
"""
        tree = ast.parse(source)
        model_class = engine._simulation_class(tree)
        method = next(f for f in model_class.body if f.name == 'simulate')
        synthetic = {**self.models[0], 'id': 'example.py', 'class_name': 'Example',
                     'source': 'Comp-Neuro-code/example.py', 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                     'parameters': engine._parameters(method, tree)}
        with tempfile.TemporaryDirectory() as temp, patch.object(engine, 'MODEL_DIR', Path(temp)), \
                patch.object(reference, 'catalog', return_value=[synthetic]):
            (Path(temp) / synthetic['id']).write_text(source, encoding='utf-8')
            result = reference.compare_model_defaults(synthetic['id'])
        self.assertEqual([i['origin'] for i in result['inputs']], ['UI starting value', 'Source example', 'Model default'])
        self.assertTrue(all(i['delta'] == 0 for i in result['inputs']))
        self.assertEqual(result['summary'], {'total_outputs': 2, 'changed_outputs': 0, 'max_abs_delta': 0.0})
        rows = result['sections'][0]['rows']
        self.assertTrue(all(r['delta'] == 0 for r in rows))
        self.assertEqual(rows[0]['value'], 0.5)

    def test_invalid_and_unavailable_selections_do_not_execute_a_model(self):
        unavailable = {**self.models[0], 'available': False}
        with patch.object(reference, 'catalog', return_value=[unavailable]), \
                patch.object(reference, 'numerical_sections') as numerical:
            for value in (None, '', unavailable['id'], '../engine.py', [], {}):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    reference.compare_model_defaults(value)
            numerical.assert_not_called()


if __name__ == '__main__':
    unittest.main()
