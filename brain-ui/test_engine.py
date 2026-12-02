# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Numerical execution, source fidelity, and input-validation regression tests.

Run with: python3 brain-ui/test_engine.py
"""
import hashlib
import math
import socket
import sys
import types
import unittest
from unittest.mock import patch

import engine


def _network_forbidden(*args, **kwargs):
    raise AssertionError('Numerical simulation attempted network access.')


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load local numerical dependencies before blocking networking below.
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        cls.models = engine.catalog()
        cls.by_id = {model['id']: model for model in cls.models}
        cls.available = [model for model in cls.models if model['available']]

    def defaults(self, entry):
        return {parameter['key']: parameter['default'] for parameter in entry['parameters']}

    def test_all_available_models_run_deterministically_without_network(self):
        self.assertGreaterEqual(len(self.available), 138)
        with patch.object(socket, 'socket', _network_forbidden), patch.object(socket, 'create_connection', _network_forbidden):
            for entry in self.available:
                with self.subTest(model=entry['id']):
                    parameters = self.defaults(entry)
                    result = engine.run(entry['id'], parameters)
                    self.assertEqual(result, engine.run(entry['id'], parameters))
                    self.assertEqual(result['parameters'], parameters)
                    self.assertEqual(result['source_sha256'], hashlib.sha256((engine.MODEL_DIR / entry['id']).read_bytes()).hexdigest())
                    self.assertTrue(result['sections'])
                    self.assertEqual(result['comparison']['changed_outputs'], 0)
                    for section in result['sections']:
                        self.assertTrue(section['rows'])
                        for row in section['rows']:
                            self.assertTrue(math.isfinite(row['value']))
                            self.assertGreaterEqual(row['value'], 0)
                            self.assertLessEqual(row['value'], 1)

    def test_changed_outputs_align_with_source_default_keys(self):
        entry = self.by_id['Acute-Stress-Disorder.py']
        defaults = self.defaults(entry)
        result = engine.run(entry['id'], dict.fromkeys(defaults, 0.1))
        raw = engine.numerical_sections(entry['id'], entry['class_name'], entry['source_sha256'], defaults)
        baseline = {(s['key'], r['key']): r['value'] for s in raw if s['key'] != 'inputs' for r in s['rows']}
        changed = 0
        for section in result['sections']:
            for row in section['rows']:
                if section['key'] == 'inputs':
                    self.assertNotIn('delta_from_default', row)
                    continue
                value = baseline[section['key'], row['key']]
                self.assertEqual(row['default_value'], value)
                self.assertEqual(row['delta_from_default'], row['value'] - value)
                changed += value != row['value']
        self.assertGreater(changed, 0)
        self.assertEqual(result['comparison'], {'basis': 'source_defaults', 'total_outputs': len(baseline),
                                                'changed_outputs': changed})

    def test_input_validation_and_closed_interval_boundaries(self):
        entry = self.by_id['Bipolar-II-Disorder.py']
        parameters = self.defaults(entry)
        key = next(iter(parameters))
        for invalid in (True, False, float('nan'), float('inf'), -float('inf'), -0.01, 1.01, '0.5', None, [], {}):
            with self.subTest(invalid=repr(invalid)):
                with self.assertRaises(ValueError):
                    engine.run(entry['id'], {**parameters, key: invalid})
        for invalid_parameters in ({}, {**parameters, 'unknown_input': 0.5}, None, []):
            with self.subTest(parameters=repr(invalid_parameters)):
                with self.assertRaises(ValueError):
                    engine.run(entry['id'], invalid_parameters)
        for invalid_model in ('../engine.py', 'missing.py', None):
            with self.subTest(model=invalid_model):
                with self.assertRaises(ValueError):
                    engine.run(invalid_model, parameters)
        for boundary in (0, 1):
            with self.subTest(boundary=boundary):
                result = engine.run(entry['id'], {name: boundary for name in parameters})
                self.assertEqual(set(result['parameters'].values()), {boundary})

    def test_representative_outputs_match_original_full_source_classes(self):
        # These exercise required inputs, camel/snake names, distinct helpers,
        # numpy-backed means, unrounded clipping, and the recovered source tail.
        sources = (
            'Bipolar-II-Disorder.py',
            'LewyBodyDiseaseModel.py',
            'intellectual_developmental_disorder_model.py',
            'ObsessiveCompulsiveRelatedDisorderDueToAnotherMedicalConditionModel.py',
            'Cannabis-Intoxication.py',
            'inhalant_intoxication_siibra_scaffold.py',
            'Acute-Stress-Disorder.py',
            'adjustment-disorder.py',
            'HoardingDisorderModel.py',
        )
        with patch.dict(sys.modules, {'siibra': types.ModuleType('siibra')}), patch.object(socket, 'socket', _network_forbidden), patch.object(socket, 'create_connection', _network_forbidden):
            for filename in sources:
                with self.subTest(model=filename):
                    entry = self.by_id[filename]
                    path = engine.MODEL_DIR / filename
                    source = path.read_text()
                    if filename == 'inhalant_intoxication_siibra_scaffold.py':
                        source = source[:source.index('\nif __name__')]
                    namespace = {'__name__': 'reference_source_model'}
                    # Import the original complete class, including atlas methods;
                    # only initialization is skipped, since it needs atlas data.
                    exec(compile(source, str(path), 'exec'), namespace)
                    original_class = namespace[entry['class_name']]
                    original = original_class.__new__(original_class)
                    for parameters in (self.defaults(entry), {p['key']: (index % 5) / 4 for index, p in enumerate(entry['parameters'])}):
                        expected = {
                            str(section): {str(key): float(value) for key, value in values.items()}
                            for section, values in original.simulate(**parameters).items()
                        }
                        actual = {
                            section['key']: {row['key']: row['value'] for row in section['rows']}
                            for section in engine.run(filename, parameters)['sections']
                        }
                        self.assertEqual(actual, expected)

    def test_repaired_sources_are_runnable_and_recovery_is_disclosed(self):
        for filename in ('Acute-Stress-Disorder.py', 'adjustment-disorder.py'):
            with self.subTest(model=filename):
                entry = self.by_id[filename]
                self.assertTrue(entry['available'])
                self.assertIn('not empirically fitted', entry['metadata']['calibration_status'])
                self.assertTrue(engine.run(filename, self.defaults(entry))['sections'])
        recovered = self.by_id['inhalant_intoxication_siibra_scaffold.py']
        self.assertTrue(recovered['available'])
        self.assertIn('non-Python text', recovered['source_note'])
        result = engine.run(recovered['id'], self.defaults(recovered))
        self.assertEqual(result['source_note'], recovered['source_note'])
        self.assertEqual(result['source_sha256'], recovered['source_sha256'])
        self.assertIn('empirical atlas features are not loaded', result['mode'])

    def test_stress_extensions_preserve_exposure_and_protection_directions(self):
        cases = (
            ('Acute-Stress-Disorder.py', 'trauma_exposure', 'psychosocial_support', 'symptoms', 'reexperiencing'),
            ('adjustment-disorder.py', 'life_stressor', 'coping_resources', 'symptoms', 'impaired_adaptation'),
        )
        def symptoms(filename, parameters, section):
            result = engine.run(filename, parameters)
            return {row['key']: row['value'] for block in result['sections'] if block['key'] == section for row in block['rows']}
        for filename, exposure, protection, section, responsive in cases:
            with self.subTest(model=filename):
                defaults = self.defaults(self.by_id[filename])
                no_event = {key: 1.0 for key in defaults}
                no_event.update({exposure: 0.0, protection: 0.0})
                self.assertTrue(all(value == 0 for value in symptoms(filename, no_event, section).values()))
                low_event = symptoms(filename, {**defaults, exposure: 0.1}, section)
                high_event = symptoms(filename, {**defaults, exposure: 0.9}, section)
                self.assertTrue(all(high_event[key] >= low_event[key] for key in low_event))
                no_support = symptoms(filename, {**defaults, protection: 0.0}, section)
                full_support = symptoms(filename, {**defaults, protection: 1.0}, section)
                self.assertTrue(all(full_support[key] <= no_support[key] for key in no_support))
                self.assertLess(full_support[responsive], no_support[responsive])

    def test_readable_labels_and_duplicate_source_identity(self):
        self.assertEqual(self.by_id['Bipolar-II-Disorder.py']['name'], 'Bipolar II Disorder')
        self.assertIn('HIV', self.by_id['major_or_mild_neurocognitive_disorder_due_to_hiv_infection_model.py']['name'])
        canonical = self.by_id['HoardingDisorderModel.py']
        duplicate = self.by_id['HoardingDisorderModel.py.py']
        self.assertEqual(canonical['name'], 'Hoarding Disorder')
        self.assertEqual(duplicate['name'], canonical['name'])
        self.assertEqual(duplicate['duplicate_of'], canonical['id'])
        self.assertEqual(duplicate['source_sha256'], canonical['source_sha256'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
