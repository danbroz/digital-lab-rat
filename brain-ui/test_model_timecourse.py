# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Source-equation and input-schedule regressions for adjustable day comparisons."""
import unittest
from unittest.mock import patch

import engine
import reference


def direct_values(model, parameters):
    sections = engine.numerical_sections(model['id'], model['class_name'], model['source_sha256'], parameters)
    return {(s['key'], r['key']): r['value']
            for s in sections if s['key'] != 'inputs' for r in s['rows']}


def traces(result):
    return {(s['section_key'], s['key']): s for s in result['time_course']['series']}


class ModelTimeCourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {m['id']: m for m in engine.catalog() if m['available']}
        cls.controls = {p['key']: p['reference'] for p in reference.reference_catalog()['parameters']}
        cls.example = cls.models['Acute-Stress-Disorder.py']

    def test_midpoint_and_endpoints_match_original_equations_across_all_models(self):
        for model in self.models.values():
            with self.subTest(model=model['id']):
                result = reference.compare_model_timecourse(model['id'], 2, 2)
                source_defaults = {p['key']: p['default'] for p in model['parameters']}
                baseline = {k: self.controls[k] for k in source_defaults}
                midpoint = {k: baseline[k] + (v - baseline[k]) / 2 for k, v in source_defaults.items()}
                course = result['time_course']
                self.assertEqual(course['days'], [0, 1, 2])
                self.assertEqual(course['target'], 'model_defaults')
                series = traces(result)
                self.assertEqual(len(series), result['summary']['total_outputs'])
                for idx, profile in enumerate((baseline, midpoint, source_defaults)):
                    expected = direct_values(model, profile)
                    self.assertEqual(series.keys(), expected.keys())
                    self.assertEqual({k: s['values'][idx] for k, s in series.items()}, expected)
                static = reference.compare_model_defaults(model['id'])
                self.assertEqual(result['summary'], static['summary'])
                self.assertEqual(result['sections'], static['sections'])
                for s in result['sections']:
                    for row in s['rows']:
                        trace = series[s['key'], row['key']]
                        self.assertEqual(trace['reference'], row['reference'])
                        self.assertEqual(trace['values'][-1], row['value'])
                for p in result['inputs']:
                    self.assertEqual(p['target_value'], p['library_default_value'])
                    self.assertEqual(p['origin'], p['library_default_origin'])
        self.assertEqual(len(self.models), 156)  # Includes the legacy duplicate file alias.

    def test_nonlinear_outputs_and_editor_target_beyond_the_observed_horizon(self):
        model = self.example
        target = {p['key']: 0.9 for p in model['parameters']}
        target['psychosocial_support'] = 0.2
        result = reference.compare_model_timecourse(model['id'], 3, 6, parameters=target)
        self.assertEqual(result['time_course']['days'], [0, 1, 2, 3])
        self.assertEqual(result['time_course']['target'], 'editor_inputs')
        self.assertEqual({s['origin'] for s in result['inputs']}, {'Editor input'})
        self.assertEqual({s['key']: s['target_value'] for s in result['inputs']}, target)
        self.assertEqual({s['key']: s['default_value'] for s in result['inputs']}, target)
        library = {p['key']: p['default'] for p in model['parameters']}
        self.assertEqual({s['key']: s['library_default_value'] for s in result['inputs']}, library)
        baseline = {key: self.controls[key] for key in target}
        mid = {k: baseline[k] + (v - baseline[k]) * 0.5 for k, v in target.items()}
        expected_mid = direct_values(model, mid)
        expected_full = direct_values(model, target)
        self.assertNotEqual(expected_mid, expected_full)
        rows = {(s['key'], r['key']): r for s in result['sections'] for r in s['rows']}
        reported_mid = {k: s['values'][-1] for k, s in traces(result).items()}
        self.assertEqual(reported_mid, expected_mid)
        self.assertEqual({k: r['value'] for k, r in rows.items()}, expected_full)
        self.assertTrue(any(abs(expected_mid[k] - (r['reference'] + r['value']) / 2) > 0.01
                            for k, r in rows.items()), 'The fixture must distinguish input ramps from output blending.')

    def test_integer_grid_boundaries_plateau_and_ramp_endpoint(self):
        for duration, ramp in ((1, 1), (60, 17), (61, 22), (120, 17), (365, 128), (365, 365), (2, 365)):
            with self.subTest(duration=duration, ramp=ramp):
                result = reference.compare_model_timecourse(self.example['id'], duration, ramp)
                days = result['time_course']['days']
                self.assertEqual(days, sorted(set(days)))
                self.assertTrue(all(type(day) is int for day in days))
                self.assertEqual((days[0], days[-1]), (0, duration))
                self.assertEqual(days, list(range(duration + 1)))
                if ramp <= duration:
                    self.assertIn(ramp, days)
                for trace in traces(result).values():
                    self.assertEqual(len(trace['values']), len(days))
                    self.assertEqual(trace['values'][0], trace['reference'])
                    if ramp <= duration:
                        plateau = trace['values'][days.index(ramp):]
                        self.assertEqual(plateau, [plateau[0]] * len(plateau))

    def test_unique_profiles_evaluated_once_even_for_an_unchanged_course(self):
        model = self.example
        baseline = {p['key']: self.controls[p['key']] for p in model['parameters']}
        for selected_target, expected_calls in ((baseline, 1), (None, 3)):
            with self.subTest(target=selected_target):
                reference._reference_outputs.cache_clear()
                with patch.object(reference, '_outputs', wraps=reference._outputs) as evaluate:
                    result = reference.compare_model_timecourse(model['id'], 50, 2, selected_target)
                profiles = [tuple(sorted(call.args[-1].items())) for call in evaluate.call_args_list]
                self.assertEqual(len(profiles), len(set(profiles)))
                self.assertEqual(len(profiles), expected_calls)
                if selected_target is not None:
                    self.assertEqual(result['summary']['changed_outputs'], 0)
                    self.assertTrue(all(all(v == s['reference'] for v in s['values']) for s in traces(result).values()))

    def test_invalid_days_and_incomplete_editor_targets_fail_before_source_execution(self):
        model = self.example
        defaults = {p['key']: p['default'] for p in model['parameters']}
        key = next(iter(defaults))
        with patch.object(reference, 'numerical_sections') as numerical:
            for invalid in (None, 0, -2, 366, 1.0, 3.5, True, False, '7', float('nan')):
                for d, r in ((invalid, 1), (1, invalid)):
                    with self.subTest(duration=d, ramp=r), self.assertRaises(ValueError):
                        reference.compare_model_timecourse(model['id'], d, r)
            for target in ({}, [], {**defaults, 'extra': 0}, {k: v for k, v in defaults.items() if k != key}):
                with self.subTest(target=target), self.assertRaises(ValueError):
                    reference.compare_model_timecourse(model['id'], 7, 2, parameters=target)
            for invalid in (True, '1', None, -1, 2, float('nan'), float('inf')):
                with self.subTest(value=invalid), self.assertRaises(ValueError):
                    reference.compare_model_timecourse(model['id'], 7, 2, {**defaults, key: invalid})
            for invalid in ('', 'reference.py', '../engine.py', None):
                with self.subTest(model=invalid), self.assertRaises(ValueError):
                    reference.compare_model_timecourse(invalid, 7, 2)
            numerical.assert_not_called()


if __name__ == '__main__':
    unittest.main()
