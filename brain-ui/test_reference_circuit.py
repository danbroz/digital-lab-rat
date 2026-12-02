# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Numerical and integration checks for the reference cortical pulse."""
import itertools
import unittest

from reference import reference_catalog, run_reference
from reference_circuit import INPUT_KEYS, _trajectory


class ReferenceCircuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = reference_catalog()
        cls.baseline = cls.catalog['circuit']

    def test_reference_pulse_and_recovery(self):
        circuit = self.baseline
        self.assertEqual(circuit['reference'], circuit['scenario'])
        self.assertEqual(circuit['time_ms'], list(range(0, 301, 5)))
        self.assertEqual(len(circuit['time_ms']), len(circuit['reference']['excitatory']))
        times = circuit['time_ms']
        for response in circuit['reference'].values():
            peak = times[response.index(max(response))]
            self.assertGreater(peak, circuit['pulse_ms'][0])
            self.assertLess(peak, circuit['pulse_ms'][1] + 30)
            self.assertGreater(max(response) - response[0], 0.25)
            self.assertAlmostEqual(response[0], response[-1], delta=0.001)
        self.assertEqual(run_reference({})['circuit'], circuit)

    def test_only_linked_inputs_change_pulse(self):
        params = {p['key']: p for p in self.catalog['parameters']}
        for key in INPUT_KEYS:
            with self.subTest(key=key):
                self.assertEqual(self.baseline['reference_inputs'][key], params[key]['reference'])
                comparison = run_reference({key: 1})['circuit']
                self.assertEqual(comparison['reference'], self.baseline['reference'])
                self.assertNotEqual(comparison['scenario'], self.baseline['reference'])
        edited = run_reference({'trauma_exposure': 1})
        self.assertGreater(edited['counts']['changed_outputs'], 0)
        self.assertEqual(edited['circuit'], self.baseline)

    def test_bounds_and_step_size_at_all_input_corners(self):
        for settings in itertools.product((0, 1), repeat=len(INPUT_KEYS)):
            inputs = dict(zip(INPUT_KEYS, settings))
            normal = _trajectory(inputs)
            finer = _trajectory(inputs, step_ms=0.25)
            for population, values in normal.items():
                with self.subTest(settings=settings, population=population):
                    self.assertTrue(all(0 <= value <= 1 for value in values))
                    largest = max(abs(a - b) for a, b in zip(values, finer[population], strict=True))
                    self.assertLess(largest, 0.01)
