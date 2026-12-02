# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Illustrative cortical pulse experiment for the shared reference profile.

A reduced two-population rate model in the tradition of Wilson and Cowan
(1972, doi:10.1016/S0006-3495(72)86068-5). Coefficients and input mappings
are chosen for this experiment. They have no clinical or subject-level fit.
"""
from math import exp


INPUT_KEYS = ('chronic_stress_load', 'neuronal_hyperexcitability_load', 'glutamate_gaba_disruption')
PULSE_MS = (75, 125)
DURATION_MS = 300
SAMPLE_MS = 5


def _trajectory(inputs, step_ms=0.5):
    """Integrate simultaneous excitatory/inhibitory rates by forward Euler."""
    recurrent_excitation = 3.4 + 0.65 * inputs['neuronal_hyperexcitability_load']
    inhibitory_feedback = 2.8 - 0.8 * inputs['glutamate_gaba_disruption']
    pulse_strength = 1.6 + 0.7 * inputs['chronic_stress_load']
    excitation = inhibition = 0.2
    excitatory, inhibitory = [], []
    sample_interval = round(SAMPLE_MS / step_ms)
    # Equilibrate each scenario under its own tonic drive before the stimulus.
    for step in range(-round(400 / step_ms), round(DURATION_MS / step_ms) + 1):
        time_ms = step * step_ms
        if step >= 0 and step % sample_interval == 0:
            excitatory.append(round(excitation, 6))
            inhibitory.append(round(inhibition, 6))
        external = pulse_strength if PULSE_MS[0] <= time_ms < PULSE_MS[1] else 0.0
        drive_e = -1.65 + recurrent_excitation * excitation - inhibitory_feedback * inhibition + external
        drive_i = -1.8 + 4.2 * excitation - 0.8 * inhibition
        target_e = 1.0 / (1.0 + exp(-drive_e))
        target_i = 1.0 / (1.0 + exp(-drive_i))
        excitation += step_ms / 12.0 * (target_e - excitation)
        inhibition += step_ms / 21.0 * (target_i - inhibition)
    return {'excitatory': excitatory, 'inhibitory': inhibitory}


def pulse_comparison(baseline, overrides):
    """Extract the circuit's three named controls from the full validated profile."""
    reference_inputs = {key: baseline[key] for key in INPUT_KEYS}
    inputs = {key: overrides.get(key, reference_inputs[key]) for key in INPUT_KEYS}
    reference = _trajectory(reference_inputs)
    scenario = reference if inputs == reference_inputs else _trajectory(inputs)
    return {'time_ms': list(range(0, DURATION_MS + 1, SAMPLE_MS)), 'pulse_ms': PULSE_MS,
            'reference': reference, 'scenario': scenario, 'inputs': inputs,
            'reference_inputs': reference_inputs}
