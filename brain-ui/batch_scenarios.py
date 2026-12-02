# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate independent and combined user-defined input changes in a disorder model."""
from functools import lru_cache
from math import fsum

from engine import numerical_sections
from reference import compare_model_defaults


def model_scenarios(model, compounds, effects, days, ramp_days, step_days, combine):
    """Sample the source equations from disorder defaults with a fixed reference profile."""
    if any(type(n) is not int or not 1 <= n <= 365 for n in (days, ramp_days)):
        raise ValueError('Duration and ramp must each be a whole number of days between 1 and 365.')
    if type(step_days) is not int or step_days < 1:
        raise ValueError('The sampling interval must be a positive whole number of days.')
    if not compounds or len(set(compounds)) != len(compounds):
        raise ValueError('Select one or more distinct compounds for each model.')
    if effects.keys() - set(compounds):
        raise ValueError('An input change names a compound outside the selected batch.')

    defaults = {p['key']: p['default'] for p in model['parameters']}
    input_keys = tuple(defaults)
    positions = {key: i for i, key in enumerate(input_keys)}
    base_profile = tuple(defaults.values())
    arms = [(compound, effects.get(compound, {})) for compound in compounds]
    for compound, changes in arms:
        for key, delta in changes.items():
            if key not in positions:
                raise ValueError(f'{model["name"]} has no input named {key}.')
            if type(delta) not in (float, int) or not -1 <= delta <= 1:
                raise ValueError(f'The signed change for {compound} and {key} must be between −1 and 1.')
    if combine:
        affected = sorted({key for _, changes in arms for key in changes})
        total = {key: fsum(changes.get(key, 0) for _, changes in arms) for key in affected}
        arms.append((None, total))

    original = compare_model_defaults(model['id'])
    if original['source_sha256'] != model['source_sha256']:
        raise ValueError('The model source changed during execution. Run it again.')
    outputs = [{'section_key': section['key'], 'key': row['key'], 'name': row['name'],
                'reference': row['reference'], 'baseline': row['value'], 'values': {}}
               for section in original['sections'] for row in section['rows']]
    row_keys = [(row['section_key'], row['key']) for row in outputs]
    base_scores = tuple(row['baseline'] for row in outputs)
    source = model['id'], model['class_name'], model['source_sha256']

    @lru_cache(maxsize=512)
    def scores(profile):
        if profile == base_profile:
            return base_scores
        sections = numerical_sections(*source, dict(zip(input_keys, profile, strict=True)))
        result = {(s['key'], r['key']): r['value'] for s in sections if s['key'] != 'inputs'
                  for r in s['rows']}
        if result.keys() != set(row_keys):
            raise ValueError('The model returned different output keys along the input schedule.')
        return tuple(result[key] for key in row_keys)

    sample_days = list(range(0, days, step_days)) + [days]
    clipped = []
    for compound, changes in arms:
        traces = [[] for _ in outputs]
        intervals = {}
        for day in sample_days:
            fraction = min(day / ramp_days, 1.0)
            profile = list(base_profile)
            for key, delta in changes.items():
                raw = fsum((defaults[key], fraction * delta))
                value = max(0.0, min(1.0, raw))
                profile[positions[key]] = value
                if raw != value:
                    if key not in intervals:
                        intervals[key] = {'arm': 'combined' if compound is None else 'individual',
                                          'compound': compound, 'input': key, 'bound': value, 'first_day': day}
                    intervals[key]['last_day'] = day
            for trace, value in zip(traces, scores(tuple(profile)), strict=True):
                trace.append(value)
        for row, trace in zip(outputs, traces, strict=True):
            if compound is None:
                row['combined'] = trace
            else:
                row['values'][compound] = trace
        clipped.extend(intervals.values())

    method = ('Day 0 uses the disorder defaults. Each user-specified input change increases in magnitude '
              'linearly until the ramp day, then holds steady. An unassigned compound has zero input change. '
              'The original model evaluates each sampled profile beside the fixed neurotypical reference. '
              'These dimensionless input changes are user assumptions independent of binding and occupancy evidence.')
    if combine:
        method += (' The combined scenario sums the assigned changes for each input before applying its '
                   '0–1 bounds. The model then calculates all outputs from those inputs.')
    return {'duration_days': days, 'ramp_days': ramp_days, 'step_days': step_days,
            'days': sample_days, 'method': method, 'outputs': outputs, 'clipped': clipped}
