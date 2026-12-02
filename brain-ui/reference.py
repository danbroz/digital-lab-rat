# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Compare one editable input profile across the repository's numerical models."""
from functools import lru_cache

from engine import catalog, numerical_sections, validate_values
from reference_circuit import INPUT_KEYS, pulse_comparison


METHOD = (
    'The synthetic low-challenge reference sets listed capacities and everyday supports to '
    '0.50 and every other input to its model minimum of 0.00. These are experimental settings. '
    'Population norms for a neurotypical brain have not been established for these scales. '
    'Inputs with identical source keys move together across models as a scenario assumption. '
    'Their biological interpretations can differ by model. Each model runs its own equations '
    'independently. Delta is the scenario output minus the same model’s reference output.'
)

# An explicit list keeps a control such as ssri_support or withdrawal_treatment_support
# at its minimum even though its name includes "support". Values on these source
# scales are synthetic. Setting an input to zero can still yield nonzero outputs.
CAPACITIES = frozenset({
    'antioxidant_reserve', 'aversive_appraisal_reserve', 'cholinergic_reserve_support',
    'cognitive_control_support', 'cognitive_reserve', 'cognitive_reserve_support',
    'coping_resources', 'declarative_compensation_support', 'developmental_plasticity',
    'genetic_resilience', 'neuroplastic_compensation', 'suppression_capacity',
    'wake_drive_reserve',
})
EVERYDAY_SUPPORTS = frozenset({
    'affirming_support', 'behavioral_sleep_support', 'caregiving_stability',
    'educational_support', 'enriched_language_environment', 'environmental_structure_support',
    'family_stability_support', 'favorable_environment_buffer', 'gender_affirming_support',
    'home_environment_quality', 'interpersonal_safety_support', 'natural_reward_engagement',
    'predictability_support', 'prosocial_support', 'protective_environment',
    'psychosocial_context_quality', 'psychosocial_support', 'secure_context_support',
    'social_learning_enrichment', 'social_support', 'stable_caregiving_support',
    'structured_environment_support', 'supportive_environment', 'supportive_relational_context',
    'supportive_relationship_context',
})
CONTEXT_TERMS = frozenset({
    'activational_hormone_load', 'adolescent_hormonal_sensitivity', 'advanced_age',
    'atypical_sexual_differentiation_load', 'body_sex_characteristic_misalignment',
    'developmental_androgen_variation', 'genetic_neurodevelopmental_variation',
    'genetic_steroid_signaling_variation', 'innate_emotional_reactivity',
    'luteal_metabolic_demand', 'novelty_seeking_trait', 'ovarian_steroid_flux',
    'prenatal_hormone_signal_divergence', 'pubertal_hormonal_milieu_load', 'pubertal_transition',
    'sensation_seeking_trait', 'sex_drive_intensity',
})


def _setting(key):
    if key in CAPACITIES:
        return 0.5, 'An illustrative midpoint for an intrinsic capacity or reserve.'
    if key in EVERYDAY_SUPPORTS:
        return 0.5, 'An illustrative midpoint for an everyday environmental or social support.'
    if key in CONTEXT_TERMS:
        return 0.0, ('This experiment holds the source term at its minimum. This setting '
                     'describes its modeled influence, independent of any person’s age, '
                     'identity, traits or physiology.')
    return 0.0, 'The low-challenge experiment starts this normalized input at its minimum.'


def _models():
    return sorted((m for m in catalog() if m['available'] and not m.get('duplicate_of')),
                  key=lambda m: (m['category']['order'], m['name'].casefold(), m['id']))


def _identity(model):
    return {field: model[field] for field in ('id', 'name', 'category', 'source', 'source_sha256')}


def _counts(models, num_parameters):
    return {'models': len(models), 'parameters': num_parameters,
            'chapters': len({m['category']['id'] for m in models}),
            'uses': sum(len(m['parameters']) for m in models)}


def reference_catalog():
    models = _models()
    controls = {}
    for model in models:
        for p in model['parameters']:
            key = p['key']
            if key not in controls:
                reference, basis = _setting(key)
                controls[key] = {field: p[field] for field in (
                    'key', 'name', 'definition', 'definition_sources', 'min', 'max', 'step')}
                controls[key].update(reference=reference, reference_basis=basis, models=[], uses=[])
            controls[key]['models'].append(model['id'])
            controls[key]['uses'].append({'model': model['id'], 'default': p['default'], 'origin': p['origin'],
                                         'definition': p['source_definition']})
    for control in controls.values():
        if len(control['models']) > 1:
            control['shared_key_note'] = ('This setting is shared by exact input name. Each source model '
                                          'defines its meaning in the context of that model’s equations.')
    circuit_baseline = {key: controls[key]['reference'] for key in INPUT_KEYS}
    return {'method': METHOD, 'counts': _counts(models, len(controls)),
            'circuit': pulse_comparison(circuit_baseline, {}),
            'parameters': sorted(controls.values(), key=lambda p: (p['name'].casefold(), p['key'])),
            'models': [_identity(model) for model in models]}


def _outputs(model_id, class_name, source_sha256, inputs):
    sections = numerical_sections(model_id, class_name, source_sha256, inputs)
    return [section for section in sections if section['key'] != 'inputs']


@lru_cache(maxsize=192)
def _reference_outputs(model_id, class_name, source_sha256, profile):
    # Source digest and exact reference values version each immutable comparison.
    return _outputs(model_id, class_name, source_sha256, dict(profile))


def _compare(reference, current, detailed):
    # The legacy UI sorts each section by the current value. Pair rows by source
    # key, since changing even one input can reverse that order.
    by_section = {s['key']: {row['key']: row['value'] for row in s['rows']} for s in reference}
    total, changed, largest = 0, 0, 0.0
    sections = []
    for section in current:
        values = by_section[section['key']]
        rows = []
        for row in section['rows']:
            base = values[row['key']]
            delta = row['value'] - base
            total += 1
            changed += delta != 0
            largest = max(largest, abs(delta))
            if detailed:
                rows.append({**row, 'definition_sources': list(row['definition_sources']),
                             'reference': base, 'delta': delta})
        if detailed:
            sections.append({**section, 'definition_sources': list(section['definition_sources']), 'rows': rows})
    return {'total_outputs': total, 'changed_outputs': changed, 'max_abs_delta': largest}, sections


def compare_model_defaults(model_id):
    """Compare the library's starting values to the fixed reference in one source model."""
    return _compare_model_profiles(model_id, None)


def compare_model_timecourse(model_id, duration_days, ramp_days, parameters=None):
    """Evaluate a selected source model along a user-defined linear input schedule."""
    for days in (duration_days, ramp_days):
        if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 365:
            raise ValueError('Duration and ramp must each be a whole number of days between 1 and 365.')
    return _compare_model_profiles(model_id, parameters, duration_days, ramp_days)


def _compare_model_profiles(model_id, parameters, duration_days=None, ramp_days=None):
    # The original disorder library accepts file aliases as distinct IDs.
    model = next((m for m in catalog() if m['id'] == model_id and m['available']), None)
    if model is None:
        raise ValueError('Select an available disorder model from the library.')
    if parameters is not None:
        if not isinstance(parameters, dict) or set(parameters) != {p['key'] for p in model['parameters']}:
            raise ValueError('Editor inputs must match every input of the selected model.')
        validate_values(parameters)
    source = model['id'], model['class_name'], model['source_sha256']
    target, reference, inputs = {}, {}, []
    for parameter in model['parameters']:
        key = parameter['key']
        value, basis = _setting(key)
        setting = parameter['default'] if parameters is None else parameters[key]
        target[key] = setting
        reference[key] = value
        item = {field: parameter[field] for field in (
            'key', 'name', 'definition', 'definition_sources', 'source_definition', 'origin')}
        if duration_days is not None:
            item.update(target_value=setting, library_default_value=parameter['default'],
                        library_default_origin=parameter['origin'])
            if parameters is not None:
                item['origin'] = 'Editor input'
        inputs.append({**item, 'default_value': setting, 'reference': value,
                       'reference_basis': basis, 'delta': setting - value})
    baseline = _reference_outputs(*source, tuple(reference.items()))
    current = baseline if target == reference else _outputs(*source, target)
    summary, sections = _compare(baseline, current, detailed=True)
    basis = (
        'Its default profile uses the starting values recorded by the disorder library. A required input '
        'uses its source example when available and the library’s 0.50 starting value otherwise. '
        'Each input identifies its origin.'
    ) if parameters is None else 'The target uses the complete set of values supplied by the editor.'
    target_name = 'model default' if parameters is None else 'editor target'
    method = (f'Both profiles use the same selected model equations. {basis} '
              'The synthetic reference sets listed capacities and everyday supports to 0.50 and all other '
              f'inputs to 0.00. Change is the {target_name} minus the reference on each dimensionless '
              'input or output scale. These experimental values have no population calibration.')
    result = {
        'report_type': 'model-default-reference-v1', 'model': model['name'], 'model_id': model['id'],
        'source': model['source'], 'source_sha256': model['source_sha256'], 'category': model['category'],
        'description': model['description'], 'method': method,
        'summary': summary, 'inputs': inputs, 'sections': sections,
    }
    if duration_days is not None:
        result['method'] += (' The comparison table evaluates the full target, including when '
                             'the selected duration ends before the ramp reaches it.')
        kind = 'model_defaults' if parameters is None else 'editor_inputs'
        result['time_course'] = _time_course(source, reference, target, sections, duration_days, ramp_days, kind)
    return result


def _time_course(source, reference, target, sections, duration_days, ramp_days, target_kind):
    days = list(range(duration_days + 1))
    labels = tuple(reference)
    start = tuple(reference[k] for k in labels)
    end = tuple(target[k] for k in labels)
    rows = {(s['key'], row['key']): row for s in sections for row in s['rows']}
    series = {(section, key): {'section_key': section, 'key': key, 'reference': row['reference'], 'values': []}
              for (section, key), row in rows.items()}
    endpoints = {start: {k: r['reference'] for k, r in rows.items()},
                 end: {k: r['value'] for k, r in rows.items()}}
    previous_profile, sample = start, endpoints[start]
    for day in days:
        if day == 0:
            profile = start
        elif day >= ramp_days:
            profile = end
        else:
            fraction = day / ramp_days
            profile = tuple(a + fraction * (b - a) for a, b in zip(start, end))
        if profile != previous_profile:
            # A linear ramp is monotone in each input. Equivalent interior
            # vectors from floating-point rounding can only appear consecutively.
            sample = endpoints.get(profile)
            if sample is None:
                output = _outputs(*source, dict(zip(labels, profile)))
                sample = {(s['key'], r['key']): r['value'] for s in output for r in s['rows']}
                if sample.keys() != series.keys():
                    raise ValueError('The model returned different output keys along the input schedule.')
            previous_profile = profile
        for key, trace in series.items():
            trace['values'].append(sample[key])
    return {'duration_days': duration_days, 'ramp_days': ramp_days, 'target': target_kind,
            'method': ('Inputs start at their synthetic reference on day 0 and move linearly to the '
                       'selected target on the specified ramp day. They hold at the target thereafter. '
                       'Each distinct sampled profile is evaluated independently using the original model '
                       'equations, and each reference output stays fixed. Days describe the chosen input '
                       'schedule. Predicting a clinical trajectory would require longitudinal calibration.'),
            'days': days, 'series': list(series.values())}


def study_projection(sections, study):
    """Illustrative mean of two fixed model profiles at observed event proportions."""
    rule = study.get('event_weight')
    if rule is None:
        return None
    if rule not in ('remaining', 'affected'):
        raise ValueError('Unknown study weighting rule.')
    weights = [p['value'] / 100 for p in study['points']]
    explanation = 'The reported event proportion weights the disorder-default profile.'
    if rule == 'remaining':
        weights = [1 - w for w in weights]
        explanation = 'One minus the reported event proportion weights the disorder-default profile.'
    series = []
    for section in sections:
        for row in section['rows']:
            base, target = row['reference'], row['value']
            values = [target if w == 1 else base + w * (target - base) for w in weights]
            series.append({'section_key': section['key'], 'key': row['key'],
                           'reference': base, 'values': values})
    return {'method': f'{explanation} The complementary weight applies to the fixed neurotypical reference. '
                      'The weights follow the study’s event definition and time window. A cumulative event '
                      'can include people whose condition later changed. '
                      'This two-profile illustration assumes those model scores for the two groups. '
                      'The paper measured the cohort outcome. The model scores are illustrative.',
            'weights': weights, 'series': series}


def run_reference(parameters, model_id=None, *, capture_report=False):
    """Apply sparse overrides and optionally return every result for one model."""
    if not isinstance(parameters, dict):
        raise ValueError('Provide a dictionary of numeric reference-brain inputs.')
    models = _models()
    if model_id is not None and (not isinstance(model_id, str) or model_id not in {m['id'] for m in models}):
        raise ValueError('Select a source model from the reference-brain library.')
    keys = {p['key'] for m in models for p in m['parameters']}
    if parameters.keys() - keys:
        raise ValueError('The scenario contains an unknown source input.')
    validate_values(parameters)
    reference = {key: _setting(key)[0] for key in keys}
    overrides = {key: value for key, value in parameters.items() if value != reference[key]}
    summaries, detail, selected_metadata = [], None, None
    for model in models:
        source = model['id'], model['class_name'], model['source_sha256']
        profile = {p['key']: reference[p['key']] for p in model['parameters']}
        baseline = _reference_outputs(*source, tuple(profile.items()))
        current = baseline
        if not overrides.keys().isdisjoint(profile):
            scenario = {key: overrides.get(key, value) for key, value in profile.items()}
            current = _outputs(*source, scenario)
        selected = model['id'] == model_id
        summary, sections = _compare(baseline, current, selected)
        identity = _identity(model)
        summaries.append({**identity, **summary})
        if selected:
            detail = {**identity, 'sections': sections}
            if capture_report:
                selected_metadata = {key: model[key] for key in ('id', 'description', 'parameters')}
    counts = _counts(models, len(keys))
    counts.update(outputs=sum(m['total_outputs'] for m in summaries),
                  changed_outputs=sum(m['changed_outputs'] for m in summaries),
                  changed_models=sum(m['changed_outputs'] > 0 for m in summaries))
    result = {'method': METHOD, 'counts': counts, 'changed_inputs': len(overrides),
              'circuit': pulse_comparison(reference, overrides),
              'models': summaries, 'detail': detail}
    if capture_report:
        # Capture the exact in-memory model/profile used in both comparisons.
        result['_report_context'] = {'reference_parameters': dict(sorted(reference.items())),
                                     'scenario_overrides': dict(parameters),
                                     'selected_model_metadata': selected_metadata}
    return result
