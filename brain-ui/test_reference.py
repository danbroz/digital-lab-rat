# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""The combined experiment must retain every source input and its original equations."""
import json
import unittest

from definitions import GLOSSARY_PATH, term_key
import engine
import reference
import server


def output_values(sections):
    return {(s['key'], row['key']): row['value']
            for s in sections if s['key'] != 'inputs' for row in s['rows']}


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = reference.reference_catalog()
        cls.controls = {p['key']: p for p in cls.library['parameters']}
        cls.models = [m for m in engine.catalog() if m['available'] and not m.get('duplicate_of')]

    def test_exact_signature_union_defaults_and_source_provenance(self):
        exposed = {(key, use['model']): use for key, p in self.controls.items() for use in p['uses']}
        bindings = set()
        for model in self.models:
            source = (engine.MODEL_DIR / model['id']).read_text()
            tree, _ = engine._parse_source(source, model['id'])
            cls = engine._simulation_class(tree)
            method = next(f for f in cls.body if getattr(f, 'name', '') == 'simulate')
            for arg in method.args.args[1:] + method.args.kwonlyargs:
                bindings.add((arg.arg, model['id']))
            for p in model['parameters']:
                actual = exposed[p['key'], model['id']]
                self.assertEqual((actual['default'], actual['origin']), (p['default'], p['origin']))
                self.assertTrue(actual['definition'])
                self.assertEqual(actual['definition'], p['source_definition'])
                self.assertIn(model['id'], self.controls[p['key']]['models'])
        self.assertEqual(set(exposed), bindings)
        counts = self.library['counts']
        self.assertEqual((counts['models'], counts['parameters'], counts['uses'], counts['chapters']),
                         (155, 872, 1097, 19))
        self.assertEqual(set(self.controls), {key for key, model in bindings})
        self.assertTrue(reference.CAPACITIES.isdisjoint(reference.EVERYDAY_SUPPORTS))
        self.assertTrue((reference.CAPACITIES | reference.EVERYDAY_SUPPORTS | reference.CONTEXT_TERMS)
                        <= self.controls.keys())
        examples = {u['model']: u['definition'] for u in self.controls['genetic_vulnerability']['uses']}
        self.assertIn('nicotinic', examples['tobacco_use_disorder_model.py'])
        self.assertIn('iron', examples['restless_legs_syndrome_siibra_model.py'].lower())

    def test_default_preserves_raw_model_results_and_zero_deltas(self):
        for key in ('cognitive_reserve', 'social_support'):
            self.assertEqual(self.controls[key]['reference'], 0.5)
        for key in ('trauma_exposure', 'ssri_support', 'pubertal_transition'):
            self.assertEqual(self.controls[key]['reference'], 0.0)
        model_id = 'tobacco_use_disorder_model.py'
        baseline = reference.run_reference({'cognitive_reserve': 0.5}, model_id)
        self.assertEqual(baseline['changed_inputs'], 0)
        self.assertEqual(baseline['counts']['outputs'], 3812)
        self.assertEqual(baseline['counts']['changed_models'], 0)
        self.assertEqual(baseline['counts']['changed_outputs'], 0)
        rows = {(s['key'], r['key']): r for s in baseline['detail']['sections'] for r in s['rows']}
        self.assertTrue(all(r['delta'] == 0 and r['value'] == r['reference'] for r in rows.values()))
        self.assertTrue(any(key == 'pfc_control' and r['reference'] > 0 for (_, key), r in rows.items()))

    def test_original_glossary_text_and_sources_survive_the_reference_api(self):
        client = server.app.test_client()
        library = client.get('/api/reference').json
        original_models = client.get('/api/models').json['models']
        original_inputs = {p['key']: p for m in original_models for p in m['parameters']}
        terms = json.loads(GLOSSARY_PATH.read_text(encoding='utf-8'))['terms']

        def check_glossary(item):
            entry = terms[term_key(item['key'])]
            self.assertEqual(item['definition'], entry['definition'], item['key'])
            self.assertEqual(item['definition_sources'], entry.get('sources', []), item['key'])

        for control in library['parameters']:
            original = original_inputs[control['key']]
            check_glossary(control)
            self.assertEqual(control['definition'], original['definition'])
            self.assertEqual(control['definition_sources'], original['definition_sources'])
            self.assertEqual(bool(control.get('shared_key_note')), len(control['uses']) > 1)

        row_count = 0
        headers = {'X-Run-Token': library['token']}
        for model in library['models']:
            response = client.post('/api/reference/run', json={'parameters': {}, 'model': model['id']},
                                   headers=headers)
            self.assertEqual(response.status_code, 200, model['id'])
            for section in response.json['detail']['sections']:
                check_glossary(section)
                for row in section['rows']:
                    check_glossary(row)
                    row_count += 1
        self.assertEqual(row_count, 3812)

    def test_every_model_compares_its_own_output_keys_at_both_profiles(self):
        # Different values across names also expose accidental aliases or swapped arguments.
        overrides = {key: (i % 9 + 1) / 10 for i, key in enumerate(sorted(self.controls))}
        response = reference.run_reference(overrides)
        summaries = {m['id']: m for m in response['models']}
        self.assertIsNone(response['detail'])
        for model in self.models:
            with self.subTest(model=model['id']):
                reference_params = {p['key']: self.controls[p['key']]['reference'] for p in model['parameters']}
                scenario_params = {key: overrides[key] for key in reference_params}
                def values(params):
                    return output_values(engine.run(model['id'], params)['sections'])
                baseline, current = values(reference_params), values(scenario_params)
                self.assertEqual(current.keys(), baseline.keys())
                changes = [abs(current[k] - baseline[k]) for k in current]
                summary = summaries[model['id']]
                self.assertEqual(summary['total_outputs'], len(current))
                self.assertEqual(summary['changed_outputs'], sum(d != 0 for d in changes))
                self.assertEqual(summary['max_abs_delta'], max(changes))

    def test_shared_parameter_fans_out_and_details_keep_signed_deltas(self):
        key, selected = 'genetic_vulnerability', 'restless_legs_syndrome_siibra_model.py'
        result = reference.run_reference({key: 0.85}, selected)
        affected = {m['id'] for m in result['models'] if m['changed_outputs']}
        self.assertGreater(len(affected), 1)
        self.assertLessEqual(affected, set(self.controls[key]['models']))
        entry = next(m for m in self.models if m['id'] == selected)
        profile = {p['key']: self.controls[p['key']]['reference'] for p in entry['parameters']}
        expected = output_values(engine.run(selected, {**profile, key: 0.85})['sections'])
        base = output_values(engine.run(selected, profile)['sections'])
        rows = {(s['key'], r['key']): r for s in result['detail']['sections'] for r in s['rows']}
        self.assertEqual(rows.keys(), expected.keys())
        for k, row in rows.items():
            self.assertEqual((row['value'], row['reference'], row['delta']),
                             (expected[k], base[k], expected[k] - base[k]))
        self.assertGreater(max(r['delta'] for r in rows.values()), 0)
        self.assertEqual(reference.run_reference({})['counts']['changed_outputs'], 0)

    def test_http_all_controls_fit_and_invalid_requests_fail(self):
        client = server.app.test_client()
        headers = {'X-Run-Token': client.get('/api/reference').json['token']}
        path = '/api/reference/run'
        data = {'parameters': dict.fromkeys(self.controls, 0.12345678901234567)}
        self.assertGreater(len(json.dumps(data)), 32768)
        full = client.post(path, json=data, headers=headers)
        self.assertEqual(full.status_code, 200)
        self.assertEqual(full.json['changed_inputs'], len(self.controls))
        for value in (True, None, '0.25', -0.1, 1.1, float('nan'), float('inf'), 10**300):
            with self.subTest(value=value):
                response = client.post(path, json={'parameters': {'social_support': value}}, headers=headers)
                self.assertEqual(response.status_code, 400)
        for payload in ([], {}, {'parameters': []}, {'parameters': {'unknown': 0.3}},
                        {'parameters': {}, 'model': []}, {'parameters': {}, 'model': '../engine.py'}):
            self.assertEqual(client.post(path, json=payload, headers=headers).status_code, 400)
        self.assertEqual(client.post(path, json=data).status_code, 403)
        self.assertEqual(client.post(path, json=data, headers={**headers, 'Origin': 'https://example.org'}).status_code, 403)
        self.assertEqual(client.post(path, data='{}', content_type='text/plain', headers=headers).status_code, 415)
        self.assertEqual(client.post(path, data=b' ' * (128 * 1024 + 1), content_type='application/json',
                                     headers=headers).status_code, 400)


if __name__ == '__main__':
    unittest.main()
