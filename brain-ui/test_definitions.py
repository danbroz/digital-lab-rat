# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Coverage and invariants for definitions shown by every runnable model."""
import unittest

from definitions import definition_fields, glossary, term_key
import engine


class DefinitionTests(unittest.TestCase):
    def test_all_controls_results_and_sections_have_explicit_definitions(self):
        seen = set()
        models = engine.catalog()
        self.assertEqual(len(models), 156)
        for model in models:
            with self.subTest(model=model['id']):
                self.assertTrue(model['available'])
                for parameter in model['parameters']:
                    seen.add(term_key(parameter['key']))
                    self.assertEqual(parameter['definition'], definition_fields(parameter['key'])['definition'])
                result = engine.run(model['id'], {p['key']: p['default'] for p in model['parameters']})
                for section in result['sections']:
                    seen.add(term_key(section['key']))
                    self.assertEqual(section['definition'], definition_fields(section['key'])['definition'])
                    for row in section['rows']:
                        seen.add(term_key(row['key']))
                        self.assertEqual(row['definition'], definition_fields(row['key'])['definition'])
        self.assertEqual(len(seen), len(glossary()))
        self.assertGreater(len(seen), 3370)
        self.assertEqual(seen, set(glossary()))

    def test_missing_definition_is_never_replaced_by_generic_text(self):
        with self.assertRaisesRegex(ValueError, 'Missing term definition'):
            definition_fields('not_a_real_model_term')

    def test_normalization_and_acronym_explanations(self):
        self.assertEqual(term_key('Genetic Liability'), 'genetic_liability')
        self.assertEqual(term_key('  HPA-feedback  '), 'hpa_feedback')
        for key, phrase in [('acc', 'anterior cingulate'), ('ssri_modulation', 'selective serotonin reuptake'),
                            ('serotonergic_dysregulation', 'serotonin')]:
            with self.subTest(key=key):
                self.assertIn(phrase, definition_fields(key)['definition'].lower())

    def test_reference_urls_and_definitions_are_readable_text(self):
        for key, entry in glossary().items():
            with self.subTest(key=key):
                self.assertNotIn('<script', entry['definition'].lower())
                self.assertGreater(len(entry['definition'].split()), 5)
                for url in entry.get('sources', []):
                    self.assertTrue(url.startswith('https://'))


if __name__ == '__main__':
    unittest.main()
