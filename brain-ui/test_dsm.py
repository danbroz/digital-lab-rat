# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""DSM chapter ordering, complete library coverage, and ambiguous-placement checks."""
import copy
import json
import unittest

import dsm
import engine


class DsmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = engine.catalog()
        cls.by_id = {model['id']: model for model in cls.models}
        cls.taxonomy = json.loads(dsm.DATA_PATH.read_text(encoding='utf-8'))

    def test_complete_library_has_explicit_categories(self):
        self.assertEqual(len(self.models), 156)
        dsm.validate_model_coverage(self.by_id)
        self.assertEqual(set(self.by_id), set(self.taxonomy['models']))
        chapters = {category['id']: category for category in dsm.categories()}
        for model in self.models:
            with self.subTest(model=model['id']):
                self.assertEqual(model['category'], chapters[model['category']['id']])
                self.assertEqual(model['category'], dsm.category_for_model(model['id']))
        self.assertEqual(len({model['category']['id'] for model in self.models}), 19)
        self.assertTrue(all(model['category']['order'] <= 19 for model in self.models))

    def test_chapter_order_matches_dsm_section_ii(self):
        categories = dsm.categories()
        self.assertEqual([category['order'] for category in categories], list(range(1, 23)))
        self.assertEqual([category['name'] for category in categories[:19]], [
            'Neurodevelopmental Disorders',
            'Schizophrenia Spectrum and Other Psychotic Disorders',
            'Bipolar and Related Disorders', 'Depressive Disorders', 'Anxiety Disorders',
            'Obsessive-Compulsive and Related Disorders',
            'Trauma- and Stressor-Related Disorders', 'Dissociative Disorders',
            'Somatic Symptom and Related Disorders', 'Feeding and Eating Disorders',
            'Elimination Disorders', 'Sleep-Wake Disorders', 'Sexual Dysfunctions',
            'Gender Dysphoria', 'Disruptive, Impulse-Control, and Conduct Disorders',
            'Substance-Related and Addictive Disorders', 'Neurocognitive Disorders',
            'Personality Disorders', 'Paraphilic Disorders',
        ])

    def test_representative_and_dual_listed_placements(self):
        placements = {
            'Autism-Spectrum-Disorder.py': 'neurodevelopmental',
            'Catatonic-Disorder-Due-to-Another-Medical-Condition.py': 'psychotic',
            'Bipolar-and-Related-Disorder-Due-to-Another-Medical-Condition.py': 'bipolar',
            'depressive_disorder_due_to_another_medical_condition_model.py': 'depressive',
            'Compulsive-and-Related-Disorder.py': 'obsessive_compulsive',
            'prolonged_grief_disorder_model.py': 'trauma_stressor',
            'functional_neurological_symptom_disorder_siibra_model.py': 'somatic',
            'Circadian-Rhythm-Sleep-Wake-Disorder.py': 'sleep_wake',
            'Cannabis-Intoxication.py': 'substance_addictive',
            'LewyBodyDiseaseModel.py': 'neurocognitive',
            'Antisocial-Personality-Disorder.py': 'personality',
            'schizotypal_personality_disorder_siibra_scaffold.py': 'personality',
            'SexualMasochismDisorderModel.py': 'paraphilic',
        }
        for filename, category_id in placements.items():
            with self.subTest(model=filename):
                self.assertEqual(self.by_id[filename]['category']['id'], category_id)
        antisocial = dsm.classification_for_model('Antisocial-Personality-Disorder.py')
        schizotypal = dsm.classification_for_model('schizotypal_personality_disorder_siibra_scaffold.py')
        self.assertEqual(antisocial['cross_reference_categories'], ['disruptive_impulse_conduct'])
        self.assertEqual(schizotypal['cross_reference_categories'], ['psychotic'])

    def test_generic_scaffolds_remain_distinct_from_named_diagnoses(self):
        generic = dsm.classification_for_model('Compulsive-and-Related-Disorder.py')
        self.assertEqual(generic['mapping_status'], 'chapter_scaffold')
        self.assertEqual(generic['dsm_labels'], ['Obsessive-Compulsive and Related Disorders'])
        self.assertIn('not a DSM diagnosis', generic['notes'])
        umbrella = dsm.classification_for_model('major_neurocognitive_disorder_siibra_scaffold.py')
        self.assertEqual(umbrella['mapping_status'], 'umbrella')
        self.assertNotEqual(generic['mapping_status'], 'exact')

    def test_legacy_duplicate_keeps_identity_and_category(self):
        canonical = self.by_id['HoardingDisorderModel.py']
        legacy = self.by_id['HoardingDisorderModel.py.py']
        self.assertEqual(legacy['duplicate_of'], canonical['id'])
        self.assertEqual(legacy['category'], canonical['category'])
        self.assertEqual(legacy['source_sha256'], canonical['source_sha256'])
        self.assertEqual(dsm.classification_for_model(legacy['id'])['duplicate_of'], canonical['id'])
        self.assertEqual(len([model for model in self.models if not model.get('duplicate_of')]), 155)

    def test_category_metadata_survives_simulation_and_cannot_mutate_catalog(self):
        filename = 'Bipolar-II-Disorder.py'
        entry = self.by_id[filename]
        parameters = {parameter['key']: parameter['default'] for parameter in entry['parameters']}
        result = engine.run(filename, parameters)
        self.assertEqual(result['category'], entry['category'])
        returned = dsm.category_for_model(filename)
        returned['name'] = 'Changed outside the taxonomy'
        self.assertEqual(dsm.category_for_model(filename)['name'], 'Bipolar and Related Disorders')
        result['category']['name'] = 'Changed outside the catalog'
        fresh = next(model for model in engine.catalog() if model['id'] == filename)
        self.assertEqual(fresh['category']['name'], 'Bipolar and Related Disorders')

    def test_unknown_or_stale_models_are_rejected_before_packaging(self):
        with self.assertRaisesRegex(ValueError, 'No reviewed DSM chapter mapping'):
            dsm.category_for_model('new_unreviewed_model.py')
        with self.assertRaisesRegex(ValueError, 'missing='):
            dsm.validate_model_coverage([*self.by_id, 'new_unreviewed_model.py'])
        with self.assertRaisesRegex(ValueError, 'stale='):
            dsm.validate_model_coverage([name for name in self.by_id if name != 'HoardingDisorderModel.py.py'])

    def test_invalid_taxonomy_and_alias_drift_are_rejected(self):
        duplicate_order = copy.deepcopy(self.taxonomy)
        duplicate_order['categories'][1]['order'] = duplicate_order['categories'][0]['order']
        unknown_category = copy.deepcopy(self.taxonomy)
        unknown_category['models']['Bipolar-II-Disorder.py']['category_id'] = 'missing_category'
        wrong_alias = copy.deepcopy(self.taxonomy)
        wrong_alias['models']['HoardingDisorderModel.py.py']['category_id'] = 'anxiety'
        for invalid in (duplicate_order, unknown_category, wrong_alias):
            with self.assertRaises(ValueError):
                dsm.validate_taxonomy(invalid)


if __name__ == '__main__':
    unittest.main(verbosity=2)
