# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Verify model/chapter identity and title-only display normalization."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chapters


def needs_manuscripts(test):
    # These content assertions apply only when the optional original corpus is installed.
    complete = all((chapters.CHAPTER_DIR / name).is_file() for name in set(chapters.CHAPTER_FILES.values()))
    return unittest.skipUnless(complete, 'optional original chapter manuscripts required')(test)


class ChapterLibraryTests(unittest.TestCase):
    @needs_manuscripts
    def test_every_model_has_a_readable_chapter_and_bibliography(self):
        report = chapters.mapping_report()
        self.assertEqual(report['unmatched_models'], [])
        self.assertEqual(report['stale_mappings'], [])
        self.assertEqual(report['missing_chapter_files'], [])
        for source in chapters.MODEL_DIR.glob('*.py'):
            with self.subTest(model=source.name):
                chapter = chapters.get_chapter(source.name)
                self.assertTrue(chapter['matched'])
                self.assertGreater(len(chapter['references']), 0)
                original = Path(chapter['source_file']).read_text(encoding='utf-8')
                self.assertEqual(chapter['content'], chapters.normalize_chapter_text(original))
                self.assertNotRegex(chapter['title'], r'^Chapter\b')
                self.assertTrue(all(not heading['title'].startswith('Chapter')
                                    for heading in chapter['headings']))
                self.assertEqual(chapter['references'], chapters._references(original)[0])
                self.assertEqual(chapter['source_links'], chapters._source_links(chapters._references(original)[0]))

    def test_labels_are_removed_without_changing_prose_or_citation_titles(self):
        original = (
            '# Chapter 154: Global Developmental Delay\n'
            '## **Chapter X: Biological Basis**\n'
            '# Chapter: Related Evidence\n'
            '# Chapter 6 — Autism Spectrum Disorder\n'
            '### Chapter 9\n'
            '## 3.5. Research Findings\n'
            'This chapter discusses development and Chapter 6 of a cited book.\n'
            '## References\n'
            '1. Author (2014). Chapter 62. Gambling Disorder. https://example.org/62\n'
        )
        expected = (
            '# Global Developmental Delay\n'
            '## **Biological Basis**\n'
            '# Related Evidence\n'
            '# Autism Spectrum Disorder\n'
            '## 3.5. Research Findings\n'
            'This chapter discusses development and Chapter 6 of a cited book.\n'
            '## References\n'
            '1. Author (2014). Chapter 62. Gambling Disorder. https://example.org/62\n'
        )
        self.assertEqual(chapters.normalize_chapter_text(original), expected)
        self.assertEqual(chapters.normalize_chapter_text(expected), expected)

    @needs_manuscripts
    def test_cleaned_titles_are_in_both_full_and_body_content(self):
        for model in ('Autism-Spectrum-Disorder.py', 'Agoraphobia.py',
                      'GlobalDevelopmentalDelayModel.py', 'alcohol_intoxication_siibra_model.py'):
            with self.subTest(model=model):
                chapter = chapters.get_chapter(model)
                self.assertNotRegex(chapter['content'], r'(?m)^#{1,6}\s+(?:\*\*)?Chapter\b')
                self.assertNotRegex(chapter['body_content'], r'(?m)^#{1,6}\s+(?:\*\*)?Chapter\b')
                self.assertIn(chapter['title'], chapter['content'])

    @needs_manuscripts
    def test_generic_compulsive_model_keeps_its_own_source_chapter(self):
        generic = chapters.get_chapter('Compulsive-and-Related-Disorder.py')
        ocd = chapters.get_chapter('obsessive_compulsive_disorder_model.py')
        self.assertEqual(generic['chapter_number'], 47)
        self.assertEqual(ocd['chapter_number'], 42)
        self.assertNotEqual(generic['source_file'], ocd['source_file'])
        self.assertIn('generic Compulsive and Related Disorder', (chapters.MODEL_DIR / 'Compulsive-and-Related-Disorder.py').read_text())

    @needs_manuscripts
    def test_short_etiology_aliases_are_explicit(self):
        expected = {
            'alzheimers_disease_neurocognitive_disorder_model.py': 123,
            'LewyBodyDiseaseModel.py': 125,
            'traumatic_brain_injury_neurocognitive_disorder_model.py': 127,
            'prion_disease_neurocognitive_disorder_model.py': 130,
            'parkinsons_disease_neurocognitive_disorder_siibra_model.py': 131,
            'multiple_etiologies_neurocognitive_disorder_siibra_scaffold.py': 134,
            'persistent_tic_disorder_model.py': 12,
        }
        for model, chapter_number in expected.items():
            with self.subTest(model=model):
                self.assertEqual(chapters.get_chapter(model)['chapter_number'], chapter_number)

    def test_duplicate_source_files_are_visible_in_coverage(self):
        report = chapters.mapping_report()
        self.assertEqual(report['duplicate_chapter_mappings'], {
            '044_hoarding_disorder.md': ['HoardingDisorderModel.py', 'HoardingDisorderModel.py.py'],
        })

    def test_unknown_and_missing_source_do_not_fuzzy_match(self):
        self.assertFalse(chapters.get_chapter('obsessive_compulsive_what.py')['matched'])
        self.assertFalse(chapters.get_chapter('../Comp-Neuro-code/Agoraphobia.py')['matched'])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(chapters, 'CHAPTER_DIR', Path(directory)):
                result = chapters.get_chapter('Agoraphobia.py')
        self.assertFalse(result['matched'])
        self.assertIn('mapped chapter could not be read', result['reason'])

    @needs_manuscripts
    def test_final_bibliography_excludes_draft_placeholder(self):
        chapter = chapters.get_chapter('major_or_mild_neurocognitive_disorder_due_to_hiv_infection_model.py')
        self.assertEqual(chapter['reference_sections'], 2)
        self.assertTrue(any('McArthur' in reference for reference in chapter['references']))
        self.assertFalse(any('automatically generated' in reference for reference in chapter['references']))
        self.assertIn('automatically generated', chapter['content'])


if __name__ == '__main__':
    unittest.main()
