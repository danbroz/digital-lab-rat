# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Specific Learning Disorder: source-grounded mechanistic research scaffold.

Reading, written-expression and mathematics liabilities feed distinct phonological, orthographic, number-processing and sequence-automaticity pathways, with shared working-memory demands and protective educational support. The simulator does not identify a diagnostic learning disorder or infer inadequate instruction.

All coefficients and protective-effect magnitudes are explicit assumptions.
No patient fitting, diagnosis, treatment recommendation, probability, or
biomarker measurement is performed. Atlas reference evidence is optional and
does not calibrate equations. Run normally for offline use; --atlas opts into
siibra downloads and tolerates missing regions/features.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import importlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import pandas as pd

# Exploratory source-linked gene/pathway panel, never a diagnostic gene test.
DEFAULT_GENE_PANEL = ['KIAA0319', 'DCDC2', 'DNAAF4', 'ROBO1']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 8,
 'chapter_file': '008_specific_learning_disorder.md',
 'chapter_path': 'chapters/008_specific_learning_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['SLD requires educational and clinical assessment; this model does not evaluate persistent '
                 'difficulties or exclusionary explanations.',
                 'Reading evidence cannot establish the same mechanism for every writing or mathematics '
                 'difficulty.',
                 'Gene candidates are historical exploratory associations and do not form a validated SLD '
                 'diagnostic panel.',
                 'No arithmetic output represents school attainment, intelligence, educational opportunity, '
                 'or an intervention effect size.'],
 'retrieval_file': 'specific_learning_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W4288060147',
                       'title': 'Genetic and Environmental Influences on Dyslexia and Dyscalculia',
                       'doi': 'https://doi.org/10.1017/9781108973595.009',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2974498397',
                       'title': 'Dyslexia, Neurodevelopmental Conditions and Comobidity: A Rule Rather than '
                                'an Exception',
                       'doi': 'https://doi.org/10.33552/ann.2019.04.000585',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2467247164',
                       'title': '[Problems associated with dyslexia].',
                       'doi': '',
                       'record_year': 2002,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4412743912',
                       'title': 'Dislexia, neurociencia de los trastornos específicos del aprendizaje',
                       'doi': 'https://doi.org/10.51378/eca.v80i181.10011',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1853751942',
                       'title': 'Dislexia y discalculia. Sistemas para el diagnóstico neuropsicológico. '
                                'Dyslexia and dyscalculia. Neuropsychological diagnostic systems',
                       'doi': '',
                       'record_year': 2013,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2937147309',
                       'title': 'Prevención primaria del fracaso escolar: El cuestionario de madurez '
                                'neuropsicológica infantil (CUMANIN). Un estudio experimental',
                       'doi': '',
                       'record_year': 1997,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4414148758',
                       'title': 'Specific Learning Disorders: Neurobiological Foundations, Differential '
                                'Diagnosis, and Educational Implications',
                       'doi': 'https://doi.org/10.56294/neuro2025268',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W854728213',
                       'title': 'Screening Program in Dyslexia for High School Students',
                       'doi': '',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4200096462',
                       'title': 'Cognitive neuropsychology and developmental dyscalculia',
                       'doi': 'https://doi.org/10.4324/9781315784755-13',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W111278719',
                       'title': 'The Diagnosis and Management of Dyscalculia',
                       'doi': 'https://doi.org/10.3238/arztebl.2012.0767',
                       'record_year': 2012,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1549509155',
                       'title': 'Neurodevelopmental Disorders: Learning Disorders',
                       'doi': 'https://doi.org/10.1002/9781118753378.ch46',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3203249613',
                       'title': 'Dyslexia as the most prevalent form of specific learning disabilities',
                       'doi': 'https://doi.org/10.46563/2686-8997-2021-2-3-146-158',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4400642266',
                       'title': 'Genetic neurodevelopmental clustering and dyslexia',
                       'doi': 'https://doi.org/10.1038/s41380-024-02649-8',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1745615096',
                       'title': 'When [5] looks like [6] : a deficit of the number magnitude representation '
                                'in developmental dyscalculia : behavioural and brain-imaging investigation',
                       'doi': '',
                       'record_year': 2009,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4392783212',
                       'title': 'A scoping review of interventions used with individuals with dyslexia to '
                                'improve their writing performance',
                       'doi': 'https://doi.org/10.34074/thes.6194',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3032879353',
                       'title': 'Specific learning disorder',
                       'doi': 'https://doi.org/10.3760/cma.j.issn.2095-428x.2015.11.004',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1976319342',
                       'title': 'Dyscalculia: A unifying concept in understanding mathematics learning '
                                'disabilities',
                       'doi': 'https://doi.org/10.1080/19404150309546744',
                       'record_year': 2003,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1518235053',
                       'title': 'Link between cognitive neuroscience and education: the case of clinical '
                                'assessment of developmental dyscalculia',
                       'doi': 'https://doi.org/10.3389/fnhum.2015.00304',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2951809602',
                       'title': 'Learning Disorders of Childhood and Adolescence',
                       'doi': 'https://doi.org/10.4324/9781315778945-32',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4396809636',
                       'title': 'The typical and atypical developing mind: a common model',
                       'doi': 'https://doi.org/10.1017/s0954579424000944',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4388724471',
                       'title': 'HISTORICAL ASPECTS OF FOREIGN STUDIES OF DYSPAXIA IN CHILDREN WITH SPEECH '
                                'DISORDERS',
                       'doi': 'https://doi.org/10.33842/22195203-2023-30-41-45',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2513780069',
                       'title': 'Sleep problems in children with dyslexia: understanding the role of sleep '
                                'in neurocognitive development through the lens of developmental disorders',
                       'doi': 'https://doi.org/10.1111/apa.13506',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2185169714',
                       'title': 'Learning Disabilities in Arithmetic and Mathematics: Theoretical and '
                                'Empirical Perspectives',
                       'doi': 'https://doi.org/10.4324/9780203998045-24',
                       'record_year': 2005,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2416171931',
                       'title': '[Dyslexia: actual status of our neurological and neuropsychological '
                                'knowledge].',
                       'doi': '',
                       'record_year': 1996,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1983740978',
                       'title': 'Diagnosing Dyslexia',
                       'doi': 'https://doi.org/10.1001/archpedi.1982.03970450036009',
                       'record_year': 1982,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3163999558',
                       'title': 'Auditory temporal processing deficits in developmental dyslexia',
                       'doi': 'https://doi.org/10.3724/sp.j.1042.2021.01231',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4378672954',
                       'title': 'Preventing the Development of Dyslexia: A Reply to Mather',
                       'doi': 'https://doi.org/10.1177/00315125231179780',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2094018483',
                       'title': 'Orthographic analogies and developmental dyslexia',
                       'doi': 'https://doi.org/10.1111/j.2044-8295.1997.tb02649.x',
                       'record_year': 1997,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1551932305',
                       'title': 'Learning Disorders: Beyond Dyslexia',
                       'doi': 'https://doi.org/10.1002/9780470015902.a0021404',
                       'record_year': 2009,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3130776140',
                       'title': 'Dyslexia: Conceptualization, Assessment, and Intervention',
                       'doi': 'https://doi.org/10.1093/acrefore/9780190264093.013.972',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2184336753',
                       'title': "L'IRM cérébrale: un outil pour la compréhension de la dyslexie de "
                                'développement',
                       'doi': '',
                       'record_year': 2002,
                       'evidence_read': 'local/cached abstract'}],
 'control_directions': {'sld_phonological_processing_load': {'direction': 'increasing',
                                                             'target_phenotypes': ['sld_reading_profile',
                                                                                   'sld_written_expression_profile',
                                                                                   'sld_mathematics_profile',
                                                                                   'sld_academic_processing_profile']},
                        'sld_orthographic_sequence_load': {'direction': 'increasing',
                                                           'target_phenotypes': ['sld_reading_profile',
                                                                                 'sld_written_expression_profile',
                                                                                 'sld_mathematics_profile',
                                                                                 'sld_academic_processing_profile']},
                        'sld_numerical_processing_load': {'direction': 'increasing',
                                                          'target_phenotypes': ['sld_reading_profile',
                                                                                'sld_written_expression_profile',
                                                                                'sld_mathematics_profile',
                                                                                'sld_academic_processing_profile']},
                        'sld_working_memory_demand': {'direction': 'increasing',
                                                      'target_phenotypes': ['sld_reading_profile',
                                                                            'sld_written_expression_profile',
                                                                            'sld_mathematics_profile',
                                                                            'sld_academic_processing_profile']},
                        'sld_targeted_learning_support': {'direction': 'decreasing',
                                                          'target_phenotypes': ['sld_reading_profile',
                                                                                'sld_written_expression_profile',
                                                                                'sld_mathematics_profile',
                                                                                'sld_academic_processing_profile']}},
 'cited_source_ids': ['https://openalex.org/W4288060147',
                      'https://openalex.org/W2974498397',
                      'https://openalex.org/W2467247164',
                      'https://openalex.org/W4412743912',
                      'https://openalex.org/W1853751942',
                      'https://openalex.org/W2937147309',
                      'https://openalex.org/W4414148758',
                      'https://openalex.org/W854728213',
                      'https://openalex.org/W4200096462',
                      'https://openalex.org/W111278719',
                      'https://openalex.org/W1549509155',
                      'https://openalex.org/W3203249613',
                      'https://openalex.org/W4400642266',
                      'https://openalex.org/W1745615096',
                      'https://openalex.org/W4392783212',
                      'https://openalex.org/W3032879353',
                      'https://openalex.org/W1976319342',
                      'https://openalex.org/W1518235053',
                      'https://openalex.org/W2951809602',
                      'https://openalex.org/W4396809636',
                      'https://openalex.org/W4388724471',
                      'https://openalex.org/W2513780069',
                      'https://openalex.org/W2185169714',
                      'https://openalex.org/W2416171931',
                      'https://openalex.org/W1983740978',
                      'https://openalex.org/W3163999558',
                      'https://openalex.org/W4378672954',
                      'https://openalex.org/W2094018483',
                      'https://openalex.org/W1551932305',
                      'https://openalex.org/W3130776140',
                      'https://openalex.org/W2184336753'],
 'gene_panel_scope': 'Exploratory historical/general pathway reference panel; no claim that these genes '
                     'define this disorder or constitute a validated diagnostic association panel',
 'equation_evidence_status': {'sld_phonological_mapping_burden': 'Domain-specific '
                                                                 'reading/writing/mathematics evidence or '
                                                                 'shared cognitive theory; equation and '
                                                                 'generalization assumed',
                              'sld_orthographic_learning_burden': 'Domain-specific '
                                                                  'reading/writing/mathematics evidence or '
                                                                  'shared cognitive theory; equation and '
                                                                  'generalization assumed',
                              'sld_quantity_symbol_mapping_burden': 'Domain-specific '
                                                                    'reading/writing/mathematics evidence or '
                                                                    'shared cognitive theory; equation and '
                                                                    'generalization assumed',
                              'sld_sequence_automaticity_burden': 'Domain-specific '
                                                                  'reading/writing/mathematics evidence or '
                                                                  'shared cognitive theory; equation and '
                                                                  'generalization assumed',
                              'sld_left_ifg_language_proxy': 'Regional/network proxy extrapolated from '
                                                             'qualitative systems-level biology; no measured '
                                                             'disease coefficient',
                              'sld_temporoparietal_language_proxy': 'Regional/network proxy extrapolated '
                                                                    'from qualitative systems-level biology; '
                                                                    'no measured disease coefficient',
                              'sld_occipitotemporal_wordform_proxy': 'Regional/network proxy extrapolated '
                                                                     'from qualitative systems-level '
                                                                     'biology; no measured disease '
                                                                     'coefficient',
                              'sld_intraparietal_number_proxy': 'Regional/network proxy extrapolated from '
                                                                'qualitative systems-level biology; no '
                                                                'measured disease coefficient',
                              'sld_premotor_writing_proxy': 'Regional/network proxy extrapolated from '
                                                            'qualitative systems-level biology; no measured '
                                                            'disease coefficient',
                              'sld_reading_accuracy_burden': 'Disorder-related clinical/behavioral construct '
                                                             'supported by cited descriptions; equation and '
                                                             'magnitude assumed',
                              'sld_reading_fluency_burden': 'Disorder-related clinical/behavioral construct '
                                                            'supported by cited descriptions; equation and '
                                                            'magnitude assumed',
                              'sld_spelling_expression_burden': 'Disorder-related clinical/behavioral '
                                                                'construct supported by cited descriptions; '
                                                                'equation and magnitude assumed',
                              'sld_arithmetic_reasoning_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'sld_reading_profile': 'Authored descriptive arithmetic composite; not a '
                                                     'validated clinical phenotype or subtype',
                              'sld_written_expression_profile': 'Authored descriptive arithmetic composite; '
                                                                'not a validated clinical phenotype or '
                                                                'subtype',
                              'sld_mathematics_profile': 'Authored descriptive arithmetic composite; not a '
                                                         'validated clinical phenotype or subtype',
                              'sld_academic_processing_profile': 'Authored descriptive arithmetic composite; '
                                                                 'not a validated clinical phenotype or '
                                                                 'subtype'}}


class SpecificLearningDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'sld_left_ifg_language_proxy': ['Area 44 (IFG) left', '44 (IFG)', 'inferior frontal'],
 'sld_temporoparietal_language_proxy': ['Area PFm (IPL) left', 'PFm', 'inferior parietal'],
 'sld_occipitotemporal_wordform_proxy': ['Area FG2 (FusG) left', 'FG2', 'fusiform'],
 'sld_intraparietal_number_proxy': ['Area hIP1 (IPS) left', 'hIP1', 'intraparietal'],
 'sld_premotor_writing_proxy': ['Area 6d1 (PreCG) left', '6d1', 'premotor']}
        self.region_descriptions = {'sld_left_ifg_language_proxy': 'Left inferior frontal representative of language/task demands; modeled '
                                'burden is not a measured activation difference.',
 'sld_temporoparietal_language_proxy': 'Temporoparietal parcel proxy for distributed phonological-language '
                                       'processing; not a precise single dyslexia region.',
 'sld_occipitotemporal_wordform_proxy': 'Occipitotemporal proxy for learned written-form processing; the '
                                        'chosen parcel does not equal an individually localized visual '
                                        'word-form area.',
 'sld_intraparietal_number_proxy': 'Intraparietal representative of quantity/numerical processing demands; '
                                   'no numerical-ability biomarker.',
 'sld_premotor_writing_proxy': 'Premotor representative of written-action sequencing; writing has language '
                               'and motor components beyond this proxy.'}
        self.input_nodes = {'sld_phonological_processing_load': 'Scenario difficulty representing and manipulating speech-sound '
                                     'information relevant to reading; not a phonological assessment score.',
 'sld_orthographic_sequence_load': 'Illustrative difficulty learning letter patterns and written-action '
                                   'sequences; not handwriting speed or a spelling test result.',
 'sld_numerical_processing_load': 'Scenario difficulty with quantity, number relationships and arithmetic '
                                  'learning; not an achievement-test score.',
 'sld_working_memory_demand': 'Illustrative demand placed on retaining and manipulating task information; '
                              'high values describe task burden, not a cause of SLD by themselves.',
 'sld_targeted_learning_support': 'Protective scenario access to targeted instruction and accommodations; no '
                                  'particular intervention efficacy is estimated.'}
        self.latent_nodes = {'sld_phonological_mapping_burden': 'Modeled difficulty mapping speech-sound structure onto written '
                                    'language; no universal dyslexia mechanism is asserted.',
 'sld_orthographic_learning_burden': 'Modeled difficulty stabilizing written word forms and spelling '
                                     'patterns; not a visual cortical measurement.',
 'sld_quantity_symbol_mapping_burden': 'Conceptual difficulty relating numerical symbols, quantities and '
                                       'arithmetic procedures; dyscalculia is heterogeneous.',
 'sld_sequence_automaticity_burden': 'Assumed burden on automatizing learned sequences across academic '
                                     'tasks; extrapolation rather than a common proven SLD lesion.'}
        self.symptom_nodes = {'sld_reading_accuracy_burden': 'Modeled difficulty with accurate word reading; not a reading-age or '
                                'standardized accuracy score.',
 'sld_reading_fluency_burden': 'Modeled difficulty reading efficiently and automatically; not words per '
                               'minute.',
 'sld_spelling_expression_burden': 'Illustrative burden on spelling and organized written expression; not a '
                                   'diagnostic written-language scale.',
 'sld_arithmetic_reasoning_burden': 'Modeled difficulty with arithmetic and numerical reasoning; not a '
                                    'mathematical achievement score.'}
        self.phenotype_nodes = {'sld_reading_profile': 'Mean of modeled reading-accuracy and reading-fluency burdens; descriptive rather '
                        'than diagnostic.',
 'sld_written_expression_profile': 'Written-expression scenario summary based on spelling and '
                                   'writing-sequence burden; not a DSM specifier decision.',
 'sld_mathematics_profile': 'Mathematics scenario summary based on number/arithmetic processing burden; not '
                            'a DSM specifier decision.',
 'sld_academic_processing_profile': 'Mean of the four modeled academic-processing burdens; no validated '
                                    'global learning score.'}
        self.edge_table = [{'source': 'sld_targeted_learning_support',
  'target': 'sld_phonological_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*inputs['sld_phonological_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_processing_load',
  'target': 'sld_phonological_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*inputs['sld_phonological_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_phonological_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*inputs['sld_phonological_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_targeted_learning_support',
  'target': 'sld_orthographic_learning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*inputs['sld_orthographic_sequence_load'] + "
              "0.25*latents['sld_phonological_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_orthographic_learning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*inputs['sld_orthographic_sequence_load'] + "
              "0.25*latents['sld_phonological_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_sequence_load',
  'target': 'sld_orthographic_learning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*inputs['sld_orthographic_sequence_load'] + "
              "0.25*latents['sld_phonological_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_mapping_burden',
  'target': 'sld_orthographic_learning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*inputs['sld_orthographic_sequence_load'] + "
              "0.25*latents['sld_phonological_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_targeted_learning_support',
  'target': 'sld_quantity_symbol_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*inputs['sld_numerical_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_numerical_processing_load',
  'target': 'sld_quantity_symbol_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*inputs['sld_numerical_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_quantity_symbol_mapping_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*inputs['sld_numerical_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - "
              "0.20*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_targeted_learning_support',
  'target': 'sld_sequence_automaticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4396809636',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W1551932305'],
  'equation': "0.35*inputs['sld_orthographic_sequence_load'] + "
              "0.25*inputs['sld_phonological_processing_load'] + "
              "0.20*inputs['sld_numerical_processing_load'] - 0.15*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_numerical_processing_load',
  'target': 'sld_sequence_automaticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4396809636',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W1551932305'],
  'equation': "0.35*inputs['sld_orthographic_sequence_load'] + "
              "0.25*inputs['sld_phonological_processing_load'] + "
              "0.20*inputs['sld_numerical_processing_load'] - 0.15*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_sequence_load',
  'target': 'sld_sequence_automaticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4396809636',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W1551932305'],
  'equation': "0.35*inputs['sld_orthographic_sequence_load'] + "
              "0.25*inputs['sld_phonological_processing_load'] + "
              "0.20*inputs['sld_numerical_processing_load'] - 0.15*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_processing_load',
  'target': 'sld_sequence_automaticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Domain-specific reading/writing/mathematics evidence or shared cognitive theory; '
                     'equation and generalization assumed',
  'source_ids': ['https://openalex.org/W4396809636',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W1551932305'],
  'equation': "0.35*inputs['sld_orthographic_sequence_load'] + "
              "0.25*inputs['sld_phonological_processing_load'] + "
              "0.20*inputs['sld_numerical_processing_load'] - 0.15*inputs['sld_targeted_learning_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_mapping_burden',
  'target': 'sld_left_ifg_language_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*latents['sld_phonological_mapping_burden'] + 0.25*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_left_ifg_language_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*latents['sld_phonological_mapping_burden'] + 0.25*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_mapping_burden',
  'target': 'sld_temporoparietal_language_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*latents['sld_phonological_mapping_burden'] + "
              "0.25*latents['sld_orthographic_learning_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_learning_burden',
  'target': 'sld_temporoparietal_language_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*latents['sld_phonological_mapping_burden'] + "
              "0.25*latents['sld_orthographic_learning_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_learning_burden',
  'target': 'sld_occipitotemporal_wordform_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_orthographic_learning_burden'] + "
              "0.25*latents['sld_sequence_automaticity_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_sequence_automaticity_burden',
  'target': 'sld_occipitotemporal_wordform_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_orthographic_learning_burden'] + "
              "0.25*latents['sld_sequence_automaticity_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_quantity_symbol_mapping_burden',
  'target': 'sld_intraparietal_number_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*latents['sld_quantity_symbol_mapping_burden'] + 0.25*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_intraparietal_number_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*latents['sld_quantity_symbol_mapping_burden'] + 0.25*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_sequence_automaticity_burden',
  'target': 'sld_premotor_writing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_sequence_automaticity_burden'] + "
              "0.25*latents['sld_orthographic_learning_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_learning_burden',
  'target': 'sld_premotor_writing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_sequence_automaticity_burden'] + "
              "0.25*latents['sld_orthographic_learning_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_phonological_mapping_burden',
  'target': 'sld_reading_accuracy_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_temporoparietal_language_proxy'] + "
              "0.25*regional_state['sld_left_ifg_language_proxy'] + "
              "0.20*latents['sld_phonological_mapping_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_temporoparietal_language_proxy',
  'target': 'sld_reading_accuracy_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_temporoparietal_language_proxy'] + "
              "0.25*regional_state['sld_left_ifg_language_proxy'] + "
              "0.20*latents['sld_phonological_mapping_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_left_ifg_language_proxy',
  'target': 'sld_reading_accuracy_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_temporoparietal_language_proxy'] + "
              "0.25*regional_state['sld_left_ifg_language_proxy'] + "
              "0.20*latents['sld_phonological_mapping_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_reading_accuracy_burden',
  'target': 'sld_reading_fluency_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_occipitotemporal_wordform_proxy'] + "
              "0.25*latents['sld_sequence_automaticity_burden'] + "
              "0.20*symptoms['sld_reading_accuracy_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_occipitotemporal_wordform_proxy',
  'target': 'sld_reading_fluency_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_occipitotemporal_wordform_proxy'] + "
              "0.25*latents['sld_sequence_automaticity_burden'] + "
              "0.20*symptoms['sld_reading_accuracy_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_sequence_automaticity_burden',
  'target': 'sld_reading_fluency_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "0.40*regional_state['sld_occipitotemporal_wordform_proxy'] + "
              "0.25*latents['sld_sequence_automaticity_burden'] + "
              "0.20*symptoms['sld_reading_accuracy_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_spelling_expression_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_orthographic_learning_burden'] + "
              "0.25*regional_state['sld_premotor_writing_proxy'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_orthographic_learning_burden',
  'target': 'sld_spelling_expression_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_orthographic_learning_burden'] + "
              "0.25*regional_state['sld_premotor_writing_proxy'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_premotor_writing_proxy',
  'target': 'sld_spelling_expression_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "0.40*latents['sld_orthographic_learning_burden'] + "
              "0.25*regional_state['sld_premotor_writing_proxy'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_working_memory_demand',
  'target': 'sld_arithmetic_reasoning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*regional_state['sld_intraparietal_number_proxy'] + "
              "0.25*latents['sld_quantity_symbol_mapping_burden'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_intraparietal_number_proxy',
  'target': 'sld_arithmetic_reasoning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*regional_state['sld_intraparietal_number_proxy'] + "
              "0.25*latents['sld_quantity_symbol_mapping_burden'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_quantity_symbol_mapping_burden',
  'target': 'sld_arithmetic_reasoning_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "0.40*regional_state['sld_intraparietal_number_proxy'] + "
              "0.25*latents['sld_quantity_symbol_mapping_burden'] + 0.20*inputs['sld_working_memory_demand']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_reading_accuracy_burden',
  'target': 'sld_reading_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'],symptoms['sld_reading_fluency_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_reading_fluency_burden',
  'target': 'sld_reading_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4288060147',
                 'https://openalex.org/W2467247164',
                 'https://openalex.org/W4412743912',
                 'https://openalex.org/W1549509155',
                 'https://openalex.org/W3203249613',
                 'https://openalex.org/W2416171931',
                 'https://openalex.org/W3163999558',
                 'https://openalex.org/W2094018483',
                 'https://openalex.org/W2184336753'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'],symptoms['sld_reading_fluency_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_spelling_expression_burden',
  'target': 'sld_written_expression_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4392783212',
                 'https://openalex.org/W4388724471',
                 'https://openalex.org/W2094018483'],
  'equation': "symptoms['sld_spelling_expression_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_arithmetic_reasoning_burden',
  'target': 'sld_mathematics_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4200096462',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W1745615096',
                 'https://openalex.org/W1976319342',
                 'https://openalex.org/W1518235053',
                 'https://openalex.org/W2185169714'],
  'equation': "symptoms['sld_arithmetic_reasoning_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_reading_accuracy_burden',
  'target': 'sld_academic_processing_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4414148758',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W4392783212',
                 'https://openalex.org/W4378672954',
                 'https://openalex.org/W3130776140'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'], symptoms['sld_reading_fluency_burden'], "
              "symptoms['sld_spelling_expression_burden'], symptoms['sld_arithmetic_reasoning_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_reading_fluency_burden',
  'target': 'sld_academic_processing_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4414148758',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W4392783212',
                 'https://openalex.org/W4378672954',
                 'https://openalex.org/W3130776140'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'], symptoms['sld_reading_fluency_burden'], "
              "symptoms['sld_spelling_expression_burden'], symptoms['sld_arithmetic_reasoning_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_spelling_expression_burden',
  'target': 'sld_academic_processing_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4414148758',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W4392783212',
                 'https://openalex.org/W4378672954',
                 'https://openalex.org/W3130776140'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'], symptoms['sld_reading_fluency_burden'], "
              "symptoms['sld_spelling_expression_burden'], symptoms['sld_arithmetic_reasoning_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sld_arithmetic_reasoning_burden',
  'target': 'sld_academic_processing_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4414148758',
                 'https://openalex.org/W111278719',
                 'https://openalex.org/W4392783212',
                 'https://openalex.org/W4378672954',
                 'https://openalex.org/W3130776140'],
  'equation': "self._mean([symptoms['sld_reading_accuracy_burden'], symptoms['sld_reading_fluency_burden'], "
              "symptoms['sld_spelling_expression_burden'], symptoms['sld_arithmetic_reasoning_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'}]
        self.region_objects = {}
        self.receptors, self.genes, self.connectivity_profiles = {}, {}, {}
        self.nodes_df, self.edges_df = pd.DataFrame(), pd.DataFrame()
        self._connectivity_matrix = None
        self._pmap = None
        if enable_atlas:
            self._initialize_atlas()

    def _initialize_atlas(self) -> None:
        try:
            self._siibra = importlib.import_module("siibra")
            self.atlas = self._siibra.atlases.get(self.atlas_spec)
            self.parcellation = (self.atlas.get_parcellation(self.parcellation_spec)
                                 if hasattr(self.atlas, "get_parcellation")
                                 else self.atlas.parcellations.get(self.parcellation_spec))
            self.space = (self.atlas.get_space(self.space_spec) if hasattr(self.atlas, "get_space")
                          else self.atlas.spaces.get(self.space_spec))
            self.atlas_status = "Atlas initialized; feature availability evaluated separately"
        except Exception as exc:
            self.atlas = self.parcellation = self.space = None
            self.atlas_status = f"Atlas unavailable: {type(exc).__name__}: {exc}"
            warnings.warn(self.atlas_status, RuntimeWarning)

    @staticmethod
    def _clip01(x: float) -> float:
        if isinstance(x, bool):
            raise ValueError("Scenario values must be numbers, not booleans.")
        value = float(x)
        if not -float("inf") < value < float("inf"):
            raise ValueError("Scenario values must be finite numbers.")
        return round(max(0.0, min(1.0, value)), 4)

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    @staticmethod
    def _name_of(obj: Any) -> str:
        return str(getattr(obj, "name", obj))

    def _modality_candidates(self, kind: str) -> List[Any]:
        cands: List[Any] = []
        namespace, typed_name, fallback = {
            "receptor": ("molecular", "ReceptorDensityFingerprint", "receptor density fingerprint"),
            "gene": ("molecular", "GeneExpressions", "gene expressions"),
            "connectivity": ("connectivity", "StreamlineCounts", "StreamlineCounts"),
        }[kind]
        for typed_namespace in (namespace, "tabular"):
            try:
                typed = getattr(getattr(self._siibra.features, typed_namespace), typed_name)
                if typed not in cands:
                    cands.append(typed)
            except (AttributeError, TypeError):
                pass
        cands.append(fallback)
        return cands

    def _safe_features_any(self, concept: Any, modalities: Sequence[Any], **kwargs: Any) -> List[Any]:
        if self._siibra is None or concept is None:
            return []
        for modality in modalities:
            try:
                with getattr(self._siibra, "QUIET", nullcontext()):
                    feats = self._siibra.features.get(concept, modality, **kwargs)
                feats = list(feats) if feats is not None else []
                if feats:
                    return feats
            except Exception:
                continue
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        if self.atlas is None or self.parcellation is None:
            return []
        matches = []
        for resource in (self.parcellation, self.atlas):
            if not hasattr(resource, "find_regions"):
                continue
            try:
                matches = list(resource.find_regions(query, filter_children=False, find_topmost=False))
            except TypeError:
                try:
                    matches = list(resource.find_regions(query))
                except Exception:
                    continue
            except Exception:
                continue
            if matches:
                break
        return [r for r in matches if "julich" in self._name_of(getattr(r, "parcellation", self.parcellation)).lower()]

    def _region_rank(self, region: Any) -> Tuple[int, int, int, str]:
        name = self._name_of(region).lower()
        generic = name in {"amygdala", "hippocampus", "insula", "prefrontal cortex", "anterior cingulate cortex"}
        return (0 if "left" in name else 1, 1 if generic else 0,
                0 if "julich" in self._name_of(getattr(region, "parcellation", self.parcellation)).lower() else 1, name)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if self.atlas is None or self.parcellation is None:
            return None
        for spec in candidates:
            for resource, kwargs in ((self.parcellation, {}), (self.atlas, {"parcellation": self.parcellation})):
                try:
                    region = resource.get_region(spec, **kwargs)
                    if region is not None:
                        return region
                except Exception:
                    continue
            matches = sorted(self._julich_matches(spec), key=self._region_rank)
            if matches:
                return matches[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows, seen = [], set()
        for region in sorted(self._julich_matches(keyword), key=self._region_rank):
            row = {"name": self._name_of(region), "identifier": getattr(region, "id", getattr(region, "identifier", None)),
                   "parcellation": self._name_of(getattr(region, "parcellation", self.parcellation))}
            token = (row["name"], row["identifier"], row["parcellation"])
            if token in seen:
                continue
            seen.add(token)
            rows.append(row)
            if len(rows) >= max(0, int(limit)):
                break
        return pd.DataFrame(rows[:max(0, int(limit))], columns=["name", "identifier", "parcellation"])

    def _spatial_props_list(self, region: Any) -> List[Any]:
        try:
            props = region.spatial_props(space=self.space)
            if props is None:
                return []
            if isinstance(props, dict):
                return [props] if "volume" in props else list(props.values())
            if isinstance(props, (list, tuple)):
                return list(props)
            if hasattr(props, "components"):
                return list(props.components)
            return [props]
        except Exception:
            return []

    def _main_component(self, region: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        props = self._spatial_props_list(region)
        def value(prop: Any, key: str, default: Any = None) -> Any:
            return prop.get(key, default) if isinstance(prop, dict) else getattr(prop, key, default)
        def volume(prop: Any) -> float:
            try:
                result = float(value(prop, "volume", 0.0))
                return result if math.isfinite(result) else 0.0
            except (TypeError, ValueError):
                return 0.0
        if not props:
            return None, None
        main = max(props, key=volume)
        try:
            centroid = value(main, "centroid")
            centroid = getattr(centroid, "coordinate", centroid)
            xyz = tuple(float(x) for x in centroid)
            if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
                xyz = None
        except (TypeError, ValueError):
            xyz = None
        return xyz, volume(main) or None

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        for feat in self._safe_features_any(region, self._modality_candidates("receptor")):
            try:
                df = feat.data
                if isinstance(df, pd.Series):
                    df = df.to_frame("value")
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df = df.copy().reset_index()
                    return df.rename(columns={"index": "receptor"}) if "receptor" not in df.columns else df
            except Exception:
                continue
        return pd.DataFrame()

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        tables = []
        for feat in self._safe_features_any(region, self._modality_candidates("gene"), gene=list(genes)):
            try:
                if isinstance(feat.data, pd.DataFrame) and not feat.data.empty:
                    tables.append(feat.data.copy())
            except Exception:
                continue
        if not tables:
            return pd.DataFrame()
        df = pd.concat(tables, ignore_index=True)
        cols = {str(c).lower(): c for c in df.columns}
        if {"gene", "level", "zscore"}.issubset(cols):
            df = df.rename(columns={cols[key]: key for key in ("gene", "level", "zscore")})
            df["level"], df["zscore"] = pd.to_numeric(df["level"], errors="coerce"), pd.to_numeric(df["zscore"], errors="coerce")
            return (df.groupby("gene", dropna=False).agg(level_mean=("level", "mean"), level_std=("level", "std"),
                    probe_count=("level", "count"), zscore_mean=("zscore", "mean"), zscore_std=("zscore", "std"))
                    .reset_index().sort_values("gene"))
        return df.reset_index(drop=True)

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        self._connectivity_matrix = pd.DataFrame()
        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        selected = [f for f in feats if str(getattr(f, "cohort", "")).lower() == self.connectivity_cohort.lower()]
        if not selected:
            selected = [f for f in feats if getattr(f, "cohort", None) in (None, "")]
        if feats and not selected:
            self.connectivity_source = f"Requested {self.connectivity_cohort} cohort unavailable; no substitute cohort used"
        for compound in selected:
            candidates = [(compound, "feature/compound data")]
            try:
                candidates.append((compound[0], "first compound element; not a disease/group average"))
            except Exception:
                pass
            for feat, selection in candidates:
                try:
                    matrix = feat.data
                    if isinstance(matrix, pd.DataFrame) and not matrix.empty:
                        self._connectivity_matrix = matrix.copy()
                        cohort = getattr(compound, "cohort", None) or "unlabelled cohort"
                        self.connectivity_source = f"{cohort}: {self._name_of(compound)}; {selection}; reference streamline counts"
                        return self._connectivity_matrix
                except Exception:
                    continue
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        name = self._name_of(region).strip().lower()
        identifier = getattr(region, "id", getattr(region, "identifier", None))
        exact = [label for label in labels if self._name_of(label).strip().lower() == name
                 or (identifier is not None and str(getattr(label, "id", getattr(label, "identifier", label))) == str(identifier))]
        if len(exact) == 1:
            return exact[0]
        hemisphere = "left" if "left" in name else ("right" if "right" in name else None)
        fuzzy = []
        generic = {"area", "insula", "amygdala", "hippocampus", "striatum", "basal ganglia", "cingulate", "anterior cingulate cortex", "prefrontal cortex"}
        for label in labels:
            value = self._name_of(label).strip().lower()
            anatomy = " ".join(word for word in value.split() if word not in {"left", "right", "lh", "rh"})
            if len(value) < 5 or not anatomy or anatomy in generic or not any(character.isalpha() for character in value):
                continue
            if hemisphere and hemisphere not in value:
                continue
            if name in value or value in name:
                fuzzy.append(label)
        return fuzzy[0] if len(fuzzy) == 1 else None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()
        try:
            label = self._match_region_label(list(matrix.index), region)
            if label is not None:
                series = matrix.loc[label]
            else:
                label = self._match_region_label(list(matrix.columns), region)
                if label is None:
                    return pd.DataFrame()
                series = matrix[label]
            series = pd.to_numeric(series, errors="coerce").dropna()
            series = series[[self._name_of(k) != self._name_of(region) for k in series.index]]
            df = series.sort_values(ascending=False).head(max(0, int(max_rows))).rename_axis("connected_region").reset_index(name="value")
            df["connected_region"] = df["connected_region"].map(self._name_of)
            return df
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """Reference structural counts between resolved representatives; no causal/disease inference."""
        matrix, rows = self._get_connectivity_matrix(), []
        if matrix.empty:
            return pd.DataFrame(columns=["source", "target", "value"])
        for source, source_region in self.region_objects.items():
            slabel = self._match_region_label(list(matrix.index), source_region)
            for target, target_region in self.region_objects.items():
                if source == target:
                    continue
                tlabel = self._match_region_label(list(matrix.columns), target_region)
                if slabel is None or tlabel is None:
                    continue
                try:
                    value = float(matrix.loc[slabel, tlabel])
                    if math.isfinite(value):
                        rows.append({"source": source, "target": target, "value": value})
                except (TypeError, ValueError, KeyError):
                    continue
        return pd.DataFrame(rows, columns=["source", "target", "value"])

    def build(self, gene_panel: Sequence[str] = DEFAULT_GENE_PANEL, connectivity_rows: int = 15) -> Dict[str, Any]:
        nodes = []
        self.region_objects.clear()
        for kind, descriptions in (("input", self.input_nodes), ("latent_biology", self.latent_nodes),
                                   ("symptom", self.symptom_nodes), ("phenotype", self.phenotype_nodes)):
            for key, desc in descriptions.items():
                nodes.append({"key": key, "label": key.replace("_", " ").title(), "node_type": kind,
                              "description": desc, "atlas_region": None, "region_identifier": None,
                              "centroid_mni": None, "volume_mm3": None, "feature_summary": None})
        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            centroid, volume = self._main_component(region) if region is not None else (None, None)
            receptor = self._receptor_table(region) if region is not None else pd.DataFrame()
            gene = self._gene_table(region, gene_panel) if region is not None else pd.DataFrame()
            profile = self._connectivity_profile(region, connectivity_rows) if region is not None else pd.DataFrame()
            self.receptors[key], self.genes[key], self.connectivity_profiles[key] = receptor, gene, profile
            if region is not None:
                self.region_objects[key] = region
            nodes.append({"key": key, "label": self._name_of(region) if region is not None else key,
                          "node_type": "region", "description": self.region_descriptions[key],
                          "atlas_region": self._name_of(region) if region is not None else None,
                          "region_identifier": getattr(region, "id", getattr(region, "identifier", None)),
                          "centroid_mni": centroid, "volume_mm3": volume,
                          "feature_summary": "unresolved" if region is None else
                          f"receptors={not receptor.empty}; genes={not gene.empty}; connectivity={not profile.empty}"})
        self.nodes_df, self.edges_df = pd.DataFrame(nodes), pd.DataFrame(self.edge_table)
        return {"nodes": self.nodes_df, "edges": self.edges_df, "regions": self.region_objects,
                "receptors": self.receptors, "genes": self.genes, "connectivity_profiles": self.connectivity_profiles,
                "circuit_connectivity": self.circuit_connectivity(), "atlas_status": self.atlas_status,
                "connectivity_source": self.connectivity_source, "metadata": MODEL_METADATA}

    def simulate(self,
        sld_phonological_processing_load: float = 0.5,
        sld_orthographic_sequence_load: float = 0.5,
        sld_numerical_processing_load: float = 0.5,
        sld_working_memory_demand: float = 0.5,
        sld_targeted_learning_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Specific Learning Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'sld_phonological_processing_load': self._clip01(sld_phonological_processing_load),
            'sld_orthographic_sequence_load': self._clip01(sld_orthographic_sequence_load),
            'sld_numerical_processing_load': self._clip01(sld_numerical_processing_load),
            'sld_working_memory_demand': self._clip01(sld_working_memory_demand),
            'sld_targeted_learning_support': self._clip01(sld_targeted_learning_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['sld_phonological_mapping_burden'] = self._clip01(0.40*inputs['sld_phonological_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - 0.20*inputs['sld_targeted_learning_support'])
        latents['sld_orthographic_learning_burden'] = self._clip01(0.40*inputs['sld_orthographic_sequence_load'] + 0.25*latents['sld_phonological_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'] - 0.20*inputs['sld_targeted_learning_support'])
        latents['sld_quantity_symbol_mapping_burden'] = self._clip01(0.40*inputs['sld_numerical_processing_load'] + 0.25*inputs['sld_working_memory_demand'] - 0.20*inputs['sld_targeted_learning_support'])
        latents['sld_sequence_automaticity_burden'] = self._clip01(0.35*inputs['sld_orthographic_sequence_load'] + 0.25*inputs['sld_phonological_processing_load'] + 0.20*inputs['sld_numerical_processing_load'] - 0.15*inputs['sld_targeted_learning_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['sld_left_ifg_language_proxy'] = self._clip01(0.40*latents['sld_phonological_mapping_burden'] + 0.25*inputs['sld_working_memory_demand'])
        regional_state['sld_temporoparietal_language_proxy'] = self._clip01(0.40*latents['sld_phonological_mapping_burden'] + 0.25*latents['sld_orthographic_learning_burden'])
        regional_state['sld_occipitotemporal_wordform_proxy'] = self._clip01(0.40*latents['sld_orthographic_learning_burden'] + 0.25*latents['sld_sequence_automaticity_burden'])
        regional_state['sld_intraparietal_number_proxy'] = self._clip01(0.40*latents['sld_quantity_symbol_mapping_burden'] + 0.25*inputs['sld_working_memory_demand'])
        regional_state['sld_premotor_writing_proxy'] = self._clip01(0.40*latents['sld_sequence_automaticity_burden'] + 0.25*latents['sld_orthographic_learning_burden'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['sld_reading_accuracy_burden'] = self._clip01(0.40*regional_state['sld_temporoparietal_language_proxy'] + 0.25*regional_state['sld_left_ifg_language_proxy'] + 0.20*latents['sld_phonological_mapping_burden'])
        symptoms['sld_reading_fluency_burden'] = self._clip01(0.40*regional_state['sld_occipitotemporal_wordform_proxy'] + 0.25*latents['sld_sequence_automaticity_burden'] + 0.20*symptoms['sld_reading_accuracy_burden'])
        symptoms['sld_spelling_expression_burden'] = self._clip01(0.40*latents['sld_orthographic_learning_burden'] + 0.25*regional_state['sld_premotor_writing_proxy'] + 0.20*inputs['sld_working_memory_demand'])
        symptoms['sld_arithmetic_reasoning_burden'] = self._clip01(0.40*regional_state['sld_intraparietal_number_proxy'] + 0.25*latents['sld_quantity_symbol_mapping_burden'] + 0.20*inputs['sld_working_memory_demand'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['sld_reading_profile'] = self._clip01(self._mean([symptoms['sld_reading_accuracy_burden'],symptoms['sld_reading_fluency_burden']]))
        phenotypes['sld_written_expression_profile'] = self._clip01(symptoms['sld_spelling_expression_burden'])
        phenotypes['sld_mathematics_profile'] = self._clip01(symptoms['sld_arithmetic_reasoning_burden'])
        phenotypes['sld_academic_processing_profile'] = self._clip01(self._mean([symptoms['sld_reading_accuracy_burden'], symptoms['sld_reading_fluency_burden'], symptoms['sld_spelling_expression_burden'], symptoms['sld_arithmetic_reasoning_burden']]))
        return {"inputs": inputs, "latents": latents, "regional_state": regional_state,
                "symptoms": symptoms, "phenotypes": phenotypes}

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        coords = tuple(float(v) for v in xyz)
        if len(coords) != 3 or not all(math.isfinite(v) for v in coords):
            raise ValueError("xyz must contain three finite MNI152 coordinates.")
        if self._siibra is None or self.parcellation is None:
            result = pd.DataFrame()
            result.attrs["availability"] = self.atlas_status
            return result
        try:
            if self._pmap is None:
                with getattr(self._siibra, "QUIET", nullcontext()):
                    self._pmap = self._siibra.get_map(parcellation=self.parcellation_spec,
                                                    space=self.assignment_space, maptype="statistical")
            point = self._siibra.Point(coords, space=self.assignment_space)
            with getattr(self._siibra, "QUIET", nullcontext()):
                result = self._pmap.assign(point)
            for column in ("map value", "correlation", "intersection over union"):
                if column in result.columns:
                    result = result.sort_values(column, ascending=False)
                    break
            return result.reset_index(drop=True)
        except Exception as exc:
            warnings.warn(f"Statistical-map assignment unavailable: {exc}", RuntimeWarning)
            return pd.DataFrame()

    def region_mask(self, node_key: str) -> Any:
        region = self.region_objects.get(node_key)
        if region is None:
            warnings.warn(f"Region '{node_key}' unresolved; call build() with available atlas evidence.", RuntimeWarning)
            return None
        for name in ("get_regional_mask", "fetch_regional_map"):
            method = getattr(region, name, None)
            if method is None:
                continue
            try:
                mask = method(self.space, maptype="labelled")
                return mask.fetch() if hasattr(mask, "fetch") else mask
            except TypeError:
                try:
                    return method(self.space)
                except Exception:
                    continue
            except Exception:
                continue
        warnings.warn(f"No compatible regional mask for '{node_key}'.", RuntimeWarning)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", action="store_true", help="Request optional siibra reference atlas features")
    args = parser.parse_args()
    model = SpecificLearningDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
