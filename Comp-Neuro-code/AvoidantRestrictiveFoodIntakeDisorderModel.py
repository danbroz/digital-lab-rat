# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Avoidant/Restrictive Food Intake Disorder: source-grounded mechanistic research scaffold.

Sensory sensitivity, feared aversive eating outcomes, low food interest and gut/interoceptive discomfort feed separable restriction pathways. Phenotypes distinguish sensory avoidance, fear avoidance and low-interest patterns; body-image concerns are not modeled as an ARFID driver.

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
DEFAULT_GENE_PANEL = ['BDNF', 'SLC6A4', 'HTR2A', 'DRD2', 'MC4R', 'GHRL']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 65,
 'chapter_file': '065_avoidant_restrictive_food_intake_disorder.md',
 'chapter_path': 'chapters/065_avoidant_restrictive_food_intake_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['Sensory, low-interest and feared-consequence pathways overlap and do not constitute '
                 'exclusive biologically validated subtypes.',
                 'No output measures malnutrition, weight, caloric intake, nutritional deficiency or acute '
                 'medical instability.',
                 'Brain-region and gene/hormone links include appetite/anxiety extrapolations; direct ARFID '
                 'biology remains limited.',
                 'The model does not assess food availability, cultural practice, another medical condition, '
                 'body-image motives, or diagnostic exclusions.'],
 'retrieval_file': 'avoidant_restrictive_food_intake_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W3011027090',
                       'title': 'Rigidity and Sensory Sensitivity: Independent Contributions to Selective '
                                'Eating in Children, Adolescents, and Young Adults',
                       'doi': 'https://doi.org/10.1080/15374416.2020.1738236',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3136715552',
                       'title': 'Neurobiology of Avoidant/Restrictive Food Intake Disorder in Youth with '
                                'Overweight/Obesity Versus Healthy Weight',
                       'doi': 'https://doi.org/10.1080/15374416.2021.1894944',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4400260789',
                       'title': 'Xeropthalmia and optic neuropathy secondary to ARFID: a case report',
                       'doi': 'https://doi.org/10.1186/s40337-024-01042-8',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2511265647',
                       'title': 'Pudendal nerve entrapment leading to avoidant/restrictive food intake '
                                'disorder (ARFID): A case report',
                       'doi': 'https://doi.org/10.1002/eat.22601',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4394056716',
                       'title': 'Adult Picky Eaters With Symptoms Of Avoidant/Restrictive Food Intake '
                                'Disorder: Comparable Distress And Comorbidity But Different Eating '
                                'Behaviors Compared To Those With Disordered Eating Symptoms',
                       'doi': 'https://doi.org/10.5281/zenodo.56471',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4406102841',
                       'title': 'The Co‐Occurrence of Autism and Avoidant/Restrictive Food Intake Disorder '
                                '(<scp>ARFID</scp>): A Prevalence‐Based Meta‐Analysis',
                       'doi': 'https://doi.org/10.1002/eat.24369',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4388817709',
                       'title': 'Diagnostic uncertainty: Avoidant/restrictive food intake disorder and '
                                'co-occurring psychosis in a severely malnourished adolescent male',
                       'doi': 'https://doi.org/10.1016/j.psycr.2023.100197',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3171508149',
                       'title': 'Delayed diagnosis of avoidant/restrictive food intake disorder and autism '
                                'spectrum disorder in a 14‐year‐old boy',
                       'doi': 'https://doi.org/10.1002/ccr3.4302',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2318488502',
                       'title': 'Avoidant/Restrictive Food Intake Disorder in<i>DSM-5</i>',
                       'doi': 'https://doi.org/10.3928/00485713-20121105-04',
                       'record_year': 2012,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2889754931',
                       'title': 'A causality dilemma: ARFID, malnutrition, psychosis, and hypomagnesemia',
                       'doi': 'https://doi.org/10.1002/eat.22939',
                       'record_year': 2018,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4200064952',
                       'title': 'Les troubles alimentaires ARFID',
                       'doi': 'https://doi.org/10.3917/ep.090.0058',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4210817600',
                       'title': 'Avoidant Restrictive Food Intake Disorder in Adults With Eosinophilic '
                                'Esophagitis',
                       'doi': 'https://doi.org/10.1016/j.gastha.2021.09.004',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1580834487',
                       'title': 'Feeding and Eating Disorders',
                       'doi': 'https://doi.org/10.1002/9781118753378.ch64',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3205375717',
                       'title': 'Trastorno de evitación y restricción de la ingesta de alimentos (ARFID) con '
                                'síntomas obsesivos en un niño con Trastorno del Espectro Autista. A '
                                'propósito de un caso',
                       'doi': 'https://doi.org/10.33734/diagnostico.v60i3.304',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3119439174',
                       'title': 'Trastorno de Evitación y Restricción de la Ingesta de Alimentos (ARFID): Lo '
                                'que el pediatra debe saber',
                       'doi': 'https://doi.org/10.32641/andespediatr.v92i2.2794',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4292121475',
                       'title': '1392\u2005Irreversible blindness in two children with autism spectrum '
                                'disorder',
                       'doi': 'https://doi.org/10.1136/archdischild-2022-rcpch.417',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4404527583',
                       'title': 'Effective Treatment Approaches for Eating Disorders in Children and '
                                'Adolescents: A Review Article',
                       'doi': 'https://doi.org/10.7759/cureus.74003',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'}],
 'cited_source_ids': ['https://openalex.org/W3011027090',
                      'https://openalex.org/W3136715552',
                      'https://openalex.org/W4400260789',
                      'https://openalex.org/W2511265647',
                      'https://openalex.org/W4394056716',
                      'https://openalex.org/W4406102841',
                      'https://openalex.org/W4388817709',
                      'https://openalex.org/W3171508149',
                      'https://openalex.org/W2318488502',
                      'https://openalex.org/W2889754931',
                      'https://openalex.org/W4200064952',
                      'https://openalex.org/W4210817600',
                      'https://openalex.org/W1580834487',
                      'https://openalex.org/W3205375717',
                      'https://openalex.org/W3119439174',
                      'https://openalex.org/W4292121475',
                      'https://openalex.org/W4404527583'],
 'control_directions': {'arfid_food_sensory_sensitivity': {'direction': 'increasing',
                                                           'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                                 'arfid_fear_avoidant_profile',
                                                                                 'arfid_low_interest_profile',
                                                                                 'arfid_restriction_function_profile']},
                        'arfid_aversive_eating_memory': {'direction': 'increasing',
                                                         'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                               'arfid_fear_avoidant_profile',
                                                                               'arfid_low_interest_profile',
                                                                               'arfid_restriction_function_profile']},
                        'arfid_low_food_interest_load': {'direction': 'increasing',
                                                         'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                               'arfid_fear_avoidant_profile',
                                                                               'arfid_low_interest_profile',
                                                                               'arfid_restriction_function_profile']},
                        'arfid_gut_interoceptive_discomfort': {'direction': 'increasing',
                                                               'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                                     'arfid_fear_avoidant_profile',
                                                                                     'arfid_low_interest_profile',
                                                                                     'arfid_restriction_function_profile']},
                        'arfid_avoidance_learning_strength': {'direction': 'increasing',
                                                              'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                                    'arfid_fear_avoidant_profile',
                                                                                    'arfid_low_interest_profile',
                                                                                    'arfid_restriction_function_profile']},
                        'arfid_feeding_regulation_support': {'direction': 'decreasing',
                                                             'target_phenotypes': ['arfid_sensory_avoidant_profile',
                                                                                   'arfid_fear_avoidant_profile',
                                                                                   'arfid_low_interest_profile',
                                                                                   'arfid_restriction_function_profile']}},
 'gene_panel_scope': 'Exploratory historical/general pathway reference panel; no claim that these genes '
                     'define this disorder or constitute a validated diagnostic association panel',
 'equation_evidence_status': {'arfid_sensory_salience_burden': 'Qualitative ADHD '
                                                               'catecholamine/executive/reward/arousal '
                                                               'evidence; causal aggregation and coefficient '
                                                               'assumed',
                              'arfid_food_threat_conditioning': 'Qualitative ADHD '
                                                                'catecholamine/executive/reward/arousal '
                                                                'evidence; causal aggregation and '
                                                                'coefficient assumed',
                              'arfid_appetite_reward_mismatch': 'Qualitative ADHD '
                                                                'catecholamine/executive/reward/arousal '
                                                                'evidence; causal aggregation and '
                                                                'coefficient assumed',
                              'arfid_interoceptive_distress_burden': 'Qualitative ADHD '
                                                                     'catecholamine/executive/reward/arousal '
                                                                     'evidence; causal aggregation and '
                                                                     'coefficient assumed',
                              'arfid_insular_food_integration_proxy': 'Small ARFID food-cue group imaging '
                                                                      'context; chosen atlas parcel and '
                                                                      'disturbance equation are assumptions',
                              'arfid_amygdala_food_threat_proxy': 'Regional/network proxy extrapolated from '
                                                                  'qualitative systems-level biology; no '
                                                                  'measured disease coefficient',
                              'arfid_ofc_food_value_proxy': 'Small ARFID food-cue group imaging context; '
                                                            'chosen atlas parcel and disturbance equation '
                                                            'are assumptions',
                              'arfid_prefrontal_flexibility_proxy': 'Regional/network proxy extrapolated '
                                                                    'from qualitative systems-level biology; '
                                                                    'no measured disease coefficient',
                              'arfid_restricted_variety_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'arfid_low_intake_burden': 'Disorder-related clinical/behavioral construct '
                                                         'supported by cited descriptions; equation and '
                                                         'magnitude assumed',
                              'arfid_feared_eating_avoidance': 'Disorder-related clinical/behavioral '
                                                               'construct supported by cited descriptions; '
                                                               'equation and magnitude assumed',
                              'arfid_nutritional_restriction_burden': 'Disorder-related clinical/behavioral '
                                                                      'construct supported by cited '
                                                                      'descriptions; equation and magnitude '
                                                                      'assumed',
                              'arfid_social_eating_interference': 'Disorder-related clinical/behavioral '
                                                                  'construct supported by cited '
                                                                  'descriptions; equation and magnitude '
                                                                  'assumed',
                              'arfid_sensory_avoidant_profile': 'Authored descriptive arithmetic composite; '
                                                                'not a validated clinical phenotype or '
                                                                'subtype',
                              'arfid_fear_avoidant_profile': 'Authored descriptive arithmetic composite; not '
                                                             'a validated clinical phenotype or subtype',
                              'arfid_low_interest_profile': 'Authored descriptive arithmetic composite; not '
                                                            'a validated clinical phenotype or subtype',
                              'arfid_restriction_function_profile': 'Authored descriptive arithmetic '
                                                                    'composite; not a validated clinical '
                                                                    'phenotype or subtype'}}


class AvoidantRestrictiveFoodIntakeDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'arfid_insular_food_integration_proxy': ['Area Id1 (Insula) left', 'Area Ig1 (Insula) left', 'insula'],
 'arfid_amygdala_food_threat_proxy': ['LB (Amygdala) left', 'amygdala'],
 'arfid_ofc_food_value_proxy': ['Area Fo4 (OFC) left', 'Area Fo3 (OFC) left', 'orbitofrontal'],
 'arfid_prefrontal_flexibility_proxy': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal']}
        self.region_descriptions = {'arfid_insular_food_integration_proxy': 'Insular parcel representative of food-sensory/body-state '
                                         'integration; a network proxy rather than an ARFID biomarker.',
 'arfid_amygdala_food_threat_proxy': 'Amygdala representative of feared eating outcomes; high values denote '
                                     'assumed threat burden rather than measured activation.',
 'arfid_ofc_food_value_proxy': 'Orbitofrontal representative of food value/motivation hypotheses; larger '
                               'values denote disturbance, not greater reward.',
 'arfid_prefrontal_flexibility_proxy': 'Prefrontal proxy for flexibility in updating food-avoidance '
                                       'learning; an assumed regulatory path.'}
        self.input_nodes = {'arfid_food_sensory_sensitivity': 'Illustrative sensitivity to food texture, taste, smell or appearance; '
                                   'not a sensory test result or a universal ARFID cause.',
 'arfid_aversive_eating_memory': 'Scenario salience of feared choking, vomiting or another aversive eating '
                                 'experience; no objective trauma-severity measure.',
 'arfid_low_food_interest_load': 'Illustrative low motivation to eat or weak appetite-related engagement; '
                                 'not a ghrelin concentration or a measured energy requirement.',
 'arfid_gut_interoceptive_discomfort': 'Scenario gastrointestinal discomfort/body-signal burden that can '
                                       'interact with food avoidance; no specific gastrointestinal '
                                       'diagnosis.',
 'arfid_avoidance_learning_strength': 'Illustrative persistence of learned avoidance of foods/eating '
                                      'contexts; not a validated conditioning parameter.',
 'arfid_feeding_regulation_support': 'Composite protective nutrition, graded learning and feeding support; '
                                     'no intervention-specific treatment effect is predicted.'}
        self.latent_nodes = {'arfid_sensory_salience_burden': 'Modeled aversive salience of food sensory features; not measured '
                                  'taste/olfactory circuit activity.',
 'arfid_food_threat_conditioning': 'Assumed learned food-threat pressure linked to feared consequences of '
                                   'eating; no laboratory conditioning result.',
 'arfid_appetite_reward_mismatch': 'Conceptual mismatch between eating motivation, bodily signals and '
                                   'nutritional need; not a proven common ARFID hormone defect.',
 'arfid_interoceptive_distress_burden': 'Modeled distress related to body sensations around eating; medical '
                                        'and learned contributions are not disentangled.'}
        self.symptom_nodes = {'arfid_restricted_variety_burden': 'Modeled restriction of accepted food variety; not a count of tolerated '
                                    'foods.',
 'arfid_low_intake_burden': 'Modeled insufficient intake pressure; not calories, weight loss or measured '
                            'nutritional deficiency.',
 'arfid_feared_eating_avoidance': 'Modeled avoidance of eating because of feared consequences; not a '
                                  'clinical phobia scale.',
 'arfid_nutritional_restriction_burden': 'Conceptual burden arising from restricted volume, variety and '
                                         'avoidance; not a measured deficiency or medical instability '
                                         'estimate.',
 'arfid_social_eating_interference': 'Assumed interference with social and everyday eating activities; not a '
                                     'validated functioning score.'}
        self.phenotype_nodes = {'arfid_sensory_avoidant_profile': 'Mean of modeled food sensory salience and restricted variety; one '
                                   'descriptive ARFID pathway, not an exclusive subtype.',
 'arfid_fear_avoidant_profile': 'Mean of modeled threat conditioning and feared-eating avoidance; pathways '
                                'can overlap.',
 'arfid_low_interest_profile': 'Mean of modeled appetite/motivation mismatch and low-intake burden; not a '
                               'hormone-based diagnosis.',
 'arfid_restriction_function_profile': 'Mean of modeled nutritional restriction and social eating '
                                       'interference; no medical or diagnostic cutoff.'}
        self.edge_table = [{'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_sensory_salience_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_food_sensory_sensitivity'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_sensory_sensitivity',
  'target': 'arfid_sensory_salience_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_food_sensory_sensitivity'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_avoidance_learning_strength',
  'target': 'arfid_sensory_salience_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_food_sensory_sensitivity'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_food_threat_conditioning',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_aversive_eating_memory'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] + "
              "0.20*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_gut_interoceptive_discomfort',
  'target': 'arfid_food_threat_conditioning',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_aversive_eating_memory'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] + "
              "0.20*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_aversive_eating_memory',
  'target': 'arfid_food_threat_conditioning',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_aversive_eating_memory'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] + "
              "0.20*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_avoidance_learning_strength',
  'target': 'arfid_food_threat_conditioning',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_aversive_eating_memory'] + "
              "0.25*inputs['arfid_avoidance_learning_strength'] + "
              "0.20*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.20*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_appetite_reward_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_low_food_interest_load'] + "
              "0.25*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_low_food_interest_load',
  'target': 'arfid_appetite_reward_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_low_food_interest_load'] + "
              "0.25*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_gut_interoceptive_discomfort',
  'target': 'arfid_appetite_reward_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_low_food_interest_load'] + "
              "0.25*inputs['arfid_gut_interoceptive_discomfort'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_interoceptive_distress_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W2889754931',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717'],
  'equation': "0.40*inputs['arfid_gut_interoceptive_discomfort'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_interoceptive_distress_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W2889754931',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717'],
  'equation': "0.40*inputs['arfid_gut_interoceptive_discomfort'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_gut_interoceptive_discomfort',
  'target': 'arfid_interoceptive_distress_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W2889754931',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717'],
  'equation': "0.40*inputs['arfid_gut_interoceptive_discomfort'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_threat_conditioning',
  'target': 'arfid_interoceptive_distress_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W2889754931',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717'],
  'equation': "0.40*inputs['arfid_gut_interoceptive_discomfort'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_insular_food_integration_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Small ARFID food-cue group imaging context; chosen atlas parcel and disturbance '
                     'equation are assumptions',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_sensory_salience_burden'] + "
              "0.25*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_interoceptive_distress_burden',
  'target': 'arfid_insular_food_integration_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Small ARFID food-cue group imaging context; chosen atlas parcel and disturbance '
                     'equation are assumptions',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_sensory_salience_burden'] + "
              "0.25*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_threat_conditioning',
  'target': 'arfid_amygdala_food_threat_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_food_threat_conditioning'] + "
              "0.25*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_interoceptive_distress_burden',
  'target': 'arfid_amygdala_food_threat_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_food_threat_conditioning'] + "
              "0.25*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_appetite_reward_mismatch',
  'target': 'arfid_ofc_food_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Small ARFID food-cue group imaging context; chosen atlas parcel and disturbance '
                     'equation are assumptions',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_appetite_reward_mismatch'] + "
              "0.25*latents['arfid_sensory_salience_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_ofc_food_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Small ARFID food-cue group imaging context; chosen atlas parcel and disturbance '
                     'equation are assumptions',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*latents['arfid_appetite_reward_mismatch'] + "
              "0.25*latents['arfid_sensory_salience_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_prefrontal_flexibility_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_avoidance_learning_strength'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_prefrontal_flexibility_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_avoidance_learning_strength'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_avoidance_learning_strength',
  'target': 'arfid_prefrontal_flexibility_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_avoidance_learning_strength'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_threat_conditioning',
  'target': 'arfid_prefrontal_flexibility_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*inputs['arfid_avoidance_learning_strength'] + "
              "0.25*latents['arfid_food_threat_conditioning'] + "
              "0.20*latents['arfid_sensory_salience_burden'] - "
              "0.15*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_restricted_variety_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_insular_food_integration_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_sensory_salience_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_insular_food_integration_proxy',
  'target': 'arfid_restricted_variety_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_insular_food_integration_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_sensory_salience_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_prefrontal_flexibility_proxy',
  'target': 'arfid_restricted_variety_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_insular_food_integration_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_sensory_salience_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_interoceptive_distress_burden',
  'target': 'arfid_low_intake_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_ofc_food_value_proxy'] + "
              "0.25*latents['arfid_appetite_reward_mismatch'] + "
              "0.20*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_ofc_food_value_proxy',
  'target': 'arfid_low_intake_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_ofc_food_value_proxy'] + "
              "0.25*latents['arfid_appetite_reward_mismatch'] + "
              "0.20*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_appetite_reward_mismatch',
  'target': 'arfid_low_intake_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_ofc_food_value_proxy'] + "
              "0.25*latents['arfid_appetite_reward_mismatch'] + "
              "0.20*latents['arfid_interoceptive_distress_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_threat_conditioning',
  'target': 'arfid_feared_eating_avoidance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_amygdala_food_threat_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_food_threat_conditioning']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_amygdala_food_threat_proxy',
  'target': 'arfid_feared_eating_avoidance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_amygdala_food_threat_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_food_threat_conditioning']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_prefrontal_flexibility_proxy',
  'target': 'arfid_feared_eating_avoidance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "0.40*regional_state['arfid_amygdala_food_threat_proxy'] + "
              "0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + "
              "0.20*latents['arfid_food_threat_conditioning']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feared_eating_avoidance',
  'target': 'arfid_nutritional_restriction_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_low_intake_burden'] + 0.25*symptoms['arfid_restricted_variety_burden'] + "
              "0.20*symptoms['arfid_feared_eating_avoidance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_low_intake_burden',
  'target': 'arfid_nutritional_restriction_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_low_intake_burden'] + 0.25*symptoms['arfid_restricted_variety_burden'] + "
              "0.20*symptoms['arfid_feared_eating_avoidance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_restricted_variety_burden',
  'target': 'arfid_nutritional_restriction_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_low_intake_burden'] + 0.25*symptoms['arfid_restricted_variety_burden'] + "
              "0.20*symptoms['arfid_feared_eating_avoidance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feeding_regulation_support',
  'target': 'arfid_social_eating_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_restricted_variety_burden'] + "
              "0.25*symptoms['arfid_feared_eating_avoidance'] + 0.20*symptoms['arfid_low_intake_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_low_intake_burden',
  'target': 'arfid_social_eating_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_restricted_variety_burden'] + "
              "0.25*symptoms['arfid_feared_eating_avoidance'] + 0.20*symptoms['arfid_low_intake_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_restricted_variety_burden',
  'target': 'arfid_social_eating_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_restricted_variety_burden'] + "
              "0.25*symptoms['arfid_feared_eating_avoidance'] + 0.20*symptoms['arfid_low_intake_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feared_eating_avoidance',
  'target': 'arfid_social_eating_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "0.35*symptoms['arfid_restricted_variety_burden'] + "
              "0.25*symptoms['arfid_feared_eating_avoidance'] + 0.20*symptoms['arfid_low_intake_burden'] - "
              "0.10*inputs['arfid_feeding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_sensory_salience_burden',
  'target': 'arfid_sensory_avoidant_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_sensory_salience_burden'],symptoms['arfid_restricted_variety_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_restricted_variety_burden',
  'target': 'arfid_sensory_avoidant_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3011027090',
                 'https://openalex.org/W4394056716',
                 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_sensory_salience_burden'],symptoms['arfid_restricted_variety_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_food_threat_conditioning',
  'target': 'arfid_fear_avoidant_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_food_threat_conditioning'],symptoms['arfid_feared_eating_avoidance']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_feared_eating_avoidance',
  'target': 'arfid_fear_avoidant_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_food_threat_conditioning'],symptoms['arfid_feared_eating_avoidance']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_appetite_reward_mismatch',
  'target': 'arfid_low_interest_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_appetite_reward_mismatch'],symptoms['arfid_low_intake_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_low_intake_burden',
  'target': 'arfid_low_interest_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3136715552', 'https://openalex.org/W3119439174'],
  'equation': "self._mean([latents['arfid_appetite_reward_mismatch'],symptoms['arfid_low_intake_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_nutritional_restriction_burden',
  'target': 'arfid_restriction_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "self._mean([symptoms['arfid_nutritional_restriction_burden'],symptoms['arfid_social_eating_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'arfid_social_eating_interference',
  'target': 'arfid_restriction_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2511265647',
                 'https://openalex.org/W4406102841',
                 'https://openalex.org/W4200064952',
                 'https://openalex.org/W4210817600',
                 'https://openalex.org/W3205375717',
                 'https://openalex.org/W3119439174',
                 'https://openalex.org/W4404527583'],
  'equation': "self._mean([symptoms['arfid_nutritional_restriction_burden'],symptoms['arfid_social_eating_interference']])",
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
        arfid_food_sensory_sensitivity: float = 0.5,
        arfid_aversive_eating_memory: float = 0.5,
        arfid_low_food_interest_load: float = 0.5,
        arfid_gut_interoceptive_discomfort: float = 0.25,
        arfid_avoidance_learning_strength: float = 0.5,
        arfid_feeding_regulation_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Avoidant/Restrictive Food Intake Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'arfid_food_sensory_sensitivity': self._clip01(arfid_food_sensory_sensitivity),
            'arfid_aversive_eating_memory': self._clip01(arfid_aversive_eating_memory),
            'arfid_low_food_interest_load': self._clip01(arfid_low_food_interest_load),
            'arfid_gut_interoceptive_discomfort': self._clip01(arfid_gut_interoceptive_discomfort),
            'arfid_avoidance_learning_strength': self._clip01(arfid_avoidance_learning_strength),
            'arfid_feeding_regulation_support': self._clip01(arfid_feeding_regulation_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['arfid_sensory_salience_burden'] = self._clip01(0.40*inputs['arfid_food_sensory_sensitivity'] + 0.25*inputs['arfid_avoidance_learning_strength'] - 0.20*inputs['arfid_feeding_regulation_support'])
        latents['arfid_food_threat_conditioning'] = self._clip01(0.40*inputs['arfid_aversive_eating_memory'] + 0.25*inputs['arfid_avoidance_learning_strength'] + 0.20*inputs['arfid_gut_interoceptive_discomfort'] - 0.20*inputs['arfid_feeding_regulation_support'])
        latents['arfid_appetite_reward_mismatch'] = self._clip01(0.40*inputs['arfid_low_food_interest_load'] + 0.25*inputs['arfid_gut_interoceptive_discomfort'] - 0.15*inputs['arfid_feeding_regulation_support'])
        latents['arfid_interoceptive_distress_burden'] = self._clip01(0.40*inputs['arfid_gut_interoceptive_discomfort'] + 0.25*latents['arfid_food_threat_conditioning'] + 0.20*latents['arfid_sensory_salience_burden'] - 0.10*inputs['arfid_feeding_regulation_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['arfid_insular_food_integration_proxy'] = self._clip01(0.40*latents['arfid_sensory_salience_burden'] + 0.25*latents['arfid_interoceptive_distress_burden'])
        regional_state['arfid_amygdala_food_threat_proxy'] = self._clip01(0.40*latents['arfid_food_threat_conditioning'] + 0.25*latents['arfid_interoceptive_distress_burden'])
        regional_state['arfid_ofc_food_value_proxy'] = self._clip01(0.40*latents['arfid_appetite_reward_mismatch'] + 0.25*latents['arfid_sensory_salience_burden'])
        regional_state['arfid_prefrontal_flexibility_proxy'] = self._clip01(0.40*inputs['arfid_avoidance_learning_strength'] + 0.25*latents['arfid_food_threat_conditioning'] + 0.20*latents['arfid_sensory_salience_burden'] - 0.15*inputs['arfid_feeding_regulation_support'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['arfid_restricted_variety_burden'] = self._clip01(0.40*regional_state['arfid_insular_food_integration_proxy'] + 0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + 0.20*latents['arfid_sensory_salience_burden'])
        symptoms['arfid_low_intake_burden'] = self._clip01(0.40*regional_state['arfid_ofc_food_value_proxy'] + 0.25*latents['arfid_appetite_reward_mismatch'] + 0.20*latents['arfid_interoceptive_distress_burden'])
        symptoms['arfid_feared_eating_avoidance'] = self._clip01(0.40*regional_state['arfid_amygdala_food_threat_proxy'] + 0.25*regional_state['arfid_prefrontal_flexibility_proxy'] + 0.20*latents['arfid_food_threat_conditioning'])
        symptoms['arfid_nutritional_restriction_burden'] = self._clip01(0.35*symptoms['arfid_low_intake_burden'] + 0.25*symptoms['arfid_restricted_variety_burden'] + 0.20*symptoms['arfid_feared_eating_avoidance'])
        symptoms['arfid_social_eating_interference'] = self._clip01(0.35*symptoms['arfid_restricted_variety_burden'] + 0.25*symptoms['arfid_feared_eating_avoidance'] + 0.20*symptoms['arfid_low_intake_burden'] - 0.10*inputs['arfid_feeding_regulation_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['arfid_sensory_avoidant_profile'] = self._clip01(self._mean([latents['arfid_sensory_salience_burden'],symptoms['arfid_restricted_variety_burden']]))
        phenotypes['arfid_fear_avoidant_profile'] = self._clip01(self._mean([latents['arfid_food_threat_conditioning'],symptoms['arfid_feared_eating_avoidance']]))
        phenotypes['arfid_low_interest_profile'] = self._clip01(self._mean([latents['arfid_appetite_reward_mismatch'],symptoms['arfid_low_intake_burden']]))
        phenotypes['arfid_restriction_function_profile'] = self._clip01(self._mean([symptoms['arfid_nutritional_restriction_burden'],symptoms['arfid_social_eating_interference']]))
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
    model = AvoidantRestrictiveFoodIntakeDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
