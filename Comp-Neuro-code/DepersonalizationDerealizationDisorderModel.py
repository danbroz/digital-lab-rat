# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Depersonalization/Derealization Disorder: source-grounded mechanistic research scaffold.

Stress-linked emotional overmodulation, interoceptive mismatch and self/context integration hypotheses feed distinct bodily detachment, environmental unreality and emotional-numbing outputs. These are uncertain mechanisms rather than established biomarkers; intact reality testing is a clinical distinction, not a simulated result.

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
DEFAULT_GENE_PANEL = ['COMT', 'SLC6A4', 'HTR2A', 'NR3C1', 'GABRA1', 'GRIN2B']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 57,
 'chapter_file': '057_depersonalization_derealization_disorder.md',
 'chapter_path': 'chapters/057_depersonalization_derealization_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['Frontolimbic inhibition, interoception and bodily-self accounts are hypotheses with small '
                 'heterogeneous studies, not established universal causes.',
                 'Reality testing, neurological/substance exclusions, duration and clinically significant '
                 'distress are not inferred from numerical outputs.',
                 'Gene panel contains broad pathway anchors; no reliable DPDR-specific genetic diagnostic '
                 'panel is known from these sources.',
                 'The static model cannot distinguish transient depersonalization, DPDR disorder and '
                 'dissociation accompanying another condition.'],
 'retrieval_file': 'depersonalization_derealization_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W2342390910',
                       'title': 'Cognitive-Affective Neuroscience of Depersonalization',
                       'doi': 'https://doi.org/10.1017/s109285290002352x',
                       'record_year': 2009,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2418555174',
                       'title': 'Depersonalization-derealization syndrome induced by reboxetine',
                       'doi': 'https://doi.org/10.4414/smw.2003.10195',
                       'record_year': 2003,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4284664302',
                       'title': '“Robbed of my life”: The Felt Loss of Familiar and Engaged Presence in '
                                'Depersonalization/Derealization Disorder',
                       'doi': 'https://doi.org/10.1163/15691624-20221398',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4401925184',
                       'title': 'Disconnecting from my heartbeat: About a case of derealization in a '
                                'critically ill patient',
                       'doi': 'https://doi.org/10.1192/j.eurpsy.2024.869',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3131145484',
                       'title': 'Depersonalization - derealization syndrome: A case report',
                       'doi': 'https://doi.org/10.18231/j.tjp.2020.038',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2592151868',
                       'title': 'Vestibular Function and Depersonalization/Derealization Symptoms',
                       'doi': 'https://doi.org/10.1163/22134808-00002480',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4301790886',
                       'title': 'Depersonalization/Derealization Disorder',
                       'doi': 'https://doi.org/10.4324/9781003057314-29',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4381486067',
                       'title': 'Depersonalization/Derealization Disorder: Symptomatology in Drug Induced '
                                'Psychopathology',
                       'doi': 'https://doi.org/10.15760/honors.1426',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4411493942',
                       'title': 'A Case of Depersonalization-Derealization Disorder',
                       'doi': 'https://doi.org/10.1192/bjo.2025.10752',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2126106316',
                       'title': 'Depersonalization and Allied Disturbances in Childhood',
                       'doi': 'https://doi.org/10.1192/bjp.104.435.472',
                       'record_year': 1958,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2118165537',
                       'title': 'The Depersonalization Syndrome',
                       'doi': 'https://doi.org/10.1192/bjp.93.390.62',
                       'record_year': 1947,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4211231674',
                       'title': 'Dissociative Disorders',
                       'doi': 'https://doi.org/10.1002/9781118753378.ch61',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2097198545',
                       'title': 'Somatoform Dissociation',
                       'doi': 'https://doi.org/10.1300/j229v01n04_02',
                       'record_year': 2001,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4246378990',
                       'title': 'Depersonalization',
                       'doi': 'https://doi.org/10.1017/cbo9780511730023',
                       'record_year': 2009,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4360617306',
                       'title': 'Strangers to Ourselves',
                       'doi': 'https://doi.org/10.1093/oso/9780197622445.003.0001',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4360617247',
                       'title': 'Making the Diagnosis',
                       'doi': 'https://doi.org/10.1093/oso/9780197622445.003.0004',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3158807158',
                       'title': '“This Is Not the Original Timeline”: A Case Report of an Extended '
                                'Dissociative Episode in a Healthy Young Male Accompanied with Severe '
                                'Decline in Mental State',
                       'doi': 'https://doi.org/10.1155/2021/6619579',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2614942140',
                       'title': 'Dissociative Disorders in DSM-5',
                       'doi': 'https://doi.org/10.1146/annurev-clinpsy-050212-185531',
                       'record_year': 2013,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4404389635',
                       'title': 'Psychological management of dissociative disorder',
                       'doi': 'https://doi.org/10.4103/ipj.ipj_131_24',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2503148385',
                       'title': 'Acute stress reactions',
                       'doi': 'https://doi.org/10.1093/med/9780199696758.003.0092',
                       'record_year': 2012,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4212764853',
                       'title': 'Dissociative Disorders',
                       'doi': 'https://doi.org/10.1146/annurev.clinpsy.1.102803.143925',
                       'record_year': 2004,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W195822930',
                       'title': '[Chronic depersonalisation following cannabis use].',
                       'doi': '',
                       'record_year': 2005,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4360617299',
                       'title': 'Differential Diagnosis',
                       'doi': 'https://doi.org/10.1093/oso/9780197622445.003.0005',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2030390151',
                       'title': 'DISSOCIATIVE SYMPTOM DISORDERS IN ADVANCED NURSING PRACTICE: BACKGROUND, '
                                'TREATMENT, AND INSTRUMENTATION TO ASSESS SYMPTOMS',
                       'doi': 'https://doi.org/10.1080/01612840701522085',
                       'record_year': 2007,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1607712518',
                       'title': 'Dissociative Disorders',
                       'doi': 'https://doi.org/10.1017/cbo9780511605406.019',
                       'record_year': 2001,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4389836147',
                       'title': 'Dissociative Disorders',
                       'doi': 'https://doi.org/10.1002/9781394259465.ch9',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4353072292',
                       'title': 'Obsessive-compulsive symptoms and dissociative experiences: Suggested '
                                'underlying mechanisms and implications for science and practice',
                       'doi': 'https://doi.org/10.3389/fpsyg.2023.1132800',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3215289461',
                       'title': 'Anxiety-related Symptoms following the Sporadic Use of Ecstasy – A Case '
                                'Study',
                       'doi': 'https://doi.org/10.1080/02791072.2021.2006372',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1547234935',
                       'title': 'Medication-associated Depersonalization Symptoms: Report of Transient '
                                'Depersonalization Symptoms Induced by Minocycline',
                       'doi': 'https://doi.org/10.1097/01.smj.0000083857.98870.98',
                       'record_year': 2004,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W20261161',
                       'title': 'Prolonged depersonalization after marijuana use',
                       'doi': 'https://doi.org/10.1176/ajp.138.2.231',
                       'record_year': 1981,
                       'evidence_read': 'local/cached abstract'}],
 'cited_source_ids': ['https://openalex.org/W2342390910',
                      'https://openalex.org/W2418555174',
                      'https://openalex.org/W4284664302',
                      'https://openalex.org/W4401925184',
                      'https://openalex.org/W3131145484',
                      'https://openalex.org/W2592151868',
                      'https://openalex.org/W4301790886',
                      'https://openalex.org/W4381486067',
                      'https://openalex.org/W4411493942',
                      'https://openalex.org/W2126106316',
                      'https://openalex.org/W2118165537',
                      'https://openalex.org/W4211231674',
                      'https://openalex.org/W2097198545',
                      'https://openalex.org/W4246378990',
                      'https://openalex.org/W4360617306',
                      'https://openalex.org/W4360617247',
                      'https://openalex.org/W3158807158',
                      'https://openalex.org/W2614942140',
                      'https://openalex.org/W4404389635',
                      'https://openalex.org/W2503148385',
                      'https://openalex.org/W4212764853',
                      'https://openalex.org/W195822930',
                      'https://openalex.org/W4360617299',
                      'https://openalex.org/W2030390151',
                      'https://openalex.org/W1607712518',
                      'https://openalex.org/W4389836147',
                      'https://openalex.org/W4353072292',
                      'https://openalex.org/W3215289461',
                      'https://openalex.org/W1547234935',
                      'https://openalex.org/W20261161'],
 'control_directions': {'dpdr_stress_alarm_load': {'direction': 'increasing',
                                                   'target_phenotypes': ['dpdr_depersonalization_profile',
                                                                         'dpdr_derealization_profile',
                                                                         'dpdr_detachment_distress_profile']},
                        'dpdr_dissociative_susceptibility': {'direction': 'increasing',
                                                             'target_phenotypes': ['dpdr_depersonalization_profile',
                                                                                   'dpdr_derealization_profile',
                                                                                   'dpdr_detachment_distress_profile']},
                        'dpdr_interoceptive_mismatch_load': {'direction': 'increasing',
                                                             'target_phenotypes': ['dpdr_depersonalization_profile',
                                                                                   'dpdr_derealization_profile',
                                                                                   'dpdr_detachment_distress_profile']},
                        'dpdr_sleep_attention_disruption': {'direction': 'increasing',
                                                            'target_phenotypes': ['dpdr_depersonalization_profile',
                                                                                  'dpdr_derealization_profile',
                                                                                  'dpdr_detachment_distress_profile']},
                        'dpdr_grounding_regulation_support': {'direction': 'decreasing',
                                                              'target_phenotypes': ['dpdr_depersonalization_profile',
                                                                                    'dpdr_derealization_profile',
                                                                                    'dpdr_detachment_distress_profile']}},
 'gene_panel_scope': 'Exploratory historical/general pathway reference panel; no claim that these genes '
                     'define this disorder or constitute a validated diagnostic association panel',
 'equation_evidence_status': {'dpdr_emotional_overmodulation': 'DPDR review/theoretical integration '
                                                               'hypothesis; not an established universal '
                                                               'cause or fitted parameter',
                              'dpdr_body_self_integration_burden': 'DPDR review/theoretical integration '
                                                                   'hypothesis; not an established universal '
                                                                   'cause or fitted parameter',
                              'dpdr_autonomic_emotion_decoupling': 'DPDR review/theoretical integration '
                                                                   'hypothesis; not an established universal '
                                                                   'cause or fitted parameter',
                              'dpdr_context_attention_burden': 'DPDR review/theoretical integration '
                                                               'hypothesis; not an established universal '
                                                               'cause or fitted parameter',
                              'dpdr_insular_integration_proxy': 'Regional/network proxy extrapolated from '
                                                                'qualitative systems-level biology; no '
                                                                'measured disease coefficient',
                              'dpdr_frontolimbic_modulation_proxy': 'Regional/network proxy extrapolated '
                                                                    'from qualitative systems-level biology; '
                                                                    'no measured disease coefficient',
                              'dpdr_amygdala_emotional_signaling_proxy': 'Regional/network proxy '
                                                                         'extrapolated from qualitative '
                                                                         'systems-level biology; no measured '
                                                                         'disease coefficient',
                              'dpdr_temporoparietal_self_proxy': 'Regional/network proxy extrapolated from '
                                                                 'qualitative systems-level biology; no '
                                                                 'measured disease coefficient',
                              'dpdr_hippocampal_context_proxy': 'Regional/network proxy extrapolated from '
                                                                'qualitative systems-level biology; no '
                                                                'measured disease coefficient',
                              'dpdr_bodily_detachment_burden': 'Disorder-related clinical/behavioral '
                                                               'construct supported by cited descriptions; '
                                                               'equation and magnitude assumed',
                              'dpdr_environmental_unreality_burden': 'Disorder-related clinical/behavioral '
                                                                     'construct supported by cited '
                                                                     'descriptions; equation and magnitude '
                                                                     'assumed',
                              'dpdr_emotional_numbing_burden': 'Disorder-related clinical/behavioral '
                                                               'construct supported by cited descriptions; '
                                                               'equation and magnitude assumed',
                              'dpdr_self_monitoring_distress': 'Disorder-related clinical/behavioral '
                                                               'construct supported by cited descriptions; '
                                                               'equation and magnitude assumed',
                              'dpdr_depersonalization_profile': 'Authored descriptive arithmetic composite; '
                                                                'not a validated clinical phenotype or '
                                                                'subtype',
                              'dpdr_derealization_profile': 'Authored descriptive arithmetic composite; not '
                                                            'a validated clinical phenotype or subtype',
                              'dpdr_detachment_distress_profile': 'Authored descriptive arithmetic '
                                                                  'composite; not a validated clinical '
                                                                  'phenotype or subtype'}}


class DepersonalizationDerealizationDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'dpdr_insular_integration_proxy': ['Area Id1 (Insula) left', 'Area Ig1 (Insula) left', 'insula'],
 'dpdr_frontolimbic_modulation_proxy': ['Area p32 (pACC) left', 'Area s32 (sACC) left', 'medial prefrontal'],
 'dpdr_amygdala_emotional_signaling_proxy': ['LB (Amygdala) left', 'amygdala'],
 'dpdr_temporoparietal_self_proxy': ['Area PFm (IPL) left', 'Area PGa (IPL) left', 'inferior parietal'],
 'dpdr_hippocampal_context_proxy': ['CA1 (Hippocampus) left', 'hippocampus']}
        self.region_descriptions = {'dpdr_insular_integration_proxy': 'Insular parcel representative for embodied feeling/integration '
                                   'hypotheses; larger means modeled disturbance, not increased insula '
                                   'activity.',
 'dpdr_frontolimbic_modulation_proxy': 'Medial prefrontal representative of frontolimbic modulation '
                                       'hypotheses; broad network proxy rather than a diagnostic '
                                       'localization.',
 'dpdr_amygdala_emotional_signaling_proxy': 'Amygdala representative of disturbed emotional signaling; a '
                                            'high burden can describe blunted felt emotion and does not '
                                            'imply hyperactivation.',
 'dpdr_temporoparietal_self_proxy': 'Inferior parietal proxy for broad temporoparietal bodily-self '
                                    'integration; exploratory localization, not a precise TPJ biomarker.',
 'dpdr_hippocampal_context_proxy': 'Hippocampal representative of contextual integration hypotheses; no '
                                   'hippocampal injury or memory deficit is inferred.'}
        self.input_nodes = {'dpdr_stress_alarm_load': 'Illustrative stress/anxiety activation relevant to dissociative experiences; not '
                           'cortisol, trauma severity or a diagnosis.',
 'dpdr_dissociative_susceptibility': 'Composite scenario susceptibility to detachment experiences; no '
                                     'genotype, personality score or disease probability.',
 'dpdr_interoceptive_mismatch_load': 'Illustrative mismatch in integrating bodily signals with felt '
                                     'self-experience; not a measured sensory or cardiac abnormality.',
 'dpdr_sleep_attention_disruption': 'Scenario burden of disturbed sleep and attention that can accompany or '
                                    'aggravate dissociative experiences.',
 'dpdr_grounding_regulation_support': 'Composite protective grounding, attentional regulation and '
                                      'psychological support; no proven treatment effect size is predicted.'}
        self.latent_nodes = {'dpdr_emotional_overmodulation': 'Hypothesized excessive top-down dampening of emotional responses in '
                                  'detachment; not demonstrated in every person with DPDR.',
 'dpdr_body_self_integration_burden': 'Assumed burden integrating interoceptive, sensory and embodied '
                                      'self-information; no objective self-processing biomarker.',
 'dpdr_autonomic_emotion_decoupling': 'Hypothesized mismatch between physiological arousal and subjective '
                                      'emotional feeling; not a measured autonomic response.',
 'dpdr_context_attention_burden': 'Assumed burden on sustained context and attention accompanying unreality; '
                                  'not a memory disorder or psychosis mechanism.'}
        self.symptom_nodes = {'dpdr_bodily_detachment_burden': 'Illustrative intensity of feeling detached from body or self; not a '
                                  'clinical depersonalization questionnaire score.',
 'dpdr_environmental_unreality_burden': 'Modeled felt unreality or unfamiliarity of surroundings; not a loss '
                                        'of reality testing or a psychosis probability.',
 'dpdr_emotional_numbing_burden': 'Modeled reduction in felt emotional immediacy; not a measured limbic '
                                  'response or a depression diagnosis.',
 'dpdr_self_monitoring_distress': 'Assumed distress and attention directed toward detachment/unreality; '
                                  'symptom monitoring is not a universal causal explanation.'}
        self.phenotype_nodes = {'dpdr_depersonalization_profile': 'Mean of modeled bodily detachment and emotional numbing; does not '
                                   'diagnose depersonalization.',
 'dpdr_derealization_profile': 'Environmental-unreality scenario summary; does not diagnose derealization.',
 'dpdr_detachment_distress_profile': 'Mean of modeled detachment, unreality, numbing and distress burdens; '
                                     'no validated cutoff or severity scale.'}
        self.edge_table = [{'source': 'dpdr_grounding_regulation_support',
  'target': 'dpdr_emotional_overmodulation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*inputs['dpdr_stress_alarm_load'] + 0.25*inputs['dpdr_dissociative_susceptibility'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_stress_alarm_load',
  'target': 'dpdr_emotional_overmodulation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*inputs['dpdr_stress_alarm_load'] + 0.25*inputs['dpdr_dissociative_susceptibility'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_dissociative_susceptibility',
  'target': 'dpdr_emotional_overmodulation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*inputs['dpdr_stress_alarm_load'] + 0.25*inputs['dpdr_dissociative_susceptibility'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_grounding_regulation_support',
  'target': 'dpdr_body_self_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*inputs['dpdr_interoceptive_mismatch_load'] + "
              "0.25*inputs['dpdr_dissociative_susceptibility'] + "
              "0.20*inputs['dpdr_sleep_attention_disruption'] - "
              "0.20*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_sleep_attention_disruption',
  'target': 'dpdr_body_self_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*inputs['dpdr_interoceptive_mismatch_load'] + "
              "0.25*inputs['dpdr_dissociative_susceptibility'] + "
              "0.20*inputs['dpdr_sleep_attention_disruption'] - "
              "0.20*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_interoceptive_mismatch_load',
  'target': 'dpdr_body_self_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*inputs['dpdr_interoceptive_mismatch_load'] + "
              "0.25*inputs['dpdr_dissociative_susceptibility'] + "
              "0.20*inputs['dpdr_sleep_attention_disruption'] - "
              "0.20*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_dissociative_susceptibility',
  'target': 'dpdr_body_self_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*inputs['dpdr_interoceptive_mismatch_load'] + "
              "0.25*inputs['dpdr_dissociative_susceptibility'] + "
              "0.20*inputs['dpdr_sleep_attention_disruption'] - "
              "0.20*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_grounding_regulation_support',
  'target': 'dpdr_autonomic_emotion_decoupling',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W2418555174',
                 'https://openalex.org/W4401925184'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + "
              "0.25*inputs['dpdr_interoceptive_mismatch_load'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_stress_alarm_load',
  'target': 'dpdr_autonomic_emotion_decoupling',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W2418555174',
                 'https://openalex.org/W4401925184'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + "
              "0.25*inputs['dpdr_interoceptive_mismatch_load'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_overmodulation',
  'target': 'dpdr_autonomic_emotion_decoupling',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W2418555174',
                 'https://openalex.org/W4401925184'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + "
              "0.25*inputs['dpdr_interoceptive_mismatch_load'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_interoceptive_mismatch_load',
  'target': 'dpdr_autonomic_emotion_decoupling',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W2418555174',
                 'https://openalex.org/W4401925184'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + "
              "0.25*inputs['dpdr_interoceptive_mismatch_load'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_grounding_regulation_support',
  'target': 'dpdr_context_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*inputs['dpdr_sleep_attention_disruption'] + "
              "0.25*latents['dpdr_body_self_integration_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_stress_alarm_load',
  'target': 'dpdr_context_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*inputs['dpdr_sleep_attention_disruption'] + "
              "0.25*latents['dpdr_body_self_integration_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_sleep_attention_disruption',
  'target': 'dpdr_context_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*inputs['dpdr_sleep_attention_disruption'] + "
              "0.25*latents['dpdr_body_self_integration_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_body_self_integration_burden',
  'target': 'dpdr_context_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'DPDR review/theoretical integration hypothesis; not an established universal cause or '
                     'fitted parameter',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*inputs['dpdr_sleep_attention_disruption'] + "
              "0.25*latents['dpdr_body_self_integration_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - "
              "0.15*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_body_self_integration_burden',
  'target': 'dpdr_insular_integration_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*latents['dpdr_body_self_integration_burden'] + "
              "0.25*latents['dpdr_autonomic_emotion_decoupling']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_autonomic_emotion_decoupling',
  'target': 'dpdr_insular_integration_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4401925184',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868'],
  'equation': "0.40*latents['dpdr_body_self_integration_burden'] + "
              "0.25*latents['dpdr_autonomic_emotion_decoupling']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_overmodulation',
  'target': 'dpdr_frontolimbic_modulation_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + 0.25*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_context_attention_burden',
  'target': 'dpdr_frontolimbic_modulation_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*latents['dpdr_emotional_overmodulation'] + 0.25*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_autonomic_emotion_decoupling',
  'target': 'dpdr_amygdala_emotional_signaling_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*latents['dpdr_autonomic_emotion_decoupling'] + "
              "0.25*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_overmodulation',
  'target': 'dpdr_amygdala_emotional_signaling_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*latents['dpdr_autonomic_emotion_decoupling'] + "
              "0.25*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_body_self_integration_burden',
  'target': 'dpdr_temporoparietal_self_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "0.40*latents['dpdr_body_self_integration_burden'] + "
              "0.25*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_context_attention_burden',
  'target': 'dpdr_temporoparietal_self_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "0.40*latents['dpdr_body_self_integration_burden'] + "
              "0.25*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_context_attention_burden',
  'target': 'dpdr_hippocampal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*latents['dpdr_context_attention_burden'] + 0.25*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_overmodulation',
  'target': 'dpdr_hippocampal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*latents['dpdr_context_attention_burden'] + 0.25*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_body_self_integration_burden',
  'target': 'dpdr_bodily_detachment_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "0.40*regional_state['dpdr_insular_integration_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_body_self_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_insular_integration_proxy',
  'target': 'dpdr_bodily_detachment_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "0.40*regional_state['dpdr_insular_integration_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_body_self_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_temporoparietal_self_proxy',
  'target': 'dpdr_bodily_detachment_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "0.40*regional_state['dpdr_insular_integration_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_body_self_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_context_attention_burden',
  'target': 'dpdr_environmental_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*regional_state['dpdr_hippocampal_context_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_hippocampal_context_proxy',
  'target': 'dpdr_environmental_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*regional_state['dpdr_hippocampal_context_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_temporoparietal_self_proxy',
  'target': 'dpdr_environmental_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "0.40*regional_state['dpdr_hippocampal_context_proxy'] + "
              "0.25*regional_state['dpdr_temporoparietal_self_proxy'] + "
              "0.20*latents['dpdr_context_attention_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_overmodulation',
  'target': 'dpdr_emotional_numbing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*regional_state['dpdr_amygdala_emotional_signaling_proxy'] + "
              "0.25*regional_state['dpdr_frontolimbic_modulation_proxy'] + "
              "0.20*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_amygdala_emotional_signaling_proxy',
  'target': 'dpdr_emotional_numbing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*regional_state['dpdr_amygdala_emotional_signaling_proxy'] + "
              "0.25*regional_state['dpdr_frontolimbic_modulation_proxy'] + "
              "0.20*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_frontolimbic_modulation_proxy',
  'target': 'dpdr_emotional_numbing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2614942140'],
  'equation': "0.40*regional_state['dpdr_amygdala_emotional_signaling_proxy'] + "
              "0.25*regional_state['dpdr_frontolimbic_modulation_proxy'] + "
              "0.20*latents['dpdr_emotional_overmodulation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_grounding_regulation_support',
  'target': 'dpdr_self_monitoring_distress',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "0.35*symptoms['dpdr_bodily_detachment_burden'] + "
              "0.25*symptoms['dpdr_environmental_unreality_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] "
              "- 0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_stress_alarm_load',
  'target': 'dpdr_self_monitoring_distress',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "0.35*symptoms['dpdr_bodily_detachment_burden'] + "
              "0.25*symptoms['dpdr_environmental_unreality_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] "
              "- 0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_bodily_detachment_burden',
  'target': 'dpdr_self_monitoring_distress',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "0.35*symptoms['dpdr_bodily_detachment_burden'] + "
              "0.25*symptoms['dpdr_environmental_unreality_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] "
              "- 0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_environmental_unreality_burden',
  'target': 'dpdr_self_monitoring_distress',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "0.35*symptoms['dpdr_bodily_detachment_burden'] + "
              "0.25*symptoms['dpdr_environmental_unreality_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] "
              "- 0.10*inputs['dpdr_grounding_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_bodily_detachment_burden',
  'target': 'dpdr_depersonalization_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'],symptoms['dpdr_emotional_numbing_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_numbing_burden',
  'target': 'dpdr_depersonalization_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W3131145484',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W2097198545'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'],symptoms['dpdr_emotional_numbing_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_environmental_unreality_burden',
  'target': 'dpdr_derealization_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2342390910',
                 'https://openalex.org/W4284664302',
                 'https://openalex.org/W2592151868',
                 'https://openalex.org/W4360617299'],
  'equation': "symptoms['dpdr_environmental_unreality_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_bodily_detachment_burden',
  'target': 'dpdr_detachment_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'], "
              "symptoms['dpdr_environmental_unreality_burden'], symptoms['dpdr_emotional_numbing_burden'], "
              "symptoms['dpdr_self_monitoring_distress']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_environmental_unreality_burden',
  'target': 'dpdr_detachment_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'], "
              "symptoms['dpdr_environmental_unreality_burden'], symptoms['dpdr_emotional_numbing_burden'], "
              "symptoms['dpdr_self_monitoring_distress']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_emotional_numbing_burden',
  'target': 'dpdr_detachment_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'], "
              "symptoms['dpdr_environmental_unreality_burden'], symptoms['dpdr_emotional_numbing_burden'], "
              "symptoms['dpdr_self_monitoring_distress']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'dpdr_self_monitoring_distress',
  'target': 'dpdr_detachment_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4301790886',
                 'https://openalex.org/W4246378990',
                 'https://openalex.org/W4404389635',
                 'https://openalex.org/W195822930'],
  'equation': "self._mean([symptoms['dpdr_bodily_detachment_burden'], "
              "symptoms['dpdr_environmental_unreality_burden'], symptoms['dpdr_emotional_numbing_burden'], "
              "symptoms['dpdr_self_monitoring_distress']])",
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
        dpdr_stress_alarm_load: float = 0.5,
        dpdr_dissociative_susceptibility: float = 0.5,
        dpdr_interoceptive_mismatch_load: float = 0.5,
        dpdr_sleep_attention_disruption: float = 0.25,
        dpdr_grounding_regulation_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Depersonalization/Derealization Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'dpdr_stress_alarm_load': self._clip01(dpdr_stress_alarm_load),
            'dpdr_dissociative_susceptibility': self._clip01(dpdr_dissociative_susceptibility),
            'dpdr_interoceptive_mismatch_load': self._clip01(dpdr_interoceptive_mismatch_load),
            'dpdr_sleep_attention_disruption': self._clip01(dpdr_sleep_attention_disruption),
            'dpdr_grounding_regulation_support': self._clip01(dpdr_grounding_regulation_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['dpdr_emotional_overmodulation'] = self._clip01(0.40*inputs['dpdr_stress_alarm_load'] + 0.25*inputs['dpdr_dissociative_susceptibility'] - 0.15*inputs['dpdr_grounding_regulation_support'])
        latents['dpdr_body_self_integration_burden'] = self._clip01(0.40*inputs['dpdr_interoceptive_mismatch_load'] + 0.25*inputs['dpdr_dissociative_susceptibility'] + 0.20*inputs['dpdr_sleep_attention_disruption'] - 0.20*inputs['dpdr_grounding_regulation_support'])
        latents['dpdr_autonomic_emotion_decoupling'] = self._clip01(0.40*latents['dpdr_emotional_overmodulation'] + 0.25*inputs['dpdr_interoceptive_mismatch_load'] + 0.20*inputs['dpdr_stress_alarm_load'] - 0.10*inputs['dpdr_grounding_regulation_support'])
        latents['dpdr_context_attention_burden'] = self._clip01(0.40*inputs['dpdr_sleep_attention_disruption'] + 0.25*latents['dpdr_body_self_integration_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - 0.15*inputs['dpdr_grounding_regulation_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['dpdr_insular_integration_proxy'] = self._clip01(0.40*latents['dpdr_body_self_integration_burden'] + 0.25*latents['dpdr_autonomic_emotion_decoupling'])
        regional_state['dpdr_frontolimbic_modulation_proxy'] = self._clip01(0.40*latents['dpdr_emotional_overmodulation'] + 0.25*latents['dpdr_context_attention_burden'])
        regional_state['dpdr_amygdala_emotional_signaling_proxy'] = self._clip01(0.40*latents['dpdr_autonomic_emotion_decoupling'] + 0.25*latents['dpdr_emotional_overmodulation'])
        regional_state['dpdr_temporoparietal_self_proxy'] = self._clip01(0.40*latents['dpdr_body_self_integration_burden'] + 0.25*latents['dpdr_context_attention_burden'])
        regional_state['dpdr_hippocampal_context_proxy'] = self._clip01(0.40*latents['dpdr_context_attention_burden'] + 0.25*latents['dpdr_emotional_overmodulation'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['dpdr_bodily_detachment_burden'] = self._clip01(0.40*regional_state['dpdr_insular_integration_proxy'] + 0.25*regional_state['dpdr_temporoparietal_self_proxy'] + 0.20*latents['dpdr_body_self_integration_burden'])
        symptoms['dpdr_environmental_unreality_burden'] = self._clip01(0.40*regional_state['dpdr_hippocampal_context_proxy'] + 0.25*regional_state['dpdr_temporoparietal_self_proxy'] + 0.20*latents['dpdr_context_attention_burden'])
        symptoms['dpdr_emotional_numbing_burden'] = self._clip01(0.40*regional_state['dpdr_amygdala_emotional_signaling_proxy'] + 0.25*regional_state['dpdr_frontolimbic_modulation_proxy'] + 0.20*latents['dpdr_emotional_overmodulation'])
        symptoms['dpdr_self_monitoring_distress'] = self._clip01(0.35*symptoms['dpdr_bodily_detachment_burden'] + 0.25*symptoms['dpdr_environmental_unreality_burden'] + 0.20*inputs['dpdr_stress_alarm_load'] - 0.10*inputs['dpdr_grounding_regulation_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['dpdr_depersonalization_profile'] = self._clip01(self._mean([symptoms['dpdr_bodily_detachment_burden'],symptoms['dpdr_emotional_numbing_burden']]))
        phenotypes['dpdr_derealization_profile'] = self._clip01(symptoms['dpdr_environmental_unreality_burden'])
        phenotypes['dpdr_detachment_distress_profile'] = self._clip01(self._mean([symptoms['dpdr_bodily_detachment_burden'], symptoms['dpdr_environmental_unreality_burden'], symptoms['dpdr_emotional_numbing_burden'], symptoms['dpdr_self_monitoring_distress']]))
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
    model = DepersonalizationDerealizationDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
