# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Phencyclidine Use Disorder: source-grounded mechanistic research scaffold.

A repeated-use/cue-reinforcement scenario is separated from current drug exposure. NMDA and acute dissociative/arousal burdens are exposure-gated; learned seeking is repetition-gated. Pharmacology, animal reinforcement, human descriptions and related ketamine context have different evidentiary status; no PCP patient coefficient or treatment prediction is claimed.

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
DEFAULT_GENE_PANEL = ['GRIN1', 'GRIN2B', 'DRD2', 'SLC6A3']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 103,
 'chapter_file': '103_phencyclidine_use_disorder.md',
 'chapter_path': 'chapters/103_phencyclidine_use_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['Use disorder is distinct from acute intoxication, an isolated exposure, PCP-induced animal '
                 'models of psychosis, and primary schizophrenia.',
                 'Reinforcement evidence includes animals; cue/control/negative-affect localization and '
                 'every coefficient are assumptions.',
                 'Related ketamine findings are labeled extrapolation and do not establish PCP patient '
                 'mechanisms.',
                 'No dose, receptor occupancy, actual elapsed time, drug interaction, emergency severity, '
                 'prognosis or treatment response is predicted.'],
 'retrieval_file': 'phencyclidine_use_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W1969701173',
                       'title': 'Phencyclidine Ingestion: Drug Abuse and Psychosis',
                       'doi': 'https://doi.org/10.3109/10826088109038866',
                       'record_year': 1981,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2404516815',
                       'title': 'Patterns of phencyclidine use.',
                       'doi': '',
                       'record_year': 1978,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W81251364',
                       'title': 'Phencyclidine use among youth: history, epidemiology, and acute and chronic '
                                'intoxication.',
                       'doi': '',
                       'record_year': 1978,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2400888507',
                       'title': 'Phencyclidine: pharmacologic and clinical review.',
                       'doi': '',
                       'record_year': 1984,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2413632320',
                       'title': 'Prolonged psychosis attributed to phencyclidine: report of three cases',
                       'doi': 'https://doi.org/10.1176/ajp.132.10.1076',
                       'record_year': 1975,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2132551712',
                       'title': 'Phencyclidine intoxication and adverse effects: a clinical and '
                                'pharmacological review of an illicit drug.',
                       'doi': '',
                       'record_year': 2007,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2420601008',
                       'title': '[Phencyclidine--angel dust].',
                       'doi': '',
                       'record_year': 2005,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W130785204',
                       'title': 'Psychotomimetic effects of PCP, LSD, and Ecstasy: pharmacological models of '
                                'schizophrenia?',
                       'doi': 'https://doi.org/10.1017/cbo9780511789977.011',
                       'record_year': 2010,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2501463237',
                       'title': 'Phencyclidine (PCP) and Amphetamine Receptor Binding Sites',
                       'doi': 'https://doi.org/10.1385/0-89603-078-4:499',
                       'record_year': 2003,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2047932245',
                       'title': 'Psychiatric Sequelae of Phencyclidine Abuse',
                       'doi': 'https://doi.org/10.3109/15563657608988154',
                       'record_year': 1976,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2513619552',
                       'title': 'Hallucinogens and dissociative drugs',
                       'doi': 'https://doi.org/10.1093/med/9780198714750.003.0015',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4399154387',
                       'title': 'Hallucinogens, dissociative drugs, and empathogens',
                       'doi': 'https://doi.org/10.1093/med/9780192844088.003.0016',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2116626394',
                       'title': 'Ketamine–Can Chronic Use Impair Memory',
                       'doi': 'https://doi.org/10.3109/10826089009056204',
                       'record_year': 1990,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3205238541',
                       'title': 'An Update of Ketamine Illicit Use',
                       'doi': 'https://doi.org/10.5772/intechopen.100644',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2473163226',
                       'title': 'A REVIEW OF KETAMINE ABUSE AND DIVERSION',
                       'doi': 'https://doi.org/10.1002/da.22536',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2019378748',
                       'title': 'Animal models of intravenous phencyclinoid self-administration',
                       'doi': 'https://doi.org/10.1016/0091-3057(87)90587-9',
                       'record_year': 1987,
                       'evidence_read': 'RAG-verified ID/title/DOI; primary abstract read at '
                                        'https://pubmed.ncbi.nlm.nih.gov/3628455/'}],
 'cited_source_ids': ['https://openalex.org/W1969701173',
                      'https://openalex.org/W2404516815',
                      'https://openalex.org/W81251364',
                      'https://openalex.org/W2400888507',
                      'https://openalex.org/W2413632320',
                      'https://openalex.org/W2132551712',
                      'https://openalex.org/W2420601008',
                      'https://openalex.org/W130785204',
                      'https://openalex.org/W2501463237',
                      'https://openalex.org/W2047932245',
                      'https://openalex.org/W2513619552',
                      'https://openalex.org/W4399154387',
                      'https://openalex.org/W2116626394',
                      'https://openalex.org/W3205238541',
                      'https://openalex.org/W2473163226',
                      'https://openalex.org/W2019378748'],
 'control_directions': {'pcp_recent_exposure_load': {'direction': 'increasing',
                                                     'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                           'pcp_current_dissociative_profile',
                                                                           'pcp_current_coexposure_arousal_profile',
                                                                           'pcp_repetition_function_profile']},
                        'pcp_repeated_use_learning': {'direction': 'increasing',
                                                      'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                            'pcp_current_dissociative_profile',
                                                                            'pcp_current_coexposure_arousal_profile',
                                                                            'pcp_repetition_function_profile']},
                        'pcp_cue_context_load': {'direction': 'increasing',
                                                 'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                       'pcp_current_dissociative_profile',
                                                                       'pcp_current_coexposure_arousal_profile',
                                                                       'pcp_repetition_function_profile']},
                        'pcp_negative_affect_load': {'direction': 'increasing',
                                                     'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                           'pcp_current_dissociative_profile',
                                                                           'pcp_current_coexposure_arousal_profile',
                                                                           'pcp_repetition_function_profile']},
                        'pcp_coexposure_load': {'direction': 'increasing',
                                                'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                      'pcp_current_dissociative_profile',
                                                                      'pcp_current_coexposure_arousal_profile',
                                                                      'pcp_repetition_function_profile']},
                        'pcp_recovery_support': {'direction': 'decreasing',
                                                 'target_phenotypes': ['pcp_repeated_seeking_profile',
                                                                       'pcp_current_dissociative_profile',
                                                                       'pcp_current_coexposure_arousal_profile',
                                                                       'pcp_repetition_function_profile']}},
 'gene_panel_scope': 'Exploratory receptor/signaling pathway reference context, not a demonstrated '
                     'disorder-specific genetic association panel or diagnostic test',
 'equation_evidence_status': {'pcp_nmda_processing_disturbance': 'PCP pharmacological/clinical context or '
                                                                 'animal reinforcement and related '
                                                                 'dissociative-drug extrapolation; causal '
                                                                 'combination and coefficient assumed',
                              'pcp_dissociative_processing_burden': 'PCP pharmacological/clinical context or '
                                                                    'animal reinforcement and related '
                                                                    'dissociative-drug extrapolation; causal '
                                                                    'combination and coefficient assumed',
                              'pcp_learned_reinforcement_pressure': 'PCP pharmacological/clinical context or '
                                                                    'animal reinforcement and related '
                                                                    'dissociative-drug extrapolation; causal '
                                                                    'combination and coefficient assumed',
                              'pcp_negative_reinforcement_pressure': 'PCP pharmacological/clinical context '
                                                                     'or animal reinforcement and related '
                                                                     'dissociative-drug extrapolation; '
                                                                     'causal combination and coefficient '
                                                                     'assumed',
                              'pcp_control_regulation_burden': 'PCP pharmacological/clinical context or '
                                                               'animal reinforcement and related '
                                                               'dissociative-drug extrapolation; causal '
                                                               'combination and coefficient assumed',
                              'pcp_current_arousal_burden': 'PCP pharmacological/clinical context or animal '
                                                            'reinforcement and related dissociative-drug '
                                                            'extrapolation; causal combination and '
                                                            'coefficient assumed',
                              'pcp_prefrontal_control_proxy': 'Explicit atlas representative/proxy '
                                                              'extrapolated from systems-level context; no '
                                                              'patient-specific regional coefficient',
                              'pcp_hippocampal_context_proxy': 'Explicit atlas representative/proxy '
                                                               'extrapolated from systems-level context; no '
                                                               'patient-specific regional coefficient',
                              'pcp_striatal_reinforcement_proxy': 'Explicit atlas representative/proxy '
                                                                  'extrapolated from systems-level context; '
                                                                  'no patient-specific regional coefficient',
                              'pcp_insular_affect_proxy': 'Explicit atlas representative/proxy extrapolated '
                                                          'from systems-level context; no patient-specific '
                                                          'regional coefficient',
                              'pcp_learned_seeking_burden': 'PCP pharmacological/clinical context or animal '
                                                            'reinforcement and related dissociative-drug '
                                                            'extrapolation; causal combination and '
                                                            'coefficient assumed',
                              'pcp_impaired_control_burden': 'PCP pharmacological/clinical context or animal '
                                                             'reinforcement and related dissociative-drug '
                                                             'extrapolation; causal combination and '
                                                             'coefficient assumed',
                              'pcp_current_context_disruption': 'PCP pharmacological/clinical context or '
                                                                'animal reinforcement and related '
                                                                'dissociative-drug extrapolation; causal '
                                                                'combination and coefficient assumed',
                              'pcp_use_related_function_interference': 'PCP pharmacological/clinical context '
                                                                       'or animal reinforcement and related '
                                                                       'dissociative-drug extrapolation; '
                                                                       'causal combination and coefficient '
                                                                       'assumed',
                              'pcp_repeated_seeking_profile': 'Authored gated/descriptive arithmetic '
                                                              'composite; not a validated diagnosis, '
                                                              'subtype, threshold or prognosis',
                              'pcp_current_dissociative_profile': 'Authored gated/descriptive arithmetic '
                                                                  'composite; not a validated diagnosis, '
                                                                  'subtype, threshold or prognosis',
                              'pcp_current_coexposure_arousal_profile': 'Authored gated/descriptive '
                                                                        'arithmetic composite; not a '
                                                                        'validated diagnosis, subtype, '
                                                                        'threshold or prognosis',
                              'pcp_repetition_function_profile': 'Authored gated/descriptive arithmetic '
                                                                 'composite; not a validated diagnosis, '
                                                                 'subtype, threshold or prognosis'},
 'supplemental_sources': [{'source_type': 'supplemental_primary',
                           'title': 'Initiation, motivation, and cessation of phencyclidine use',
                           'authors': ['D. B. Graeven', 'J. G. Sharp'],
                           'year': 1981,
                           'doi': 'https://doi.org/10.1080/00223980.1981.9915244',
                           'url': 'https://pubmed.ncbi.nlm.nih.gov/7241405/',
                           'evidence_read': 'Primary PubMed abstract read separately; exact original not '
                                            'recovered by local retrieval, not represented as a local '
                                            'catalog result'}]}


class PhencyclidineUseDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'pcp_prefrontal_control_proxy': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal'],
 'pcp_hippocampal_context_proxy': ['CA1 (Hippocampus) left', 'hippocampus'],
 'pcp_striatal_reinforcement_proxy': ['striatum left', 'caudate left', 'striatum'],
 'pcp_insular_affect_proxy': ['Area Id1 (Insula) left', 'insula']}
        self.region_descriptions = {'pcp_prefrontal_control_proxy': 'Prefrontal representative of assumed control/processing burden; not an '
                                 'established PCP use-disorder lesion or measured activation deficit.',
 'pcp_hippocampal_context_proxy': 'Hippocampal representative of current contextual-processing disturbance; '
                                  'no prediction of irreversible memory injury.',
 'pcp_striatal_reinforcement_proxy': 'Broad striatal proxy for reinforcement hypotheses, not a demonstrated '
                                     'PCP-specific patient imaging biomarker.',
 'pcp_insular_affect_proxy': 'Insular representative of distress/body-state hypotheses; general circuit '
                             'extrapolation rather than PCP patient localization.'}
        self.input_nodes = {'pcp_recent_exposure_load': 'Illustrative current/recent PCP exposure burden; not a dose, concentration, '
                             'route, time since use or toxicological result.',
 'pcp_repeated_use_learning': 'Scenario history of repeated PCP-associated learning and use; not a frequency '
                              'count, diagnostic criterion or validated dependence measure.',
 'pcp_cue_context_load': 'Illustrative salience of learned PCP-related cues and contexts; no measured '
                         'craving or cue-reactivity result.',
 'pcp_negative_affect_load': 'Scenario distress/negative affect that may interact with repeated seeking; '
                             'does not establish a PCP withdrawal syndrome.',
 'pcp_coexposure_load': 'Composite scenario burden of concurrent substances or contexts complicating current '
                        'effects; not a specific drug interaction or overdose estimate.',
 'pcp_recovery_support': 'Protective scenario recovery structure and psychosocial support; no medication '
                         'effect, treatment efficacy or abstinence duration is predicted.'}
        self.latent_nodes = {'pcp_nmda_processing_disturbance': 'Exposure-gated conceptual NMDA-related processing disturbance. Zero '
                                    'recent exposure gives zero modeled current blockade; not receptor '
                                    'occupancy or a concentration-response model.',
 'pcp_dissociative_processing_burden': 'Current exposure-linked disturbance of sensory/context integration; '
                                       'not a diagnosis of DPDR or a measured dissociation scale.',
 'pcp_learned_reinforcement_pressure': 'Repetition-gated assumed reinforcement pressure from cues, distress '
                                       'and current drug context. Animal/human evidence is qualitative; '
                                       'weights are not fitted.',
 'pcp_negative_reinforcement_pressure': 'Assumed repeated-use pressure toward seeking relief from distress; '
                                        'no validated PCP-specific withdrawal or allostatic coefficient.',
 'pcp_control_regulation_burden': 'Assumed burden on regulating action in the context of repeated learning '
                                  'and current dissociative effects; not a stop-signal or decision-making '
                                  'test.',
 'pcp_current_arousal_burden': 'Exposure-gated current arousal disturbance; not blood pressure, autonomic '
                               'measurement or emergency severity.'}
        self.symptom_nodes = {'pcp_learned_seeking_burden': 'Repetition-gated modeled cue/relief seeking; zero repeated-use setting makes '
                               'this term zero, without diagnosing or excluding a use disorder.',
 'pcp_impaired_control_burden': 'Illustrative control burden associated with repeated reinforcement and '
                                'current processing disturbance; not a DSM criterion count.',
 'pcp_current_context_disruption': 'Current exposure-linked context/cognitive disturbance, separately '
                                   'displayed from repeated seeking; not a psychosis probability.',
 'pcp_use_related_function_interference': 'Assumed everyday interference from seeking, control burden and '
                                          'distress; no prognosis or validated functional score.'}
        self.phenotype_nodes = {'pcp_repeated_seeking_profile': 'Mean of learned seeking and impaired-control burdens; a use-related '
                                 'research composite, not a diagnosis.',
 'pcp_current_dissociative_profile': 'Mean of current exposure-linked dissociation/context burdens; remains '
                                     'distinct from the dedicated intoxication model.',
 'pcp_current_coexposure_arousal_profile': 'Exposure-gated current arousal/coexposure summary; not an '
                                           'interaction-risk probability or toxicological severity estimate.',
 'pcp_repetition_function_profile': 'Mean of modeled repeated seeking and functional interference; no '
                                    'diagnostic or clinical threshold.'}
        self.edge_table = [{'source': 'pcp_recent_exposure_load',
  'target': 'pcp_nmda_processing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_repeated_use_learning'] + "
              "0.20*inputs['pcp_coexposure_load'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_coexposure_load',
  'target': 'pcp_nmda_processing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_repeated_use_learning'] + "
              "0.20*inputs['pcp_coexposure_load'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_nmda_processing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_repeated_use_learning'] + "
              "0.20*inputs['pcp_coexposure_load'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_nmda_processing_disturbance',
  'target': 'pcp_dissociative_processing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*latents['pcp_nmda_processing_disturbance'] + 0.25*inputs['pcp_recent_exposure_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recent_exposure_load',
  'target': 'pcp_dissociative_processing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*latents['pcp_nmda_processing_disturbance'] + 0.25*inputs['pcp_recent_exposure_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_learned_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + "
              "0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - "
              "0.15*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recovery_support',
  'target': 'pcp_learned_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + "
              "0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - "
              "0.15*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recent_exposure_load',
  'target': 'pcp_learned_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + "
              "0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - "
              "0.15*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_cue_context_load',
  'target': 'pcp_learned_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + "
              "0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - "
              "0.15*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_affect_load',
  'target': 'pcp_learned_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + "
              "0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - "
              "0.15*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_negative_affect_load'] + "
              "0.25*inputs['pcp_cue_context_load'] - 0.20*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recovery_support',
  'target': 'pcp_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_negative_affect_load'] + "
              "0.25*inputs['pcp_cue_context_load'] - 0.20*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_affect_load',
  'target': 'pcp_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_negative_affect_load'] + "
              "0.25*inputs['pcp_cue_context_load'] - 0.20*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_cue_context_load',
  'target': 'pcp_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_negative_affect_load'] + "
              "0.25*inputs['pcp_cue_context_load'] - 0.20*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recovery_support',
  'target': 'pcp_control_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_dissociative_processing_burden'] + 0.20*inputs['pcp_repeated_use_learning'] "
              "- 0.20*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_control_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_dissociative_processing_burden'] + 0.20*inputs['pcp_repeated_use_learning'] "
              "- 0.20*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_reinforcement_pressure',
  'target': 'pcp_control_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_dissociative_processing_burden'] + 0.20*inputs['pcp_repeated_use_learning'] "
              "- 0.20*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_dissociative_processing_burden',
  'target': 'pcp_control_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_dissociative_processing_burden'] + 0.20*inputs['pcp_repeated_use_learning'] "
              "- 0.20*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recent_exposure_load',
  'target': 'pcp_current_arousal_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W81251364',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_coexposure_load'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_coexposure_load',
  'target': 'pcp_current_arousal_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W81251364',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_coexposure_load'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_control_regulation_burden',
  'target': 'pcp_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_control_regulation_burden'] + "
              "0.25*latents['pcp_nmda_processing_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_nmda_processing_disturbance',
  'target': 'pcp_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_control_regulation_burden'] + "
              "0.25*latents['pcp_nmda_processing_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_nmda_processing_disturbance',
  'target': 'pcp_hippocampal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*latents['pcp_nmda_processing_disturbance'] + "
              "0.25*latents['pcp_dissociative_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_dissociative_processing_burden',
  'target': 'pcp_hippocampal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*latents['pcp_nmda_processing_disturbance'] + "
              "0.25*latents['pcp_dissociative_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_reinforcement_pressure',
  'target': 'pcp_striatal_reinforcement_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_negative_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_reinforcement_pressure',
  'target': 'pcp_striatal_reinforcement_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "0.40*latents['pcp_learned_reinforcement_pressure'] + "
              "0.25*latents['pcp_negative_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_reinforcement_pressure',
  'target': 'pcp_insular_affect_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_negative_reinforcement_pressure'] + "
              "0.25*latents['pcp_current_arousal_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_current_arousal_burden',
  'target': 'pcp_insular_affect_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2047932245',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*latents['pcp_negative_reinforcement_pressure'] + "
              "0.25*latents['pcp_current_arousal_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_learned_seeking_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] "
              "+ 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - "
              "0.10*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recovery_support',
  'target': 'pcp_learned_seeking_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] "
              "+ 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - "
              "0.10*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_reinforcement_pressure',
  'target': 'pcp_learned_seeking_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] "
              "+ 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - "
              "0.10*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_striatal_reinforcement_proxy',
  'target': 'pcp_learned_seeking_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] "
              "+ 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - "
              "0.10*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_cue_context_load',
  'target': 'pcp_learned_seeking_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] "
              "+ 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - "
              "0.10*inputs['pcp_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_negative_reinforcement_pressure',
  'target': 'pcp_impaired_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*regional_state['pcp_prefrontal_control_proxy'] + "
              "0.25*latents['pcp_learned_reinforcement_pressure'] + "
              "0.20*latents['pcp_negative_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_prefrontal_control_proxy',
  'target': 'pcp_impaired_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*regional_state['pcp_prefrontal_control_proxy'] + "
              "0.25*latents['pcp_learned_reinforcement_pressure'] + "
              "0.20*latents['pcp_negative_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_reinforcement_pressure',
  'target': 'pcp_impaired_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2116626394',
                 'https://openalex.org/W3205238541'],
  'equation': "0.40*regional_state['pcp_prefrontal_control_proxy'] + "
              "0.25*latents['pcp_learned_reinforcement_pressure'] + "
              "0.20*latents['pcp_negative_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_hippocampal_context_proxy',
  'target': 'pcp_current_context_disruption',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*regional_state['pcp_hippocampal_context_proxy'] + "
              "0.25*latents['pcp_dissociative_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_dissociative_processing_burden',
  'target': 'pcp_current_context_disruption',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "0.40*regional_state['pcp_hippocampal_context_proxy'] + "
              "0.25*latents['pcp_dissociative_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recovery_support',
  'target': 'pcp_use_related_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "0.35*symptoms['pcp_impaired_control_burden'] + 0.25*symptoms['pcp_learned_seeking_burden'] + "
              "0.20*regional_state['pcp_insular_affect_proxy'] - 0.10*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_insular_affect_proxy',
  'target': 'pcp_use_related_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "0.35*symptoms['pcp_impaired_control_burden'] + 0.25*symptoms['pcp_learned_seeking_burden'] + "
              "0.20*regional_state['pcp_insular_affect_proxy'] - 0.10*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_impaired_control_burden',
  'target': 'pcp_use_related_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "0.35*symptoms['pcp_impaired_control_burden'] + 0.25*symptoms['pcp_learned_seeking_burden'] + "
              "0.20*regional_state['pcp_insular_affect_proxy'] - 0.10*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_seeking_burden',
  'target': 'pcp_use_related_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'PCP pharmacological/clinical context or animal reinforcement and related '
                     'dissociative-drug extrapolation; causal combination and coefficient assumed',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "0.35*symptoms['pcp_impaired_control_burden'] + 0.25*symptoms['pcp_learned_seeking_burden'] + "
              "0.20*regional_state['pcp_insular_affect_proxy'] - 0.10*inputs['pcp_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_repeated_seeking_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_impaired_control_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_seeking_burden',
  'target': 'pcp_repeated_seeking_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_impaired_control_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_impaired_control_burden',
  'target': 'pcp_repeated_seeking_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2404516815',
                 'https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226',
                 'https://openalex.org/W2019378748'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_impaired_control_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_dissociative_processing_burden',
  'target': 'pcp_current_dissociative_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "self._mean([latents['pcp_dissociative_processing_burden'],symptoms['pcp_current_context_disruption']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_current_context_disruption',
  'target': 'pcp_current_dissociative_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W2420601008',
                 'https://openalex.org/W130785204',
                 'https://openalex.org/W2501463237'],
  'equation': "self._mean([latents['pcp_dissociative_processing_burden'],symptoms['pcp_current_context_disruption']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_recent_exposure_load',
  'target': 'pcp_current_coexposure_arousal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W81251364',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_recent_exposure_load']*self._mean([latents['pcp_current_arousal_burden'],regional_state['pcp_insular_affect_proxy']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_current_arousal_burden',
  'target': 'pcp_current_coexposure_arousal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W81251364',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_recent_exposure_load']*self._mean([latents['pcp_current_arousal_burden'],regional_state['pcp_insular_affect_proxy']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_insular_affect_proxy',
  'target': 'pcp_current_coexposure_arousal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W1969701173',
                 'https://openalex.org/W81251364',
                 'https://openalex.org/W2132551712',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541'],
  'equation': "inputs['pcp_recent_exposure_load']*self._mean([latents['pcp_current_arousal_burden'],regional_state['pcp_insular_affect_proxy']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_repeated_use_learning',
  'target': 'pcp_repetition_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_use_related_function_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_learned_seeking_burden',
  'target': 'pcp_repetition_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_use_related_function_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pcp_use_related_function_interference',
  'target': 'pcp_repetition_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2513619552',
                 'https://openalex.org/W4399154387',
                 'https://openalex.org/W3205238541',
                 'https://openalex.org/W2473163226'],
  'equation': "inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_use_related_function_interference']])",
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
        pcp_recent_exposure_load: float = 0.25,
        pcp_repeated_use_learning: float = 0.5,
        pcp_cue_context_load: float = 0.5,
        pcp_negative_affect_load: float = 0.5,
        pcp_coexposure_load: float = 0.25,
        pcp_recovery_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Phencyclidine Use Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'pcp_recent_exposure_load': self._clip01(pcp_recent_exposure_load),
            'pcp_repeated_use_learning': self._clip01(pcp_repeated_use_learning),
            'pcp_cue_context_load': self._clip01(pcp_cue_context_load),
            'pcp_negative_affect_load': self._clip01(pcp_negative_affect_load),
            'pcp_coexposure_load': self._clip01(pcp_coexposure_load),
            'pcp_recovery_support': self._clip01(pcp_recovery_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['pcp_nmda_processing_disturbance'] = self._clip01(inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_repeated_use_learning'] + 0.20*inputs['pcp_coexposure_load']))
        latents['pcp_dissociative_processing_burden'] = self._clip01(0.40*latents['pcp_nmda_processing_disturbance'] + 0.25*inputs['pcp_recent_exposure_load'])
        latents['pcp_learned_reinforcement_pressure'] = self._clip01(inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_cue_context_load'] + 0.25*inputs['pcp_negative_affect_load'] + 0.20*inputs['pcp_recent_exposure_load'] - 0.15*inputs['pcp_recovery_support']))
        latents['pcp_negative_reinforcement_pressure'] = self._clip01(inputs['pcp_repeated_use_learning']*(0.40*inputs['pcp_negative_affect_load'] + 0.25*inputs['pcp_cue_context_load'] - 0.20*inputs['pcp_recovery_support']))
        latents['pcp_control_regulation_burden'] = self._clip01(0.40*latents['pcp_learned_reinforcement_pressure'] + 0.25*latents['pcp_dissociative_processing_burden'] + 0.20*inputs['pcp_repeated_use_learning'] - 0.20*inputs['pcp_recovery_support'])
        latents['pcp_current_arousal_burden'] = self._clip01(inputs['pcp_recent_exposure_load']*(0.40 + 0.25*inputs['pcp_coexposure_load']))
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['pcp_prefrontal_control_proxy'] = self._clip01(0.40*latents['pcp_control_regulation_burden'] + 0.25*latents['pcp_nmda_processing_disturbance'])
        regional_state['pcp_hippocampal_context_proxy'] = self._clip01(0.40*latents['pcp_nmda_processing_disturbance'] + 0.25*latents['pcp_dissociative_processing_burden'])
        regional_state['pcp_striatal_reinforcement_proxy'] = self._clip01(0.40*latents['pcp_learned_reinforcement_pressure'] + 0.25*latents['pcp_negative_reinforcement_pressure'])
        regional_state['pcp_insular_affect_proxy'] = self._clip01(0.40*latents['pcp_negative_reinforcement_pressure'] + 0.25*latents['pcp_current_arousal_burden'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['pcp_learned_seeking_burden'] = self._clip01(inputs['pcp_repeated_use_learning']*(0.40*regional_state['pcp_striatal_reinforcement_proxy'] + 0.25*inputs['pcp_cue_context_load'] + 0.20*latents['pcp_negative_reinforcement_pressure'] - 0.10*inputs['pcp_recovery_support']))
        symptoms['pcp_impaired_control_burden'] = self._clip01(0.40*regional_state['pcp_prefrontal_control_proxy'] + 0.25*latents['pcp_learned_reinforcement_pressure'] + 0.20*latents['pcp_negative_reinforcement_pressure'])
        symptoms['pcp_current_context_disruption'] = self._clip01(0.40*regional_state['pcp_hippocampal_context_proxy'] + 0.25*latents['pcp_dissociative_processing_burden'])
        symptoms['pcp_use_related_function_interference'] = self._clip01(0.35*symptoms['pcp_impaired_control_burden'] + 0.25*symptoms['pcp_learned_seeking_burden'] + 0.20*regional_state['pcp_insular_affect_proxy'] - 0.10*inputs['pcp_recovery_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['pcp_repeated_seeking_profile'] = self._clip01(inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_impaired_control_burden']]))
        phenotypes['pcp_current_dissociative_profile'] = self._clip01(self._mean([latents['pcp_dissociative_processing_burden'],symptoms['pcp_current_context_disruption']]))
        phenotypes['pcp_current_coexposure_arousal_profile'] = self._clip01(inputs['pcp_recent_exposure_load']*self._mean([latents['pcp_current_arousal_burden'],regional_state['pcp_insular_affect_proxy']]))
        phenotypes['pcp_repetition_function_profile'] = self._clip01(inputs['pcp_repeated_use_learning']*self._mean([symptoms['pcp_learned_seeking_burden'],symptoms['pcp_use_related_function_interference']]))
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
    model = PhencyclidineUseDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
