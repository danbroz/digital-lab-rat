# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Tobacco Withdrawal: source-grounded mechanistic research scaffold.

Prior nicotine adaptation and reduction jointly gate cholinergic-transition, reward, stress and cognitive burden interpretations. Cues and stress modify the gated scenario; neither acute abstinence alone nor a symptom score diagnoses tobacco use disorder or predicts recurrence.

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
DEFAULT_GENE_PANEL = ['CHRNA4', 'CHRNB2', 'CHRNA5', 'CYP2A6', 'DRD2']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 160,
 'chapter_file': '160_tobacco_withdrawal.md',
 'chapter_path': 'chapters/160_tobacco_withdrawal.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'control_directions': {'twd_nicotine_adaptation_load': {'direction': 'increasing',
                                                         'target_phenotypes': ['twd_craving_affect_profile',
                                                                               'twd_cognition_sleep_profile',
                                                                               'twd_integrated_withdrawal_profile']},
                        'twd_nicotine_reduction_load': {'direction': 'increasing',
                                                        'target_phenotypes': ['twd_craving_affect_profile',
                                                                              'twd_cognition_sleep_profile',
                                                                              'twd_integrated_withdrawal_profile']},
                        'twd_cue_context_load': {'direction': 'increasing',
                                                 'target_phenotypes': ['twd_craving_affect_profile',
                                                                       'twd_cognition_sleep_profile',
                                                                       'twd_integrated_withdrawal_profile']},
                        'twd_stress_context': {'direction': 'increasing',
                                               'target_phenotypes': ['twd_craving_affect_profile',
                                                                     'twd_cognition_sleep_profile',
                                                                     'twd_integrated_withdrawal_profile']},
                        'twd_transition_sensitivity': {'direction': 'increasing',
                                                       'target_phenotypes': ['twd_craving_affect_profile',
                                                                             'twd_cognition_sleep_profile',
                                                                             'twd_integrated_withdrawal_profile']},
                        'twd_recovery_support': {'direction': 'decreasing',
                                                 'target_phenotypes': ['twd_craving_affect_profile',
                                                                       'twd_cognition_sleep_profile',
                                                                       'twd_integrated_withdrawal_profile']}},
 'limitations': ['Both prior adaptation and reduction are necessary gates in this scaffold; acute abstinence '
                 'alone does not imply tobacco dependence.',
                 'Craving outside an acute exposure transition is possible but is outside this gated '
                 'withdrawal interpretation.',
                 'Symptoms are nonspecific and cannot diagnose their cause, tobacco use disorder or '
                 'psychiatric comorbidity.',
                 'Reference genes/regions and assumed support effects are exploratory; no cessation '
                 'medication, dose, timetable or recurrence forecast is provided.'],
 'retrieval_file': 'tobacco_withdrawal_local_top2000_20261012.json',
 'evidence_scope': 'Critically read local abstracts; direct disorder evidence separated from related '
                   'mechanistic context',
 'evidence_worksheet': 'tmp/brain-ui-expansion/worksheets/tobacco_withdrawal.md',
 'source_work_ids': ['https://openalex.org/W1518500150',
                     'https://openalex.org/W1971596397',
                     'https://openalex.org/W1980408305',
                     'https://openalex.org/W2015449375',
                     'https://openalex.org/W2020585030',
                     'https://openalex.org/W2036647318',
                     'https://openalex.org/W2089373530',
                     'https://openalex.org/W2102245303',
                     'https://openalex.org/W2122502474',
                     'https://openalex.org/W2126521275',
                     'https://openalex.org/W2150767252',
                     'https://openalex.org/W2158696674',
                     'https://openalex.org/W2161688133',
                     'https://openalex.org/W2171029992',
                     'https://openalex.org/W2174736803',
                     'https://openalex.org/W2268523364',
                     'https://openalex.org/W2334311958',
                     'https://openalex.org/W2418071380',
                     'https://openalex.org/W2423789281',
                     'https://openalex.org/W2476724860',
                     'https://openalex.org/W2774545777',
                     'https://openalex.org/W2805931165',
                     'https://openalex.org/W4240121737',
                     'https://openalex.org/W4321239628',
                     'https://openalex.org/W4404529877',
                     'https://openalex.org/W86039370'],
 'gene_panel_status': 'Exploratory pathway-annotation panel selected from '
                      'transmitter/hormone/metabolism/pain concepts; not evidence of disorder-specific '
                      'causal variants, association replication or a diagnostic signature',
 'regional_state_status': 'Explicit systems-level proxies; regional arithmetic is a proposed interpretation, '
                          'not a finding from individual imaging or the healthy atlas'}


class TobaccoWithdrawalModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'twd_striatal_reward_proxy': ['ventral striatum', 'nucleus accumbens'],
 'twd_amygdala_stress_proxy': ['CM (Amygdala) left', 'amygdala'],
 'twd_prefrontal_cognition_proxy': ['Area 9/46d (DLPFC) left', 'dorsolateral prefrontal']}
        self.region_descriptions = {'twd_striatal_reward_proxy': 'Ventral-striatal representative of reward and cue discomfort; a conceptual '
                              'proxy rather than a measured nicotine-withdrawal biomarker.',
 'twd_amygdala_stress_proxy': 'Amygdala proxy for affective stress context during the modeled transition; '
                              'optional healthy-reference data do not measure an individual withdrawal '
                              'state.',
 'twd_prefrontal_cognition_proxy': 'Prefrontal representative of concentration and regulation context; not a '
                                   'cognitive-task score or evidence of permanent cortical damage.'}
        self.input_nodes = {'twd_nicotine_adaptation_load': 'Illustrative prior adaptation to repeated nicotine exposure; not cigarette '
                                 'count, cotinine concentration or a diagnosis of tobacco use disorder.',
 'twd_nicotine_reduction_load': 'Hypothetical reduction in adapted nicotine exposure; not time since '
                                'cessation, a dose change, a tapering plan or a withdrawal diagnosis.',
 'twd_cue_context_load': 'Scenario intensity of learned tobacco-related cues during the modeled reduction; '
                         'no cue-reactivity test or prediction of renewed tobacco use.',
 'twd_stress_context': 'Illustrative adverse-affect or stress context during the transition; not a cortisol '
                       'measurement or proof that tobacco is useful for stress.',
 'twd_transition_sensitivity': 'Hypothetical individual susceptibility to discomfort during nicotine '
                               'reduction; not a genetic test, prevalence estimate or measured severity.',
 'twd_recovery_support': 'Composite patient-chosen recovery environment and comfort support; protective '
                         'arithmetic does not prescribe a nicotine product, medication or cessation regimen.'}
        self.latent_nodes = {'twd_adaptation_reduction_transition': 'Joint prior-adaptation and reduction gate for an illustrative '
                                        'nicotine-withdrawal transition; no clinical dose, receptor '
                                        'threshold or time-course is estimated.',
 'twd_cholinergic_transition_pressure': 'Assumed cholinergic signaling disturbance after reducing adapted '
                                        'nicotine exposure; not nicotinic receptor occupancy or measured '
                                        'upregulation.',
 'twd_reward_discomfort_pressure': 'Modeled reward-related discomfort and cue pressure during the gated '
                                   'transition; no dopamine deficiency or relapse probability is asserted.',
 'twd_stress_arousal_pressure': 'Illustrative affective and arousal burden during reduction; context '
                                'contributes only when adaptation and reduction are present in this '
                                'scaffold.'}
        self.symptom_nodes = {'twd_craving_pressure': 'Illustrative urge for tobacco during the gated reduction scenario; not a craving '
                         'questionnaire score or a prediction of use.',
 'twd_irritability_negative_affect': 'Modeled irritability and adverse-affect burden during reduction; not a '
                                     'diagnosis of depression or anxiety.',
 'twd_concentration_difficulty': 'Relative modeled concentration difficulty during the transition; no '
                                 'objective vigilance, memory or executive performance is predicted.',
 'twd_restlessness_pressure': 'Illustrative restlessness during adapted nicotine reduction; not a measured '
                              'motor or autonomic disturbance.',
 'twd_sleep_disruption_pressure': 'Modeled disturbance of desired sleep during the transition; not insomnia, '
                                  'hours of sleep or a physiological sleep recording.',
 'twd_appetite_change_pressure': 'Hypothetical appetite-change burden during nicotine reduction; no caloric '
                                 'intake, weight gain or metabolic effect is estimated.'}
        self.phenotype_nodes = {'twd_craving_affect_profile': 'Mean of modeled urge and affective/restlessness burdens during reduction; '
                               'not a probability of return to tobacco use.',
 'twd_cognition_sleep_profile': 'Research composite of modeled concentration and sleep difficulty; not a '
                                'validated neurocognitive or withdrawal scale.',
 'twd_integrated_withdrawal_profile': 'Mean of six modeled withdrawal-like disturbances; not a diagnostic '
                                      'threshold, severity rating, recurrence probability or duration '
                                      'estimate.'}
        self.edge_table = [{'source': 'twd_nicotine_adaptation_load',
  'target': 'twd_adaptation_reduction_transition',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + "
              "0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - "
              "0.15*inputs['twd_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_reduction_load',
  'target': 'twd_adaptation_reduction_transition',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + "
              "0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - "
              "0.15*inputs['twd_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_recovery_support',
  'target': 'twd_adaptation_reduction_transition',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + "
              "0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - "
              "0.15*inputs['twd_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_context',
  'target': 'twd_adaptation_reduction_transition',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + "
              "0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - "
              "0.15*inputs['twd_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_transition_sensitivity',
  'target': 'twd_adaptation_reduction_transition',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + "
              "0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - "
              "0.15*inputs['twd_recovery_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_adaptation_reduction_transition',
  'target': 'twd_cholinergic_transition_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2036647318',
                 'https://openalex.org/W2423789281',
                 'https://openalex.org/W1980408305',
                 'https://openalex.org/W2174736803',
                 'https://openalex.org/W2774545777',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_transition_sensitivity']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_transition_sensitivity',
  'target': 'twd_cholinergic_transition_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2036647318',
                 'https://openalex.org/W2423789281',
                 'https://openalex.org/W1980408305',
                 'https://openalex.org/W2174736803',
                 'https://openalex.org/W2774545777',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_transition_sensitivity']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_reduction_load',
  'target': 'twd_cholinergic_transition_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2036647318',
                 'https://openalex.org/W2423789281',
                 'https://openalex.org/W1980408305',
                 'https://openalex.org/W2174736803',
                 'https://openalex.org/W2774545777',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_transition_sensitivity']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_adaptation_load',
  'target': 'twd_cholinergic_transition_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2036647318',
                 'https://openalex.org/W2423789281',
                 'https://openalex.org/W1980408305',
                 'https://openalex.org/W2174736803',
                 'https://openalex.org/W2774545777',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_transition_sensitivity']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_reward_discomfort_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] "
              "+ 0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_adaptation_reduction_transition',
  'target': 'twd_reward_discomfort_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] "
              "+ 0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cue_context_load',
  'target': 'twd_reward_discomfort_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] "
              "+ 0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_reduction_load',
  'target': 'twd_reward_discomfort_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] "
              "+ 0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_adaptation_load',
  'target': 'twd_reward_discomfort_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] "
              "+ 0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_stress_arousal_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] "
              "+ 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_adaptation_reduction_transition',
  'target': 'twd_stress_arousal_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] "
              "+ 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_context',
  'target': 'twd_stress_arousal_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] "
              "+ 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_reduction_load',
  'target': 'twd_stress_arousal_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] "
              "+ 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_adaptation_load',
  'target': 'twd_stress_arousal_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] "
              "+ 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_reward_discomfort_pressure'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cue_context_load',
  'target': 'twd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_reward_discomfort_pressure'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_reduction_load',
  'target': 'twd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_reward_discomfort_pressure'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_nicotine_adaptation_load',
  'target': 'twd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*latents['twd_reward_discomfort_pressure'] + "
              "0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_amygdala_stress_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_stress_arousal_pressure'] + "
              "0.25*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_amygdala_stress_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_stress_arousal_pressure'] + "
              "0.25*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_prefrontal_cognition_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_prefrontal_cognition_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_prefrontal_cognition_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*regional_state['twd_striatal_reward_proxy'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_striatal_reward_proxy',
  'target': 'twd_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*regional_state['twd_striatal_reward_proxy'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "0.40*regional_state['twd_striatal_reward_proxy'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_irritability_negative_affect',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*regional_state['twd_amygdala_stress_proxy'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_amygdala_stress_proxy',
  'target': 'twd_irritability_negative_affect',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*regional_state['twd_amygdala_stress_proxy'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_irritability_negative_affect',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*regional_state['twd_amygdala_stress_proxy'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + 0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_concentration_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*regional_state['twd_prefrontal_cognition_proxy'] + "
              "0.25*latents['twd_cholinergic_transition_pressure'] + "
              "0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_prefrontal_cognition_proxy',
  'target': 'twd_concentration_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*regional_state['twd_prefrontal_cognition_proxy'] + "
              "0.25*latents['twd_cholinergic_transition_pressure'] + "
              "0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_concentration_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "0.40*regional_state['twd_prefrontal_cognition_proxy'] + "
              "0.25*latents['twd_cholinergic_transition_pressure'] + "
              "0.20*latents['twd_reward_discomfort_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_restlessness_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_stress_arousal_pressure'] + "
              "0.25*regional_state['twd_amygdala_stress_proxy'] + "
              "0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_restlessness_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_stress_arousal_pressure'] + "
              "0.25*regional_state['twd_amygdala_stress_proxy'] + "
              "0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_amygdala_stress_proxy',
  'target': 'twd_restlessness_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W2015449375',
                 'https://openalex.org/W2102245303'],
  'equation': "0.40*latents['twd_stress_arousal_pressure'] + "
              "0.25*regional_state['twd_amygdala_stress_proxy'] + "
              "0.20*latents['twd_cholinergic_transition_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_prefrontal_cognition_proxy',
  'target': 'twd_sleep_disruption_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2122502474'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + "
              "0.20*regional_state['twd_prefrontal_cognition_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_adaptation_reduction_transition',
  'target': 'twd_sleep_disruption_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2122502474'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + "
              "0.20*regional_state['twd_prefrontal_cognition_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_stress_arousal_pressure',
  'target': 'twd_sleep_disruption_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2122502474'],
  'equation': "0.40*latents['twd_adaptation_reduction_transition'] + "
              "0.25*latents['twd_stress_arousal_pressure'] + "
              "0.20*regional_state['twd_prefrontal_cognition_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_adaptation_reduction_transition',
  'target': 'twd_appetite_change_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2122502474',
                 'https://openalex.org/W86039370'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + "
              "0.20*latents['twd_adaptation_reduction_transition']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_cholinergic_transition_pressure',
  'target': 'twd_appetite_change_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2122502474',
                 'https://openalex.org/W86039370'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + "
              "0.20*latents['twd_adaptation_reduction_transition']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_reward_discomfort_pressure',
  'target': 'twd_appetite_change_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2122502474',
                 'https://openalex.org/W86039370'],
  'equation': "0.40*latents['twd_cholinergic_transition_pressure'] + "
              "0.25*latents['twd_reward_discomfort_pressure'] + "
              "0.20*latents['twd_adaptation_reduction_transition']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_craving_pressure',
  'target': 'twd_craving_affect_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_restlessness_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_irritability_negative_affect',
  'target': 'twd_craving_affect_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_restlessness_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_restlessness_pressure',
  'target': 'twd_craving_affect_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W2150767252',
                 'https://openalex.org/W2334311958',
                 'https://openalex.org/W2089373530',
                 'https://openalex.org/W2161688133',
                 'https://openalex.org/W1518500150'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_restlessness_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_concentration_difficulty',
  'target': 'twd_cognition_sleep_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "self._mean([symptoms['twd_concentration_difficulty'],symptoms['twd_sleep_disruption_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_sleep_disruption_pressure',
  'target': 'twd_cognition_sleep_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W1971596397',
                 'https://openalex.org/W4240121737',
                 'https://openalex.org/W2476724860',
                 'https://openalex.org/W2158696674'],
  'equation': "self._mean([symptoms['twd_concentration_difficulty'],symptoms['twd_sleep_disruption_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_craving_pressure',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_irritability_negative_affect',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_concentration_difficulty',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_restlessness_pressure',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_sleep_disruption_pressure',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'twd_appetite_change_pressure',
  'target': 'twd_integrated_withdrawal_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2805931165',
                 'https://openalex.org/W1971596397',
                 'https://openalex.org/W2418071380',
                 'https://openalex.org/W2126521275',
                 'https://openalex.org/W2122502474'],
  'equation': "self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']])",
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
        twd_nicotine_adaptation_load: float = 0.5,
        twd_nicotine_reduction_load: float = 0.5,
        twd_cue_context_load: float = 0.4,
        twd_stress_context: float = 0.4,
        twd_transition_sensitivity: float = 0.5,
        twd_recovery_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Tobacco Withdrawal scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'twd_nicotine_adaptation_load': self._clip01(twd_nicotine_adaptation_load),
            'twd_nicotine_reduction_load': self._clip01(twd_nicotine_reduction_load),
            'twd_cue_context_load': self._clip01(twd_cue_context_load),
            'twd_stress_context': self._clip01(twd_stress_context),
            'twd_transition_sensitivity': self._clip01(twd_transition_sensitivity),
            'twd_recovery_support': self._clip01(twd_recovery_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['twd_adaptation_reduction_transition'] = self._clip01(inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*(0.45 + 0.20*inputs['twd_transition_sensitivity'] + 0.15*inputs['twd_stress_context'] - 0.15*inputs['twd_recovery_support']))
        latents['twd_cholinergic_transition_pressure'] = self._clip01(0.40*latents['twd_adaptation_reduction_transition'] + 0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_transition_sensitivity'])
        latents['twd_reward_discomfort_pressure'] = self._clip01(0.40*latents['twd_adaptation_reduction_transition'] + 0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'] + 0.20*latents['twd_cholinergic_transition_pressure'])
        latents['twd_stress_arousal_pressure'] = self._clip01(0.40*latents['twd_adaptation_reduction_transition'] + 0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_stress_context'] + 0.20*latents['twd_reward_discomfort_pressure'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['twd_striatal_reward_proxy'] = self._clip01(0.40*latents['twd_reward_discomfort_pressure'] + 0.25*inputs['twd_nicotine_adaptation_load']*inputs['twd_nicotine_reduction_load']*inputs['twd_cue_context_load'])
        regional_state['twd_amygdala_stress_proxy'] = self._clip01(0.40*latents['twd_stress_arousal_pressure'] + 0.25*latents['twd_cholinergic_transition_pressure'])
        regional_state['twd_prefrontal_cognition_proxy'] = self._clip01(0.40*latents['twd_cholinergic_transition_pressure'] + 0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['twd_craving_pressure'] = self._clip01(0.40*regional_state['twd_striatal_reward_proxy'] + 0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_stress_arousal_pressure'])
        symptoms['twd_irritability_negative_affect'] = self._clip01(0.40*regional_state['twd_amygdala_stress_proxy'] + 0.25*latents['twd_stress_arousal_pressure'] + 0.20*latents['twd_reward_discomfort_pressure'])
        symptoms['twd_concentration_difficulty'] = self._clip01(0.40*regional_state['twd_prefrontal_cognition_proxy'] + 0.25*latents['twd_cholinergic_transition_pressure'] + 0.20*latents['twd_reward_discomfort_pressure'])
        symptoms['twd_restlessness_pressure'] = self._clip01(0.40*latents['twd_stress_arousal_pressure'] + 0.25*regional_state['twd_amygdala_stress_proxy'] + 0.20*latents['twd_cholinergic_transition_pressure'])
        symptoms['twd_sleep_disruption_pressure'] = self._clip01(0.40*latents['twd_adaptation_reduction_transition'] + 0.25*latents['twd_stress_arousal_pressure'] + 0.20*regional_state['twd_prefrontal_cognition_proxy'])
        symptoms['twd_appetite_change_pressure'] = self._clip01(0.40*latents['twd_cholinergic_transition_pressure'] + 0.25*latents['twd_reward_discomfort_pressure'] + 0.20*latents['twd_adaptation_reduction_transition'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['twd_craving_affect_profile'] = self._clip01(self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_restlessness_pressure']]))
        phenotypes['twd_cognition_sleep_profile'] = self._clip01(self._mean([symptoms['twd_concentration_difficulty'],symptoms['twd_sleep_disruption_pressure']]))
        phenotypes['twd_integrated_withdrawal_profile'] = self._clip01(self._mean([symptoms['twd_craving_pressure'],symptoms['twd_irritability_negative_affect'],symptoms['twd_concentration_difficulty'],symptoms['twd_restlessness_pressure'],symptoms['twd_sleep_disruption_pressure'],symptoms['twd_appetite_change_pressure']]))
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
    model = TobaccoWithdrawalModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
