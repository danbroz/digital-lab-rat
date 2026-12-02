# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Alcohol Use Disorder: source-grounded mechanistic research scaffold.

Repeated exposure, cues, stress and impaired control act through incentive learning, negative reinforcement, excitatory-inhibitory adaptation and executive burden. Outputs describe hypothetical craving and compulsive-use pressure rather than drinking amount, acute withdrawal severity or relapse probability.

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
DEFAULT_GENE_PANEL = ['ADH1B', 'ALDH2', 'GABRA2', 'OPRM1', 'CRHR1', 'DRD2']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 97,
 'chapter_file': '097_alcohol_use_disorder.md',
 'chapter_path': 'chapters/097_alcohol_use_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'control_directions': {'aud_repeated_exposure_load': {'direction': 'increasing',
                                                       'target_phenotypes': ['aud_cue_control_profile',
                                                                             'aud_stress_relief_profile',
                                                                             'aud_persistent_use_burden_profile']},
                        'aud_cue_load': {'direction': 'increasing',
                                         'target_phenotypes': ['aud_cue_control_profile',
                                                               'aud_stress_relief_profile',
                                                               'aud_persistent_use_burden_profile']},
                        'aud_stress_context': {'direction': 'increasing',
                                               'target_phenotypes': ['aud_cue_control_profile',
                                                                     'aud_stress_relief_profile',
                                                                     'aud_persistent_use_burden_profile']},
                        'aud_control_burden': {'direction': 'increasing',
                                               'target_phenotypes': ['aud_cue_control_profile',
                                                                     'aud_stress_relief_profile',
                                                                     'aud_persistent_use_burden_profile']},
                        'aud_withdrawal_history_load': {'direction': 'increasing',
                                                        'target_phenotypes': ['aud_cue_control_profile',
                                                                              'aud_stress_relief_profile',
                                                                              'aud_persistent_use_burden_profile']},
                        'aud_recovery_support': {'direction': 'decreasing',
                                                 'target_phenotypes': ['aud_cue_control_profile',
                                                                       'aud_stress_relief_profile',
                                                                       'aud_persistent_use_burden_profile']}},
 'limitations': ['AUD, acute alcohol intoxication and acute withdrawal are distinct constructs; this '
                 'scaffold does not predict blood alcohol or withdrawal complications.',
                 'Animal, human association and review evidence support different levels of interpretation, '
                 'not one common numerical effect size.',
                 'Metabolism genes and signaling genes are an exploratory heterogeneous panel, not a '
                 'diagnostic test or a validated polygenic score.',
                 'A static addiction-cycle interpretation cannot simulate longitudinal recurrence, '
                 'individualized treatment effects or recovery trajectory.'],
 'retrieval_file': 'alcohol_use_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Critically read local abstracts; direct disorder evidence separated from related '
                   'mechanistic context',
 'evidence_worksheet': 'tmp/brain-ui-expansion/worksheets/alcohol_use_disorder.md',
 'source_work_ids': ['https://openalex.org/W1631734079',
                     'https://openalex.org/W1995185795',
                     'https://openalex.org/W2025171250',
                     'https://openalex.org/W2034205729',
                     'https://openalex.org/W2072284850',
                     'https://openalex.org/W2084200679',
                     'https://openalex.org/W2141757671',
                     'https://openalex.org/W2182643995',
                     'https://openalex.org/W2527123982',
                     'https://openalex.org/W2618381139',
                     'https://openalex.org/W2804174922',
                     'https://openalex.org/W2965794648',
                     'https://openalex.org/W3144349103',
                     'https://openalex.org/W4390657691',
                     'https://openalex.org/W57715494'],
 'gene_panel_status': 'Exploratory pathway-annotation panel selected from '
                      'transmitter/hormone/metabolism/pain concepts; not evidence of disorder-specific '
                      'causal variants, association replication or a diagnostic signature',
 'regional_state_status': 'Explicit systems-level proxies; regional arithmetic is a proposed interpretation, '
                          'not a finding from individual imaging or the healthy atlas'}


class AlcoholUseDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'aud_ventral_striatal_proxy': ['ventral striatum', 'nucleus accumbens'],
 'aud_extended_amygdala_proxy': ['CM (Amygdala) left', 'amygdala'],
 'aud_prefrontal_control_proxy': ['Area 9/46d (DLPFC) left', 'dorsolateral prefrontal'],
 'aud_insular_interoceptive_proxy': ['Area Id1 (Insula) left', 'insula']}
        self.region_descriptions = {'aud_ventral_striatal_proxy': 'Ventral-striatal representative of alcohol incentive and cue pressure; '
                               'reference connectivity does not establish individual craving or disorder '
                               'severity.',
 'aud_extended_amygdala_proxy': 'Amygdala representative of broader extended-amygdala stress processes; it '
                                'does not resolve the entire extended amygdala or directly measure CRF '
                                'signaling.',
 'aud_prefrontal_control_proxy': 'Prefrontal representative of alcohol-related regulatory burden; numerical '
                                 'scores are not cortical volume, activation or neuropsychological '
                                 'performance.',
 'aud_insular_interoceptive_proxy': 'Insular proxy for bodily and motivational aspects of alcohol urge; no '
                                    'single insular disease biomarker is assumed.'}
        self.input_nodes = {'aud_repeated_exposure_load': 'Illustrative cumulative alcohol exposure and adaptation burden; not standard '
                               'drinks, blood alcohol concentration or a clinical severity estimate.',
 'aud_cue_load': 'Scenario intensity of learned alcohol-related cues and opportunity; no laboratory '
                 'cue-reactivity or craving-scale score is implied.',
 'aud_stress_context': 'Illustrative stress or adverse-affect context that may interact with alcohol '
                       'reinforcement; not a cortisol assay or a measure of life events.',
 'aud_control_burden': 'Scenario burden on executive and inhibitory control relevant to alcohol-related '
                       'choices; no neuropsychological impairment is diagnosed.',
 'aud_withdrawal_history_load': 'Hypothetical history-related alcohol adaptation and abstinence discomfort '
                                'context; not a prediction of current withdrawal, seizures or delirium.',
 'aud_recovery_support': 'Composite recovery environment and patient-chosen support; the protective '
                         'subtraction does not estimate any medication, psychotherapy or detoxification '
                         'effect.'}
        self.latent_nodes = {'aud_incentive_learning_pressure': 'Assumed motivational pressure from learned alcohol reinforcement and '
                                    'cues; not measured dopamine release or a fitted incentive-sensitization '
                                    'parameter.',
 'aud_negative_reinforcement_pressure': 'Modeled pressure to seek alcohol to relieve aversive internal '
                                        'states; no current withdrawal syndrome or clinical indication is '
                                        'predicted.',
 'aud_excitation_inhibition_adaptation': 'Conceptual alcohol-related adaptation involving inhibitory and '
                                         'excitatory signaling; no GABA, glutamate concentration, receptor '
                                         'density or seizure risk is estimated.',
 'aud_executive_regulation_burden': 'Modeled burden on control over alcohol-related behavior, incorporating '
                                    'incentive and stress pressure; no proof of irreversible prefrontal '
                                    'damage.'}
        self.symptom_nodes = {'aud_cue_evoked_craving_pressure': 'Illustrative urge pressure evoked by modeled alcohol cues; not a '
                                    'craving questionnaire score or likelihood of drinking.',
 'aud_relief_seeking_pressure': 'Modeled alcohol-seeking pressure associated with relief from aversive '
                                'affect; does not indicate that alcohol is a useful or recommended coping '
                                'strategy.',
 'aud_impaired_control_pressure': 'Research disturbance index for regulation of alcohol-related behavior; '
                                  'not a count of diagnostic criteria or proof of lost agency.',
 'aud_compulsive_use_pressure': 'Hypothetical pressure toward persistent alcohol use despite adverse '
                                'context; no drinking quantity, relapse event or patient outcome is '
                                'predicted.'}
        self.phenotype_nodes = {'aud_cue_control_profile': 'Mean of modeled cue-related urge and regulatory burden; not an '
                            'alcohol-use-disorder severity score.',
 'aud_stress_relief_profile': 'Composite of negative-reinforcement context and persistent-use pressure; not '
                              'acute withdrawal severity or a relapse probability.',
 'aud_persistent_use_burden_profile': 'Mean of four modeled alcohol-related motivational and control '
                                      'pressures; unvalidated as a diagnostic or treatment-response metric.'}
        self.edge_table = [{'source': 'aud_recovery_support',
  'target': 'aud_incentive_learning_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_cue_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_stress_context',
  'target': 'aud_incentive_learning_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_cue_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_repeated_exposure_load',
  'target': 'aud_incentive_learning_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_cue_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_load',
  'target': 'aud_incentive_learning_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_cue_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_recovery_support',
  'target': 'aud_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*inputs['aud_withdrawal_history_load'] + 0.25*inputs['aud_stress_context'] + "
              "0.20*inputs['aud_repeated_exposure_load'] - 0.20*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_repeated_exposure_load',
  'target': 'aud_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*inputs['aud_withdrawal_history_load'] + 0.25*inputs['aud_stress_context'] + "
              "0.20*inputs['aud_repeated_exposure_load'] - 0.20*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_withdrawal_history_load',
  'target': 'aud_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*inputs['aud_withdrawal_history_load'] + 0.25*inputs['aud_stress_context'] + "
              "0.20*inputs['aud_repeated_exposure_load'] - 0.20*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_stress_context',
  'target': 'aud_negative_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*inputs['aud_withdrawal_history_load'] + 0.25*inputs['aud_stress_context'] + "
              "0.20*inputs['aud_repeated_exposure_load'] - 0.20*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_recovery_support',
  'target': 'aud_excitation_inhibition_adaptation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_withdrawal_history_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_stress_context',
  'target': 'aud_excitation_inhibition_adaptation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_withdrawal_history_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_repeated_exposure_load',
  'target': 'aud_excitation_inhibition_adaptation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_withdrawal_history_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_withdrawal_history_load',
  'target': 'aud_excitation_inhibition_adaptation',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_withdrawal_history_load'] + "
              "0.20*inputs['aud_stress_context'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_recovery_support',
  'target': 'aud_executive_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*inputs['aud_control_burden'] + 0.25*latents['aud_incentive_learning_pressure'] + "
              "0.20*latents['aud_negative_reinforcement_pressure'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_negative_reinforcement_pressure',
  'target': 'aud_executive_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*inputs['aud_control_burden'] + 0.25*latents['aud_incentive_learning_pressure'] + "
              "0.20*latents['aud_negative_reinforcement_pressure'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_control_burden',
  'target': 'aud_executive_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*inputs['aud_control_burden'] + 0.25*latents['aud_incentive_learning_pressure'] + "
              "0.20*latents['aud_negative_reinforcement_pressure'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_incentive_learning_pressure',
  'target': 'aud_executive_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*inputs['aud_control_burden'] + 0.25*latents['aud_incentive_learning_pressure'] + "
              "0.20*latents['aud_negative_reinforcement_pressure'] - 0.15*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_incentive_learning_pressure',
  'target': 'aud_ventral_striatal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*latents['aud_incentive_learning_pressure'] + 0.25*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_load',
  'target': 'aud_ventral_striatal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*latents['aud_incentive_learning_pressure'] + 0.25*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_negative_reinforcement_pressure',
  'target': 'aud_extended_amygdala_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*latents['aud_negative_reinforcement_pressure'] + "
              "0.25*latents['aud_excitation_inhibition_adaptation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_excitation_inhibition_adaptation',
  'target': 'aud_extended_amygdala_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*latents['aud_negative_reinforcement_pressure'] + "
              "0.25*latents['aud_excitation_inhibition_adaptation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_executive_regulation_burden',
  'target': 'aud_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*latents['aud_executive_regulation_burden'] + "
              "0.25*latents['aud_excitation_inhibition_adaptation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_excitation_inhibition_adaptation',
  'target': 'aud_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*latents['aud_executive_regulation_burden'] + "
              "0.25*latents['aud_excitation_inhibition_adaptation']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_load',
  'target': 'aud_insular_interoceptive_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.35*latents['aud_negative_reinforcement_pressure'] + "
              "0.25*latents['aud_incentive_learning_pressure'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_negative_reinforcement_pressure',
  'target': 'aud_insular_interoceptive_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.35*latents['aud_negative_reinforcement_pressure'] + "
              "0.25*latents['aud_incentive_learning_pressure'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_incentive_learning_pressure',
  'target': 'aud_insular_interoceptive_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.35*latents['aud_negative_reinforcement_pressure'] + "
              "0.25*latents['aud_incentive_learning_pressure'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_load',
  'target': 'aud_cue_evoked_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*regional_state['aud_ventral_striatal_proxy'] + "
              "0.25*regional_state['aud_insular_interoceptive_proxy'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_ventral_striatal_proxy',
  'target': 'aud_cue_evoked_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*regional_state['aud_ventral_striatal_proxy'] + "
              "0.25*regional_state['aud_insular_interoceptive_proxy'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_insular_interoceptive_proxy',
  'target': 'aud_cue_evoked_craving_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "0.40*regional_state['aud_ventral_striatal_proxy'] + "
              "0.25*regional_state['aud_insular_interoceptive_proxy'] + 0.20*inputs['aud_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_stress_context',
  'target': 'aud_relief_seeking_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*regional_state['aud_extended_amygdala_proxy'] + "
              "0.25*latents['aud_negative_reinforcement_pressure'] + 0.20*inputs['aud_stress_context']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_extended_amygdala_proxy',
  'target': 'aud_relief_seeking_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*regional_state['aud_extended_amygdala_proxy'] + "
              "0.25*latents['aud_negative_reinforcement_pressure'] + 0.20*inputs['aud_stress_context']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_negative_reinforcement_pressure',
  'target': 'aud_relief_seeking_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "0.40*regional_state['aud_extended_amygdala_proxy'] + "
              "0.25*latents['aud_negative_reinforcement_pressure'] + 0.20*inputs['aud_stress_context']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_relief_seeking_pressure',
  'target': 'aud_impaired_control_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*regional_state['aud_prefrontal_control_proxy'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_prefrontal_control_proxy',
  'target': 'aud_impaired_control_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*regional_state['aud_prefrontal_control_proxy'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_evoked_craving_pressure',
  'target': 'aud_impaired_control_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2527123982',
                 'https://openalex.org/W2025171250'],
  'equation': "0.40*regional_state['aud_prefrontal_control_proxy'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_recovery_support',
  'target': 'aud_compulsive_use_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.35*symptoms['aud_impaired_control_pressure'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_relief_seeking_pressure',
  'target': 'aud_compulsive_use_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.35*symptoms['aud_impaired_control_pressure'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_impaired_control_pressure',
  'target': 'aud_compulsive_use_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.35*symptoms['aud_impaired_control_pressure'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_evoked_craving_pressure',
  'target': 'aud_compulsive_use_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "0.35*symptoms['aud_impaired_control_pressure'] + "
              "0.25*symptoms['aud_cue_evoked_craving_pressure'] + "
              "0.20*symptoms['aud_relief_seeking_pressure'] - 0.10*inputs['aud_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_evoked_craving_pressure',
  'target': 'aud_cue_control_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_impaired_control_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_impaired_control_pressure',
  'target': 'aud_cue_control_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2618381139',
                 'https://openalex.org/W2141757671'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_impaired_control_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_relief_seeking_pressure',
  'target': 'aud_stress_relief_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "self._mean([symptoms['aud_relief_seeking_pressure'],regional_state['aud_extended_amygdala_proxy'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_extended_amygdala_proxy',
  'target': 'aud_stress_relief_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "self._mean([symptoms['aud_relief_seeking_pressure'],regional_state['aud_extended_amygdala_proxy'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_compulsive_use_pressure',
  'target': 'aud_stress_relief_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2965794648',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2072284850',
                 'https://openalex.org/W2034205729'],
  'equation': "self._mean([symptoms['aud_relief_seeking_pressure'],regional_state['aud_extended_amygdala_proxy'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_cue_evoked_craving_pressure',
  'target': 'aud_persistent_use_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_relief_seeking_pressure'],symptoms['aud_impaired_control_pressure'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_relief_seeking_pressure',
  'target': 'aud_persistent_use_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_relief_seeking_pressure'],symptoms['aud_impaired_control_pressure'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_impaired_control_pressure',
  'target': 'aud_persistent_use_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_relief_seeking_pressure'],symptoms['aud_impaired_control_pressure'],symptoms['aud_compulsive_use_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'aud_compulsive_use_pressure',
  'target': 'aud_persistent_use_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W3144349103',
                 'https://openalex.org/W2084200679',
                 'https://openalex.org/W2141757671',
                 'https://openalex.org/W2182643995',
                 'https://openalex.org/W1995185795'],
  'equation': "self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_relief_seeking_pressure'],symptoms['aud_impaired_control_pressure'],symptoms['aud_compulsive_use_pressure']])",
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
        aud_repeated_exposure_load: float = 0.5,
        aud_cue_load: float = 0.5,
        aud_stress_context: float = 0.4,
        aud_control_burden: float = 0.4,
        aud_withdrawal_history_load: float = 0.3,
        aud_recovery_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Alcohol Use Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'aud_repeated_exposure_load': self._clip01(aud_repeated_exposure_load),
            'aud_cue_load': self._clip01(aud_cue_load),
            'aud_stress_context': self._clip01(aud_stress_context),
            'aud_control_burden': self._clip01(aud_control_burden),
            'aud_withdrawal_history_load': self._clip01(aud_withdrawal_history_load),
            'aud_recovery_support': self._clip01(aud_recovery_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['aud_incentive_learning_pressure'] = self._clip01(0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_cue_load'] + 0.20*inputs['aud_stress_context'] - 0.15*inputs['aud_recovery_support'])
        latents['aud_negative_reinforcement_pressure'] = self._clip01(0.40*inputs['aud_withdrawal_history_load'] + 0.25*inputs['aud_stress_context'] + 0.20*inputs['aud_repeated_exposure_load'] - 0.20*inputs['aud_recovery_support'])
        latents['aud_excitation_inhibition_adaptation'] = self._clip01(0.40*inputs['aud_repeated_exposure_load'] + 0.25*inputs['aud_withdrawal_history_load'] + 0.20*inputs['aud_stress_context'] - 0.10*inputs['aud_recovery_support'])
        latents['aud_executive_regulation_burden'] = self._clip01(0.40*inputs['aud_control_burden'] + 0.25*latents['aud_incentive_learning_pressure'] + 0.20*latents['aud_negative_reinforcement_pressure'] - 0.15*inputs['aud_recovery_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['aud_ventral_striatal_proxy'] = self._clip01(0.40*latents['aud_incentive_learning_pressure'] + 0.25*inputs['aud_cue_load'])
        regional_state['aud_extended_amygdala_proxy'] = self._clip01(0.40*latents['aud_negative_reinforcement_pressure'] + 0.25*latents['aud_excitation_inhibition_adaptation'])
        regional_state['aud_prefrontal_control_proxy'] = self._clip01(0.40*latents['aud_executive_regulation_burden'] + 0.25*latents['aud_excitation_inhibition_adaptation'])
        regional_state['aud_insular_interoceptive_proxy'] = self._clip01(0.35*latents['aud_negative_reinforcement_pressure'] + 0.25*latents['aud_incentive_learning_pressure'] + 0.20*inputs['aud_cue_load'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['aud_cue_evoked_craving_pressure'] = self._clip01(0.40*regional_state['aud_ventral_striatal_proxy'] + 0.25*regional_state['aud_insular_interoceptive_proxy'] + 0.20*inputs['aud_cue_load'])
        symptoms['aud_relief_seeking_pressure'] = self._clip01(0.40*regional_state['aud_extended_amygdala_proxy'] + 0.25*latents['aud_negative_reinforcement_pressure'] + 0.20*inputs['aud_stress_context'])
        symptoms['aud_impaired_control_pressure'] = self._clip01(0.40*regional_state['aud_prefrontal_control_proxy'] + 0.25*symptoms['aud_cue_evoked_craving_pressure'] + 0.20*symptoms['aud_relief_seeking_pressure'])
        symptoms['aud_compulsive_use_pressure'] = self._clip01(0.35*symptoms['aud_impaired_control_pressure'] + 0.25*symptoms['aud_cue_evoked_craving_pressure'] + 0.20*symptoms['aud_relief_seeking_pressure'] - 0.10*inputs['aud_recovery_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['aud_cue_control_profile'] = self._clip01(self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_impaired_control_pressure']]))
        phenotypes['aud_stress_relief_profile'] = self._clip01(self._mean([symptoms['aud_relief_seeking_pressure'],regional_state['aud_extended_amygdala_proxy'],symptoms['aud_compulsive_use_pressure']]))
        phenotypes['aud_persistent_use_burden_profile'] = self._clip01(self._mean([symptoms['aud_cue_evoked_craving_pressure'],symptoms['aud_relief_seeking_pressure'],symptoms['aud_impaired_control_pressure'],symptoms['aud_compulsive_use_pressure']]))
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
    model = AlcoholUseDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
