# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Gambling Disorder: source-grounded mechanistic research scaffold.

Hypothetical uncertainty-related salience, cue learning, habits, regulatory burden and distress interact in a source-informed behavioral-addiction graph. The model explores persistence and stopping difficulty; it does not calculate odds, wagering returns, financial losses or optimal gambling strategies.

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
DEFAULT_GENE_PANEL = ['DRD2', 'DRD3', 'COMT', 'SLC6A4']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 161,
 'chapter_file': '161_gambling_disorder.md',
 'chapter_path': 'chapters/161_gambling_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'control_directions': {'gambling_uncertainty_salience_load': {'direction': 'increasing',
                                                               'target_phenotypes': ['gambling_cue_habit_profile',
                                                                                     'gambling_regulation_distress_profile',
                                                                                     'gambling_integrated_burden_profile']},
                        'gambling_cue_load': {'direction': 'increasing',
                                              'target_phenotypes': ['gambling_cue_habit_profile',
                                                                    'gambling_regulation_distress_profile',
                                                                    'gambling_integrated_burden_profile']},
                        'gambling_habit_load': {'direction': 'increasing',
                                                'target_phenotypes': ['gambling_cue_habit_profile',
                                                                      'gambling_regulation_distress_profile',
                                                                      'gambling_integrated_burden_profile']},
                        'gambling_control_burden': {'direction': 'increasing',
                                                    'target_phenotypes': ['gambling_cue_habit_profile',
                                                                          'gambling_regulation_distress_profile',
                                                                          'gambling_integrated_burden_profile']},
                        'gambling_stress_context': {'direction': 'increasing',
                                                    'target_phenotypes': ['gambling_cue_habit_profile',
                                                                          'gambling_regulation_distress_profile',
                                                                          'gambling_integrated_burden_profile']},
                        'gambling_recovery_support': {'direction': 'decreasing',
                                                      'target_phenotypes': ['gambling_cue_habit_profile',
                                                                            'gambling_regulation_distress_profile',
                                                                            'gambling_integrated_burden_profile']}},
 'limitations': ['Gambling frequency, enthusiasm or exposure alone does not establish a disorder; distress '
                 'and impairment require independent clinical interpretation.',
                 'Parkinson/dopaminergic-treatment cases are distinct mechanistic contexts and do not '
                 'establish a universal primary-gambling-disorder mechanism.',
                 'Drug withdrawal cannot be transplanted into behavioral addiction as a receptor-transition '
                 'model; this scaffold has no pharmacological withdrawal gate.',
                 'Assumed equations do not simulate wagers, odds, returns, loss chasing strategies, income, '
                 'debt or financial decisions.'],
 'retrieval_file': 'gambling_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Critically read local abstracts; direct disorder evidence separated from related '
                   'mechanistic context',
 'evidence_worksheet': 'tmp/brain-ui-expansion/worksheets/gambling_disorder.md',
 'source_work_ids': ['https://openalex.org/W1915176043',
                     'https://openalex.org/W1996897619',
                     'https://openalex.org/W2015144607',
                     'https://openalex.org/W2028099964',
                     'https://openalex.org/W2126524907',
                     'https://openalex.org/W2338185525',
                     'https://openalex.org/W2634239510',
                     'https://openalex.org/W2794162231',
                     'https://openalex.org/W2806205722',
                     'https://openalex.org/W2914001608',
                     'https://openalex.org/W2921363374',
                     'https://openalex.org/W2957522434',
                     'https://openalex.org/W3011772232',
                     'https://openalex.org/W3109792940',
                     'https://openalex.org/W4236437901',
                     'https://openalex.org/W4385850737',
                     'https://openalex.org/W4403136944',
                     'https://openalex.org/W61924640'],
 'gene_panel_status': 'Exploratory pathway-annotation panel selected from '
                      'transmitter/hormone/metabolism/pain concepts; not evidence of disorder-specific '
                      'causal variants, association replication or a diagnostic signature',
 'regional_state_status': 'Explicit systems-level proxies; regional arithmetic is a proposed interpretation, '
                          'not a finding from individual imaging or the healthy atlas'}


class GamblingDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'gambling_ventral_striatal_proxy': ['ventral striatum', 'nucleus accumbens'],
 'gambling_orbitofrontal_value_proxy': ['Area Fo4 (OFC) left', 'orbitofrontal'],
 'gambling_prefrontal_control_proxy': ['Area 9/46d (DLPFC) left', 'dorsolateral prefrontal'],
 'gambling_insular_distress_proxy': ['Area Id1 (Insula) left', 'insula']}
        self.region_descriptions = {'gambling_ventral_striatal_proxy': 'Ventral-striatal representative of proposed incentive and repetition '
                                    'processes; a systems proxy, not an individual gambling-disorder imaging '
                                    'signature.',
 'gambling_orbitofrontal_value_proxy': 'Orbitofrontal proxy for uncertainty and value-interpretation burden; '
                                       'no real-world value calculation, outcome prediction or financial '
                                       'recommendation.',
 'gambling_prefrontal_control_proxy': 'Prefrontal representative of stopping and flexible choice context; '
                                      'not measured brain activity or a universal motor-inhibition deficit.',
 'gambling_insular_distress_proxy': 'Insular proxy for subjective salience and distress context; its state '
                                    'is a proposed interpretation independent of healthy-atlas features.'}
        self.input_nodes = {'gambling_uncertainty_salience_load': 'Illustrative motivational pull of uncertain rewards or distorted '
                                       'reward expectations; not actual odds, expected returns or a wagering '
                                       'parameter.',
 'gambling_cue_load': 'Scenario salience of learned gambling-related cues and opportunities; not a '
                      'cue-reactivity test or a recommendation about a gambling environment.',
 'gambling_habit_load': 'Hypothetical strength of learned repetitive engagement patterns; not a diagnosis '
                        'based on frequency or time spent gambling.',
 'gambling_control_burden': 'Scenario burden on stopping and flexible decision-making; not a '
                            'neuropsychological impairment, personality judgment or measure of agency.',
 'gambling_stress_context': 'Illustrative distress context interacting with persistent engagement; not a '
                            'mood diagnosis or an inference that gambling usefully relieves distress.',
 'gambling_recovery_support': 'Composite patient-chosen support, access to help and protective environment; '
                              'no intervention effect size, financial strategy or investment advice is '
                              'estimated.'}
        self.latent_nodes = {'gambling_incentive_pull': 'Assumed motivational pull of uncertain outcomes and learned cues; not dopamine '
                            'concentration, reward probability or evidence of a universal reward deficit.',
 'gambling_habit_persistence_pressure': 'Modeled pressure toward repetitive engagement patterns; static '
                                        'arithmetic does not simulate habit acquisition or establish that '
                                        'repetition alone is pathological.',
 'gambling_regulation_burden': 'Illustrative burden on stopping and flexible action selection; not a '
                               'cognitive test or proof of a permanent prefrontal dysfunction.',
 'gambling_distress_engagement_loop': 'One-pass interpretation of distress and repeated engagement '
                                      'reinforcing one another; no financial exposure, physiological drug '
                                      'withdrawal or clinical causal effect is modeled.'}
        self.symptom_nodes = {'gambling_urge_pressure': 'Relative modeled urge for engagement; not a craving questionnaire or a '
                           'prediction that an individual will gamble.',
 'gambling_persistence_despite_context': 'Illustrative persistence pressure despite adverse context; no '
                                         'monetary loss, wager count or real-world outcome is calculated.',
 'gambling_stopping_difficulty': 'Modeled difficulty interrupting an unwanted engagement pattern; not a '
                                 'diagnostic criterion count, proof of lost agency or a validated cognitive '
                                 'score.',
 'gambling_distress_related_return_pressure': 'Hypothetical pressure toward renewed engagement during '
                                              'distress; no event probability, clinical outcome or useful '
                                              'coping benefit is asserted.',
 'gambling_functional_burden': 'Illustrative disturbance of personally valued function in the scenario; not '
                               'debt, income, legal risk, financial harm or a social-outcome prediction.'}
        self.phenotype_nodes = {'gambling_cue_habit_profile': 'Mean of modeled urge and repetitive engagement pressure; not an estimate of '
                               'gambling frequency or severity.',
 'gambling_regulation_distress_profile': 'Research composite of stopping difficulty and distress-linked '
                                         'persistence; not a mood diagnosis or recurrence probability.',
 'gambling_integrated_burden_profile': 'Mean of five modeled disturbance indices; not a diagnostic '
                                       'threshold, treatment-selection score, financial forecast or odds '
                                       'calculation.'}
        self.edge_table = [{'source': 'gambling_recovery_support',
  'target': 'gambling_incentive_pull',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*inputs['gambling_uncertainty_salience_load'] + 0.25*inputs['gambling_cue_load'] + "
              "0.20*inputs['gambling_stress_context'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stress_context',
  'target': 'gambling_incentive_pull',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*inputs['gambling_uncertainty_salience_load'] + 0.25*inputs['gambling_cue_load'] + "
              "0.20*inputs['gambling_stress_context'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_uncertainty_salience_load',
  'target': 'gambling_incentive_pull',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*inputs['gambling_uncertainty_salience_load'] + 0.25*inputs['gambling_cue_load'] + "
              "0.20*inputs['gambling_stress_context'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_cue_load',
  'target': 'gambling_incentive_pull',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*inputs['gambling_uncertainty_salience_load'] + 0.25*inputs['gambling_cue_load'] + "
              "0.20*inputs['gambling_stress_context'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_recovery_support',
  'target': 'gambling_habit_persistence_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*inputs['gambling_habit_load'] + 0.25*latents['gambling_incentive_pull'] + "
              "0.20*inputs['gambling_cue_load'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_cue_load',
  'target': 'gambling_habit_persistence_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*inputs['gambling_habit_load'] + 0.25*latents['gambling_incentive_pull'] + "
              "0.20*inputs['gambling_cue_load'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_load',
  'target': 'gambling_habit_persistence_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*inputs['gambling_habit_load'] + 0.25*latents['gambling_incentive_pull'] + "
              "0.20*inputs['gambling_cue_load'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_incentive_pull',
  'target': 'gambling_habit_persistence_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*inputs['gambling_habit_load'] + 0.25*latents['gambling_incentive_pull'] + "
              "0.20*inputs['gambling_cue_load'] - 0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_recovery_support',
  'target': 'gambling_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*inputs['gambling_control_burden'] + 0.25*latents['gambling_habit_persistence_pressure'] "
              "+ 0.20*inputs['gambling_stress_context'] - 0.20*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stress_context',
  'target': 'gambling_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*inputs['gambling_control_burden'] + 0.25*latents['gambling_habit_persistence_pressure'] "
              "+ 0.20*inputs['gambling_stress_context'] - 0.20*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_control_burden',
  'target': 'gambling_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*inputs['gambling_control_burden'] + 0.25*latents['gambling_habit_persistence_pressure'] "
              "+ 0.20*inputs['gambling_stress_context'] - 0.20*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_persistence_pressure',
  'target': 'gambling_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*inputs['gambling_control_burden'] + 0.25*latents['gambling_habit_persistence_pressure'] "
              "+ 0.20*inputs['gambling_stress_context'] - 0.20*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_recovery_support',
  'target': 'gambling_distress_engagement_loop',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*inputs['gambling_stress_context'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*latents['gambling_habit_persistence_pressure'] - "
              "0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_persistence_pressure',
  'target': 'gambling_distress_engagement_loop',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*inputs['gambling_stress_context'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*latents['gambling_habit_persistence_pressure'] - "
              "0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stress_context',
  'target': 'gambling_distress_engagement_loop',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*inputs['gambling_stress_context'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*latents['gambling_habit_persistence_pressure'] - "
              "0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_regulation_burden',
  'target': 'gambling_distress_engagement_loop',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*inputs['gambling_stress_context'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*latents['gambling_habit_persistence_pressure'] - "
              "0.15*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_incentive_pull',
  'target': 'gambling_ventral_striatal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2914001608'],
  'equation': "0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_habit_persistence_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_persistence_pressure',
  'target': 'gambling_ventral_striatal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2914001608'],
  'equation': "0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_habit_persistence_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_uncertainty_salience_load',
  'target': 'gambling_orbitofrontal_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*inputs['gambling_uncertainty_salience_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_incentive_pull',
  'target': 'gambling_orbitofrontal_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*inputs['gambling_uncertainty_salience_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_regulation_burden',
  'target': 'gambling_orbitofrontal_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_regulation_burden'] + "
              "0.20*inputs['gambling_uncertainty_salience_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_regulation_burden',
  'target': 'gambling_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*latents['gambling_regulation_burden'] + "
              "0.25*latents['gambling_habit_persistence_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_persistence_pressure',
  'target': 'gambling_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*latents['gambling_regulation_burden'] + "
              "0.25*latents['gambling_habit_persistence_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_distress_engagement_loop',
  'target': 'gambling_insular_distress_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*latents['gambling_distress_engagement_loop'] + 0.25*latents['gambling_incentive_pull']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_incentive_pull',
  'target': 'gambling_insular_distress_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Proposed regional proxy; broader mechanistic extrapolation; assumed coefficients',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*latents['gambling_distress_engagement_loop'] + 0.25*latents['gambling_incentive_pull']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_cue_load',
  'target': 'gambling_urge_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2914001608'],
  'equation': "0.40*regional_state['gambling_ventral_striatal_proxy'] + "
              "0.25*latents['gambling_incentive_pull'] + 0.20*inputs['gambling_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_ventral_striatal_proxy',
  'target': 'gambling_urge_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2914001608'],
  'equation': "0.40*regional_state['gambling_ventral_striatal_proxy'] + "
              "0.25*latents['gambling_incentive_pull'] + 0.20*inputs['gambling_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_incentive_pull',
  'target': 'gambling_urge_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2914001608'],
  'equation': "0.40*regional_state['gambling_ventral_striatal_proxy'] + "
              "0.25*latents['gambling_incentive_pull'] + 0.20*inputs['gambling_cue_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_urge_pressure',
  'target': 'gambling_persistence_despite_context',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*latents['gambling_habit_persistence_pressure'] + "
              "0.25*regional_state['gambling_orbitofrontal_value_proxy'] + "
              "0.20*symptoms['gambling_urge_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_habit_persistence_pressure',
  'target': 'gambling_persistence_despite_context',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*latents['gambling_habit_persistence_pressure'] + "
              "0.25*regional_state['gambling_orbitofrontal_value_proxy'] + "
              "0.20*symptoms['gambling_urge_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_orbitofrontal_value_proxy',
  'target': 'gambling_persistence_despite_context',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "0.40*latents['gambling_habit_persistence_pressure'] + "
              "0.25*regional_state['gambling_orbitofrontal_value_proxy'] + "
              "0.20*symptoms['gambling_urge_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_regulation_burden',
  'target': 'gambling_stopping_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*regional_state['gambling_prefrontal_control_proxy'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*latents['gambling_regulation_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_prefrontal_control_proxy',
  'target': 'gambling_stopping_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*regional_state['gambling_prefrontal_control_proxy'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*latents['gambling_regulation_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_persistence_despite_context',
  'target': 'gambling_stopping_difficulty',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "0.40*regional_state['gambling_prefrontal_control_proxy'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*latents['gambling_regulation_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stopping_difficulty',
  'target': 'gambling_distress_related_return_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*regional_state['gambling_insular_distress_proxy'] + "
              "0.25*latents['gambling_distress_engagement_loop'] + "
              "0.20*symptoms['gambling_stopping_difficulty']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_insular_distress_proxy',
  'target': 'gambling_distress_related_return_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*regional_state['gambling_insular_distress_proxy'] + "
              "0.25*latents['gambling_distress_engagement_loop'] + "
              "0.20*symptoms['gambling_stopping_difficulty']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_distress_engagement_loop',
  'target': 'gambling_distress_related_return_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W3109792940',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2634239510',
                 'https://openalex.org/W1996897619'],
  'equation': "0.40*regional_state['gambling_insular_distress_proxy'] + "
              "0.25*latents['gambling_distress_engagement_loop'] + "
              "0.20*symptoms['gambling_stopping_difficulty']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_recovery_support',
  'target': 'gambling_functional_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W4403136944',
                 'https://openalex.org/W3011772232'],
  'equation': "0.35*symptoms['gambling_stopping_difficulty'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*symptoms['gambling_distress_related_return_pressure'] - "
              "0.10*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_distress_related_return_pressure',
  'target': 'gambling_functional_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W4403136944',
                 'https://openalex.org/W3011772232'],
  'equation': "0.35*symptoms['gambling_stopping_difficulty'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*symptoms['gambling_distress_related_return_pressure'] - "
              "0.10*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stopping_difficulty',
  'target': 'gambling_functional_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W4403136944',
                 'https://openalex.org/W3011772232'],
  'equation': "0.35*symptoms['gambling_stopping_difficulty'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*symptoms['gambling_distress_related_return_pressure'] - "
              "0.10*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_persistence_despite_context',
  'target': 'gambling_functional_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative source context; assumed directional equation; no fitted effect size',
  'source_ids': ['https://openalex.org/W4385850737',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W4403136944',
                 'https://openalex.org/W3011772232'],
  'equation': "0.35*symptoms['gambling_stopping_difficulty'] + "
              "0.25*symptoms['gambling_persistence_despite_context'] + "
              "0.20*symptoms['gambling_distress_related_return_pressure'] - "
              "0.10*inputs['gambling_recovery_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_urge_pressure',
  'target': 'gambling_cue_habit_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_persistence_despite_context',
  'target': 'gambling_cue_habit_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W61924640',
                 'https://openalex.org/W2338185525',
                 'https://openalex.org/W2015144607',
                 'https://openalex.org/W4236437901'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stopping_difficulty',
  'target': 'gambling_regulation_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "self._mean([symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_distress_related_return_pressure',
  'target': 'gambling_regulation_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W1915176043',
                 'https://openalex.org/W61924640',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2957522434',
                 'https://openalex.org/W2794162231'],
  'equation': "self._mean([symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_urge_pressure',
  'target': 'gambling_integrated_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_persistence_despite_context',
  'target': 'gambling_integrated_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_stopping_difficulty',
  'target': 'gambling_integrated_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_distress_related_return_pressure',
  'target': 'gambling_integrated_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gambling_functional_burden',
  'target': 'gambling_integrated_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Descriptive composite; assumed coefficients',
  'source_ids': ['https://openalex.org/W2806205722',
                 'https://openalex.org/W1915176043',
                 'https://openalex.org/W2921363374',
                 'https://openalex.org/W2126524907',
                 'https://openalex.org/W2028099964'],
  'equation': "self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']])",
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
        gambling_uncertainty_salience_load: float = 0.5,
        gambling_cue_load: float = 0.5,
        gambling_habit_load: float = 0.4,
        gambling_control_burden: float = 0.4,
        gambling_stress_context: float = 0.4,
        gambling_recovery_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Gambling Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'gambling_uncertainty_salience_load': self._clip01(gambling_uncertainty_salience_load),
            'gambling_cue_load': self._clip01(gambling_cue_load),
            'gambling_habit_load': self._clip01(gambling_habit_load),
            'gambling_control_burden': self._clip01(gambling_control_burden),
            'gambling_stress_context': self._clip01(gambling_stress_context),
            'gambling_recovery_support': self._clip01(gambling_recovery_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['gambling_incentive_pull'] = self._clip01(0.40*inputs['gambling_uncertainty_salience_load'] + 0.25*inputs['gambling_cue_load'] + 0.20*inputs['gambling_stress_context'] - 0.15*inputs['gambling_recovery_support'])
        latents['gambling_habit_persistence_pressure'] = self._clip01(0.40*inputs['gambling_habit_load'] + 0.25*latents['gambling_incentive_pull'] + 0.20*inputs['gambling_cue_load'] - 0.15*inputs['gambling_recovery_support'])
        latents['gambling_regulation_burden'] = self._clip01(0.40*inputs['gambling_control_burden'] + 0.25*latents['gambling_habit_persistence_pressure'] + 0.20*inputs['gambling_stress_context'] - 0.20*inputs['gambling_recovery_support'])
        latents['gambling_distress_engagement_loop'] = self._clip01(0.40*inputs['gambling_stress_context'] + 0.25*latents['gambling_regulation_burden'] + 0.20*latents['gambling_habit_persistence_pressure'] - 0.15*inputs['gambling_recovery_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['gambling_ventral_striatal_proxy'] = self._clip01(0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_habit_persistence_pressure'])
        regional_state['gambling_orbitofrontal_value_proxy'] = self._clip01(0.40*latents['gambling_incentive_pull'] + 0.25*latents['gambling_regulation_burden'] + 0.20*inputs['gambling_uncertainty_salience_load'])
        regional_state['gambling_prefrontal_control_proxy'] = self._clip01(0.40*latents['gambling_regulation_burden'] + 0.25*latents['gambling_habit_persistence_pressure'])
        regional_state['gambling_insular_distress_proxy'] = self._clip01(0.40*latents['gambling_distress_engagement_loop'] + 0.25*latents['gambling_incentive_pull'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['gambling_urge_pressure'] = self._clip01(0.40*regional_state['gambling_ventral_striatal_proxy'] + 0.25*latents['gambling_incentive_pull'] + 0.20*inputs['gambling_cue_load'])
        symptoms['gambling_persistence_despite_context'] = self._clip01(0.40*latents['gambling_habit_persistence_pressure'] + 0.25*regional_state['gambling_orbitofrontal_value_proxy'] + 0.20*symptoms['gambling_urge_pressure'])
        symptoms['gambling_stopping_difficulty'] = self._clip01(0.40*regional_state['gambling_prefrontal_control_proxy'] + 0.25*symptoms['gambling_persistence_despite_context'] + 0.20*latents['gambling_regulation_burden'])
        symptoms['gambling_distress_related_return_pressure'] = self._clip01(0.40*regional_state['gambling_insular_distress_proxy'] + 0.25*latents['gambling_distress_engagement_loop'] + 0.20*symptoms['gambling_stopping_difficulty'])
        symptoms['gambling_functional_burden'] = self._clip01(0.35*symptoms['gambling_stopping_difficulty'] + 0.25*symptoms['gambling_persistence_despite_context'] + 0.20*symptoms['gambling_distress_related_return_pressure'] - 0.10*inputs['gambling_recovery_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['gambling_cue_habit_profile'] = self._clip01(self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context']]))
        phenotypes['gambling_regulation_distress_profile'] = self._clip01(self._mean([symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure']]))
        phenotypes['gambling_integrated_burden_profile'] = self._clip01(self._mean([symptoms['gambling_urge_pressure'],symptoms['gambling_persistence_despite_context'],symptoms['gambling_stopping_difficulty'],symptoms['gambling_distress_related_return_pressure'],symptoms['gambling_functional_burden']]))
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
    model = GamblingDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
