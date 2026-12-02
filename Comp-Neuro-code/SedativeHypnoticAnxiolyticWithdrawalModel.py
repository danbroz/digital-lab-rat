# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Sedative, Hypnotic, or Anxiolytic Withdrawal: source-grounded mechanistic research scaffold.

A prior inhibitory-system adaptation scenario interacts with reduction of sedative effect. Adaptation times reduction gates the withdrawal drive; downstream excitation, autonomic/sleep and sensory/cognitive burdens are separate. No taper schedule, dose conversion, seizure probability or clinical management plan is generated.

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
DEFAULT_GENE_PANEL = ['GABRA1', 'GABRA2', 'GABRG2', 'GRIN2B', 'SLC6A1']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 159,
 'chapter_file': '159_sedative_hypnotic_anxiolytic_withdrawal.md',
 'chapter_path': 'chapters/159_sedative_hypnotic_anxiolytic_withdrawal.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['Physiological adaptation and withdrawal are distinct from a sedative use disorder; '
                 'prescribed use may produce adaptation.',
                 'Benzodiazepine-dominant evidence is not assumed equivalent across barbiturates, Z-drugs '
                 'and every anxiolytic.',
                 'No dose, half-life, taper schedule, treatment adjustment, seizure probability or '
                 'medical-stability estimate is produced.',
                 'Rebound, return of an underlying disorder and withdrawal cannot be separated without '
                 'clinical history and measurements.'],
 'retrieval_file': 'sedative_hypnotic_anxiolytic_withdrawal_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W2127281247',
                       'title': 'Neuropsychiatric aspects of sedative drug withdrawal',
                       'doi': 'https://doi.org/10.1002/hup.470030304',
                       'record_year': 1988,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W79539540',
                       'title': '[Abuse potential during use and withdrawal psychosis after treatment with '
                                'the hypnotic zolpidem (Stilnoct)].',
                       'doi': '',
                       'record_year': 1993,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4290350433',
                       'title': 'Long-term anxiolytic therapy: the issue of drug withdrawal.',
                       'doi': '',
                       'record_year': 1987,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2461568307',
                       'title': 'Sedative/Hypnotic Dependence: Patient Stabilization, Tolerance Testing, and '
                                'Withdrawal',
                       'doi': 'https://doi.org/10.1177/106002808602000702',
                       'record_year': 1986,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2204504716',
                       'title': 'Benzodiazepine dependence and withdrawal: identification and medical '
                                'management.',
                       'doi': '',
                       'record_year': 1992,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2262701290',
                       'title': 'Zolpidem Dependence, Withdrawal Seizure and Comorbidity Following Different '
                                'Outcomes: Two case Reports and a Review of the Literature',
                       'doi': 'https://doi.org/10.6136/jms.2008.28(6).263',
                       'record_year': 2008,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4382236992',
                       'title': 'Zolpidem Dependence with Withdrawal Seizures',
                       'doi': 'https://doi.org/10.4103/ajim.ajim_98_21',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2019047388',
                       'title': 'Alcohol and Benzodiazepines: Withdrawal Syndromes',
                       'doi': 'https://doi.org/10.1111/j.1530-0277.1980.tb04808.x',
                       'record_year': 1980,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3215351832',
                       'title': 'Ketamine: A Potential Adjunct for Severe Benzodiazepine Withdrawal',
                       'doi': 'https://doi.org/10.7759/cureus.20114',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2336615682',
                       'title': 'Benzodiazepine dependence: strategies for prevention and withdrawal',
                       'doi': '',
                       'record_year': 1996,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2063995940',
                       'title': 'The benzodiazepine withdrawal syndrome',
                       'doi': 'https://doi.org/10.1111/j.1360-0443.1994.tb03743.x',
                       'record_year': 1994,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2161767972',
                       'title': 'Withdrawal phenomena after long-term administration of benzodiazepines',
                       'doi': 'https://doi.org/10.1097/00004714-198308000-00017',
                       'record_year': 1983,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1986626993',
                       'title': 'Catatonia in mixed alcohol and benzodiazepine withdrawal',
                       'doi': 'https://doi.org/10.4103/0976-500x.142449',
                       'record_year': 2014,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W189042985',
                       'title': 'Guidelines for the clinical use of benzodiazepines: pharmacokinetics, '
                                'dependency, rebound and withdrawal. Canadian Society for Clinical '
                                'Pharmacology.',
                       'doi': '',
                       'record_year': 1999,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3108732537',
                       'title': 'Benzodiazepine Withdrawal',
                       'doi': 'https://doi.org/10.1093/med/9780197517277.003.0008',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2155517380',
                       'title': 'Depression following withdrawal from long-term benzodiazepine use: a report '
                                'of four cases',
                       'doi': 'https://doi.org/10.1017/s0033291700019899',
                       'record_year': 1984,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2151814958',
                       'title': 'Motor Phenomena in Benzodiazepine Withdrawal',
                       'doi': 'https://doi.org/10.1176/ps.40.12.1277',
                       'record_year': 1989,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2065472193',
                       'title': 'Catatonia After Benzodiazepine Withdrawal',
                       'doi': 'https://doi.org/10.1097/00004714-199608000-00007',
                       'record_year': 1996,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2028672020',
                       'title': 'Withdrawal From Benzodiazepine Therapy',
                       'doi': 'https://doi.org/10.1001/jama.1977.03270410032003',
                       'record_year': 1977,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2943225381',
                       'title': 'Complicated Withdrawal Phenomena During Benzodiazepine Cessation in Older '
                                'Adults',
                       'doi': 'https://doi.org/10.7556/jaoa.2019.055',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1982837732',
                       'title': 'Benzodiazepine withdrawal seizures: analysis of 48 case reports.',
                       'doi': '',
                       'record_year': 1987,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2061430598',
                       'title': 'A pilot study of the effects of flumazenil on symptoms persisting after '
                                'benzodiazepine withdrawal',
                       'doi': 'https://doi.org/10.1177/026988119200600303',
                       'record_year': 1992,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2461798389',
                       'title': '[The addiction potential of benzodiazepines. Application of the results of '
                                'treatment of alcohol withdrawal syndrome].',
                       'doi': '',
                       'record_year': 1981,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4231253110',
                       'title': 'Benzodiazepines and withdrawal psychosis. Report of three cases',
                       'doi': 'https://doi.org/10.1001/jama.237.1.36',
                       'record_year': 1977,
                       'evidence_read': 'local/cached abstract'}],
 'cited_source_ids': ['https://openalex.org/W2127281247',
                      'https://openalex.org/W79539540',
                      'https://openalex.org/W4290350433',
                      'https://openalex.org/W2461568307',
                      'https://openalex.org/W2204504716',
                      'https://openalex.org/W2262701290',
                      'https://openalex.org/W4382236992',
                      'https://openalex.org/W2019047388',
                      'https://openalex.org/W3215351832',
                      'https://openalex.org/W2336615682',
                      'https://openalex.org/W2063995940',
                      'https://openalex.org/W2161767972',
                      'https://openalex.org/W1986626993',
                      'https://openalex.org/W189042985',
                      'https://openalex.org/W3108732537',
                      'https://openalex.org/W2155517380',
                      'https://openalex.org/W2151814958',
                      'https://openalex.org/W2065472193',
                      'https://openalex.org/W2028672020',
                      'https://openalex.org/W2943225381',
                      'https://openalex.org/W1982837732',
                      'https://openalex.org/W2061430598',
                      'https://openalex.org/W2461798389',
                      'https://openalex.org/W4231253110'],
 'control_directions': {'sha_prior_adaptation_load': {'direction': 'increasing',
                                                      'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                            'sha_sensory_cognitive_profile',
                                                                            'sha_withdrawal_expression_profile']},
                        'sha_sedative_effect_reduction': {'direction': 'increasing',
                                                          'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                                'sha_sensory_cognitive_profile',
                                                                                'sha_withdrawal_expression_profile']},
                        'sha_baseline_arousal_vulnerability': {'direction': 'increasing',
                                                               'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                                     'sha_sensory_cognitive_profile',
                                                                                     'sha_withdrawal_expression_profile']},
                        'sha_sleep_regulation_burden': {'direction': 'increasing',
                                                        'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                              'sha_sensory_cognitive_profile',
                                                                              'sha_withdrawal_expression_profile']},
                        'sha_medical_cofactor_burden': {'direction': 'increasing',
                                                        'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                              'sha_sensory_cognitive_profile',
                                                                              'sha_withdrawal_expression_profile']},
                        'sha_clinical_regulation_support': {'direction': 'decreasing',
                                                            'target_phenotypes': ['sha_alarm_sleep_profile',
                                                                                  'sha_sensory_cognitive_profile',
                                                                                  'sha_withdrawal_expression_profile']}},
 'gene_panel_scope': 'Exploratory receptor/signaling pathway reference context, not a demonstrated '
                     'disorder-specific genetic association panel or diagnostic test',
 'equation_evidence_status': {'sha_adaptation_reduction_drive': 'Predominantly benzodiazepine '
                                                                'withdrawal/adaptation clinical evidence; '
                                                                'broad-class aggregation, interaction gate '
                                                                'and weights assumed',
                              'sha_inhibitory_adaptation_mismatch': 'Predominantly benzodiazepine '
                                                                    'withdrawal/adaptation clinical '
                                                                    'evidence; broad-class aggregation, '
                                                                    'interaction gate and weights assumed',
                              'sha_excitatory_rebound_burden': 'Predominantly benzodiazepine '
                                                               'withdrawal/adaptation clinical evidence; '
                                                               'broad-class aggregation, interaction gate '
                                                               'and weights assumed',
                              'sha_autonomic_alarm_burden': 'Predominantly benzodiazepine '
                                                            'withdrawal/adaptation clinical evidence; '
                                                            'broad-class aggregation, interaction gate and '
                                                            'weights assumed',
                              'sha_sleep_sensory_instability': 'Predominantly benzodiazepine '
                                                               'withdrawal/adaptation clinical evidence; '
                                                               'broad-class aggregation, interaction gate '
                                                               'and weights assumed',
                              'sha_thalamic_state_proxy': 'Explicit atlas representative/proxy extrapolated '
                                                          'from systems-level context; no patient-specific '
                                                          'regional coefficient',
                              'sha_amygdala_alarm_proxy': 'Explicit atlas representative/proxy extrapolated '
                                                          'from systems-level context; no patient-specific '
                                                          'regional coefficient',
                              'sha_prefrontal_control_proxy': 'Explicit atlas representative/proxy '
                                                              'extrapolated from systems-level context; no '
                                                              'patient-specific regional coefficient',
                              'sha_insular_autonomic_proxy': 'Explicit atlas representative/proxy '
                                                             'extrapolated from systems-level context; no '
                                                             'patient-specific regional coefficient',
                              'sha_anxiety_agitation_burden': 'Predominantly benzodiazepine '
                                                              'withdrawal/adaptation clinical evidence; '
                                                              'broad-class aggregation, interaction gate and '
                                                              'weights assumed',
                              'sha_sleep_disruption_burden': 'Predominantly benzodiazepine '
                                                             'withdrawal/adaptation clinical evidence; '
                                                             'broad-class aggregation, interaction gate and '
                                                             'weights assumed',
                              'sha_sensory_motor_burden': 'Predominantly benzodiazepine '
                                                          'withdrawal/adaptation clinical evidence; '
                                                          'broad-class aggregation, interaction gate and '
                                                          'weights assumed',
                              'sha_cognitive_perceptual_burden': 'Predominantly benzodiazepine '
                                                                 'withdrawal/adaptation clinical evidence; '
                                                                 'broad-class aggregation, interaction gate '
                                                                 'and weights assumed',
                              'sha_alarm_sleep_profile': 'Authored gated/descriptive arithmetic composite; '
                                                         'not a validated diagnosis, subtype, threshold or '
                                                         'prognosis',
                              'sha_sensory_cognitive_profile': 'Authored gated/descriptive arithmetic '
                                                               'composite; not a validated diagnosis, '
                                                               'subtype, threshold or prognosis',
                              'sha_withdrawal_expression_profile': 'Authored gated/descriptive arithmetic '
                                                                   'composite; not a validated diagnosis, '
                                                                   'subtype, threshold or prognosis'},
 'supplemental_sources': [{'source_type': 'supplemental_primary',
                           'title': 'Joint Clinical Practice Guideline on Benzodiazepine Tapering: '
                                    'Considerations When Risks Outweigh Benefits',
                           'year': 2025,
                           'doi': 'https://doi.org/10.1007/s11606-025-09499-2',
                           'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12463801/',
                           'evidence_read': 'Primary official guideline checked separately from local '
                                            'retrieval; clinical context only, no regimen encoded'}]}


class SedativeHypnoticAnxiolyticWithdrawalModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'sha_thalamic_state_proxy': ['thalamus left', 'thalamus'],
 'sha_amygdala_alarm_proxy': ['LB (Amygdala) left', 'amygdala'],
 'sha_prefrontal_control_proxy': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal'],
 'sha_insular_autonomic_proxy': ['Area Id1 (Insula) left', 'insula']}
        self.region_descriptions = {'sha_thalamic_state_proxy': 'Broad thalamic state/sensory-regulation proxy; no established '
                             'withdrawal-specific parcel abnormality.',
 'sha_amygdala_alarm_proxy': 'Amygdala representative of assumed threat/alarm burden; not a measured '
                             'activation response.',
 'sha_prefrontal_control_proxy': 'Prefrontal representative of state-related control disturbance; no '
                                 'permanent injury or executive test score is inferred.',
 'sha_insular_autonomic_proxy': 'Insular representative of autonomic/body-state hypotheses; general '
                                'systems-level proxy.'}
        self.input_nodes = {'sha_prior_adaptation_load': 'Illustrative prior physiological adaptation to sedative/hypnotic/anxiolytic '
                              'effects; not a dose, duration, addiction diagnosis or measured receptor '
                              'change.',
 'sha_sedative_effect_reduction': 'Scenario reduction of previously present sedative effect; not a taper '
                                  'rate, prescribed dose reduction, or recommendation to change medication.',
 'sha_baseline_arousal_vulnerability': 'Illustrative susceptibility to arousal/anxiety disturbance; not a '
                                       'clinical anxiety score or genetic risk estimate.',
 'sha_sleep_regulation_burden': 'Scenario burden in sleep/state regulation that can amplify modeled '
                                'withdrawal expression; not a polysomnographic result.',
 'sha_medical_cofactor_burden': 'Composite complicating medical/coexposure context; no specific interaction, '
                                'contraindication, or emergency risk is estimated.',
 'sha_clinical_regulation_support': 'Protective scenario professional/regulatory support and monitoring; no '
                                    'medication, taper regimen or treatment effect size is modeled.'}
        self.latent_nodes = {'sha_adaptation_reduction_drive': 'Explicit assumed interaction between prior adaptation and reduced '
                                   'effect. Zero adaptation or zero reduction makes modeled withdrawal drive '
                                   'zero; not a clinical exclusion rule.',
 'sha_inhibitory_adaptation_mismatch': 'Assumed mismatch between adapted inhibitory regulation and current '
                                       'sedative effect; not GABA concentration or measured receptor '
                                       'sensitivity.',
 'sha_excitatory_rebound_burden': 'Modeled excitation pressure after reduced inhibitory effect; not a '
                                  'neuronal firing measurement or seizure-risk probability.',
 'sha_autonomic_alarm_burden': 'Assumed autonomic/alarm disturbance in the withdrawal scenario; not heart '
                               'rate, blood pressure or a clinical withdrawal scale.',
 'sha_sleep_sensory_instability': 'Modeled sleep and sensory-state instability; no sleep-stage, EEG or '
                                  'hallucination measurement.'}
        self.symptom_nodes = {'sha_anxiety_agitation_burden': 'Modeled anxiety/agitation in an adaptation-reduction scenario; does not '
                                 'distinguish rebound, recurrence of an underlying condition, or another '
                                 'diagnosis.',
 'sha_sleep_disruption_burden': 'Modeled sleep-disruption burden; not sleep duration, insomnia severity or a '
                                'recovery-time estimate.',
 'sha_sensory_motor_burden': 'Illustrative sensory/motor disturbance in withdrawal context; not a tremor '
                             'amplitude or a neurological diagnosis.',
 'sha_cognitive_perceptual_burden': 'Modeled cognitive/perceptual disturbance; not a delirium, psychosis or '
                                    'seizure probability.'}
        self.phenotype_nodes = {'sha_alarm_sleep_profile': 'Mean of modeled alarm and sleep burdens; a research composite without clinical '
                            'thresholds.',
 'sha_sensory_cognitive_profile': 'Mean of modeled sensory/motor and cognitive/perceptual burdens; does not '
                                  'predict a complicated withdrawal syndrome.',
 'sha_withdrawal_expression_profile': 'Mean of four adaptation-reduction expression indices; not a '
                                      'diagnostic scale, medical severity or taper guidance.'}
        self.edge_table = [{'source': 'sha_prior_adaptation_load',
  'target': 'sha_adaptation_reduction_drive',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "inputs['sha_prior_adaptation_load']*inputs['sha_sedative_effect_reduction']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sedative_effect_reduction',
  'target': 'sha_adaptation_reduction_drive',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "inputs['sha_prior_adaptation_load']*inputs['sha_sedative_effect_reduction']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_adaptation_reduction_drive',
  'target': 'sha_inhibitory_adaptation_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "latents['sha_adaptation_reduction_drive']*(0.40 + "
              "0.25*inputs['sha_baseline_arousal_vulnerability'] + "
              "0.20*inputs['sha_medical_cofactor_burden'] - 0.15*inputs['sha_clinical_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_clinical_regulation_support',
  'target': 'sha_inhibitory_adaptation_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "latents['sha_adaptation_reduction_drive']*(0.40 + "
              "0.25*inputs['sha_baseline_arousal_vulnerability'] + "
              "0.20*inputs['sha_medical_cofactor_burden'] - 0.15*inputs['sha_clinical_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_medical_cofactor_burden',
  'target': 'sha_inhibitory_adaptation_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "latents['sha_adaptation_reduction_drive']*(0.40 + "
              "0.25*inputs['sha_baseline_arousal_vulnerability'] + "
              "0.20*inputs['sha_medical_cofactor_burden'] - 0.15*inputs['sha_clinical_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_baseline_arousal_vulnerability',
  'target': 'sha_inhibitory_adaptation_mismatch',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "latents['sha_adaptation_reduction_drive']*(0.40 + "
              "0.25*inputs['sha_baseline_arousal_vulnerability'] + "
              "0.20*inputs['sha_medical_cofactor_burden'] - 0.15*inputs['sha_clinical_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_medical_cofactor_burden',
  'target': 'sha_excitatory_rebound_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_inhibitory_adaptation_mismatch'] + "
              "0.25*latents['sha_adaptation_reduction_drive'] + "
              "0.20*latents['sha_adaptation_reduction_drive']*inputs['sha_medical_cofactor_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_inhibitory_adaptation_mismatch',
  'target': 'sha_excitatory_rebound_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_inhibitory_adaptation_mismatch'] + "
              "0.25*latents['sha_adaptation_reduction_drive'] + "
              "0.20*latents['sha_adaptation_reduction_drive']*inputs['sha_medical_cofactor_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_adaptation_reduction_drive',
  'target': 'sha_excitatory_rebound_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_inhibitory_adaptation_mismatch'] + "
              "0.25*latents['sha_adaptation_reduction_drive'] + "
              "0.20*latents['sha_adaptation_reduction_drive']*inputs['sha_medical_cofactor_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_clinical_regulation_support',
  'target': 'sha_autonomic_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*latents['sha_adaptation_reduction_drive']*inputs['sha_baseline_arousal_vulnerability'] - "
              "0.10*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_autonomic_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*latents['sha_adaptation_reduction_drive']*inputs['sha_baseline_arousal_vulnerability'] - "
              "0.10*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_baseline_arousal_vulnerability',
  'target': 'sha_autonomic_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*latents['sha_adaptation_reduction_drive']*inputs['sha_baseline_arousal_vulnerability'] - "
              "0.10*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_adaptation_reduction_drive',
  'target': 'sha_autonomic_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*latents['sha_adaptation_reduction_drive']*inputs['sha_baseline_arousal_vulnerability'] - "
              "0.10*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_clinical_regulation_support',
  'target': 'sha_sleep_sensory_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_adaptation_reduction_drive']*inputs['sha_sleep_regulation_burden'] + "
              "0.25*latents['sha_excitatory_rebound_burden'] - "
              "0.15*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_regulation_burden',
  'target': 'sha_sleep_sensory_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_adaptation_reduction_drive']*inputs['sha_sleep_regulation_burden'] + "
              "0.25*latents['sha_excitatory_rebound_burden'] - "
              "0.15*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_sleep_sensory_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_adaptation_reduction_drive']*inputs['sha_sleep_regulation_burden'] + "
              "0.25*latents['sha_excitatory_rebound_burden'] - "
              "0.15*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_adaptation_reduction_drive',
  'target': 'sha_sleep_sensory_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_adaptation_reduction_drive']*inputs['sha_sleep_regulation_burden'] + "
              "0.25*latents['sha_excitatory_rebound_burden'] - "
              "0.15*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_sensory_instability',
  'target': 'sha_thalamic_state_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_thalamic_state_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_autonomic_alarm_burden',
  'target': 'sha_amygdala_alarm_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_autonomic_alarm_burden'] + "
              "0.25*latents['sha_inhibitory_adaptation_mismatch']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_inhibitory_adaptation_mismatch',
  'target': 'sha_amygdala_alarm_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_autonomic_alarm_burden'] + "
              "0.25*latents['sha_inhibitory_adaptation_mismatch']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_sensory_instability',
  'target': 'sha_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_autonomic_alarm_burden',
  'target': 'sha_insular_autonomic_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_autonomic_alarm_burden'] + 0.25*latents['sha_sleep_sensory_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_sensory_instability',
  'target': 'sha_insular_autonomic_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_autonomic_alarm_burden'] + 0.25*latents['sha_sleep_sensory_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_anxiety_agitation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_amygdala_alarm_proxy'] + 0.25*latents['sha_autonomic_alarm_burden'] "
              "+ 0.20*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_amygdala_alarm_proxy',
  'target': 'sha_anxiety_agitation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_amygdala_alarm_proxy'] + 0.25*latents['sha_autonomic_alarm_burden'] "
              "+ 0.20*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_autonomic_alarm_burden',
  'target': 'sha_anxiety_agitation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_amygdala_alarm_proxy'] + 0.25*latents['sha_autonomic_alarm_burden'] "
              "+ 0.20*latents['sha_excitatory_rebound_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_autonomic_alarm_burden',
  'target': 'sha_sleep_disruption_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*regional_state['sha_thalamic_state_proxy'] + "
              "0.25*latents['sha_sleep_sensory_instability'] + 0.20*latents['sha_autonomic_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_thalamic_state_proxy',
  'target': 'sha_sleep_disruption_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*regional_state['sha_thalamic_state_proxy'] + "
              "0.25*latents['sha_sleep_sensory_instability'] + 0.20*latents['sha_autonomic_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_sensory_instability',
  'target': 'sha_sleep_disruption_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "0.40*regional_state['sha_thalamic_state_proxy'] + "
              "0.25*latents['sha_sleep_sensory_instability'] + 0.20*latents['sha_autonomic_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_insular_autonomic_proxy',
  'target': 'sha_sensory_motor_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*regional_state['sha_insular_autonomic_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_excitatory_rebound_burden',
  'target': 'sha_sensory_motor_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*regional_state['sha_insular_autonomic_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_thalamic_state_proxy',
  'target': 'sha_sensory_motor_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*latents['sha_excitatory_rebound_burden'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*regional_state['sha_insular_autonomic_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_sensory_instability',
  'target': 'sha_cognitive_perceptual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_prefrontal_control_proxy'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*latents['sha_sleep_sensory_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_prefrontal_control_proxy',
  'target': 'sha_cognitive_perceptual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_prefrontal_control_proxy'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*latents['sha_sleep_sensory_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_thalamic_state_proxy',
  'target': 'sha_cognitive_perceptual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Predominantly benzodiazepine withdrawal/adaptation clinical evidence; broad-class '
                     'aggregation, interaction gate and weights assumed',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "0.40*regional_state['sha_prefrontal_control_proxy'] + "
              "0.25*regional_state['sha_thalamic_state_proxy'] + "
              "0.20*latents['sha_sleep_sensory_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_anxiety_agitation_burden',
  'target': 'sha_alarm_sleep_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_disruption_burden',
  'target': 'sha_alarm_sleep_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W2161767972',
                 'https://openalex.org/W3108732537'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sensory_motor_burden',
  'target': 'sha_sensory_cognitive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "self._mean([symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_cognitive_perceptual_burden',
  'target': 'sha_sensory_cognitive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W79539540',
                 'https://openalex.org/W2262701290',
                 'https://openalex.org/W4382236992',
                 'https://openalex.org/W2019047388',
                 'https://openalex.org/W1986626993',
                 'https://openalex.org/W2151814958',
                 'https://openalex.org/W2065472193',
                 'https://openalex.org/W2943225381',
                 'https://openalex.org/W1982837732',
                 'https://openalex.org/W4231253110'],
  'equation': "self._mean([symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_anxiety_agitation_burden',
  'target': 'sha_withdrawal_expression_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden'],symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sleep_disruption_burden',
  'target': 'sha_withdrawal_expression_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden'],symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_sensory_motor_burden',
  'target': 'sha_withdrawal_expression_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden'],symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'sha_cognitive_perceptual_burden',
  'target': 'sha_withdrawal_expression_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2127281247',
                 'https://openalex.org/W4290350433',
                 'https://openalex.org/W2204504716',
                 'https://openalex.org/W2063995940',
                 'https://openalex.org/W189042985',
                 'https://openalex.org/W3108732537',
                 'https://openalex.org/W2943225381'],
  'equation': "self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden'],symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']])",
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
        sha_prior_adaptation_load: float = 0.5,
        sha_sedative_effect_reduction: float = 0.5,
        sha_baseline_arousal_vulnerability: float = 0.5,
        sha_sleep_regulation_burden: float = 0.5,
        sha_medical_cofactor_burden: float = 0.25,
        sha_clinical_regulation_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Sedative, Hypnotic, or Anxiolytic Withdrawal scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'sha_prior_adaptation_load': self._clip01(sha_prior_adaptation_load),
            'sha_sedative_effect_reduction': self._clip01(sha_sedative_effect_reduction),
            'sha_baseline_arousal_vulnerability': self._clip01(sha_baseline_arousal_vulnerability),
            'sha_sleep_regulation_burden': self._clip01(sha_sleep_regulation_burden),
            'sha_medical_cofactor_burden': self._clip01(sha_medical_cofactor_burden),
            'sha_clinical_regulation_support': self._clip01(sha_clinical_regulation_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['sha_adaptation_reduction_drive'] = self._clip01(inputs['sha_prior_adaptation_load']*inputs['sha_sedative_effect_reduction'])
        latents['sha_inhibitory_adaptation_mismatch'] = self._clip01(latents['sha_adaptation_reduction_drive']*(0.40 + 0.25*inputs['sha_baseline_arousal_vulnerability'] + 0.20*inputs['sha_medical_cofactor_burden'] - 0.15*inputs['sha_clinical_regulation_support']))
        latents['sha_excitatory_rebound_burden'] = self._clip01(0.40*latents['sha_inhibitory_adaptation_mismatch'] + 0.25*latents['sha_adaptation_reduction_drive'] + 0.20*latents['sha_adaptation_reduction_drive']*inputs['sha_medical_cofactor_burden'])
        latents['sha_autonomic_alarm_burden'] = self._clip01(0.40*latents['sha_excitatory_rebound_burden'] + 0.25*latents['sha_adaptation_reduction_drive']*inputs['sha_baseline_arousal_vulnerability'] - 0.10*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support'])
        latents['sha_sleep_sensory_instability'] = self._clip01(0.40*latents['sha_adaptation_reduction_drive']*inputs['sha_sleep_regulation_burden'] + 0.25*latents['sha_excitatory_rebound_burden'] - 0.15*latents['sha_adaptation_reduction_drive']*inputs['sha_clinical_regulation_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['sha_thalamic_state_proxy'] = self._clip01(0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden'])
        regional_state['sha_amygdala_alarm_proxy'] = self._clip01(0.40*latents['sha_autonomic_alarm_burden'] + 0.25*latents['sha_inhibitory_adaptation_mismatch'])
        regional_state['sha_prefrontal_control_proxy'] = self._clip01(0.40*latents['sha_sleep_sensory_instability'] + 0.25*latents['sha_excitatory_rebound_burden'])
        regional_state['sha_insular_autonomic_proxy'] = self._clip01(0.40*latents['sha_autonomic_alarm_burden'] + 0.25*latents['sha_sleep_sensory_instability'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['sha_anxiety_agitation_burden'] = self._clip01(0.40*regional_state['sha_amygdala_alarm_proxy'] + 0.25*latents['sha_autonomic_alarm_burden'] + 0.20*latents['sha_excitatory_rebound_burden'])
        symptoms['sha_sleep_disruption_burden'] = self._clip01(0.40*regional_state['sha_thalamic_state_proxy'] + 0.25*latents['sha_sleep_sensory_instability'] + 0.20*latents['sha_autonomic_alarm_burden'])
        symptoms['sha_sensory_motor_burden'] = self._clip01(0.40*latents['sha_excitatory_rebound_burden'] + 0.25*regional_state['sha_thalamic_state_proxy'] + 0.20*regional_state['sha_insular_autonomic_proxy'])
        symptoms['sha_cognitive_perceptual_burden'] = self._clip01(0.40*regional_state['sha_prefrontal_control_proxy'] + 0.25*regional_state['sha_thalamic_state_proxy'] + 0.20*latents['sha_sleep_sensory_instability'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['sha_alarm_sleep_profile'] = self._clip01(self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden']]))
        phenotypes['sha_sensory_cognitive_profile'] = self._clip01(self._mean([symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']]))
        phenotypes['sha_withdrawal_expression_profile'] = self._clip01(self._mean([symptoms['sha_anxiety_agitation_burden'],symptoms['sha_sleep_disruption_burden'],symptoms['sha_sensory_motor_burden'],symptoms['sha_cognitive_perceptual_burden']]))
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
    model = SedativeHypnoticAnxiolyticWithdrawalModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
