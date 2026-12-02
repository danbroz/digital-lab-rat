# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Hallucinogen Persisting Perception Disorder: source-grounded mechanistic research scaffold.

Persistent post-exposure visual-processing hypotheses are separated from current exposure and psychosis. Visual gain, sensory filtering, contextual integration and distress feed distinct positive-visual, image-persistence and unreality burdens; mechanistic evidence is limited and no exact inhibitory lesion is established.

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
DEFAULT_GENE_PANEL = ['HTR2A', 'GABRA1', 'GRIN2B', 'SLC6A4', 'BDNF']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 158,
 'chapter_file': '158_hallucinogen_persisting_perception_disorder.md',
 'chapter_path': 'chapters/158_hallucinogen_persisting_perception_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['HPPD requires history and differential assessment; visual snow, migraine, eye/neurological '
                 'disease, ongoing intoxication and psychosis are not identified by this model.',
                 'Case reports and related perceptual biology do not establish a universal inhibitory lesion '
                 'or receptor abnormality.',
                 'The gene panel is general visual/signaling context, not HPPD association or diagnostic '
                 'evidence.',
                 'Static assumed scores cannot estimate duration, prognosis, treatment response, '
                 'exposure-specific risk, or visual performance.'],
 'retrieval_file': 'hallucinogen_persisting_perception_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W2402293079',
                       'title': 'LSD-associated "Alice in Wonderland Syndrome"(AIWS): A Hallucinogen '
                                'Persisting Perception Disorder (HPPD) Case Report.',
                       'doi': '',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3195174663',
                       'title': 'Hallucinogen Persisting Perception Disorder Following Recreational '
                                'Dextromethorphan Use',
                       'doi': 'https://doi.org/10.1097/adt.0000000000000287',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2376514477',
                       'title': 'The “Endless Trip”: Psychopathology and psychopharmacology in the '
                                'Hallucinogen Persisting Perception Disorder (HPPD)',
                       'doi': 'https://doi.org/10.1016/j.eurpsy.2016.01.1060',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4221117412',
                       'title': 'Pathological Delta Oscillations in Hallucinogen Persisting Perception '
                                'Disorder: A Case Report',
                       'doi': 'https://doi.org/10.3389/fpsyt.2022.867314',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2106188235',
                       'title': 'Hallucinogen persisting perception disorder after psilocybin consumption: a '
                                'case study',
                       'doi': 'https://doi.org/10.1016/j.eurpsy.2005.04.008',
                       'record_year': 2005,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2412155769',
                       'title': 'Synthetic Cannabis Substances (SPS) Use and Hallucinogen Persisting '
                                'Perception Disorder (HPPD): Two Case Reports.',
                       'doi': '',
                       'record_year': 2014,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2110193646',
                       'title': 'Hallucinogen Persisting Perception Disorder and Risk of Suicide',
                       'doi': 'https://doi.org/10.1177/0897190014566314',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2395809390',
                       'title': '[Synesthesias in the context of hallucinogen-induced persistent perception '
                                'disorder following the use of lsd].',
                       'doi': '',
                       'record_year': 2014,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2749574850',
                       'title': 'The trip of a lifetime: hallucinogen persisting perceptual disorder',
                       'doi': 'https://doi.org/10.1177/1039856217726694',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4242698627',
                       'title': 'Hallucinogen Persistent Perception Disorder Induced by New Psychoactive '
                                'Substituted Phenethylamines; A Review with Illustrative Case',
                       'doi': 'https://doi.org/10.2174/1573400512999160803102947',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2940978390',
                       'title': 'Neuro-Ophthalmic Symptoms of Primary Headache Disorders: Why the Patient '
                                'With Headache May Present to Neuro-Ophthalmology',
                       'doi': 'https://doi.org/10.1097/wno.0000000000000790',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2089607158',
                       'title': 'Neurobiological and Molecular Bases of Methamphetamine-Induced Behavioral '
                                'Sensitization and Spontaneous Recurrence of Methamphetamine Psychosis, and '
                                'its Implication in Schizophrenia',
                       'doi': 'https://doi.org/10.2174/157340006778018111',
                       'record_year': 2006,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4237312525',
                       'title': 'A Neuropharmacological Investigation on Hallucinogenic Drugs. Laboratory '
                                'Results versus Clinical Trials',
                       'doi': 'https://doi.org/10.1007/978-3-7091-4702-3_5',
                       'record_year': 1964,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1978751446',
                       'title': 'Complex visual hallucinations. Clinical and neurobiological insights',
                       'doi': 'https://doi.org/10.1093/brain/121.10.1819',
                       'record_year': 1998,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2030862220',
                       'title': 'Long-term psychiatric and neurologic treatment after a traumatic midbrain '
                                'lesion',
                       'doi': 'https://doi.org/10.1080/13554799708404042',
                       'record_year': 1997,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2987186463',
                       'title': 'Primary visual cortex excitability is not atypical in acquired synaesthesia',
                       'doi': 'https://doi.org/10.1016/j.brs.2019.10.021',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2150903999',
                       'title': 'Hallucinogen persisting perception disorder: what do we know after 50 '
                                'years?',
                       'doi': 'https://doi.org/10.1016/s0376-8716(02)00306-x',
                       'record_year': 2003,
                       'evidence_read': 'RAG-verified ID/title/DOI; actual primary abstract read at '
                                        'https://pubmed.ncbi.nlm.nih.gov/12609692/'}],
 'cited_source_ids': ['https://openalex.org/W2402293079',
                      'https://openalex.org/W3195174663',
                      'https://openalex.org/W2376514477',
                      'https://openalex.org/W4221117412',
                      'https://openalex.org/W2106188235',
                      'https://openalex.org/W2412155769',
                      'https://openalex.org/W2110193646',
                      'https://openalex.org/W2395809390',
                      'https://openalex.org/W2749574850',
                      'https://openalex.org/W4242698627',
                      'https://openalex.org/W2940978390',
                      'https://openalex.org/W2089607158',
                      'https://openalex.org/W4237312525',
                      'https://openalex.org/W1978751446',
                      'https://openalex.org/W2030862220',
                      'https://openalex.org/W2987186463',
                      'https://openalex.org/W2150903999'],
 'control_directions': {'hppd_persistent_visual_susceptibility': {'direction': 'increasing',
                                                                  'target_phenotypes': ['hppd_visual_persistence_profile',
                                                                                        'hppd_context_distress_profile',
                                                                                        'hppd_visual_function_profile']},
                        'hppd_visual_stimulation_load': {'direction': 'increasing',
                                                         'target_phenotypes': ['hppd_visual_persistence_profile',
                                                                               'hppd_context_distress_profile',
                                                                               'hppd_visual_function_profile']},
                        'hppd_stress_attention_load': {'direction': 'increasing',
                                                       'target_phenotypes': ['hppd_visual_persistence_profile',
                                                                             'hppd_context_distress_profile',
                                                                             'hppd_visual_function_profile']},
                        'hppd_sleep_regulation_disruption': {'direction': 'increasing',
                                                             'target_phenotypes': ['hppd_visual_persistence_profile',
                                                                                   'hppd_context_distress_profile',
                                                                                   'hppd_visual_function_profile']},
                        'hppd_regulation_support': {'direction': 'decreasing',
                                                    'target_phenotypes': ['hppd_visual_persistence_profile',
                                                                          'hppd_context_distress_profile',
                                                                          'hppd_visual_function_profile']}},
 'gene_panel_scope': 'Exploratory receptor/signaling pathway reference context, not a demonstrated '
                     'disorder-specific genetic association panel or diagnostic test',
 'equation_evidence_status': {'hppd_visual_gain_disturbance': 'HPPD case-level visual observations or '
                                                              'related perceptual-system hypothesis; no '
                                                              'established universal inhibitory lesion; '
                                                              'coefficient assumed',
                              'hppd_sensory_filtering_burden': 'HPPD case-level visual observations or '
                                                               'related perceptual-system hypothesis; no '
                                                               'established universal inhibitory lesion; '
                                                               'coefficient assumed',
                              'hppd_context_integration_burden': 'HPPD case-level visual observations or '
                                                                 'related perceptual-system hypothesis; no '
                                                                 'established universal inhibitory lesion; '
                                                                 'coefficient assumed',
                              'hppd_perceptual_alarm_burden': 'HPPD case-level visual observations or '
                                                              'related perceptual-system hypothesis; no '
                                                              'established universal inhibitory lesion; '
                                                              'coefficient assumed',
                              'hppd_occipital_processing_proxy': 'Explicit atlas representative/proxy '
                                                                 'extrapolated from systems-level context; '
                                                                 'no patient-specific regional coefficient',
                              'hppd_thalamic_filtering_proxy': 'Explicit atlas representative/proxy '
                                                               'extrapolated from systems-level context; no '
                                                               'patient-specific regional coefficient',
                              'hppd_temporoparietal_context_proxy': 'Explicit atlas representative/proxy '
                                                                    'extrapolated from systems-level '
                                                                    'context; no patient-specific regional '
                                                                    'coefficient',
                              'hppd_insular_alarm_proxy': 'Explicit atlas representative/proxy extrapolated '
                                                          'from systems-level context; no patient-specific '
                                                          'regional coefficient',
                              'hppd_positive_visual_burden': 'HPPD case-level visual observations or related '
                                                             'perceptual-system hypothesis; no established '
                                                             'universal inhibitory lesion; coefficient '
                                                             'assumed',
                              'hppd_image_persistence_burden': 'HPPD case-level visual observations or '
                                                               'related perceptual-system hypothesis; no '
                                                               'established universal inhibitory lesion; '
                                                               'coefficient assumed',
                              'hppd_perceptual_unreality_burden': 'HPPD case-level visual observations or '
                                                                  'related perceptual-system hypothesis; no '
                                                                  'established universal inhibitory lesion; '
                                                                  'coefficient assumed',
                              'hppd_perception_related_interference': 'HPPD case-level visual observations '
                                                                      'or related perceptual-system '
                                                                      'hypothesis; no established universal '
                                                                      'inhibitory lesion; coefficient '
                                                                      'assumed',
                              'hppd_visual_persistence_profile': 'Authored gated/descriptive arithmetic '
                                                                 'composite; not a validated diagnosis, '
                                                                 'subtype, threshold or prognosis',
                              'hppd_context_distress_profile': 'Authored gated/descriptive arithmetic '
                                                               'composite; not a validated diagnosis, '
                                                               'subtype, threshold or prognosis',
                              'hppd_visual_function_profile': 'Authored gated/descriptive arithmetic '
                                                              'composite; not a validated diagnosis, '
                                                              'subtype, threshold or prognosis'}}


class HallucinogenPersistingPerceptionDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'hppd_occipital_processing_proxy': ['Area hOc1 (V1) left', 'hOc1', 'primary visual'],
 'hppd_thalamic_filtering_proxy': ['thalamus left', 'thalamus'],
 'hppd_temporoparietal_context_proxy': ['Area PFm (IPL) left', 'Area PGa (IPL) left', 'inferior parietal'],
 'hppd_insular_alarm_proxy': ['Area Id1 (Insula) left', 'insula']}
        self.region_descriptions = {'hppd_occipital_processing_proxy': 'Occipital representative for persistent visual-processing hypotheses; '
                                    'not a confirmed HPPD lesion or an activation measurement.',
 'hppd_thalamic_filtering_proxy': 'Broad thalamic sensory-filtering proxy; general biological extrapolation, '
                                  'not a measured HPPD thalamic abnormality.',
 'hppd_temporoparietal_context_proxy': 'Inferior parietal proxy for broad perceptual-context integration; no '
                                       'precise diagnostic localization.',
 'hppd_insular_alarm_proxy': 'Insular representative of distress/body-state integration around perceptual '
                             'changes; not an HPPD biomarker.'}
        self.input_nodes = {'hppd_persistent_visual_susceptibility': 'Illustrative post-exposure susceptibility to persistent visual '
                                          'disturbances; not a dose, exposure count or probability of HPPD.',
 'hppd_visual_stimulation_load': 'Scenario visual demand or stimulation that can challenge filtering; no '
                                 'prescribed lighting or measured visual input.',
 'hppd_stress_attention_load': 'Illustrative distress and attention directed toward unusual perception; no '
                               'assumption that symptoms are purely psychological.',
 'hppd_sleep_regulation_disruption': 'Scenario burden of disrupted sleep/state regulation relevant to '
                                     'perceptual distress; not measured EEG or sleep physiology.',
 'hppd_regulation_support': 'Composite protective contextual/psychological regulation support; no medication '
                            'effect or proven symptom resolution is predicted.'}
        self.latent_nodes = {'hppd_visual_gain_disturbance': 'Hypothesized persistent visual-gain disturbance, gated by scenario '
                                 'susceptibility; no measured cortical excitability or proven '
                                 'inhibitory-interneuron loss.',
 'hppd_sensory_filtering_burden': 'Assumed difficulty filtering visual information; not a demonstrated '
                                  'HPPD-specific thalamic or GABA deficit.',
 'hppd_context_integration_burden': 'Conceptual burden integrating unusual visual experience into familiar '
                                    'context; not a memory lesion or psychosis process.',
 'hppd_perceptual_alarm_burden': 'Assumed distress/alarm around perceptual changes, separately represented '
                                 'from visual disturbance itself.'}
        self.symptom_nodes = {'hppd_positive_visual_burden': 'Modeled burden of positive visual phenomena such as unusual patterns/visual '
                                'noise; does not diagnose visual snow syndrome.',
 'hppd_image_persistence_burden': 'Illustrative burden of persistent or trailing visual images; not a '
                                  'quantified afterimage duration or clinical palinopsia test.',
 'hppd_perceptual_unreality_burden': 'Modeled unfamiliarity/unreality around perception, distinct from a '
                                     'loss of reality testing or psychotic diagnosis.',
 'hppd_perception_related_interference': 'Assumed everyday interference from visual disturbance and '
                                         'distress; not a validated severity or disability score.'}
        self.phenotype_nodes = {'hppd_visual_persistence_profile': 'Mean of positive visual and image-persistence burdens; an unvalidated '
                                    'perceptual research composite.',
 'hppd_context_distress_profile': 'Mean of modeled perceptual unreality and alarm; no DPDR or anxiety '
                                  'diagnosis.',
 'hppd_visual_function_profile': 'Mean of modeled visual changes and functional interference; not a '
                                 'diagnostic criterion score.'}
        self.edge_table = [{'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_visual_gain_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40 + "
              "0.25*inputs['hppd_visual_stimulation_load'] + 0.20*inputs['hppd_sleep_regulation_disruption'] "
              "- 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_regulation_support',
  'target': 'hppd_visual_gain_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40 + "
              "0.25*inputs['hppd_visual_stimulation_load'] + 0.20*inputs['hppd_sleep_regulation_disruption'] "
              "- 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sleep_regulation_disruption',
  'target': 'hppd_visual_gain_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40 + "
              "0.25*inputs['hppd_visual_stimulation_load'] + 0.20*inputs['hppd_sleep_regulation_disruption'] "
              "- 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_stimulation_load',
  'target': 'hppd_visual_gain_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40 + "
              "0.25*inputs['hppd_visual_stimulation_load'] + 0.20*inputs['hppd_sleep_regulation_disruption'] "
              "- 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_sensory_filtering_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*latents['hppd_visual_gain_disturbance'] "
              "+ 0.25 + 0.20*inputs['hppd_visual_stimulation_load'] - "
              "0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_regulation_support',
  'target': 'hppd_sensory_filtering_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*latents['hppd_visual_gain_disturbance'] "
              "+ 0.25 + 0.20*inputs['hppd_visual_stimulation_load'] - "
              "0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_stimulation_load',
  'target': 'hppd_sensory_filtering_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*latents['hppd_visual_gain_disturbance'] "
              "+ 0.25 + 0.20*inputs['hppd_visual_stimulation_load'] - "
              "0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_gain_disturbance',
  'target': 'hppd_sensory_filtering_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*latents['hppd_visual_gain_disturbance'] "
              "+ 0.25 + 0.20*inputs['hppd_visual_stimulation_load'] - "
              "0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sensory_filtering_burden',
  'target': 'hppd_context_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] "
              "+ 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_context_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] "
              "+ 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_regulation_support',
  'target': 'hppd_context_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] "
              "+ 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sleep_regulation_disruption',
  'target': 'hppd_context_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] "
              "+ 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_stress_attention_load',
  'target': 'hppd_context_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] "
              "+ 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_perceptual_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_regulation_support',
  'target': 'hppd_perceptual_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sleep_regulation_disruption',
  'target': 'hppd_perceptual_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_stress_attention_load',
  'target': 'hppd_perceptual_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_gain_disturbance',
  'target': 'hppd_perceptual_alarm_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_gain_disturbance',
  'target': 'hppd_occipital_processing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*latents['hppd_visual_gain_disturbance'] + 0.25*latents['hppd_sensory_filtering_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sensory_filtering_burden',
  'target': 'hppd_occipital_processing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*latents['hppd_visual_gain_disturbance'] + 0.25*latents['hppd_sensory_filtering_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sensory_filtering_burden',
  'target': 'hppd_thalamic_filtering_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "0.25*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_sleep_regulation_disruption']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sleep_regulation_disruption',
  'target': 'hppd_thalamic_filtering_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "0.25*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_sleep_regulation_disruption']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_thalamic_filtering_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*latents['hppd_sensory_filtering_burden'] + "
              "0.25*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_sleep_regulation_disruption']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_context_integration_burden',
  'target': 'hppd_temporoparietal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_context_integration_burden'] + "
              "0.25*latents['hppd_visual_gain_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_gain_disturbance',
  'target': 'hppd_temporoparietal_context_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*latents['hppd_context_integration_burden'] + "
              "0.25*latents['hppd_visual_gain_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_perceptual_alarm_burden',
  'target': 'hppd_insular_alarm_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "0.40*latents['hppd_perceptual_alarm_burden'] + "
              "0.25*latents['hppd_context_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_context_integration_burden',
  'target': 'hppd_insular_alarm_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Explicit atlas representative/proxy extrapolated from systems-level context; no '
                     'patient-specific regional coefficient',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W2110193646',
                 'https://openalex.org/W2749574850'],
  'equation': "0.40*latents['hppd_perceptual_alarm_burden'] + "
              "0.25*latents['hppd_context_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_stimulation_load',
  'target': 'hppd_positive_visual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_visual_stimulation_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_occipital_processing_proxy',
  'target': 'hppd_positive_visual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_visual_stimulation_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_visual_gain_disturbance',
  'target': 'hppd_positive_visual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_visual_stimulation_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_persistent_visual_susceptibility',
  'target': 'hppd_positive_visual_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*latents['hppd_visual_gain_disturbance'] + "
              "0.20*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_visual_stimulation_load']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_sensory_filtering_burden',
  'target': 'hppd_image_persistence_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*regional_state['hppd_thalamic_filtering_proxy'] + "
              "0.20*latents['hppd_sensory_filtering_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_occipital_processing_proxy',
  'target': 'hppd_image_persistence_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*regional_state['hppd_thalamic_filtering_proxy'] + "
              "0.20*latents['hppd_sensory_filtering_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_thalamic_filtering_proxy',
  'target': 'hppd_image_persistence_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "0.40*regional_state['hppd_occipital_processing_proxy'] + "
              "0.25*regional_state['hppd_thalamic_filtering_proxy'] + "
              "0.20*latents['hppd_sensory_filtering_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_perceptual_alarm_burden',
  'target': 'hppd_perceptual_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*regional_state['hppd_temporoparietal_context_proxy'] + "
              "0.25*latents['hppd_context_integration_burden'] + "
              "0.20*latents['hppd_perceptual_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_temporoparietal_context_proxy',
  'target': 'hppd_perceptual_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*regional_state['hppd_temporoparietal_context_proxy'] + "
              "0.25*latents['hppd_context_integration_burden'] + "
              "0.20*latents['hppd_perceptual_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_context_integration_burden',
  'target': 'hppd_perceptual_unreality_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "0.40*regional_state['hppd_temporoparietal_context_proxy'] + "
              "0.25*latents['hppd_context_integration_burden'] + "
              "0.20*latents['hppd_perceptual_alarm_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_regulation_support',
  'target': 'hppd_perception_related_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "0.35*symptoms['hppd_positive_visual_burden'] + 0.25*symptoms['hppd_image_persistence_burden'] "
              "+ 0.20*regional_state['hppd_insular_alarm_proxy'] - 0.10*inputs['hppd_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_insular_alarm_proxy',
  'target': 'hppd_perception_related_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "0.35*symptoms['hppd_positive_visual_burden'] + 0.25*symptoms['hppd_image_persistence_burden'] "
              "+ 0.20*regional_state['hppd_insular_alarm_proxy'] - 0.10*inputs['hppd_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_positive_visual_burden',
  'target': 'hppd_perception_related_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "0.35*symptoms['hppd_positive_visual_burden'] + 0.25*symptoms['hppd_image_persistence_burden'] "
              "+ 0.20*regional_state['hppd_insular_alarm_proxy'] - 0.10*inputs['hppd_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_image_persistence_burden',
  'target': 'hppd_perception_related_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'HPPD case-level visual observations or related perceptual-system hypothesis; no '
                     'established universal inhibitory lesion; coefficient assumed',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "0.35*symptoms['hppd_positive_visual_burden'] + 0.25*symptoms['hppd_image_persistence_burden'] "
              "+ 0.20*regional_state['hppd_insular_alarm_proxy'] - 0.10*inputs['hppd_regulation_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_positive_visual_burden',
  'target': 'hppd_visual_persistence_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_image_persistence_burden',
  'target': 'hppd_visual_persistence_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2412155769',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2987186463',
                 'https://openalex.org/W2150903999'],
  'equation': "self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_perceptual_unreality_burden',
  'target': 'hppd_context_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "self._mean([symptoms['hppd_perceptual_unreality_burden'],latents['hppd_perceptual_alarm_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_perceptual_alarm_burden',
  'target': 'hppd_context_distress_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2395809390',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W2940978390',
                 'https://openalex.org/W1978751446',
                 'https://openalex.org/W2030862220'],
  'equation': "self._mean([symptoms['hppd_perceptual_unreality_burden'],latents['hppd_perceptual_alarm_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_positive_visual_burden',
  'target': 'hppd_visual_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden'],symptoms['hppd_perception_related_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_image_persistence_burden',
  'target': 'hppd_visual_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden'],symptoms['hppd_perception_related_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'hppd_perception_related_interference',
  'target': 'hppd_visual_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored gated/descriptive arithmetic composite; not a validated diagnosis, subtype, '
                     'threshold or prognosis',
  'source_ids': ['https://openalex.org/W2402293079',
                 'https://openalex.org/W3195174663',
                 'https://openalex.org/W2376514477',
                 'https://openalex.org/W4221117412',
                 'https://openalex.org/W2106188235',
                 'https://openalex.org/W2749574850',
                 'https://openalex.org/W4242698627',
                 'https://openalex.org/W2150903999'],
  'equation': "self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden'],symptoms['hppd_perception_related_interference']])",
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
        hppd_persistent_visual_susceptibility: float = 0.5,
        hppd_visual_stimulation_load: float = 0.5,
        hppd_stress_attention_load: float = 0.5,
        hppd_sleep_regulation_disruption: float = 0.25,
        hppd_regulation_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Hallucinogen Persisting Perception Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'hppd_persistent_visual_susceptibility': self._clip01(hppd_persistent_visual_susceptibility),
            'hppd_visual_stimulation_load': self._clip01(hppd_visual_stimulation_load),
            'hppd_stress_attention_load': self._clip01(hppd_stress_attention_load),
            'hppd_sleep_regulation_disruption': self._clip01(hppd_sleep_regulation_disruption),
            'hppd_regulation_support': self._clip01(hppd_regulation_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['hppd_visual_gain_disturbance'] = self._clip01(inputs['hppd_persistent_visual_susceptibility']*(0.40 + 0.25*inputs['hppd_visual_stimulation_load'] + 0.20*inputs['hppd_sleep_regulation_disruption'] - 0.15*inputs['hppd_regulation_support']))
        latents['hppd_sensory_filtering_burden'] = self._clip01(inputs['hppd_persistent_visual_susceptibility']*(0.40*latents['hppd_visual_gain_disturbance'] + 0.25 + 0.20*inputs['hppd_visual_stimulation_load'] - 0.20*inputs['hppd_regulation_support']))
        latents['hppd_context_integration_burden'] = self._clip01(0.40*latents['hppd_sensory_filtering_burden'] + inputs['hppd_persistent_visual_susceptibility']*(0.25*inputs['hppd_sleep_regulation_disruption'] + 0.20*inputs['hppd_stress_attention_load'] - 0.15*inputs['hppd_regulation_support']))
        latents['hppd_perceptual_alarm_burden'] = self._clip01(inputs['hppd_persistent_visual_susceptibility']*(0.40*inputs['hppd_stress_attention_load'] + 0.25*latents['hppd_visual_gain_disturbance'] + 0.20*inputs['hppd_sleep_regulation_disruption'] - 0.20*inputs['hppd_regulation_support']))
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['hppd_occipital_processing_proxy'] = self._clip01(0.40*latents['hppd_visual_gain_disturbance'] + 0.25*latents['hppd_sensory_filtering_burden'])
        regional_state['hppd_thalamic_filtering_proxy'] = self._clip01(0.40*latents['hppd_sensory_filtering_burden'] + 0.25*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_sleep_regulation_disruption'])
        regional_state['hppd_temporoparietal_context_proxy'] = self._clip01(0.40*latents['hppd_context_integration_burden'] + 0.25*latents['hppd_visual_gain_disturbance'])
        regional_state['hppd_insular_alarm_proxy'] = self._clip01(0.40*latents['hppd_perceptual_alarm_burden'] + 0.25*latents['hppd_context_integration_burden'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['hppd_positive_visual_burden'] = self._clip01(0.40*regional_state['hppd_occipital_processing_proxy'] + 0.25*latents['hppd_visual_gain_disturbance'] + 0.20*inputs['hppd_persistent_visual_susceptibility']*inputs['hppd_visual_stimulation_load'])
        symptoms['hppd_image_persistence_burden'] = self._clip01(0.40*regional_state['hppd_occipital_processing_proxy'] + 0.25*regional_state['hppd_thalamic_filtering_proxy'] + 0.20*latents['hppd_sensory_filtering_burden'])
        symptoms['hppd_perceptual_unreality_burden'] = self._clip01(0.40*regional_state['hppd_temporoparietal_context_proxy'] + 0.25*latents['hppd_context_integration_burden'] + 0.20*latents['hppd_perceptual_alarm_burden'])
        symptoms['hppd_perception_related_interference'] = self._clip01(0.35*symptoms['hppd_positive_visual_burden'] + 0.25*symptoms['hppd_image_persistence_burden'] + 0.20*regional_state['hppd_insular_alarm_proxy'] - 0.10*inputs['hppd_regulation_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['hppd_visual_persistence_profile'] = self._clip01(self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden']]))
        phenotypes['hppd_context_distress_profile'] = self._clip01(self._mean([symptoms['hppd_perceptual_unreality_burden'],latents['hppd_perceptual_alarm_burden']]))
        phenotypes['hppd_visual_function_profile'] = self._clip01(self._mean([symptoms['hppd_positive_visual_burden'],symptoms['hppd_image_persistence_burden'],symptoms['hppd_perception_related_interference']]))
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
    model = HallucinogenPersistingPerceptionDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
