# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Attention-Deficit/Hyperactivity Disorder: source-grounded mechanistic research scaffold.

Catecholaminergic regulation, executive development, sleep/arousal and competing rewards feed separable control, reward-delay and activity-regulation pathways. Outputs distinguish inattentive and hyperactive/impulsive patterns without classifying a clinical presentation.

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
DEFAULT_GENE_PANEL = ['DRD4', 'DRD5', 'SLC6A3', 'ADRA2A', 'SLC6A2', 'SNAP25']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 7,
 'chapter_file': '007_attention_deficit_hyperactivity_disorder.md',
 'chapter_path': 'chapters/007_attention_deficit_hyperactivity_disorder.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['No single catecholamine defect, candidate gene, brain parcel, or cognitive deficit defines '
                 'all ADHD.',
                 'Inputs do not encode symptom duration, age of onset, cross-setting impairment or '
                 'differential diagnosis.',
                 'Candidate genes are exploratory historical pathway anchors, not a validated genetic panel.',
                 'Support is composite and cannot compare medications, doses, behavioral programs, or '
                 'individual treatment effects.'],
 'retrieval_file': 'attention_deficit_hyperactivity_disorder_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W3164146664',
                       'title': 'Attention Deficit Hyperactivity Disorder (ADHD) - Symptoms Diagnosis &amp; '
                                'Treatment Incorporating Historical Perspectives',
                       'doi': 'https://doi.org/10.33552/ann.2021.10.000727',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2998868290',
                       'title': 'Attention‐Deficit/Hyperactivity Disorder in Childhood',
                       'doi': 'https://doi.org/10.1002/9781119171492.wecad504',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1982290287',
                       'title': 'Perspectives on Attention Deficit Hyperactivity Disorder: Executive '
                                'Functions, Working Memory, and Language Disabilities',
                       'doi': 'https://doi.org/10.1055/s-2004-833672',
                       'record_year': 2004,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2470045819',
                       'title': '[Attention deficit hyperactivity disorder (ADHD): etiology, diagnosis and '
                                'treatment].',
                       'doi': '',
                       'record_year': 2000,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4406986552',
                       'title': 'Neurobiology of Attention-Deficit/Hyperactivity Disorder',
                       'doi': 'https://doi.org/10.1093/med/9780197640654.003.0064',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2494325111',
                       'title': 'Attention deficit/hyperactivity disorder over the life course',
                       'doi': 'https://doi.org/10.1093/acprof:oso/9780199657018.003.0014',
                       'record_year': 2013,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2553237546',
                       'title': 'Attention-deficit/hyperactivity disorder (ADHD): A review of '
                                'neuroscientific evidence of developmental delay and dysfunction',
                       'doi': 'https://doi.org/10.15761/jsin.1000124',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4389830832',
                       'title': 'Neurodevelopmental Disorders <scp>II</scp> : '
                                'Attention‐Deficit/Hyperactivity Disorder',
                       'doi': 'https://doi.org/10.1002/9781394259472.ch5',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2287817919',
                       'title': 'Mechanism of Action of Agents Used in Attention-Deficit/Hyperactivity '
                                'Disorder',
                       'doi': '',
                       'record_year': 2006,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4388104845',
                       'title': 'Attention Deficit Hyperactivity Disorder Misdiagnosis: Why Medical '
                                'Evaluation Should Be a Part of ADHD Assessment',
                       'doi': 'https://doi.org/10.3390/brainsci13111522',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4321603739',
                       'title': 'Can Having Attention-Deficit/Hyperactivity Disorder or a Learning Disorder '
                                'Complicate Recovery from Concussion?',
                       'doi': 'https://doi.org/10.1093/oso/9780190630119.003.0011',
                       'record_year': 2023,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4292438869',
                       'title': 'Elements That Influence the Development of Attention Deficit Hyperactivity '
                                'Disorder (ADHD) in Children',
                       'doi': 'https://doi.org/10.7759/cureus.27835',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2763309798',
                       'title': 'The Role of N-Methyl-D-Aspartate Receptor - Mediated Neurotransmission in '
                                'Attention Deficit (Hyperactivity) Disorder (ADHD/ADD)',
                       'doi': 'https://doi.org/10.2174/2211556004666150609224409',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2292652034',
                       'title': 'Attention deficit hyperactivity disorder and disordered eating behaviors: '
                                'links, risks, and challenges faced',
                       'doi': 'https://doi.org/10.2147/ndt.s68763',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2081524661',
                       'title': 'attention-deficit/hyperactivity disorder (adhd): delay-of-reinforcement '
                                'gradients and other behavioral mechanisms',
                       'doi': 'https://doi.org/10.1017/s0140525x05220071',
                       'record_year': 2005,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4388367234',
                       'title': 'Attention-deficit/Hyperactivity Disorder',
                       'doi': 'https://doi.org/10.1093/oso/9780199207688.003.0008',
                       'record_year': 2008,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2585064131',
                       'title': 'Attention Deficit Hyperactivity Disorder and Motor Impairment',
                       'doi': 'https://doi.org/10.1177/0031512517690607',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4224437069',
                       'title': 'Assessing and managing attention-deficit hyperactivity disorder in people '
                                'with intellectual disability',
                       'doi': 'https://doi.org/10.1192/bja.2022.23',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2625741498',
                       'title': 'Attention-Deficit/Hyperactivity Disorder: An Overview',
                       'doi': 'https://doi.org/10.3928/00485713-20151203-01',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4405447412',
                       'title': 'Where does attention-deficit/hyperactivity disorder fit in the '
                                'psychopathology hierarchy? A symptom-focused analysis.',
                       'doi': 'https://doi.org/10.1037/abn0000966',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1881155487',
                       'title': 'Attention Deficit Hyperactivity Disorder: The Differential Diagnosis',
                       'doi': 'https://doi.org/10.1177/0883073891006001s04',
                       'record_year': 1991,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1913907396',
                       'title': 'Attention Deficit/Hyperactivity Disorder and Substance Abuse',
                       'doi': 'https://doi.org/10.1111/j.1749-6632.2001.tb05783.x',
                       'record_year': 2001,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3120882270',
                       'title': 'Attention-Deficit/Hyperactivity Disorder in Children and Adolescents',
                       'doi': 'https://doi.org/10.2310/psych.13007',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2971548558',
                       'title': 'Treatment-resistant attention-deficit hyperactivity disorder: Clinical '
                                'significance, concept, and management',
                       'doi': 'https://doi.org/10.4103/tpsy.tpsy_14_19',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3204790405',
                       'title': 'Presentation and outcomes of attention deficit and hyperactivity disorder '
                                'in females and males',
                       'doi': 'https://doi.org/10.1192/j.eurpsy.2021.224',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3171106649',
                       'title': 'Sex Differences in Attention-Deficit/Hyperactivity Disorder (ADHD): Short '
                                'Literature Review',
                       'doi': 'https://doi.org/10.17721/bsp.2020.2(12).13',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3014925487',
                       'title': 'What Is the Link Between Attention-Deficit/Hyperactivity Disorder and Sleep '
                                'Disturbance? A\xa0Multimodal Examination of Longitudinal Relationships and '
                                'Brain Structure Using Large-Scale Population-Based Cohorts',
                       'doi': 'https://doi.org/10.1016/j.biopsych.2020.03.010',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2513404937',
                       'title': 'Characterization of Cognitive-Linguistic Profile and Neuroimaging in '
                                'Attention Deficit Hyperactivity Disorder',
                       'doi': 'https://doi.org/10.2174/9781681081519116010006',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4214510369',
                       'title': 'Attention-Deficit/Hyperactivity Disorder',
                       'doi': 'https://doi.org/10.1542/pir.2020-000612',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4396612909',
                       'title': 'Short- and Long-Term Outcomes of Suboptimal Medication Adherence in '
                                'Adolescents with Attention-Deficit/Hyperactivity Disorder: A Systematic '
                                'Literature Review',
                       'doi': 'https://doi.org/10.1089/cap.2024.0018',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1751993556',
                       'title': 'Novel treatments for attention-deficit/hyperactivity disorder in children.',
                       'doi': '',
                       'record_year': 2002,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3081526041',
                       'title': 'Attention deficit hyperactivity disorder in adults: common in primary care, '
                                'misdiagnosed, and impairing, but highly responsive to treatment',
                       'doi': 'https://doi.org/10.3399/bjgp20x712553',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'}],
 'control_directions': {'adhd_catecholaminergic_regulation_load': {'direction': 'increasing',
                                                                   'target_phenotypes': ['adhd_inattentive_profile',
                                                                                         'adhd_hyperactive_impulsive_profile',
                                                                                         'adhd_combined_regulation_profile']},
                        'adhd_executive_developmental_load': {'direction': 'increasing',
                                                              'target_phenotypes': ['adhd_inattentive_profile',
                                                                                    'adhd_hyperactive_impulsive_profile',
                                                                                    'adhd_combined_regulation_profile']},
                        'adhd_sleep_arousal_disruption': {'direction': 'increasing',
                                                          'target_phenotypes': ['adhd_inattentive_profile',
                                                                                'adhd_hyperactive_impulsive_profile',
                                                                                'adhd_combined_regulation_profile']},
                        'adhd_competing_reward_distraction': {'direction': 'increasing',
                                                              'target_phenotypes': ['adhd_inattentive_profile',
                                                                                    'adhd_hyperactive_impulsive_profile',
                                                                                    'adhd_combined_regulation_profile']},
                        'adhd_structured_support': {'direction': 'decreasing',
                                                    'target_phenotypes': ['adhd_inattentive_profile',
                                                                          'adhd_hyperactive_impulsive_profile',
                                                                          'adhd_combined_regulation_profile']}},
 'cited_source_ids': ['https://openalex.org/W3164146664',
                      'https://openalex.org/W2998868290',
                      'https://openalex.org/W1982290287',
                      'https://openalex.org/W2470045819',
                      'https://openalex.org/W4406986552',
                      'https://openalex.org/W2494325111',
                      'https://openalex.org/W2553237546',
                      'https://openalex.org/W4389830832',
                      'https://openalex.org/W2287817919',
                      'https://openalex.org/W4388104845',
                      'https://openalex.org/W4321603739',
                      'https://openalex.org/W4292438869',
                      'https://openalex.org/W2763309798',
                      'https://openalex.org/W2292652034',
                      'https://openalex.org/W2081524661',
                      'https://openalex.org/W4388367234',
                      'https://openalex.org/W2585064131',
                      'https://openalex.org/W4224437069',
                      'https://openalex.org/W2625741498',
                      'https://openalex.org/W4405447412',
                      'https://openalex.org/W1881155487',
                      'https://openalex.org/W1913907396',
                      'https://openalex.org/W3120882270',
                      'https://openalex.org/W2971548558',
                      'https://openalex.org/W3204790405',
                      'https://openalex.org/W3171106649',
                      'https://openalex.org/W3014925487',
                      'https://openalex.org/W2513404937',
                      'https://openalex.org/W4214510369',
                      'https://openalex.org/W4396612909',
                      'https://openalex.org/W1751993556',
                      'https://openalex.org/W3081526041'],
 'gene_panel_scope': 'Exploratory historical/general pathway reference panel; no claim that these genes '
                     'define this disorder or constitute a validated diagnostic association panel',
 'equation_evidence_status': {'adhd_catecholamine_regulation_disturbance': 'Qualitative ADHD '
                                                                           'catecholamine/executive/reward/arousal '
                                                                           'evidence; causal aggregation and '
                                                                           'coefficient assumed',
                              'adhd_executive_timing_disturbance': 'Qualitative ADHD '
                                                                   'catecholamine/executive/reward/arousal '
                                                                   'evidence; causal aggregation and '
                                                                   'coefficient assumed',
                              'adhd_immediate_reward_bias': 'Qualitative ADHD '
                                                            'catecholamine/executive/reward/arousal '
                                                            'evidence; causal aggregation and coefficient '
                                                            'assumed',
                              'adhd_arousal_instability': 'Qualitative ADHD '
                                                          'catecholamine/executive/reward/arousal evidence; '
                                                          'causal aggregation and coefficient assumed',
                              'adhd_dlpfc_control_burden': 'Regional/network proxy extrapolated from '
                                                           'qualitative systems-level biology; no measured '
                                                           'disease coefficient',
                              'adhd_dacc_monitoring_burden': 'Regional/network proxy extrapolated from '
                                                             'qualitative systems-level biology; no measured '
                                                             'disease coefficient',
                              'adhd_striatal_reward_proxy': 'Regional/network proxy extrapolated from '
                                                            'qualitative systems-level biology; no measured '
                                                            'disease coefficient',
                              'adhd_cerebellar_timing_proxy': 'Regional/network proxy extrapolated from '
                                                              'qualitative systems-level biology; no '
                                                              'measured disease coefficient',
                              'adhd_sustained_attention_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'adhd_response_inhibition_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'adhd_activity_regulation_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'adhd_organization_burden': 'Disorder-related clinical/behavioral construct '
                                                          'supported by cited descriptions; equation and '
                                                          'magnitude assumed',
                              'adhd_inattentive_profile': 'Authored descriptive arithmetic composite; not a '
                                                          'validated clinical phenotype or subtype',
                              'adhd_hyperactive_impulsive_profile': 'Authored descriptive arithmetic '
                                                                    'composite; not a validated clinical '
                                                                    'phenotype or subtype',
                              'adhd_combined_regulation_profile': 'Authored descriptive arithmetic '
                                                                  'composite; not a validated clinical '
                                                                  'phenotype or subtype'}}


class AttentionDeficitHyperactivityDisorderModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'adhd_dlpfc_control_burden': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal'],
 'adhd_dacc_monitoring_burden': ['Area p24c (pACC) left', 'Area 33 (ACC) left', 'anterior cingulate'],
 'adhd_striatal_reward_proxy': ['striatum left', 'caudate left', 'striatum'],
 'adhd_cerebellar_timing_proxy': ['cerebellum left', 'cerebellum']}
        self.region_descriptions = {'adhd_dlpfc_control_burden': 'Modeled disturbance in a dorsolateral prefrontal representative of '
                              'working-memory/task control; not a measured activation deficit.',
 'adhd_dacc_monitoring_burden': 'Cingulate parcel proxy for performance monitoring and state regulation; '
                                'larger values mean assumed disturbance.',
 'adhd_striatal_reward_proxy': 'Broad striatal representative of reward and action-selection burden; not a '
                               'precisely localized ventral striatum measurement.',
 'adhd_cerebellar_timing_proxy': 'Exploratory cerebellar representative of distributed timing/control; ADHD '
                                 'cannot be localized to this parcel alone.'}
        self.input_nodes = {'adhd_catecholaminergic_regulation_load': 'Illustrative susceptibility to dysregulated dopamine and '
                                           'norepinephrine signaling in attention/reward systems; not '
                                           'transmitter concentration or a genotype score.',
 'adhd_executive_developmental_load': 'Scenario difficulty in developing or recruiting executive regulation; '
                                      'not cortical maturity, chronological age or an ADHD probability.',
 'adhd_sleep_arousal_disruption': 'Illustrative burden of disrupted sleep or unstable wakeful arousal that '
                                  'can aggravate attention and activity regulation.',
 'adhd_competing_reward_distraction': 'Scenario intensity of competing cues and immediate rewards that '
                                      'challenge sustained task engagement; not a measure of screen time.',
 'adhd_structured_support': 'Composite protective task structure, accommodations and regulatory support; no '
                            'medication dose or treatment response is predicted.'}
        self.latent_nodes = {'adhd_catecholamine_regulation_disturbance': 'Modeled burden of catecholamine-dependent signaling '
                                              'regulation; increased burden does not assert globally low or '
                                              'high dopamine.',
 'adhd_executive_timing_disturbance': 'Illustrative disturbance of task control, response timing and '
                                      'regulation; not a direct developmental delay measurement.',
 'adhd_immediate_reward_bias': 'Modeled pressure toward immediate rewards over delayed task goals; not a '
                               'validated delay-discounting parameter.',
 'adhd_arousal_instability': 'Assumed variability in wakeful regulatory state; not measured EEG activity or '
                             'sleep physiology.'}
        self.symptom_nodes = {'adhd_sustained_attention_burden': 'Modeled difficulty sustaining attention under the scenario; not a '
                                    'continuous-performance-test score.',
 'adhd_response_inhibition_burden': 'Modeled difficulty suppressing premature or competing responses; not a '
                                    'stop-signal reaction time.',
 'adhd_activity_regulation_burden': 'Illustrative burden on regulating motor activity; no symptom count or '
                                    'accelerometry measurement.',
 'adhd_organization_burden': 'Modeled difficulty organizing multistep tasks and maintaining goals; not a '
                             'clinical functioning scale.'}
        self.phenotype_nodes = {'adhd_inattentive_profile': 'Mean of modeled sustained-attention and organization burdens; not a DSM '
                             'presentation classifier.',
 'adhd_hyperactive_impulsive_profile': 'Mean of modeled response-inhibition and activity-regulation burdens; '
                                       'no clinical presentation diagnosis.',
 'adhd_combined_regulation_profile': 'Mean of four modeled attention, inhibition, activity and organization '
                                     'burdens; an unvalidated research composite.'}
        self.edge_table = [{'source': 'adhd_structured_support',
  'target': 'adhd_catecholamine_regulation_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2287817919',
                 'https://openalex.org/W1751993556'],
  'equation': "0.40*inputs['adhd_catecholaminergic_regulation_load'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholaminergic_regulation_load',
  'target': 'adhd_catecholamine_regulation_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2287817919',
                 'https://openalex.org/W1751993556'],
  'equation': "0.40*inputs['adhd_catecholaminergic_regulation_load'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sleep_arousal_disruption',
  'target': 'adhd_catecholamine_regulation_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2287817919',
                 'https://openalex.org/W1751993556'],
  'equation': "0.40*inputs['adhd_catecholaminergic_regulation_load'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_structured_support',
  'target': 'adhd_executive_timing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*inputs['adhd_executive_developmental_load'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.20*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sleep_arousal_disruption',
  'target': 'adhd_executive_timing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*inputs['adhd_executive_developmental_load'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.20*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_developmental_load',
  'target': 'adhd_executive_timing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*inputs['adhd_executive_developmental_load'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.20*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholamine_regulation_disturbance',
  'target': 'adhd_executive_timing_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*inputs['adhd_executive_developmental_load'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_sleep_arousal_disruption'] - 0.20*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_structured_support',
  'target': 'adhd_immediate_reward_bias',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*inputs['adhd_competing_reward_distraction'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_executive_developmental_load'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_developmental_load',
  'target': 'adhd_immediate_reward_bias',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*inputs['adhd_competing_reward_distraction'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_executive_developmental_load'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_competing_reward_distraction',
  'target': 'adhd_immediate_reward_bias',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*inputs['adhd_competing_reward_distraction'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_executive_developmental_load'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholamine_regulation_disturbance',
  'target': 'adhd_immediate_reward_bias',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*inputs['adhd_competing_reward_distraction'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_executive_developmental_load'] - 0.15*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_structured_support',
  'target': 'adhd_arousal_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4388104845',
                 'https://openalex.org/W1881155487',
                 'https://openalex.org/W3014925487'],
  'equation': "0.40*inputs['adhd_sleep_arousal_disruption'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_competing_reward_distraction'] - 0.10*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_competing_reward_distraction',
  'target': 'adhd_arousal_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4388104845',
                 'https://openalex.org/W1881155487',
                 'https://openalex.org/W3014925487'],
  'equation': "0.40*inputs['adhd_sleep_arousal_disruption'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_competing_reward_distraction'] - 0.10*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sleep_arousal_disruption',
  'target': 'adhd_arousal_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4388104845',
                 'https://openalex.org/W1881155487',
                 'https://openalex.org/W3014925487'],
  'equation': "0.40*inputs['adhd_sleep_arousal_disruption'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_competing_reward_distraction'] - 0.10*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholamine_regulation_disturbance',
  'target': 'adhd_arousal_instability',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Qualitative ADHD catecholamine/executive/reward/arousal evidence; causal aggregation '
                     'and coefficient assumed',
  'source_ids': ['https://openalex.org/W4388104845',
                 'https://openalex.org/W1881155487',
                 'https://openalex.org/W3014925487'],
  'equation': "0.40*inputs['adhd_sleep_arousal_disruption'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance'] + "
              "0.20*inputs['adhd_competing_reward_distraction'] - 0.10*inputs['adhd_structured_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_timing_disturbance',
  'target': 'adhd_dlpfc_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholamine_regulation_disturbance',
  'target': 'adhd_dlpfc_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_timing_disturbance',
  'target': 'adhd_dacc_monitoring_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_arousal_instability',
  'target': 'adhd_dacc_monitoring_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_immediate_reward_bias',
  'target': 'adhd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*latents['adhd_immediate_reward_bias'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_catecholamine_regulation_disturbance',
  'target': 'adhd_striatal_reward_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "0.40*latents['adhd_immediate_reward_bias'] + "
              "0.25*latents['adhd_catecholamine_regulation_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_timing_disturbance',
  'target': 'adhd_cerebellar_timing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W2585064131'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_arousal_instability',
  'target': 'adhd_cerebellar_timing_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W2585064131'],
  'equation': "0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_competing_reward_distraction',
  'target': 'adhd_sustained_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + 0.25*latents['adhd_arousal_instability'] + "
              "0.20*inputs['adhd_competing_reward_distraction']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_dlpfc_control_burden',
  'target': 'adhd_sustained_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + 0.25*latents['adhd_arousal_instability'] + "
              "0.20*inputs['adhd_competing_reward_distraction']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_arousal_instability',
  'target': 'adhd_sustained_attention_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + 0.25*latents['adhd_arousal_instability'] + "
              "0.20*inputs['adhd_competing_reward_distraction']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_immediate_reward_bias',
  'target': 'adhd_response_inhibition_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dacc_monitoring_burden'] + "
              "0.25*regional_state['adhd_striatal_reward_proxy'] + "
              "0.20*latents['adhd_immediate_reward_bias']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_dacc_monitoring_burden',
  'target': 'adhd_response_inhibition_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dacc_monitoring_burden'] + "
              "0.25*regional_state['adhd_striatal_reward_proxy'] + "
              "0.20*latents['adhd_immediate_reward_bias']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_striatal_reward_proxy',
  'target': 'adhd_response_inhibition_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dacc_monitoring_burden'] + "
              "0.25*regional_state['adhd_striatal_reward_proxy'] + "
              "0.20*latents['adhd_immediate_reward_bias']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_cerebellar_timing_proxy',
  'target': 'adhd_activity_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W2585064131'],
  'equation': "0.40*latents['adhd_arousal_instability'] + 0.25*regional_state['adhd_striatal_reward_proxy'] "
              "+ 0.20*regional_state['adhd_cerebellar_timing_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_arousal_instability',
  'target': 'adhd_activity_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W2585064131'],
  'equation': "0.40*latents['adhd_arousal_instability'] + 0.25*regional_state['adhd_striatal_reward_proxy'] "
              "+ 0.20*regional_state['adhd_cerebellar_timing_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_striatal_reward_proxy',
  'target': 'adhd_activity_regulation_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W2585064131'],
  'equation': "0.40*latents['adhd_arousal_instability'] + 0.25*regional_state['adhd_striatal_reward_proxy'] "
              "+ 0.20*regional_state['adhd_cerebellar_timing_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_executive_timing_disturbance',
  'target': 'adhd_organization_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + "
              "0.25*symptoms['adhd_sustained_attention_burden'] + "
              "0.20*latents['adhd_executive_timing_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_dlpfc_control_burden',
  'target': 'adhd_organization_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + "
              "0.25*symptoms['adhd_sustained_attention_burden'] + "
              "0.20*latents['adhd_executive_timing_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sustained_attention_burden',
  'target': 'adhd_organization_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "0.40*regional_state['adhd_dlpfc_control_burden'] + "
              "0.25*symptoms['adhd_sustained_attention_burden'] + "
              "0.20*latents['adhd_executive_timing_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sustained_attention_burden',
  'target': 'adhd_inattentive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'],symptoms['adhd_organization_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_organization_burden',
  'target': 'adhd_inattentive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'],symptoms['adhd_organization_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_response_inhibition_burden',
  'target': 'adhd_hyperactive_impulsive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "self._mean([symptoms['adhd_response_inhibition_burden'],symptoms['adhd_activity_regulation_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_activity_regulation_burden',
  'target': 'adhd_hyperactive_impulsive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4406986552',
                 'https://openalex.org/W2081524661',
                 'https://openalex.org/W4388367234'],
  'equation': "self._mean([symptoms['adhd_response_inhibition_burden'],symptoms['adhd_activity_regulation_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_sustained_attention_burden',
  'target': 'adhd_combined_regulation_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'], "
              "symptoms['adhd_response_inhibition_burden'], symptoms['adhd_activity_regulation_burden'], "
              "symptoms['adhd_organization_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_response_inhibition_burden',
  'target': 'adhd_combined_regulation_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'], "
              "symptoms['adhd_response_inhibition_burden'], symptoms['adhd_activity_regulation_burden'], "
              "symptoms['adhd_organization_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_activity_regulation_burden',
  'target': 'adhd_combined_regulation_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'], "
              "symptoms['adhd_response_inhibition_burden'], symptoms['adhd_activity_regulation_burden'], "
              "symptoms['adhd_organization_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'adhd_organization_burden',
  'target': 'adhd_combined_regulation_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W1982290287',
                 'https://openalex.org/W2470045819',
                 'https://openalex.org/W4406986552',
                 'https://openalex.org/W4388367234',
                 'https://openalex.org/W2513404937'],
  'equation': "self._mean([symptoms['adhd_sustained_attention_burden'], "
              "symptoms['adhd_response_inhibition_burden'], symptoms['adhd_activity_regulation_burden'], "
              "symptoms['adhd_organization_burden']])",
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
        adhd_catecholaminergic_regulation_load: float = 0.5,
        adhd_executive_developmental_load: float = 0.5,
        adhd_sleep_arousal_disruption: float = 0.25,
        adhd_competing_reward_distraction: float = 0.5,
        adhd_structured_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Attention-Deficit/Hyperactivity Disorder scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'adhd_catecholaminergic_regulation_load': self._clip01(adhd_catecholaminergic_regulation_load),
            'adhd_executive_developmental_load': self._clip01(adhd_executive_developmental_load),
            'adhd_sleep_arousal_disruption': self._clip01(adhd_sleep_arousal_disruption),
            'adhd_competing_reward_distraction': self._clip01(adhd_competing_reward_distraction),
            'adhd_structured_support': self._clip01(adhd_structured_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['adhd_catecholamine_regulation_disturbance'] = self._clip01(0.40*inputs['adhd_catecholaminergic_regulation_load'] + 0.20*inputs['adhd_sleep_arousal_disruption'] - 0.15*inputs['adhd_structured_support'])
        latents['adhd_executive_timing_disturbance'] = self._clip01(0.40*inputs['adhd_executive_developmental_load'] + 0.25*latents['adhd_catecholamine_regulation_disturbance'] + 0.20*inputs['adhd_sleep_arousal_disruption'] - 0.20*inputs['adhd_structured_support'])
        latents['adhd_immediate_reward_bias'] = self._clip01(0.40*inputs['adhd_competing_reward_distraction'] + 0.25*latents['adhd_catecholamine_regulation_disturbance'] + 0.20*inputs['adhd_executive_developmental_load'] - 0.15*inputs['adhd_structured_support'])
        latents['adhd_arousal_instability'] = self._clip01(0.40*inputs['adhd_sleep_arousal_disruption'] + 0.25*latents['adhd_catecholamine_regulation_disturbance'] + 0.20*inputs['adhd_competing_reward_distraction'] - 0.10*inputs['adhd_structured_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['adhd_dlpfc_control_burden'] = self._clip01(0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_catecholamine_regulation_disturbance'])
        regional_state['adhd_dacc_monitoring_burden'] = self._clip01(0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability'])
        regional_state['adhd_striatal_reward_proxy'] = self._clip01(0.40*latents['adhd_immediate_reward_bias'] + 0.25*latents['adhd_catecholamine_regulation_disturbance'])
        regional_state['adhd_cerebellar_timing_proxy'] = self._clip01(0.40*latents['adhd_executive_timing_disturbance'] + 0.25*latents['adhd_arousal_instability'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['adhd_sustained_attention_burden'] = self._clip01(0.40*regional_state['adhd_dlpfc_control_burden'] + 0.25*latents['adhd_arousal_instability'] + 0.20*inputs['adhd_competing_reward_distraction'])
        symptoms['adhd_response_inhibition_burden'] = self._clip01(0.40*regional_state['adhd_dacc_monitoring_burden'] + 0.25*regional_state['adhd_striatal_reward_proxy'] + 0.20*latents['adhd_immediate_reward_bias'])
        symptoms['adhd_activity_regulation_burden'] = self._clip01(0.40*latents['adhd_arousal_instability'] + 0.25*regional_state['adhd_striatal_reward_proxy'] + 0.20*regional_state['adhd_cerebellar_timing_proxy'])
        symptoms['adhd_organization_burden'] = self._clip01(0.40*regional_state['adhd_dlpfc_control_burden'] + 0.25*symptoms['adhd_sustained_attention_burden'] + 0.20*latents['adhd_executive_timing_disturbance'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['adhd_inattentive_profile'] = self._clip01(self._mean([symptoms['adhd_sustained_attention_burden'],symptoms['adhd_organization_burden']]))
        phenotypes['adhd_hyperactive_impulsive_profile'] = self._clip01(self._mean([symptoms['adhd_response_inhibition_burden'],symptoms['adhd_activity_regulation_burden']]))
        phenotypes['adhd_combined_regulation_profile'] = self._clip01(self._mean([symptoms['adhd_sustained_attention_burden'], symptoms['adhd_response_inhibition_burden'], symptoms['adhd_activity_regulation_burden'], symptoms['adhd_organization_burden']]))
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
    model = AttentionDeficitHyperactivityDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
