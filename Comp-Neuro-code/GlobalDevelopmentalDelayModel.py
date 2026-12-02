# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Global Developmental Delay: source-grounded mechanistic research scaffold.

Developmental etiologic scenarios act through circuit assembly, plasticity, distributed processing and sensorimotor integration. Domain outputs describe relative communication, cognitive, motor and adaptive disturbance; they do not measure developmental age or implement diagnostic assessment.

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
DEFAULT_GENE_PANEL = ['EBF3', 'SCN3A', 'SYNGAP1', 'POGZ', 'WDR26', 'BCL11A']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 154,
 'chapter_file': '154_global_developmental_delay.md',
 'chapter_path': 'chapters/154_global_developmental_delay.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['GDD is a heterogeneous age-limited descriptive diagnosis; no single brain lesion or '
                 'molecular mechanism is assumed.',
                 'The model does not assess milestones, intellectual disability, sensory impairment, a '
                 'genetic variant or an acquired injury.',
                 'A regional gene-expression panel is exploratory reference context; causes represented in '
                 'that panel apply only to some etiologies.',
                 'Static assumed equations cannot estimate developmental trajectory, prognosis, or response '
                 'to early intervention.'],
 'retrieval_file': 'global_developmental_delay_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W2025728976',
                       'title': 'Evaluating a Child with Partial Developmental Delay (ParDD), Global '
                                'Developmental Delay (GDD)/Mental Retardation (MR): Clinical Expertise Based '
                                'or Evidence-Based?',
                       'doi': 'https://doi.org/10.2174/157339606776894621',
                       'record_year': 2006,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2599861321',
                       'title': 'Задержки раннего нервно-психического развития: подходы к диагностике',
                       'doi': '',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3161782820',
                       'title': 'EBF3 Neurodevelopmental Disorder',
                       'doi': '',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3167609891',
                       'title': 'SCN3A- Related Neurodevelopmental Disorder',
                       'doi': '',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4407877245',
                       'title': 'Adolescents and adults with FOXP1 syndrome show high rates of anxiety and '
                                'externalizing behaviors but not psychiatric decompensation or skill loss',
                       'doi': 'https://doi.org/10.3389/fpsyt.2025.1526383',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3091372661',
                       'title': 'Developmental Disability Across the Lifespan',
                       'doi': 'https://doi.org/10.1007/978-1-4939-0779-3_167-1',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3199002893',
                       'title': 'White-Sutton Syndrome',
                       'doi': '',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2990533583',
                       'title': 'WDR26-Related Intellectual Disability',
                       'doi': '',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3048680264',
                       'title': 'Behavior and cognitive functioning in <scp>Witteveen–Kolk</scp> syndrome',
                       'doi': 'https://doi.org/10.1002/ajmg.a.61775',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2987779507',
                       'title': 'SYNGAP1-Related Intellectual Disability',
                       'doi': '',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2986360224',
                       'title': 'BCL11A-Related Intellectual Disability',
                       'doi': '',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W304406084',
                       'title': 'Inherited metabolic disorders presenting with epilepsy in childhood',
                       'doi': 'https://doi.org/10.3233/pep-14092',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2743036356',
                       'title': 'Nicolaides-Baraitser Syndrome',
                       'doi': '',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2883751352',
                       'title': 'Status Epilepticus in Neonates',
                       'doi': 'https://doi.org/10.1055/s-0038-1667213',
                       'record_year': 2018,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2336650840',
                       'title': 'NEURODEVELOPMENTAL DISORDERS IN CHILDREN WITH EPILEPSY',
                       'doi': 'https://doi.org/10.17749/2077-8333.2016.8.1.050-054',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2991354797',
                       'title': 'Gabriele-de Vries Syndrome',
                       'doi': '',
                       'record_year': 1993,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3131375471',
                       'title': 'ASXL3-Related Disorder',
                       'doi': '',
                       'record_year': 1993,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4401354687',
                       'title': 'Inherited <i>PURA</i> Pathogenic Variant Associated With a Mild '
                                'Neurodevelopmental Disorder',
                       'doi': 'https://doi.org/10.1212/nxg.0000000000200181',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4235065692',
                       'title': 'Acquisition of Developmental Milestones in Hypomyelination With Atrophy of '
                                'the Basal Ganglia and Cerebellum and Other TUBB4A-Related '
                                'Leukoencephalopathy',
                       'doi': 'https://doi.org/10.1177/08830738211000977',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W201541931',
                       'title': 'TBC1D24-Related Disorders',
                       'doi': '',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3041076343',
                       'title': 'KCNK9 Imprinting Syndrome',
                       'doi': '',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3091042400',
                       'title': 'FBXL4-Related Encephalomyopathic Mitochondrial DNA Depletion Syndrome',
                       'doi': '',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3014649737',
                       'title': 'ASPM Primary Microcephaly',
                       'doi': '',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2513191180',
                       'title': 'DEVELOPMENTAL DELAY AND MENTAL RETARDATION IN PATIENTS WITH INHERITED '
                                'METABOLIC DISORDERS',
                       'doi': '',
                       'record_year': 2016,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3188113921',
                       'title': 'SCN2A Pathogenic Variants- Important Causes of Epilepsy and Developmental '
                                'Delay',
                       'doi': 'https://doi.org/10.19080/gjidd.2021.07.555722',
                       'record_year': 2021,
                       'evidence_read': 'local/cached abstract'}],
 'control_directions': {'gdd_developmental_etiologic_load': {'direction': 'increasing',
                                                             'target_phenotypes': ['gdd_communication_cognition_profile',
                                                                                   'gdd_sensorimotor_profile',
                                                                                   'gdd_multidomain_burden_profile']},
                        'gdd_acquired_neural_insult': {'direction': 'increasing',
                                                       'target_phenotypes': ['gdd_communication_cognition_profile',
                                                                             'gdd_sensorimotor_profile',
                                                                             'gdd_multidomain_burden_profile']},
                        'gdd_nutritional_metabolic_burden': {'direction': 'increasing',
                                                             'target_phenotypes': ['gdd_communication_cognition_profile',
                                                                                   'gdd_sensorimotor_profile',
                                                                                   'gdd_multidomain_burden_profile']},
                        'gdd_sensory_access_barriers': {'direction': 'increasing',
                                                        'target_phenotypes': ['gdd_communication_cognition_profile',
                                                                              'gdd_sensorimotor_profile',
                                                                              'gdd_multidomain_burden_profile']},
                        'gdd_developmental_support': {'direction': 'decreasing',
                                                      'target_phenotypes': ['gdd_communication_cognition_profile',
                                                                            'gdd_sensorimotor_profile',
                                                                            'gdd_multidomain_burden_profile']}},
 'cited_source_ids': ['https://openalex.org/W2025728976',
                      'https://openalex.org/W2599861321',
                      'https://openalex.org/W3161782820',
                      'https://openalex.org/W3167609891',
                      'https://openalex.org/W4407877245',
                      'https://openalex.org/W3091372661',
                      'https://openalex.org/W3199002893',
                      'https://openalex.org/W2990533583',
                      'https://openalex.org/W3048680264',
                      'https://openalex.org/W2987779507',
                      'https://openalex.org/W2986360224',
                      'https://openalex.org/W304406084',
                      'https://openalex.org/W2743036356',
                      'https://openalex.org/W2883751352',
                      'https://openalex.org/W2336650840',
                      'https://openalex.org/W2991354797',
                      'https://openalex.org/W3131375471',
                      'https://openalex.org/W4401354687',
                      'https://openalex.org/W4235065692',
                      'https://openalex.org/W201541931',
                      'https://openalex.org/W3041076343',
                      'https://openalex.org/W3091042400',
                      'https://openalex.org/W3014649737',
                      'https://openalex.org/W2513191180',
                      'https://openalex.org/W3188113921'],
 'gene_panel_scope': 'Examples of etiologic genes in the inspected developmental-syndrome sources; panel is '
                     'incomplete and not diagnostic',
 'equation_evidence_status': {'gdd_circuit_assembly_disturbance': 'Related developmental/genetic etiologic '
                                                                  'context; aggregate latent process and '
                                                                  'equation are modeling assumptions',
                              'gdd_activity_dependent_plasticity_burden': 'Related developmental/genetic '
                                                                          'etiologic context; aggregate '
                                                                          'latent process and equation are '
                                                                          'modeling assumptions',
                              'gdd_distributed_processing_burden': 'Related developmental/genetic etiologic '
                                                                   'context; aggregate latent process and '
                                                                   'equation are modeling assumptions',
                              'gdd_sensorimotor_integration_burden': 'Related developmental/genetic '
                                                                     'etiologic context; aggregate latent '
                                                                     'process and equation are modeling '
                                                                     'assumptions',
                              'gdd_frontoparietal_proxy': 'Regional/network proxy extrapolated from '
                                                          'qualitative systems-level biology; no measured '
                                                          'disease coefficient',
                              'gdd_language_network_proxy': 'Regional/network proxy extrapolated from '
                                                            'qualitative systems-level biology; no measured '
                                                            'disease coefficient',
                              'gdd_motor_network_proxy': 'Regional/network proxy extrapolated from '
                                                         'qualitative systems-level biology; no measured '
                                                         'disease coefficient',
                              'gdd_hippocampal_learning_proxy': 'Regional/network proxy extrapolated from '
                                                                'qualitative systems-level biology; no '
                                                                'measured disease coefficient',
                              'gdd_communication_domain_burden': 'Disorder-related clinical/behavioral '
                                                                 'construct supported by cited descriptions; '
                                                                 'equation and magnitude assumed',
                              'gdd_cognitive_domain_burden': 'Disorder-related clinical/behavioral construct '
                                                             'supported by cited descriptions; equation and '
                                                             'magnitude assumed',
                              'gdd_gross_motor_domain_burden': 'Disorder-related clinical/behavioral '
                                                               'construct supported by cited descriptions; '
                                                               'equation and magnitude assumed',
                              'gdd_fine_motor_domain_burden': 'Disorder-related clinical/behavioral '
                                                              'construct supported by cited descriptions; '
                                                              'equation and magnitude assumed',
                              'gdd_adaptive_domain_burden': 'Disorder-related clinical/behavioral construct '
                                                            'supported by cited descriptions; equation and '
                                                            'magnitude assumed',
                              'gdd_communication_cognition_profile': 'Authored descriptive arithmetic '
                                                                     'composite; not a validated clinical '
                                                                     'phenotype or subtype',
                              'gdd_sensorimotor_profile': 'Authored descriptive arithmetic composite; not a '
                                                          'validated clinical phenotype or subtype',
                              'gdd_multidomain_burden_profile': 'Authored descriptive arithmetic composite; '
                                                                'not a validated clinical phenotype or '
                                                                'subtype'}}


class GlobalDevelopmentalDelayModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'gdd_frontoparietal_proxy': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal'],
 'gdd_language_network_proxy': ['Area 44 (IFG) left', '44 (IFG)', 'inferior frontal'],
 'gdd_motor_network_proxy': ['Area 4a (PreCG) left', '4a', 'precentral'],
 'gdd_hippocampal_learning_proxy': ['CA1 (Hippocampus) left', 'hippocampus']}
        self.region_descriptions = {'gdd_frontoparietal_proxy': 'Assumed burden in a frontoparietal representative supporting distributed '
                             'cognition; one parcel is a proxy, not a GDD-specific localization.',
 'gdd_language_network_proxy': 'Conceptual language-network disturbance represented by a left inferior '
                               'frontal parcel; does not exhaust receptive or expressive language anatomy.',
 'gdd_motor_network_proxy': 'Motor-network representative disturbance, modeled without inferring a specific '
                            'lesion or motor diagnosis.',
 'gdd_hippocampal_learning_proxy': 'Hippocampal representative of learning and memory context; broader '
                                   'developmental extrapolation, not an established GDD biomarker.'}
        self.input_nodes = {'gdd_developmental_etiologic_load': 'Illustrative burden of congenital or early developmental causes '
                                     'affecting several developmental domains; not an etiologic diagnosis or '
                                     'a genetic test.',
 'gdd_acquired_neural_insult': 'Scenario burden of an acquired early neural insult, such as perinatal '
                               'injury; no measurement of lesion size or injury severity.',
 'gdd_nutritional_metabolic_burden': 'Scenario burden of nutritional or metabolic disruption relevant to '
                                     'development; it does not establish a specific deficiency or metabolic '
                                     'disease.',
 'gdd_sensory_access_barriers': 'Illustrative difficulty accessing usable hearing, vision or sensorimotor '
                                'information; not a sensory examination result.',
 'gdd_developmental_support': 'Composite protective access to early developmental support, accommodations '
                              'and underlying-cause management; no intervention effect size is estimated.'}
        self.latent_nodes = {'gdd_circuit_assembly_disturbance': 'Modeled disturbance of early neural circuit organization. Many '
                                     'different etiologies can produce this conceptual burden; it is not a '
                                     'measured common GDD lesion.',
 'gdd_activity_dependent_plasticity_burden': 'Assumed burden on learning through experience and synaptic '
                                             'adaptation, informed by developmental biology; no synapse or '
                                             'plasticity measurement.',
 'gdd_distributed_processing_burden': 'Conceptual difficulty coordinating information across developmental '
                                      'networks; not a quantitative connectivity biomarker.',
 'gdd_sensorimotor_integration_burden': 'Modeled burden integrating sensory information with movement and '
                                        'exploration; several developmental pathways may contribute.'}
        self.symptom_nodes = {'gdd_communication_domain_burden': 'Relative disturbance in modeled communication development; not a '
                                    'speech-language test score or developmental age.',
 'gdd_cognitive_domain_burden': 'Relative disturbance in modeled cognitive development; not an intelligence '
                                'quotient or a diagnosis of intellectual disability.',
 'gdd_gross_motor_domain_burden': 'Relative disturbance in modeled gross motor development; no milestone '
                                  'timing or clinical motor scale is predicted.',
 'gdd_fine_motor_domain_burden': 'Relative disturbance in modeled fine motor and coordinated action '
                                 'development; not a standardized developmental measure.',
 'gdd_adaptive_domain_burden': 'Illustrative burden on everyday adaptive development arising from multiple '
                               'modeled domains; no adaptive behavior score is estimated.'}
        self.phenotype_nodes = {'gdd_communication_cognition_profile': 'Mean of modeled communication and cognitive domain burdens; a '
                                        'descriptive research composite.',
 'gdd_sensorimotor_profile': 'Mean of modeled gross and fine motor domain burdens; not a clinical motor '
                             'assessment.',
 'gdd_multidomain_burden_profile': 'Mean of all five modeled developmental-domain burdens; it does not count '
                                   'delayed domains or determine a GDD diagnosis.'}
        self.edge_table = [{'source': 'gdd_developmental_support',
  'target': 'gdd_circuit_assembly_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "0.40*inputs['gdd_developmental_etiologic_load'] + 0.25*inputs['gdd_acquired_neural_insult'] + "
              "0.20*inputs['gdd_nutritional_metabolic_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_nutritional_metabolic_burden',
  'target': 'gdd_circuit_assembly_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "0.40*inputs['gdd_developmental_etiologic_load'] + 0.25*inputs['gdd_acquired_neural_insult'] + "
              "0.20*inputs['gdd_nutritional_metabolic_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_developmental_etiologic_load',
  'target': 'gdd_circuit_assembly_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "0.40*inputs['gdd_developmental_etiologic_load'] + 0.25*inputs['gdd_acquired_neural_insult'] + "
              "0.20*inputs['gdd_nutritional_metabolic_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_acquired_neural_insult',
  'target': 'gdd_circuit_assembly_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "0.40*inputs['gdd_developmental_etiologic_load'] + 0.25*inputs['gdd_acquired_neural_insult'] + "
              "0.20*inputs['gdd_nutritional_metabolic_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_developmental_support',
  'target': 'gdd_activity_dependent_plasticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2987779507',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*inputs['gdd_nutritional_metabolic_burden'] + 0.20*inputs['gdd_sensory_access_barriers'] "
              "- 0.20*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensory_access_barriers',
  'target': 'gdd_activity_dependent_plasticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2987779507',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*inputs['gdd_nutritional_metabolic_burden'] + 0.20*inputs['gdd_sensory_access_barriers'] "
              "- 0.20*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_circuit_assembly_disturbance',
  'target': 'gdd_activity_dependent_plasticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2987779507',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*inputs['gdd_nutritional_metabolic_burden'] + 0.20*inputs['gdd_sensory_access_barriers'] "
              "- 0.20*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_nutritional_metabolic_burden',
  'target': 'gdd_activity_dependent_plasticity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2987779507',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*inputs['gdd_nutritional_metabolic_burden'] + 0.20*inputs['gdd_sensory_access_barriers'] "
              "- 0.20*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_acquired_neural_insult',
  'target': 'gdd_distributed_processing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3167609891',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W3014649737'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.20*inputs['gdd_acquired_neural_insult']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_circuit_assembly_disturbance',
  'target': 'gdd_distributed_processing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3167609891',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W3014649737'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.20*inputs['gdd_acquired_neural_insult']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_activity_dependent_plasticity_burden',
  'target': 'gdd_distributed_processing_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3167609891',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W3014649737'],
  'equation': "0.40*latents['gdd_circuit_assembly_disturbance'] + "
              "0.25*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.20*inputs['gdd_acquired_neural_insult']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_developmental_support',
  'target': 'gdd_sensorimotor_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3199002893', 'https://openalex.org/W201541931'],
  'equation': "0.40*inputs['gdd_sensory_access_barriers'] + 0.25*latents['gdd_circuit_assembly_disturbance'] "
              "+ 0.20*inputs['gdd_acquired_neural_insult'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_acquired_neural_insult',
  'target': 'gdd_sensorimotor_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3199002893', 'https://openalex.org/W201541931'],
  'equation': "0.40*inputs['gdd_sensory_access_barriers'] + 0.25*latents['gdd_circuit_assembly_disturbance'] "
              "+ 0.20*inputs['gdd_acquired_neural_insult'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensory_access_barriers',
  'target': 'gdd_sensorimotor_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3199002893', 'https://openalex.org/W201541931'],
  'equation': "0.40*inputs['gdd_sensory_access_barriers'] + 0.25*latents['gdd_circuit_assembly_disturbance'] "
              "+ 0.20*inputs['gdd_acquired_neural_insult'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_circuit_assembly_disturbance',
  'target': 'gdd_sensorimotor_integration_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Related developmental/genetic etiologic context; aggregate latent process and equation '
                     'are modeling assumptions',
  'source_ids': ['https://openalex.org/W3199002893', 'https://openalex.org/W201541931'],
  'equation': "0.40*inputs['gdd_sensory_access_barriers'] + 0.25*latents['gdd_circuit_assembly_disturbance'] "
              "+ 0.20*inputs['gdd_acquired_neural_insult'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_distributed_processing_burden',
  'target': 'gdd_frontoparietal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3167609891',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W3014649737'],
  'equation': "0.40*latents['gdd_distributed_processing_burden'] + "
              "0.25*latents['gdd_activity_dependent_plasticity_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_activity_dependent_plasticity_burden',
  'target': 'gdd_frontoparietal_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3167609891',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W3014649737'],
  'equation': "0.40*latents['gdd_distributed_processing_burden'] + "
              "0.25*latents['gdd_activity_dependent_plasticity_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensory_access_barriers',
  'target': 'gdd_language_network_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_activity_dependent_plasticity_burden',
  'target': 'gdd_language_network_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_distributed_processing_burden',
  'target': 'gdd_language_network_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensorimotor_integration_burden',
  'target': 'gdd_motor_network_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*latents['gdd_sensorimotor_integration_burden'] + "
              "0.25*inputs['gdd_acquired_neural_insult']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_acquired_neural_insult',
  'target': 'gdd_motor_network_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*latents['gdd_sensorimotor_integration_burden'] + "
              "0.25*inputs['gdd_acquired_neural_insult']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_activity_dependent_plasticity_burden',
  'target': 'gdd_hippocampal_learning_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "0.40*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.25*latents['gdd_distributed_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_distributed_processing_burden',
  'target': 'gdd_hippocampal_learning_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "0.40*latents['gdd_activity_dependent_plasticity_burden'] + "
              "0.25*latents['gdd_distributed_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensory_access_barriers',
  'target': 'gdd_communication_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*regional_state['gdd_language_network_proxy'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_language_network_proxy',
  'target': 'gdd_communication_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*regional_state['gdd_language_network_proxy'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_distributed_processing_burden',
  'target': 'gdd_communication_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W3131375471',
                 'https://openalex.org/W4401354687'],
  'equation': "0.40*regional_state['gdd_language_network_proxy'] + "
              "0.25*latents['gdd_distributed_processing_burden'] + "
              "0.20*inputs['gdd_sensory_access_barriers']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_distributed_processing_burden',
  'target': 'gdd_cognitive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "0.40*regional_state['gdd_frontoparietal_proxy'] + "
              "0.25*regional_state['gdd_hippocampal_learning_proxy'] + "
              "0.20*latents['gdd_distributed_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_frontoparietal_proxy',
  'target': 'gdd_cognitive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "0.40*regional_state['gdd_frontoparietal_proxy'] + "
              "0.25*regional_state['gdd_hippocampal_learning_proxy'] + "
              "0.20*latents['gdd_distributed_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_hippocampal_learning_proxy',
  'target': 'gdd_cognitive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "0.40*regional_state['gdd_frontoparietal_proxy'] + "
              "0.25*regional_state['gdd_hippocampal_learning_proxy'] + "
              "0.20*latents['gdd_distributed_processing_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_motor_network_proxy',
  'target': 'gdd_gross_motor_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*regional_state['gdd_motor_network_proxy'] + "
              "0.25*latents['gdd_sensorimotor_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensorimotor_integration_burden',
  'target': 'gdd_gross_motor_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*regional_state['gdd_motor_network_proxy'] + "
              "0.25*latents['gdd_sensorimotor_integration_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_motor_network_proxy',
  'target': 'gdd_fine_motor_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*latents['gdd_sensorimotor_integration_burden'] + "
              "0.25*regional_state['gdd_frontoparietal_proxy'] + "
              "0.20*regional_state['gdd_motor_network_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_sensorimotor_integration_burden',
  'target': 'gdd_fine_motor_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*latents['gdd_sensorimotor_integration_burden'] + "
              "0.25*regional_state['gdd_frontoparietal_proxy'] + "
              "0.20*regional_state['gdd_motor_network_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_frontoparietal_proxy',
  'target': 'gdd_fine_motor_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "0.40*latents['gdd_sensorimotor_integration_burden'] + "
              "0.25*regional_state['gdd_frontoparietal_proxy'] + "
              "0.20*regional_state['gdd_motor_network_proxy']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_developmental_support',
  'target': 'gdd_adaptive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3091372661',
                 'https://openalex.org/W201541931',
                 'https://openalex.org/W3188113921'],
  'equation': "0.35*symptoms['gdd_cognitive_domain_burden'] + "
              "0.25*symptoms['gdd_communication_domain_burden'] + "
              "0.20*symptoms['gdd_fine_motor_domain_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_fine_motor_domain_burden',
  'target': 'gdd_adaptive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3091372661',
                 'https://openalex.org/W201541931',
                 'https://openalex.org/W3188113921'],
  'equation': "0.35*symptoms['gdd_cognitive_domain_burden'] + "
              "0.25*symptoms['gdd_communication_domain_burden'] + "
              "0.20*symptoms['gdd_fine_motor_domain_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_cognitive_domain_burden',
  'target': 'gdd_adaptive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3091372661',
                 'https://openalex.org/W201541931',
                 'https://openalex.org/W3188113921'],
  'equation': "0.35*symptoms['gdd_cognitive_domain_burden'] + "
              "0.25*symptoms['gdd_communication_domain_burden'] + "
              "0.20*symptoms['gdd_fine_motor_domain_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_communication_domain_burden',
  'target': 'gdd_adaptive_domain_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3091372661',
                 'https://openalex.org/W201541931',
                 'https://openalex.org/W3188113921'],
  'equation': "0.35*symptoms['gdd_cognitive_domain_burden'] + "
              "0.25*symptoms['gdd_communication_domain_burden'] + "
              "0.20*symptoms['gdd_fine_motor_domain_burden'] - 0.10*inputs['gdd_developmental_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_communication_domain_burden',
  'target': 'gdd_communication_cognition_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'],symptoms['gdd_cognitive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_cognitive_domain_burden',
  'target': 'gdd_communication_cognition_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W4407877245',
                 'https://openalex.org/W3048680264',
                 'https://openalex.org/W4235065692'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'],symptoms['gdd_cognitive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_gross_motor_domain_burden',
  'target': 'gdd_sensorimotor_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "self._mean([symptoms['gdd_gross_motor_domain_burden'],symptoms['gdd_fine_motor_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_fine_motor_domain_burden',
  'target': 'gdd_sensorimotor_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W3161782820',
                 'https://openalex.org/W2883751352',
                 'https://openalex.org/W4235065692',
                 'https://openalex.org/W201541931'],
  'equation': "self._mean([symptoms['gdd_gross_motor_domain_burden'],symptoms['gdd_fine_motor_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_communication_domain_burden',
  'target': 'gdd_multidomain_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'], "
              "symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], "
              "symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_cognitive_domain_burden',
  'target': 'gdd_multidomain_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'], "
              "symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], "
              "symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_gross_motor_domain_burden',
  'target': 'gdd_multidomain_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'], "
              "symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], "
              "symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_fine_motor_domain_burden',
  'target': 'gdd_multidomain_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'], "
              "symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], "
              "symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'gdd_adaptive_domain_burden',
  'target': 'gdd_multidomain_burden_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2025728976',
                 'https://openalex.org/W2599861321',
                 'https://openalex.org/W3161782820',
                 'https://openalex.org/W3167609891',
                 'https://openalex.org/W3199002893',
                 'https://openalex.org/W2990533583',
                 'https://openalex.org/W2987779507'],
  'equation': "self._mean([symptoms['gdd_communication_domain_burden'], "
              "symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], "
              "symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']])",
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
        gdd_developmental_etiologic_load: float = 0.5,
        gdd_acquired_neural_insult: float = 0.25,
        gdd_nutritional_metabolic_burden: float = 0.25,
        gdd_sensory_access_barriers: float = 0.25,
        gdd_developmental_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Global Developmental Delay scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'gdd_developmental_etiologic_load': self._clip01(gdd_developmental_etiologic_load),
            'gdd_acquired_neural_insult': self._clip01(gdd_acquired_neural_insult),
            'gdd_nutritional_metabolic_burden': self._clip01(gdd_nutritional_metabolic_burden),
            'gdd_sensory_access_barriers': self._clip01(gdd_sensory_access_barriers),
            'gdd_developmental_support': self._clip01(gdd_developmental_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['gdd_circuit_assembly_disturbance'] = self._clip01(0.40*inputs['gdd_developmental_etiologic_load'] + 0.25*inputs['gdd_acquired_neural_insult'] + 0.20*inputs['gdd_nutritional_metabolic_burden'] - 0.10*inputs['gdd_developmental_support'])
        latents['gdd_activity_dependent_plasticity_burden'] = self._clip01(0.40*latents['gdd_circuit_assembly_disturbance'] + 0.25*inputs['gdd_nutritional_metabolic_burden'] + 0.20*inputs['gdd_sensory_access_barriers'] - 0.20*inputs['gdd_developmental_support'])
        latents['gdd_distributed_processing_burden'] = self._clip01(0.40*latents['gdd_circuit_assembly_disturbance'] + 0.25*latents['gdd_activity_dependent_plasticity_burden'] + 0.20*inputs['gdd_acquired_neural_insult'])
        latents['gdd_sensorimotor_integration_burden'] = self._clip01(0.40*inputs['gdd_sensory_access_barriers'] + 0.25*latents['gdd_circuit_assembly_disturbance'] + 0.20*inputs['gdd_acquired_neural_insult'] - 0.10*inputs['gdd_developmental_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['gdd_frontoparietal_proxy'] = self._clip01(0.40*latents['gdd_distributed_processing_burden'] + 0.25*latents['gdd_activity_dependent_plasticity_burden'])
        regional_state['gdd_language_network_proxy'] = self._clip01(0.40*latents['gdd_activity_dependent_plasticity_burden'] + 0.25*latents['gdd_distributed_processing_burden'] + 0.20*inputs['gdd_sensory_access_barriers'])
        regional_state['gdd_motor_network_proxy'] = self._clip01(0.40*latents['gdd_sensorimotor_integration_burden'] + 0.25*inputs['gdd_acquired_neural_insult'])
        regional_state['gdd_hippocampal_learning_proxy'] = self._clip01(0.40*latents['gdd_activity_dependent_plasticity_burden'] + 0.25*latents['gdd_distributed_processing_burden'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['gdd_communication_domain_burden'] = self._clip01(0.40*regional_state['gdd_language_network_proxy'] + 0.25*latents['gdd_distributed_processing_burden'] + 0.20*inputs['gdd_sensory_access_barriers'])
        symptoms['gdd_cognitive_domain_burden'] = self._clip01(0.40*regional_state['gdd_frontoparietal_proxy'] + 0.25*regional_state['gdd_hippocampal_learning_proxy'] + 0.20*latents['gdd_distributed_processing_burden'])
        symptoms['gdd_gross_motor_domain_burden'] = self._clip01(0.40*regional_state['gdd_motor_network_proxy'] + 0.25*latents['gdd_sensorimotor_integration_burden'])
        symptoms['gdd_fine_motor_domain_burden'] = self._clip01(0.40*latents['gdd_sensorimotor_integration_burden'] + 0.25*regional_state['gdd_frontoparietal_proxy'] + 0.20*regional_state['gdd_motor_network_proxy'])
        symptoms['gdd_adaptive_domain_burden'] = self._clip01(0.35*symptoms['gdd_cognitive_domain_burden'] + 0.25*symptoms['gdd_communication_domain_burden'] + 0.20*symptoms['gdd_fine_motor_domain_burden'] - 0.10*inputs['gdd_developmental_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['gdd_communication_cognition_profile'] = self._clip01(self._mean([symptoms['gdd_communication_domain_burden'],symptoms['gdd_cognitive_domain_burden']]))
        phenotypes['gdd_sensorimotor_profile'] = self._clip01(self._mean([symptoms['gdd_gross_motor_domain_burden'],symptoms['gdd_fine_motor_domain_burden']]))
        phenotypes['gdd_multidomain_burden_profile'] = self._clip01(self._mean([symptoms['gdd_communication_domain_burden'], symptoms['gdd_cognitive_domain_burden'], symptoms['gdd_gross_motor_domain_burden'], symptoms['gdd_fine_motor_domain_burden'], symptoms['gdd_adaptive_domain_burden']]))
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
    model = GlobalDevelopmentalDelayModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
