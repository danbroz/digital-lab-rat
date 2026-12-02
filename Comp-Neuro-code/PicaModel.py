# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Pica: source-grounded mechanistic research scaffold.

Nutrient-related signals, sensory reinforcement, learned habits, access to nonfood material and discomfort act through distinct conceptual pathways. The model separates an urge/habit burden from opportunity for ingestion; toxicological outcomes and diagnosis are outside its scope.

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
DEFAULT_GENE_PANEL = ['TFRC', 'HAMP', 'SLC11A2', 'DRD2', 'SLC6A4']
MODEL_METADATA = {'version': '1.0.0',
 'chapter_number': 155,
 'chapter_file': '155_pica.md',
 'chapter_path': 'chapters/155_pica.md',
 'calibration_status': 'Source-grounded research scaffold; not empirically fitted',
 'coefficient_basis': 'Assumed major/moderate/weak/protective weights; source evidence supports qualitative '
                      'interpretation, not numerical magnitudes',
 'input_scale': '0..1 illustrative scenario settings; no conversion from a questionnaire, dose, laboratory '
                'result, or clinical assessment',
 'output_scale': '0..1 dimensionless modeled disturbance indices; no diagnostic thresholds or probabilities',
 'atlas_role': 'Optional reference tissue/cohort context; independent of simulator arithmetic',
 'reference_models': ['Acute-Stress-Disorder.py (offline atlas helper pattern only)'],
 'limitations': ['Pica occurs in heterogeneous developmental, nutritional, behavioral and cultural contexts; '
                 'no common lesion or neurotransmitter defect is established.',
                 'Nutrient deficiency and pica can co-occur without proving direction of causality; the '
                 'model does not diagnose iron deficiency.',
                 'Atlas/gene panels are explicitly extrapolated pathway anchors rather than pica biomarkers.',
                 'Age appropriateness, cultural practices, medical complications and behavioral function '
                 'require assessment beyond this static scenario.'],
 'retrieval_file': 'pica_local_top2000_20261012.json',
 'evidence_scope': 'Local abstract corpus, with direct evidence separated from broader mechanistic '
                   'extrapolation',
 'evidence_sources': [{'id': 'https://openalex.org/W3045055097',
                       'title': 'Pica/Pagophagia-Associated Hyponatremia: Patient Presenting With Seizure',
                       'doi': 'https://doi.org/10.7759/cureus.9330',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2179488580',
                       'title': 'Pica: el síntoma olvidado',
                       'doi': '',
                       'record_year': 2011,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2793026542',
                       'title': 'Pagophagia in a Female with Recurrent Depressive Disorder: A Case Report '
                                'with Review of Literature',
                       'doi': 'https://doi.org/10.5080/u22798',
                       'record_year': 2018,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4399592032',
                       'title': 'Geophagia (Pica) Could Be Consideration a Substrate for Addiction?',
                       'doi': 'https://doi.org/10.52403/ijrr.20240573',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1985740914',
                       'title': 'Pagophagia, or compulsive ice consumption: a historical perspective',
                       'doi': 'https://doi.org/10.1017/s0033291700038022',
                       'record_year': 1992,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W27156338',
                       'title': '[Pica--a qualitative appetite disorder].',
                       'doi': '',
                       'record_year': 1999,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2122261100',
                       'title': 'An Iron Deficiency Anemia Case That Came with Raw Rice Consumption',
                       'doi': 'https://doi.org/10.14235/bs.2014.280',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2116384658',
                       'title': '[Pica: the portrait of a little known clinical entity].',
                       'doi': '',
                       'record_year': 2007,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2413830201',
                       'title': '[Pica: pathogenesis and therapeutic approach].',
                       'doi': '',
                       'record_year': 2001,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4408974063',
                       'title': 'Iron Deficiency in Adults',
                       'doi': 'https://doi.org/10.1001/jama.2025.0452',
                       'record_year': 2025,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1482707657',
                       'title': 'Pica habit amylophagia - a case report',
                       'doi': '',
                       'record_year': 2014,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4230064089',
                       'title': 'Pica',
                       'doi': 'https://doi.org/10.1002/9781118625392.wbecp374',
                       'record_year': 2015,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2735534922',
                       'title': 'Pica, constipation and cardiorespiratory arrest',
                       'doi': 'https://doi.org/10.1136/bcr-2017-221066',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3003911582',
                       'title': 'Pica como forma de debut de enfermedad celíaca',
                       'doi': '',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4401175531',
                       'title': 'Off-Label Use of Naltrexone in Pica and Other Compulsive Behaviors: A '
                                'Report of Two Cases',
                       'doi': 'https://doi.org/10.7759/cureus.65845',
                       'record_year': 2024,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2485456547',
                       'title': 'Pica in Response to Food Shortage',
                       'doi': 'https://doi.org/10.7312/columbia/9780231146098.003.0007',
                       'record_year': 2012,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2119814722',
                       'title': 'Onset of Obsessive Compulsive Disorder in Pregnancy with Pica as the Sole '
                                'Manifestation',
                       'doi': 'https://doi.org/10.4103/0253-7176.106030',
                       'record_year': 2012,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2416899874',
                       'title': "'Impulsive pica': a new diagnostic category?",
                       'doi': '',
                       'record_year': 2002,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2990445027',
                       'title': 'Caso clínico: Pica en la adolescencia',
                       'doi': '',
                       'record_year': 2018,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2728735515',
                       'title': 'A child with Pica. A case presentation',
                       'doi': 'https://doi.org/10.1016/j.eurpsy.2017.01.472',
                       'record_year': 2017,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2898566145',
                       'title': 'Tramadol‐associated pica',
                       'doi': 'https://doi.org/10.1111/pcn.12789',
                       'record_year': 2018,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W3031347644',
                       'title': 'A Pica Case with Chewing Gum Swallowing',
                       'doi': 'https://doi.org/10.46237/amusbfd.560425',
                       'record_year': 2020,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W4307892774',
                       'title': 'Schwere Hypokaliämie aufgrund Geophagie in der Schwangerschaft – Ein '
                                'Fallbericht',
                       'doi': 'https://doi.org/10.1055/s-0042-1757052',
                       'record_year': 2022,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1532786066',
                       'title': 'Massive Ingestion of Foreign Bodies by Patients with Schizophrenia',
                       'doi': '',
                       'record_year': 2003,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W1980560945',
                       'title': 'Perinatal iron deficiency and neurocognitive development',
                       'doi': 'https://doi.org/10.3389/fnhum.2013.00585',
                       'record_year': 2013,
                       'evidence_read': 'local/cached abstract'},
                      {'id': 'https://openalex.org/W2982358884',
                       'title': 'The neonatal period: A missed opportunity for the prevention of iron '
                                'deficiency and its associated neurological consequences?',
                       'doi': 'https://doi.org/10.1111/nbu.12407',
                       'record_year': 2019,
                       'evidence_read': 'local/cached abstract'}],
 'cited_source_ids': ['https://openalex.org/W3045055097',
                      'https://openalex.org/W2179488580',
                      'https://openalex.org/W2793026542',
                      'https://openalex.org/W4399592032',
                      'https://openalex.org/W1985740914',
                      'https://openalex.org/W27156338',
                      'https://openalex.org/W2122261100',
                      'https://openalex.org/W2116384658',
                      'https://openalex.org/W2413830201',
                      'https://openalex.org/W4408974063',
                      'https://openalex.org/W1482707657',
                      'https://openalex.org/W4230064089',
                      'https://openalex.org/W2735534922',
                      'https://openalex.org/W3003911582',
                      'https://openalex.org/W4401175531',
                      'https://openalex.org/W2485456547',
                      'https://openalex.org/W2119814722',
                      'https://openalex.org/W2416899874',
                      'https://openalex.org/W2990445027',
                      'https://openalex.org/W2728735515',
                      'https://openalex.org/W2898566145',
                      'https://openalex.org/W3031347644',
                      'https://openalex.org/W4307892774',
                      'https://openalex.org/W1532786066',
                      'https://openalex.org/W1980560945',
                      'https://openalex.org/W2982358884'],
 'control_directions': {'pica_nutrient_related_drive': {'direction': 'increasing',
                                                        'target_phenotypes': ['pica_nutrient_appetitive_profile',
                                                                              'pica_sensory_habit_profile',
                                                                              'pica_ingestion_function_profile']},
                        'pica_sensory_reinforcement_load': {'direction': 'increasing',
                                                            'target_phenotypes': ['pica_nutrient_appetitive_profile',
                                                                                  'pica_sensory_habit_profile',
                                                                                  'pica_ingestion_function_profile']},
                        'pica_learned_nonfood_habit': {'direction': 'increasing',
                                                       'target_phenotypes': ['pica_nutrient_appetitive_profile',
                                                                             'pica_sensory_habit_profile',
                                                                             'pica_ingestion_function_profile']},
                        'pica_nonfood_access': {'direction': 'increasing',
                                                'target_phenotypes': ['pica_ingestion_function_profile']},
                        'pica_gastrointestinal_discomfort': {'direction': 'increasing',
                                                             'target_phenotypes': ['pica_nutrient_appetitive_profile',
                                                                                   'pica_sensory_habit_profile',
                                                                                   'pica_ingestion_function_profile']},
                        'pica_care_nutrition_support': {'direction': 'decreasing',
                                                        'target_phenotypes': ['pica_nutrient_appetitive_profile',
                                                                              'pica_sensory_habit_profile',
                                                                              'pica_ingestion_function_profile']}},
 'gene_panel_scope': 'Exploratory historical/general pathway reference panel; no claim that these genes '
                     'define this disorder or constitute a validated diagnostic association panel',
 'equation_evidence_status': {'pica_appetitive_signal_disturbance': 'Pica clinical/nutrient association '
                                                                    'context; latent causal process and '
                                                                    'numerical magnitude are hypotheses',
                              'pica_nonfood_reinforcement_pressure': 'Pica clinical/nutrient association '
                                                                     'context; latent causal process and '
                                                                     'numerical magnitude are hypotheses',
                              'pica_habit_control_burden': 'Pica clinical/nutrient association context; '
                                                           'latent causal process and numerical magnitude '
                                                           'are hypotheses',
                              'pica_interoceptive_discomfort_burden': 'Pica clinical/nutrient association '
                                                                      'context; latent causal process and '
                                                                      'numerical magnitude are hypotheses',
                              'pica_insular_body_state_proxy': 'Regional/network proxy extrapolated from '
                                                               'qualitative systems-level biology; no '
                                                               'measured disease coefficient',
                              'pica_striatal_habit_proxy': 'Regional/network proxy extrapolated from '
                                                           'qualitative systems-level biology; no measured '
                                                           'disease coefficient',
                              'pica_ofc_value_proxy': 'Regional/network proxy extrapolated from qualitative '
                                                      'systems-level biology; no measured disease '
                                                      'coefficient',
                              'pica_prefrontal_control_proxy': 'Regional/network proxy extrapolated from '
                                                               'qualitative systems-level biology; no '
                                                               'measured disease coefficient',
                              'pica_nonfood_urge_burden': 'Disorder-related clinical/behavioral construct '
                                                          'supported by cited descriptions; equation and '
                                                          'magnitude assumed',
                              'pica_persistent_habit_burden': 'Disorder-related clinical/behavioral '
                                                              'construct supported by cited descriptions; '
                                                              'equation and magnitude assumed',
                              'pica_ingestion_opportunity_burden': 'Disorder-related clinical/behavioral '
                                                                   'construct supported by cited '
                                                                   'descriptions; equation and magnitude '
                                                                   'assumed',
                              'pica_daily_function_interference': 'Disorder-related clinical/behavioral '
                                                                  'construct supported by cited '
                                                                  'descriptions; equation and magnitude '
                                                                  'assumed',
                              'pica_nutrient_appetitive_profile': 'Authored descriptive arithmetic '
                                                                  'composite; not a validated clinical '
                                                                  'phenotype or subtype',
                              'pica_sensory_habit_profile': 'Authored descriptive arithmetic composite; not '
                                                            'a validated clinical phenotype or subtype',
                              'pica_ingestion_function_profile': 'Authored descriptive arithmetic composite; '
                                                                 'not a validated clinical phenotype or '
                                                                 'subtype'}}


class PicaModel:
    """Disorder-specific graph, independent normalized simulator, optional atlas."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {'pica_insular_body_state_proxy': ['Area Id1 (Insula) left', 'insula'],
 'pica_striatal_habit_proxy': ['striatum left', 'caudate left', 'striatum'],
 'pica_ofc_value_proxy': ['Area Fo4 (OFC) left', 'Area Fo3 (OFC) left', 'orbitofrontal'],
 'pica_prefrontal_control_proxy': ['Area 9/46d (DLPFC) left', '9/46d', 'dorsolateral prefrontal']}
        self.region_descriptions = {'pica_insular_body_state_proxy': 'Exploratory insular representative of body-state integration; '
                                  'extrapolated appetite biology rather than established pica localization.',
 'pica_striatal_habit_proxy': 'Broad striatal proxy for learned reinforcement/habit mechanisms; no '
                              'pica-specific atlas feature is assumed.',
 'pica_ofc_value_proxy': 'Orbitofrontal representative for sensory/appetitive valuation; general '
                         'reward-system extrapolation.',
 'pica_prefrontal_control_proxy': 'Prefrontal proxy for regulation of learned behavior; not evidence of a '
                                  'pica-specific cortical deficit.'}
        self.input_nodes = {'pica_nutrient_related_drive': 'Illustrative nutrient-related appetitive drive relevant to some pica '
                                'presentations; not an iron result or proof that deficiency causes pica.',
 'pica_sensory_reinforcement_load': 'Scenario reinforcing value of nonfood texture, taste or oral sensory '
                                    'stimulation; not a universal explanation for pica.',
 'pica_learned_nonfood_habit': 'Illustrative learned cue-response strength for consuming nonfood material; '
                               'not a behavioral assessment result.',
 'pica_nonfood_access': 'Scenario opportunity to encounter and consume nonfood material. Zero removes '
                        'modeled ingestion opportunity, without eliminating an urge.',
 'pica_gastrointestinal_discomfort': 'Illustrative gastrointestinal discomfort accompanying some '
                                     'presentations; direction of causation is uncertain and complications '
                                     'are not measured.',
 'pica_care_nutrition_support': 'Composite protective supervision, behavioral support and correction of '
                                'verified nutritional problems; no medical treatment effect is estimated.'}
        self.latent_nodes = {'pica_appetitive_signal_disturbance': 'Assumed nutrient/interoceptive pressure on appetite-related '
                                       'behavior. It applies only as a scenario and does not equate pica '
                                       'with iron deficiency.',
 'pica_nonfood_reinforcement_pressure': 'Modeled reinforcing value of nonfood behavior, combining sensory '
                                        'and learned pathways; no measured reward-circuit signal.',
 'pica_habit_control_burden': 'Assumed difficulty interrupting a learned nonfood-ingestion habit; not a '
                              'diagnosis of compulsivity or an inhibition test score.',
 'pica_interoceptive_discomfort_burden': 'Conceptual burden of gastrointestinal/body-state discomfort; this '
                                         'variable does not predict obstruction, infection, or poisoning.'}
        self.symptom_nodes = {'pica_nonfood_urge_burden': 'Modeled pressure to consume nonfood material; not a count of actual ingestion '
                             'or a clinical severity measure.',
 'pica_persistent_habit_burden': 'Illustrative persistence of modeled nonfood behavior; does not estimate '
                                 'duration or satisfy diagnostic criteria.',
 'pica_ingestion_opportunity_burden': 'Access-gated modeled nonfood-ingestion pressure; zero access makes '
                                      'this output zero, but is not a prediction of actual ingestion '
                                      'frequency.',
 'pica_daily_function_interference': 'Assumed interference of pica-related behavior/body discomfort with '
                                     'daily functioning; no complication probability is estimated.'}
        self.phenotype_nodes = {'pica_nutrient_appetitive_profile': 'Mean of modeled nutrient-appetitive disturbance and nonfood urge; not '
                                     'a nutritional diagnosis.',
 'pica_sensory_habit_profile': 'Mean of modeled nonfood reinforcement and habit burden; a descriptive '
                               'scenario profile.',
 'pica_ingestion_function_profile': 'Mean of modeled ingestion opportunity and functional interference; not '
                                    'a toxicological risk estimate.'}
        self.edge_table = [{'source': 'pica_care_nutrition_support',
  'target': 'pica_appetitive_signal_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2179488580',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2413830201',
                 'https://openalex.org/W4408974063',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W1980560945',
                 'https://openalex.org/W2982358884'],
  'equation': "0.40*inputs['pica_nutrient_related_drive'] + 0.20*inputs['pica_gastrointestinal_discomfort'] "
              "- 0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nutrient_related_drive',
  'target': 'pica_appetitive_signal_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2179488580',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2413830201',
                 'https://openalex.org/W4408974063',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W1980560945',
                 'https://openalex.org/W2982358884'],
  'equation': "0.40*inputs['pica_nutrient_related_drive'] + 0.20*inputs['pica_gastrointestinal_discomfort'] "
              "- 0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_gastrointestinal_discomfort',
  'target': 'pica_appetitive_signal_disturbance',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2179488580',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2413830201',
                 'https://openalex.org/W4408974063',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W1980560945',
                 'https://openalex.org/W2982358884'],
  'equation': "0.40*inputs['pica_nutrient_related_drive'] + 0.20*inputs['pica_gastrointestinal_discomfort'] "
              "- 0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_care_nutrition_support',
  'target': 'pica_nonfood_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_sensory_reinforcement_load'] + 0.25*inputs['pica_learned_nonfood_habit'] + "
              "0.20*latents['pica_appetitive_signal_disturbance'] - "
              "0.15*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_appetitive_signal_disturbance',
  'target': 'pica_nonfood_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_sensory_reinforcement_load'] + 0.25*inputs['pica_learned_nonfood_habit'] + "
              "0.20*latents['pica_appetitive_signal_disturbance'] - "
              "0.15*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_sensory_reinforcement_load',
  'target': 'pica_nonfood_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_sensory_reinforcement_load'] + 0.25*inputs['pica_learned_nonfood_habit'] + "
              "0.20*latents['pica_appetitive_signal_disturbance'] - "
              "0.15*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_learned_nonfood_habit',
  'target': 'pica_nonfood_reinforcement_pressure',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_sensory_reinforcement_load'] + 0.25*inputs['pica_learned_nonfood_habit'] + "
              "0.20*latents['pica_appetitive_signal_disturbance'] - "
              "0.15*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_care_nutrition_support',
  'target': 'pica_habit_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_learned_nonfood_habit'] + "
              "0.25*latents['pica_nonfood_reinforcement_pressure'] - "
              "0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_learned_nonfood_habit',
  'target': 'pica_habit_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_learned_nonfood_habit'] + "
              "0.25*latents['pica_nonfood_reinforcement_pressure'] - "
              "0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_reinforcement_pressure',
  'target': 'pica_habit_control_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*inputs['pica_learned_nonfood_habit'] + "
              "0.25*latents['pica_nonfood_reinforcement_pressure'] - "
              "0.20*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_care_nutrition_support',
  'target': 'pica_interoceptive_discomfort_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2735534922',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W4307892774',
                 'https://openalex.org/W1532786066'],
  'equation': "0.40*inputs['pica_gastrointestinal_discomfort'] + "
              "0.25*latents['pica_appetitive_signal_disturbance'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_gastrointestinal_discomfort',
  'target': 'pica_interoceptive_discomfort_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2735534922',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W4307892774',
                 'https://openalex.org/W1532786066'],
  'equation': "0.40*inputs['pica_gastrointestinal_discomfort'] + "
              "0.25*latents['pica_appetitive_signal_disturbance'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_appetitive_signal_disturbance',
  'target': 'pica_interoceptive_discomfort_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Pica clinical/nutrient association context; latent causal process and numerical '
                     'magnitude are hypotheses',
  'source_ids': ['https://openalex.org/W2735534922',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W4307892774',
                 'https://openalex.org/W1532786066'],
  'equation': "0.40*inputs['pica_gastrointestinal_discomfort'] + "
              "0.25*latents['pica_appetitive_signal_disturbance'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_interoceptive_discomfort_burden',
  'target': 'pica_insular_body_state_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2735534922',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W4307892774',
                 'https://openalex.org/W1532786066'],
  'equation': "0.40*latents['pica_interoceptive_discomfort_burden'] + "
              "0.25*latents['pica_appetitive_signal_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_appetitive_signal_disturbance',
  'target': 'pica_insular_body_state_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2735534922',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W4307892774',
                 'https://openalex.org/W1532786066'],
  'equation': "0.40*latents['pica_interoceptive_discomfort_burden'] + "
              "0.25*latents['pica_appetitive_signal_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_habit_control_burden',
  'target': 'pica_striatal_habit_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*latents['pica_habit_control_burden'] + "
              "0.25*latents['pica_nonfood_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_reinforcement_pressure',
  'target': 'pica_striatal_habit_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*latents['pica_habit_control_burden'] + "
              "0.25*latents['pica_nonfood_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_reinforcement_pressure',
  'target': 'pica_ofc_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4399592032',
                 'https://openalex.org/W27156338',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2485456547',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515'],
  'equation': "0.40*latents['pica_nonfood_reinforcement_pressure'] + "
              "0.25*latents['pica_appetitive_signal_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_appetitive_signal_disturbance',
  'target': 'pica_ofc_value_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W4399592032',
                 'https://openalex.org/W27156338',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2485456547',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515'],
  'equation': "0.40*latents['pica_nonfood_reinforcement_pressure'] + "
              "0.25*latents['pica_appetitive_signal_disturbance']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_habit_control_burden',
  'target': 'pica_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*latents['pica_habit_control_burden'] + "
              "0.25*latents['pica_interoceptive_discomfort_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_interoceptive_discomfort_burden',
  'target': 'pica_prefrontal_control_proxy',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Regional/network proxy extrapolated from qualitative systems-level biology; no '
                     'measured disease coefficient',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*latents['pica_habit_control_burden'] + "
              "0.25*latents['pica_interoceptive_discomfort_burden']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_reinforcement_pressure',
  'target': 'pica_nonfood_urge_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_ofc_value_proxy'] + "
              "0.25*regional_state['pica_insular_body_state_proxy'] + "
              "0.20*latents['pica_nonfood_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_ofc_value_proxy',
  'target': 'pica_nonfood_urge_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_ofc_value_proxy'] + "
              "0.25*regional_state['pica_insular_body_state_proxy'] + "
              "0.20*latents['pica_nonfood_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_insular_body_state_proxy',
  'target': 'pica_nonfood_urge_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_ofc_value_proxy'] + "
              "0.25*regional_state['pica_insular_body_state_proxy'] + "
              "0.20*latents['pica_nonfood_reinforcement_pressure']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_learned_nonfood_habit',
  'target': 'pica_persistent_habit_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_striatal_habit_proxy'] + "
              "0.25*regional_state['pica_prefrontal_control_proxy'] + "
              "0.20*inputs['pica_learned_nonfood_habit']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_striatal_habit_proxy',
  'target': 'pica_persistent_habit_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_striatal_habit_proxy'] + "
              "0.25*regional_state['pica_prefrontal_control_proxy'] + "
              "0.20*inputs['pica_learned_nonfood_habit']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_prefrontal_control_proxy',
  'target': 'pica_persistent_habit_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "0.40*regional_state['pica_striatal_habit_proxy'] + "
              "0.25*regional_state['pica_prefrontal_control_proxy'] + "
              "0.20*inputs['pica_learned_nonfood_habit']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_access',
  'target': 'pica_ingestion_opportunity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4230064089',
                 'https://openalex.org/W2735534922',
                 'https://openalex.org/W1532786066'],
  'equation': "inputs['pica_nonfood_access']*(0.40*symptoms['pica_nonfood_urge_burden'] + "
              "0.25*symptoms['pica_persistent_habit_burden'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_urge_burden',
  'target': 'pica_ingestion_opportunity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4230064089',
                 'https://openalex.org/W2735534922',
                 'https://openalex.org/W1532786066'],
  'equation': "inputs['pica_nonfood_access']*(0.40*symptoms['pica_nonfood_urge_burden'] + "
              "0.25*symptoms['pica_persistent_habit_burden'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_persistent_habit_burden',
  'target': 'pica_ingestion_opportunity_burden',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W4230064089',
                 'https://openalex.org/W2735534922',
                 'https://openalex.org/W1532786066'],
  'equation': "inputs['pica_nonfood_access']*(0.40*symptoms['pica_nonfood_urge_burden'] + "
              "0.25*symptoms['pica_persistent_habit_burden'])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_care_nutrition_support',
  'target': 'pica_daily_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2116384658',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W4401175531',
                 'https://openalex.org/W2990445027'],
  'equation': "0.40*symptoms['pica_persistent_habit_burden'] + "
              "0.25*symptoms['pica_ingestion_opportunity_burden'] + "
              "0.20*latents['pica_interoceptive_discomfort_burden'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_interoceptive_discomfort_burden',
  'target': 'pica_daily_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2116384658',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W4401175531',
                 'https://openalex.org/W2990445027'],
  'equation': "0.40*symptoms['pica_persistent_habit_burden'] + "
              "0.25*symptoms['pica_ingestion_opportunity_burden'] + "
              "0.20*latents['pica_interoceptive_discomfort_burden'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_persistent_habit_burden',
  'target': 'pica_daily_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2116384658',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W4401175531',
                 'https://openalex.org/W2990445027'],
  'equation': "0.40*symptoms['pica_persistent_habit_burden'] + "
              "0.25*symptoms['pica_ingestion_opportunity_burden'] + "
              "0.20*latents['pica_interoceptive_discomfort_burden'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_ingestion_opportunity_burden',
  'target': 'pica_daily_function_interference',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Disorder-related clinical/behavioral construct supported by cited descriptions; '
                     'equation and magnitude assumed',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2116384658',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W4401175531',
                 'https://openalex.org/W2990445027'],
  'equation': "0.40*symptoms['pica_persistent_habit_burden'] + "
              "0.25*symptoms['pica_ingestion_opportunity_burden'] + "
              "0.20*latents['pica_interoceptive_discomfort_burden'] - "
              "0.10*inputs['pica_care_nutrition_support']",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_appetitive_signal_disturbance',
  'target': 'pica_nutrient_appetitive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2179488580',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2413830201',
                 'https://openalex.org/W4408974063',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W1980560945',
                 'https://openalex.org/W2982358884'],
  'equation': "self._mean([latents['pica_appetitive_signal_disturbance'],symptoms['pica_nonfood_urge_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_urge_burden',
  'target': 'pica_nutrient_appetitive_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2179488580',
                 'https://openalex.org/W2122261100',
                 'https://openalex.org/W2413830201',
                 'https://openalex.org/W4408974063',
                 'https://openalex.org/W3003911582',
                 'https://openalex.org/W1980560945',
                 'https://openalex.org/W2982358884'],
  'equation': "self._mean([latents['pica_appetitive_signal_disturbance'],symptoms['pica_nonfood_urge_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_nonfood_reinforcement_pressure',
  'target': 'pica_sensory_habit_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "self._mean([latents['pica_nonfood_reinforcement_pressure'],symptoms['pica_persistent_habit_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_persistent_habit_burden',
  'target': 'pica_sensory_habit_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W2793026542',
                 'https://openalex.org/W4399592032',
                 'https://openalex.org/W4230064089',
                 'https://openalex.org/W2119814722',
                 'https://openalex.org/W2416899874',
                 'https://openalex.org/W2728735515',
                 'https://openalex.org/W2898566145'],
  'equation': "self._mean([latents['pica_nonfood_reinforcement_pressure'],symptoms['pica_persistent_habit_burden']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_ingestion_opportunity_burden',
  'target': 'pica_ingestion_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4230064089',
                 'https://openalex.org/W2735534922',
                 'https://openalex.org/W1532786066'],
  'equation': "self._mean([symptoms['pica_ingestion_opportunity_burden'],symptoms['pica_daily_function_interference']])",
  'coefficient_status': 'Assumed; not a fitted effect size'},
 {'source': 'pica_daily_function_interference',
  'target': 'pica_ingestion_function_profile',
  'relation': 'Assumed equation contribution; direction and interpretation described in source-linked '
              'worksheet',
  'evidence_status': 'Authored descriptive arithmetic composite; not a validated clinical phenotype or '
                     'subtype',
  'source_ids': ['https://openalex.org/W4230064089',
                 'https://openalex.org/W2735534922',
                 'https://openalex.org/W1532786066'],
  'equation': "self._mean([symptoms['pica_ingestion_opportunity_burden'],symptoms['pica_daily_function_interference']])",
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
        pica_nutrient_related_drive: float = 0.5,
        pica_sensory_reinforcement_load: float = 0.5,
        pica_learned_nonfood_habit: float = 0.5,
        pica_nonfood_access: float = 0.5,
        pica_gastrointestinal_discomfort: float = 0.25,
        pica_care_nutrition_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Pica scenario, not empirically fitted.

        Five named 0..1 Series follow an acyclic biological interpretation.
        Inputs are clipped, protective controls subtract, and every numerical
        coefficient is assumed. Disease-specific and extrapolated evidence
        constrain interpretation, never establish effect sizes or causation.
        """
        inputs = pd.Series({
            'pica_nutrient_related_drive': self._clip01(pica_nutrient_related_drive),
            'pica_sensory_reinforcement_load': self._clip01(pica_sensory_reinforcement_load),
            'pica_learned_nonfood_habit': self._clip01(pica_learned_nonfood_habit),
            'pica_nonfood_access': self._clip01(pica_nonfood_access),
            'pica_gastrointestinal_discomfort': self._clip01(pica_gastrointestinal_discomfort),
            'pica_care_nutrition_support': self._clip01(pica_care_nutrition_support),
        }, dtype=float, name="inputs")
        latents = pd.Series(dtype=float, name='latents')
        latents['pica_appetitive_signal_disturbance'] = self._clip01(0.40*inputs['pica_nutrient_related_drive'] + 0.20*inputs['pica_gastrointestinal_discomfort'] - 0.20*inputs['pica_care_nutrition_support'])
        latents['pica_nonfood_reinforcement_pressure'] = self._clip01(0.40*inputs['pica_sensory_reinforcement_load'] + 0.25*inputs['pica_learned_nonfood_habit'] + 0.20*latents['pica_appetitive_signal_disturbance'] - 0.15*inputs['pica_care_nutrition_support'])
        latents['pica_habit_control_burden'] = self._clip01(0.40*inputs['pica_learned_nonfood_habit'] + 0.25*latents['pica_nonfood_reinforcement_pressure'] - 0.20*inputs['pica_care_nutrition_support'])
        latents['pica_interoceptive_discomfort_burden'] = self._clip01(0.40*inputs['pica_gastrointestinal_discomfort'] + 0.25*latents['pica_appetitive_signal_disturbance'] - 0.10*inputs['pica_care_nutrition_support'])
        regional_state = pd.Series(dtype=float, name='regional_state')
        regional_state['pica_insular_body_state_proxy'] = self._clip01(0.40*latents['pica_interoceptive_discomfort_burden'] + 0.25*latents['pica_appetitive_signal_disturbance'])
        regional_state['pica_striatal_habit_proxy'] = self._clip01(0.40*latents['pica_habit_control_burden'] + 0.25*latents['pica_nonfood_reinforcement_pressure'])
        regional_state['pica_ofc_value_proxy'] = self._clip01(0.40*latents['pica_nonfood_reinforcement_pressure'] + 0.25*latents['pica_appetitive_signal_disturbance'])
        regional_state['pica_prefrontal_control_proxy'] = self._clip01(0.40*latents['pica_habit_control_burden'] + 0.25*latents['pica_interoceptive_discomfort_burden'])
        symptoms = pd.Series(dtype=float, name='symptoms')
        symptoms['pica_nonfood_urge_burden'] = self._clip01(0.40*regional_state['pica_ofc_value_proxy'] + 0.25*regional_state['pica_insular_body_state_proxy'] + 0.20*latents['pica_nonfood_reinforcement_pressure'])
        symptoms['pica_persistent_habit_burden'] = self._clip01(0.40*regional_state['pica_striatal_habit_proxy'] + 0.25*regional_state['pica_prefrontal_control_proxy'] + 0.20*inputs['pica_learned_nonfood_habit'])
        symptoms['pica_ingestion_opportunity_burden'] = self._clip01(inputs['pica_nonfood_access']*(0.40*symptoms['pica_nonfood_urge_burden'] + 0.25*symptoms['pica_persistent_habit_burden']))
        symptoms['pica_daily_function_interference'] = self._clip01(0.40*symptoms['pica_persistent_habit_burden'] + 0.25*symptoms['pica_ingestion_opportunity_burden'] + 0.20*latents['pica_interoceptive_discomfort_burden'] - 0.10*inputs['pica_care_nutrition_support'])
        phenotypes = pd.Series(dtype=float, name='phenotypes')
        phenotypes['pica_nutrient_appetitive_profile'] = self._clip01(self._mean([latents['pica_appetitive_signal_disturbance'],symptoms['pica_nonfood_urge_burden']]))
        phenotypes['pica_sensory_habit_profile'] = self._clip01(self._mean([latents['pica_nonfood_reinforcement_pressure'],symptoms['pica_persistent_habit_burden']]))
        phenotypes['pica_ingestion_function_profile'] = self._clip01(self._mean([symptoms['pica_ingestion_opportunity_burden'],symptoms['pica_daily_function_interference']]))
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
    model = PicaModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA['calibration_status'])
    print(bundle['atlas_status'])
    print('NODES', bundle['nodes'].to_string(index=False), sep='\n')
    print('EDGES', bundle['edges'].to_string(index=False), sep='\n')
    for section, values in model.simulate().items():
        print(section.upper(), values.to_string(), sep='\n')
