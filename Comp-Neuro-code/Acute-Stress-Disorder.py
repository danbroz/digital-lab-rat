# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Chapter 52 Acute Stress Disorder: a transparent siibra research scaffold.

The chapter provides qualitative directions, often extrapolated from chronic
PTSD. This script supplies inspectable arithmetic assumptions; no coefficients
are fitted to patient data. Atlas features describe reference tissue/cohorts and
never calibrate the simulator. Scores are dimensionless disturbance indices,
not cortisol concentrations, disease probabilities, diagnostic criteria, or
clinical severity measurements. Gene candidates do not establish ASD causality.

Extraction worksheet:
* Drivers: acute trauma; composite biological/prior-trauma vulnerability; support.
* Biology: HPA feedback, catecholamines, monoamines, inhibitory/excitatory balance,
  stress sensitization, inflammatory signaling, and fear-memory processing.
* Circuit: amygdala, hippocampus, medial PFC/ACC; insula and TPJ are exploratory
  chapter-mentioned dissociation proxies, not established ASD-specific parcels.
* Expression: intrusion, avoidance, dissociation, negative mood, alarm, sleep,
  and impaired cognitive control. Developmental/drug-specific responses are not
  distinguishable with the preserved three inputs and remain qualitative scope.

Run ``python Acute-Stress-Disorder.py`` for the offline numerical demonstration;
add ``--atlas`` for optional siibra evidence retrieval (may need downloads).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import pandas as pd


# Chapter-named genes/pathways: NR3C1, CRHR1, SLC6A4, BDNF, IL1B/IL6/TNF.
# FKBP5/COMT/MAOA/DRD2/HTR2A/GABRA1/GRIN2B are exploratory pathway candidates.
# Regional gene expression is reference evidence, not an ASD patient biomarker.
DEFAULT_GENE_PANEL = [
    "NR3C1", "CRHR1", "FKBP5", "SLC6A4", "BDNF", "COMT", "MAOA",
    "DRD2", "HTR2A", "GABRA1", "GRIN2B", "IL1B", "IL6", "TNF",
]
MODEL_METADATA = {
    "version": "2.0.0",
    "chapter_number": 52,
    "chapter_file": "052_acute_stress_disorder.md",
    "chapter_path": "chapters/052_acute_stress_disorder.md",
    "calibration_status": "Chapter-derived, example-tuned; not empirically fitted",
    "coefficient_basis": "Transparent assumed weights in the supplied SIIBRA skill ranges; compared with local PTSD and GAD examples",
    "reference_models": ["PosttraumaticStressDisorderModel.py", "generalized_anxiety_disorder_siibra_model.py"],
    "evidence_scope": "Chapter qualitative claims, with PTSD/general-stress extrapolations and explicitly marked exploratory/assumed links; no patient dataset",
    "worksheet": {
        "drivers": ["acute trauma", "composite prior-trauma/genetic/developmental vulnerability", "psychosocial support"],
        "biology": ["HPA feedback", "catecholamines", "monoamines", "GABA/glutamate balance", "epigenetic sensitization", "inflammation", "fear-memory plasticity"],
        "regions": ["amygdala", "hippocampus", "medial PFC proxy", "ACC representative", "exploratory insula/TPJ proxies"],
        "symptoms": ["intrusion", "avoidance", "dissociation", "negative mood", "hyperarousal", "sleep", "cognitive control"],
        "protection": "Composite psychosocial support subtracts along assumed restoration paths; no drug-response fitting",
    },
    "coefficient_rationale": "Major 0.35-0.40, moderate 0.20-0.25, weak 0.10, protective -0.10 to -0.20. Ranges follow skill; sign/order follow chapter and local PTSD/GAD. Interaction exposure*vulnerability and every magnitude remain assumptions.",
    "input_scale": "0..1 scenario settings, no mapping from clinical questionnaires or biomarkers",
    "output_scale": "0..1 dimensionless disturbance indices, rounded to four decimal places",
    "atlas_role": "Optional healthy/reference multimodal context; never used as disease coefficient estimates",
    "limitations": [
        "No measured training dataset, fitted coefficients, clinical thresholds, or diagnostic prediction",
        "Several chapter mechanisms extrapolate from chronic PTSD or general stress research",
        "Composite vulnerability and support cannot distinguish age, past trauma, genotype, or drug effects",
        "Insula/TPJ dissociation paths and all numerical coefficients are explicit modeling assumptions",
        "Static one-pass graph cannot estimate symptom duration, recovery time, or transition to PTSD",
    ],
    "sources": [
        "Local Chapter 52: Neurobiological Systems; Genetic and Molecular Basis; Brain Structure and Function; Treatment Mechanisms; Future Directions",
        "create-comp-neuro-code-SKILL.md",
        "https://siibra-python.readthedocs.io/en/latest/autoapi/siibra/core/atlas/index.html",
        "https://siibra-python.readthedocs.io/en/latest/examples/03_data_features/009_compound_features.html",
        "https://siibra-python.readthedocs.io/en/latest/examples/03_data_features/004_gene_expressions.html",
    ],
}


class AcuteStressDisorderModel:
    """Chapter-derived knowledge graph, optional atlas evidence, and simulator.

    Atlas loading is opt-in so ``simulate`` and ``build`` remain usable offline.
    Missing regions/features are represented by empty evidence tables. Optional
    atlas evidence does not alter numerical outputs or infer ASD tissue changes.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
        enable_atlas: bool = False,
    ) -> None:
        self.atlas_spec, self.parcellation_spec, self.space_spec = atlas_spec, parcellation_spec, space_spec
        self.assignment_space, self.connectivity_cohort = "mni152", connectivity_cohort
        self.atlas = self.parcellation = self.space = self._siibra = None
        self.atlas_status = "Atlas evidence not requested (offline numerical mode)"
        self.connectivity_source = "No connectivity evidence loaded"
        self.region_candidates = {
            "amygdala": ["LB (Amygdala) left", "CM (Amygdala) left", "SF (Amygdala) left", "amygdala"],
            "hippocampus": ["CA1 (Hippocampus) left", "DG (Hippocampus) left", "hippocampus"],
            "medial_pfc_proxy": ["Area p32 (pACC) left", "Area s32 (sACC) left", "p32", "s32"],
            "acc": ["Area 33 (ACC) left", "Area p24ab (pACC) left", "33 (ACC)"],
            "insula_proxy": ["Area Id1 (Insula) left", "Area Ig1 (Insula) left", "insula"],
            "tpj_proxy": ["Area PFm (IPL) left", "Area PGa (IPL) left", "PFm", "PGa"],
        }
        self.region_descriptions = {
            "amygdala": "Left cytoarchitectonic representative of threat processing; index means modeled threat reactivity",
            "hippocampus": "Left representative of contextual memory; index means modeled contextualization disturbance, not volume loss",
            "medial_pfc_proxy": "pACC/sACC parcel proxy for broader medial prefrontal regulation; index means impaired regulation",
            "acc": "Single cingulate parcel representative; index means control disturbance, not measured activation",
            "insula_proxy": "Exploratory insular representative of chapter Future Directions on dissociation; specificity uncertain",
            "tpj_proxy": "Inferior parietal proxy for broad temporoparietal integration; not a precise TPJ localization",
        }
        self.input_nodes = {
            "trauma_exposure": "Dimensionless acute traumatic exposure scenario; not a clinical event/severity measurement",
            "biological_vulnerability": "Composite prior-trauma, developmental, genetic and comorbidity susceptibility",
            "psychosocial_support": "Composite protective safety/support and regulatory restoration; no drug-effect prediction",
        }
        self.latent_nodes = {
            "epigenetic_stress_sensitization": "Stress-sensitivity burden; not a DNA methylation measurement",
            "hpa_axis_dysregulation": "Stress-feedback disturbance; high values do not imply high or low cortisol",
            "noradrenergic_hyperarousal": "Catecholaminergic/autonomic alarm pressure",
            "neuroimmune_activation": "Inflammatory pathway burden; not measured cytokine levels",
            "inhibitory_excitatory_imbalance": "Combined GABA/glutamate dysregulation pressure; not transmitter concentration",
            "serotonergic_regulation_disturbance": "Mood/arousal regulation disturbance",
            "dopaminergic_reward_salience_disturbance": "Reward/salience disturbance, with no direction asserted for dopamine concentration",
            "fear_memory_overconsolidation": "Pressure toward salient, insufficiently extinguished fear memories",
            "frontotemporal_integration_disturbance": "Exploratory stress-linked memory/self-context integration disturbance",
        }
        self.symptom_nodes = {
            "hyperarousal": "Alarm/hypervigilance expression index",
            "reexperiencing": "Intrusive or present-like traumatic recollection index",
            "avoidance": "Avoidance of trauma-related reminders index",
            "dissociation": "Dissociative expression index; mechanisms and coefficients remain uncertain",
            "negative_mood": "Numbing/negative-affect expression index",
            "cognitive_control_impairment": "Concentration/regulatory impairment index; larger means more disturbance",
            "sleep_disruption": "Arousal/memory-linked sleep disturbance index",
            "severe_stress_salience_disturbance": "Nonspecific altered-salience expression; not a psychosis probability or diagnosis",
        }
        self.phenotype_nodes = {
            "autonomic_alarm_profile": "Mean of hyperarousal and sleep disturbance indices",
            "trauma_memory_profile": "Mean of reexperiencing and avoidance indices",
            "dissociative_context_profile": "Mean of dissociation and cognitive impairment indices",
            "affective_disturbance_profile": "Mean of negative mood and nonspecific salience disturbance indices",
            "overall_acute_stress_burden": "Mean of five core modeled symptom indices; no validated clinical scale",
        }
        # Directions are chapter-grounded; every weight and the exposure gate are
        # modeling assumptions. 'extrapolated' flags PTSD/general stress claims;
        # exploratory circuit proposals do not establish acute ASD causality.
        pathways = [
            ("trauma_exposure", "epigenetic_stress_sensitization", "embeds stress responsivity", "extrapolated"),
            ("biological_vulnerability", "epigenetic_stress_sensitization", "modifies exposure-linked sensitization", "extrapolated"),
            ("trauma_exposure", "hpa_axis_dysregulation", "activates stress-feedback systems", "chapter-supported"),
            ("epigenetic_stress_sensitization", "hpa_axis_dysregulation", "modulates glucocorticoid feedback", "extrapolated"),
            ("trauma_exposure", "noradrenergic_hyperarousal", "activates catecholaminergic alarm", "chapter-supported"),
            ("hpa_axis_dysregulation", "noradrenergic_hyperarousal", "couples endocrine and autonomic stress", "modeling assumption"),
            ("trauma_exposure", "neuroimmune_activation", "recruits inflammatory signaling", "extrapolated"),
            ("hpa_axis_dysregulation", "neuroimmune_activation", "modulates immune signaling", "extrapolated"),
            ("epigenetic_stress_sensitization", "neuroimmune_activation", "links stress embedding and immune burden", "modeling assumption"),
            ("hpa_axis_dysregulation", "inhibitory_excitatory_imbalance", "couples cortisol and excitatory plasticity", "extrapolated"),
            ("noradrenergic_hyperarousal", "inhibitory_excitatory_imbalance", "couples alarm and neuronal excitability", "modeling assumption"),
            ("trauma_exposure", "inhibitory_excitatory_imbalance", "perturbs GABA/glutamate balance", "extrapolated"),
            ("hpa_axis_dysregulation", "serotonergic_regulation_disturbance", "links severe stress and serotonergic regulation", "extrapolated"),
            ("trauma_exposure", "serotonergic_regulation_disturbance", "perturbs serotonergic regulation", "extrapolated"),
            ("noradrenergic_hyperarousal", "dopaminergic_reward_salience_disturbance", "links stress and reward/salience shifts", "extrapolated"),
            ("hpa_axis_dysregulation", "dopaminergic_reward_salience_disturbance", "links endocrine stress and salience disturbance", "modeling assumption"),
            ("trauma_exposure", "dopaminergic_reward_salience_disturbance", "perturbs reward/salience regulation", "extrapolated"),
            ("noradrenergic_hyperarousal", "fear_memory_overconsolidation", "amplifies emotional memory consolidation", "chapter-supported"),
            ("inhibitory_excitatory_imbalance", "fear_memory_overconsolidation", "perturbs memory plasticity", "extrapolated"),
            ("hpa_axis_dysregulation", "fear_memory_overconsolidation", "perturbs consolidation/extinction", "extrapolated"),
            ("inhibitory_excitatory_imbalance", "frontotemporal_integration_disturbance", "burdens distributed integration", "modeling assumption"),
            ("hpa_axis_dysregulation", "frontotemporal_integration_disturbance", "burdens memory integration", "modeling assumption"),
            ("fear_memory_overconsolidation", "frontotemporal_integration_disturbance", "fragments autobiographical context", "modeling assumption"),
            ("fear_memory_overconsolidation", "amygdala", "amplifies threat-cue reactivity", "extrapolated"),
            ("noradrenergic_hyperarousal", "amygdala", "amplifies limbic alarm", "extrapolated"),
            ("hpa_axis_dysregulation", "amygdala", "modulates fear-circuit activity", "extrapolated"),
            ("inhibitory_excitatory_imbalance", "hippocampus", "burdens contextual memory", "extrapolated"),
            ("hpa_axis_dysregulation", "hippocampus", "impairs contextualization under stress", "extrapolated"),
            ("epigenetic_stress_sensitization", "hippocampus", "couples prior adversity and memory vulnerability", "extrapolated"),
            ("hpa_axis_dysregulation", "medial_pfc_proxy", "burdens top-down regulation", "extrapolated"),
            ("inhibitory_excitatory_imbalance", "medial_pfc_proxy", "burdens cortical regulatory signaling", "modeling assumption"),
            ("serotonergic_regulation_disturbance", "medial_pfc_proxy", "modulates emotional regulation", "extrapolated"),
            ("medial_pfc_proxy", "acc", "shares prefrontal/cingulate control burden", "modeling assumption"),
            ("noradrenergic_hyperarousal", "acc", "burdens attention/control", "modeling assumption"),
            ("neuroimmune_activation", "acc", "burdens executive function", "modeling assumption"),
            ("frontotemporal_integration_disturbance", "insula_proxy", "distributed embodiment/integration proposal", "exploratory assumption"),
            ("hippocampus", "insula_proxy", "context and interoceptive integration coupling", "exploratory assumption"),
            ("amygdala", "insula_proxy", "limbic/interoceptive integration coupling", "exploratory assumption"),
            ("frontotemporal_integration_disturbance", "tpj_proxy", "distributed self-context integration proposal", "exploratory assumption"),
            ("hippocampus", "tpj_proxy", "context integration proposal", "exploratory assumption"),
            ("medial_pfc_proxy", "tpj_proxy", "distributed integration proposal", "exploratory assumption"),
            ("noradrenergic_hyperarousal", "hyperarousal", "drives physiological alarm", "chapter-supported"),
            ("amygdala", "hyperarousal", "amplifies fear/alarm expression", "extrapolated"),
            ("acc", "hyperarousal", "weakened regulation permits alarm", "modeling assumption"),
            ("fear_memory_overconsolidation", "reexperiencing", "makes fear memories vivid/intrusive", "chapter-supported"),
            ("amygdala", "reexperiencing", "amplifies trauma-cue salience", "extrapolated"),
            ("hippocampus", "reexperiencing", "impaired context permits present-like recollection", "extrapolated"),
            ("amygdala", "avoidance", "threat-cue bias promotes avoidance", "modeling assumption"),
            ("reexperiencing", "avoidance", "reminder distress reinforces avoidance", "modeling assumption"),
            ("medial_pfc_proxy", "avoidance", "impaired fear extinction sustains avoidance", "extrapolated"),
            ("frontotemporal_integration_disturbance", "dissociation", "links disrupted integration and dissociation", "exploratory assumption"),
            ("insula_proxy", "dissociation", "embodiment integration hypothesis", "exploratory assumption"),
            ("tpj_proxy", "dissociation", "self-context integration hypothesis", "exploratory assumption"),
            ("serotonergic_regulation_disturbance", "negative_mood", "perturbs mood regulation", "extrapolated"),
            ("dopaminergic_reward_salience_disturbance", "negative_mood", "perturbs reward/pleasure", "extrapolated"),
            ("neuroimmune_activation", "negative_mood", "contributes sickness/withdrawal expression", "extrapolated"),
            ("medial_pfc_proxy", "cognitive_control_impairment", "reduces executive regulation", "extrapolated"),
            ("acc", "cognitive_control_impairment", "burdens attention/control", "extrapolated"),
            ("hippocampus", "cognitive_control_impairment", "burdens contextual memory", "extrapolated"),
            ("noradrenergic_hyperarousal", "sleep_disruption", "maintains physiological vigilance", "chapter-supported"),
            ("hyperarousal", "sleep_disruption", "sustains sleep interference", "chapter-supported"),
            ("fear_memory_overconsolidation", "sleep_disruption", "contributes nightmares/intrusions", "chapter-supported"),
            ("dopaminergic_reward_salience_disturbance", "severe_stress_salience_disturbance", "perturbs salience under severe stress", "extrapolated"),
            ("inhibitory_excitatory_imbalance", "severe_stress_salience_disturbance", "perturbs perceptual integration", "modeling assumption"),
            ("amygdala", "severe_stress_salience_disturbance", "biases threat-related interpretation", "modeling assumption"),
        ]
        self.edge_table = [
            {"source": source, "target": target, "relation": relation,
             "acute_stress_change": "increased modeled disturbance", "evidence_scope": evidence,
             "coefficient_status": "assumed; not fitted"}
            for source, target, relation, evidence in pathways
        ]
        for target in ("epigenetic_stress_sensitization", "hpa_axis_dysregulation", "noradrenergic_hyperarousal",
                       "inhibitory_excitatory_imbalance", "serotonergic_regulation_disturbance",
                       "fear_memory_overconsolidation", "hippocampus", "medial_pfc_proxy"):
            self.edge_table.append({"source": "psychosocial_support", "target": target,
                                   "relation": "composite protective/regulatory restoration assumption",
                                   "acute_stress_change": "reduced modeled disturbance",
                                   "evidence_scope": "chapter motivates protection; direct path and magnitude assumed",
                                   "coefficient_status": "assumed; not fitted"})
        for target in ("hpa_axis_dysregulation", "noradrenergic_hyperarousal", "serotonergic_regulation_disturbance"):
            self.edge_table.append({"source": "biological_vulnerability", "target": target,
                                   "relation": "exposure-gated susceptibility assumption",
                                   "acute_stress_change": "increased modeled disturbance",
                                   "evidence_scope": "GxE/prior-trauma direction; composite gate assumed",
                                   "coefficient_status": "assumed; not fitted"})
        for target, members in {
            "autonomic_alarm_profile": ["hyperarousal", "sleep_disruption"],
            "trauma_memory_profile": ["reexperiencing", "avoidance"],
            "dissociative_context_profile": ["dissociation", "cognitive_control_impairment"],
            "affective_disturbance_profile": ["negative_mood", "severe_stress_salience_disturbance"],
            "overall_acute_stress_burden": ["hyperarousal", "reexperiencing", "avoidance", "dissociation", "negative_mood"],
        }.items():
            for source in members:
                self.edge_table.append({"source": source, "target": target, "relation": "unweighted descriptive composite",
                                       "acute_stress_change": "increased composite", "evidence_scope": "modeling assumption",
                                       "coefficient_status": "assumed; not fitted"})
        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}
        self.connectivity = self.connectivity_profiles  # preserve previous atlas API alias
        self.nodes_df, self.edges_df = pd.DataFrame(), pd.DataFrame()
        self._connectivity_matrix: Optional[pd.DataFrame] = None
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

    def simulate(
        self,
        trauma_exposure: float = 0.5,
        biological_vulnerability: float = 0.5,
        psychosocial_support: float = 0.5,
    ) -> Dict[str, pd.Series]:
        """Book-derived, uncalibrated Acute Stress Disorder scenario model.

        Inputs, latents, regional_state, symptoms and phenotypes are named 0..1
        pd.Series rounded to four decimals. Larger non-input values mean more
        simulated disturbance. Every coefficient is an assumption, selected
        within the supplied skill's major/moderate/weak/protective ranges and
        structurally compared with the local PTSD and GAD examples. No patient
        data fitting or atlas-based disease calibration has been performed.

        Inputs are clipped. Exposure times vulnerability is a stated interaction
        assumption: susceptibility alone does not generate an acute-trauma
        response in this static scenario. Thus zero exposure gives zero modeled
        acute disturbance; it says nothing about other disorders or symptoms.
        Support subtracts along regulatory-restoration paths, with no drug or
        treatment efficacy estimated. HPA means feedback dysregulation, never a
        high/low cortisol reading. Insula/TPJ dissociation links are exploratory
        chapter proposals. All reference atlas features are independent of these
        equations. Composite outputs have no clinical cutoffs or probabilities.
        """
        inputs = pd.Series({
            "trauma_exposure": self._clip01(trauma_exposure),
            "biological_vulnerability": self._clip01(biological_vulnerability),
            "psychosocial_support": self._clip01(psychosocial_support),
        }, dtype=float, name="inputs")
        exposure, vulnerability, support = (inputs[key] for key in
            ("trauma_exposure", "biological_vulnerability", "psychosocial_support"))
        susceptibility = exposure * vulnerability  # explicit GxE/prior-adversity scenario gate
        # Major weights 0.35..0.40, moderate 0.20..0.25, weak 0.10;
        # protective weights -0.10..-0.20. Sums are not re-scaled to force severity.
        latents = pd.Series(dtype=float, name="latents")
        latents["epigenetic_stress_sensitization"] = self._clip01(0.40*susceptibility + 0.20*exposure - 0.10*support)
        latents["hpa_axis_dysregulation"] = self._clip01(0.40*exposure + 0.25*susceptibility + 0.20*latents["epigenetic_stress_sensitization"] - 0.15*support)
        latents["noradrenergic_hyperarousal"] = self._clip01(0.40*exposure + 0.20*latents["hpa_axis_dysregulation"] + 0.20*susceptibility - 0.15*support)
        latents["neuroimmune_activation"] = self._clip01(0.40*exposure + 0.20*latents["hpa_axis_dysregulation"] + 0.10*latents["epigenetic_stress_sensitization"])
        latents["inhibitory_excitatory_imbalance"] = self._clip01(0.40*latents["noradrenergic_hyperarousal"] + 0.25*latents["hpa_axis_dysregulation"] + 0.20*exposure - 0.10*support)
        latents["serotonergic_regulation_disturbance"] = self._clip01(0.35*latents["hpa_axis_dysregulation"] + 0.20*susceptibility + 0.20*exposure - 0.10*support)
        latents["dopaminergic_reward_salience_disturbance"] = self._clip01(0.35*latents["noradrenergic_hyperarousal"] + 0.20*latents["hpa_axis_dysregulation"] + 0.20*exposure)
        latents["fear_memory_overconsolidation"] = self._clip01(0.40*latents["noradrenergic_hyperarousal"] + 0.25*latents["inhibitory_excitatory_imbalance"] + 0.20*latents["hpa_axis_dysregulation"] - 0.15*support)
        latents["frontotemporal_integration_disturbance"] = self._clip01(0.40*latents["inhibitory_excitatory_imbalance"] + 0.25*latents["hpa_axis_dysregulation"] + 0.20*latents["fear_memory_overconsolidation"])
        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["amygdala"] = self._clip01(0.40*latents["fear_memory_overconsolidation"] + 0.25*latents["noradrenergic_hyperarousal"] + 0.20*latents["hpa_axis_dysregulation"])
        regional_state["hippocampus"] = self._clip01(0.40*latents["inhibitory_excitatory_imbalance"] + 0.25*latents["hpa_axis_dysregulation"] + 0.20*latents["epigenetic_stress_sensitization"] - 0.10*support)
        regional_state["medial_pfc_proxy"] = self._clip01(0.40*latents["hpa_axis_dysregulation"] + 0.25*latents["inhibitory_excitatory_imbalance"] + 0.20*latents["serotonergic_regulation_disturbance"] - 0.20*support)
        regional_state["acc"] = self._clip01(0.40*regional_state["medial_pfc_proxy"] + 0.25*latents["noradrenergic_hyperarousal"] + 0.20*latents["neuroimmune_activation"])
        regional_state["insula_proxy"] = self._clip01(0.40*latents["frontotemporal_integration_disturbance"] + 0.25*regional_state["hippocampus"] + 0.20*regional_state["amygdala"])
        regional_state["tpj_proxy"] = self._clip01(0.40*latents["frontotemporal_integration_disturbance"] + 0.25*regional_state["hippocampus"] + 0.20*regional_state["medial_pfc_proxy"])
        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["hyperarousal"] = self._clip01(0.40*latents["noradrenergic_hyperarousal"] + 0.25*regional_state["amygdala"] + 0.20*regional_state["acc"])
        symptoms["reexperiencing"] = self._clip01(0.40*latents["fear_memory_overconsolidation"] + 0.25*regional_state["amygdala"] + 0.20*regional_state["hippocampus"])
        symptoms["avoidance"] = self._clip01(0.40*regional_state["amygdala"] + 0.25*symptoms["reexperiencing"] + 0.20*regional_state["medial_pfc_proxy"])
        symptoms["dissociation"] = self._clip01(0.40*latents["frontotemporal_integration_disturbance"] + 0.25*regional_state["insula_proxy"] + 0.20*regional_state["tpj_proxy"])
        symptoms["negative_mood"] = self._clip01(0.40*latents["serotonergic_regulation_disturbance"] + 0.25*latents["dopaminergic_reward_salience_disturbance"] + 0.20*latents["neuroimmune_activation"])
        symptoms["cognitive_control_impairment"] = self._clip01(0.40*regional_state["medial_pfc_proxy"] + 0.25*regional_state["acc"] + 0.20*regional_state["hippocampus"])
        symptoms["sleep_disruption"] = self._clip01(0.40*latents["noradrenergic_hyperarousal"] + 0.25*symptoms["hyperarousal"] + 0.20*latents["fear_memory_overconsolidation"])
        symptoms["severe_stress_salience_disturbance"] = self._clip01(0.40*latents["dopaminergic_reward_salience_disturbance"] + 0.25*latents["inhibitory_excitatory_imbalance"] + 0.20*regional_state["amygdala"])
        phenotypes = pd.Series({
            "autonomic_alarm_profile": self._clip01(self._mean([symptoms["hyperarousal"], symptoms["sleep_disruption"]])),
            "trauma_memory_profile": self._clip01(self._mean([symptoms["reexperiencing"], symptoms["avoidance"]])),
            "dissociative_context_profile": self._clip01(self._mean([symptoms["dissociation"], symptoms["cognitive_control_impairment"]])),
            "affective_disturbance_profile": self._clip01(self._mean([symptoms["negative_mood"], symptoms["severe_stress_salience_disturbance"]])),
            "overall_acute_stress_burden": self._clip01(self._mean([symptoms[key] for key in ("hyperarousal", "reexperiencing", "avoidance", "dissociation", "negative_mood")])),
        }, dtype=float, name="phenotypes")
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
    parser.add_argument("--atlas", action="store_true", help="Request optional siibra atlas/reference features")
    args = parser.parse_args()
    model = AcuteStressDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA["calibration_status"])
    print(bundle["atlas_status"])
    print("\nNODES\n", bundle["nodes"].to_string(index=False))
    print("\nEDGES\n", bundle["edges"].to_string(index=False))
    if args.atlas:
        for modality in ("receptors", "genes", "connectivity_profiles"):
            print("\n", modality.upper())
            for key, table in bundle[modality].items():
                print(key, "no available evidence" if table.empty else table.head().to_string(index=False))
        print("\nCIRCUIT CONNECTIVITY\n", bundle["circuit_connectivity"].to_string(index=False))
    # Illustrative scenario, never an estimate of a person's measured condition.
    for section, series in model.simulate(trauma_exposure=0.75, biological_vulnerability=0.50,
                                          psychosocial_support=0.30).items():
        print(f"\n{section.upper()}\n{series.to_string()}")
    # Optional after atlas loading: model.assign_mni_point((-24.0, -4.0, -16.0))
