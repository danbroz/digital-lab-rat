# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Chapter-informed, atlas-ready research scaffold for Hoarding Disorder.

Source: book_chapters/044_hoarding_disorder.md in the companion
Biological Basis of Mental Health Disorders project. The chapter explicitly
extrapolates much of its biology from related disorders. These pathways are
hypotheses; candidate genes are exploratory, not established HD biomarkers.

Numerical tuning follows the transparent one-pass normalized structure of the
existing PTSD and OCD examples. Coefficients are modeling assumptions chosen
for chapter directionality and stable numerical behavior, not fitted estimates.
Scores are dimensionless model burdens, not clinical probabilities or scales.

Default execution is offline. Pass --atlas to request real siibra features;
missing atlas data remain empty and never determine the simulation coefficients.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib
import itertools
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

siibra: Any = None  # Imported lazily only when atlas access is explicitly enabled.

DEFAULT_GENE_PANEL = [
    "BDNF", "SLC6A4", "HTR2A", "HTR2C", "DRD2", "DRD4", "SLC6A3",
    "COMT", "GRIN2B", "SLC1A2", "SLC17A7",
]

MODEL_METADATA = {
    "version": "2.0",
    "chapter_number": 44,
    "chapter_file": "044_hoarding_disorder.md",
    "calibration_status": "Chapter-derived, example-tuned; not empirically fitted",
    "chapter": "044_hoarding_disorder.md",
    "chapter_title": "Chapter 44: Hoarding Disorder",
    "chapter_path": "chapters/044_hoarding_disorder.md",
    "coefficient_basis": "Chapter-derived pathway directions; coefficient magnitudes are modeling assumptions, checked against the PTSD/OCD example structure and synthetic scenarios, not patient data.",
    "reference_models": ["PosttraumaticStressDisorderModel.py", "obsessive_compulsive_disorder_model.py"],
    "coefficient_rationale": "Positive weights sum to 1 at each stage; largest terms represent the chapter's executive-control, attachment and reward themes. Protective support enters selected latent pathways at 0.10-0.20. Downstream burden uses these protected latents without repeatedly subtracting the same support.",
    "coefficient_evidence_status": "All numerical coefficients are assumed. Neurotransmitter, gene, region-to-symptom, and reward-acquisition pathways are chapter extrapolations/hypotheses rather than empirically estimated HD effects.",
    "evidence_scope": "The chapter describes many neurotransmitter, candidate-gene and imaging mechanisms as extrapolations from related disorders. Atlas measurements are descriptive reference evidence and are not disorder-specific coefficient estimates.",
    "output_interpretation": "All downstream scores are normalized model burdens: higher means greater modeled dysregulation. Scores are not diagnosis, probabilities, measured neurotransmitter levels or treatment predictions, and are not calibrated for comparisons between disorders.",
    "gene_panel_status": "Exploratory pathway panel, not validated HD risk variants or biomarkers.",
    "atlas_mode": "Optional; unresolved regions and unavailable features stay empty. Numerical simulation is independent of atlas access.",
}


class HoardingDisorderModel:
    """One-pass HD model with optional atlas reference profiling.

    Inputs retain the existing five-key interface. Developmental and ADHD loads
    model executive vulnerability; stressful events model a distinct emotional
    attachment/arousal route. Recovery support represents skills/exposure and
    external structure at the model level, without prescribing an intervention.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        assignment_space: str = "mni152",
        connectivity_cohort: str = "HCP",
        enable_atlas: bool = False,
    ) -> None:
        self.atlas = self.parcellation = self.space = None
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = assignment_space
        self.connectivity_cohort = connectivity_cohort
        self.atlas_status = "disabled: offline numerical mode"
        if enable_atlas:
            global siibra
            try:
                siibra = importlib.import_module("siibra")
                self.atlas = siibra.atlases.get(atlas_spec)
                self.parcellation = (
                    self.atlas.get_parcellation(parcellation_spec)
                    if hasattr(self.atlas, "get_parcellation")
                    else self.atlas.parcellations.get(parcellation_spec)
                )
                self.space = (
                    self.atlas.get_space(space_spec)
                    if hasattr(self.atlas, "get_space")
                    else self.atlas.spaces.get(space_spec)
                )
                self.atlas_status = "enabled: reference features are queried on build"
            except Exception as exc:
                self.atlas = self.parcellation = self.space = None
                self.atlas_status = f"unavailable: {type(exc).__name__}"
                warnings.warn("siibra atlas unavailable; using the complete offline scaffold.")

        # Broad systems-level claims remain explicitly labeled proxies. In
        # particular, the bed nucleus of the stria terminalis is NOT striatum.
        self.region_node_descriptions = {
            "dlpfc": "DLPFC executive-control anchor; broader frontal labels are representatives, not exact functional localizations.",
            "acc": "ACC conflict-monitoring and emotional-control anchor.",
            "amygdala": "Amygdala emotional salience and discard-related distress anchor.",
            "hippocampus": "Hippocampal associative/context learning anchor; HD role is inferential in the chapter.",
            "basal_ganglia_proxy": "Representative basal-ganglia/habit-gating parcel; not a complete CSTC loop or a ventral-striatum-specific claim.",
            "ofc_proxy": "Orbitofrontal representative for the chapter's valuation hypothesis.",
            "insula_proxy": "Insular representative for proposed emotional/interoceptive salience; chapter evidence is inferential.",
        }
        self.region_candidates = {
            "dlpfc": ["Area 9/46d left", "Area 9/46v left", "Area 46 left", "MFG1 left", "MFG2 left", "dorsolateral prefrontal cortex", "middle frontal gyrus"],
            "acc": ["Area p32 (pACC) left", "Area s32 (sACC) left", "Area 33 (ACC) left", "Area p24 left", "anterior cingulate cortex"],
            "amygdala": ["LB (Amygdala) left", "CM (Amygdala) left", "SF (Amygdala) left", "amygdala"],
            "hippocampus": ["CA1 (Hippocampus) left", "CA3 (Hippocampus) left", "DG (Hippocampus) left", "hippocampus"],
            "basal_ganglia_proxy": ["caudate left", "putamen left", "striatum", "basal ganglia"],
            "ofc_proxy": ["Area Fo4 (OFC) left", "Area Fo3 (OFC) left", "orbitofrontal", "Fo4", "Fo3"],
            "insula_proxy": ["Area Id1 (Insula) left", "Area Ig1 (Insula) left", "Area Ig2 (Insula) left", "insula"],
        }
        self.input_nodes = {
            "genetic_vulnerability": "Aggregate heritable pathway liability; no single gene or genotype measurement is inferred.",
            "stressful_life_events": "Stress/loss exposure, including the chapter's possible adversity and epigenetic stress-adaptation pathway.",
            "neurodevelopmental_liability": "Developmental vulnerability in executive and emotional learning systems.",
            "adhd_comorbidity_load": "Attention/executive vulnerability used to explore the chapter's ADHD-overlap hypothesis.",
            "recovery_support": "Protective skills practice, exposure/learning and external organization; an assumed model support index.",
        }
        self.latent_nodes = {
            "stress_sensitive_neuroplastic_vulnerability": "Hypothesized combined stress-feedback/HPA and BDNF-linked plasticity burden, including possible environmental embedding; these pathways are aggregated, not separately estimated.",
            "dopaminergic_control_dysregulation": "Hypothesized dopamine-related executive/attention burden, not a dopamine concentration.",
            "glutamatergic_association_bias": "Hypothesized glutamate-linked inflexible learning and possession associations.",
            "serotonergic_emotional_dysregulation": "Secondary anxiety/mood-related serotonergic hypothesis; not assumed to be the sole core HD mechanism.",
            "noradrenergic_arousal": "Stress-related arousal hypothesis contributing to emotional reactivity.",
            "frontostriatal_control_failure": "Distributed executive/habit-control burden.",
            "frontolimbic_disconnection": "Functional regulatory burden; not a measured structural connection loss.",
            "object_safety_identity_binding": "Inflexible learned possession/safety/identity associations.",
            "reward_acquisition_bias": "Hypothesized reward/habit bias toward acquisition, distinct from discard distress.",
        }
        self.symptom_nodes = {
            "executive_dysfunction": "Modeled planning, organization and categorization difficulties.",
            "cognitive_inflexibility": "Modeled difficulty updating learned rules and shifting decisions.",
            "attention_disorganization": "Modeled distractibility and poor sorting follow-through.",
            "distress_when_discarding": "Modeled possession-related emotional distress.",
            "indecisiveness": "Modeled keep/discard decision difficulty.",
            "compulsive_saving": "Modeled persistent saving/retention burden.",
            "excessive_acquisition": "Modeled acquisition burden; this need not occur in every person with HD.",
            "clutter_accumulation": "Modeled downstream clutter burden, not measured clutter volume.",
        }
        # Worksheet: inputs = inherited/developmental/ADHD/stress/support loads;
        # chemistry = latent; circuitry = named anchors plus explicit proxies;
        # expression = saving/discard distress/acquisition/control/clutter.
        # Relations below describe chapter-supported hypotheses. The numerical
        # one-pass implementation resolves the chapter's feedback cycle without
        # claiming time dynamics or counting edges as independent observations.
        pathways = {
            "stress_sensitive_neuroplastic_vulnerability": ("stress-sensitive plasticity hypothesis", ["genetic_vulnerability", "stressful_life_events", "neurodevelopmental_liability"]),
            "dopaminergic_control_dysregulation": ("dopamine-linked control/attention hypothesis", ["genetic_vulnerability", "adhd_comorbidity_load", "neurodevelopmental_liability", "stressful_life_events"]),
            "glutamatergic_association_bias": ("inflexible association/plasticity hypothesis", ["genetic_vulnerability", "stressful_life_events", "neurodevelopmental_liability", "dopaminergic_control_dysregulation"]),
            "serotonergic_emotional_dysregulation": ("secondary mood/anxiety-related hypothesis", ["genetic_vulnerability", "stressful_life_events", "neurodevelopmental_liability", "stress_sensitive_neuroplastic_vulnerability"]),
            "noradrenergic_arousal": ("stress/arousal hypothesis", ["stressful_life_events", "stress_sensitive_neuroplastic_vulnerability", "dopaminergic_control_dysregulation", "genetic_vulnerability"]),
            "frontostriatal_control_failure": ("executive and habit-control burden", ["dopaminergic_control_dysregulation", "glutamatergic_association_bias", "neurodevelopmental_liability", "stress_sensitive_neuroplastic_vulnerability"]),
            "frontolimbic_disconnection": ("regulatory communication burden", ["stress_sensitive_neuroplastic_vulnerability", "frontostriatal_control_failure", "glutamatergic_association_bias", "serotonergic_emotional_dysregulation"]),
            "object_safety_identity_binding": ("possession-safety/identity learning hypothesis", ["glutamatergic_association_bias", "stress_sensitive_neuroplastic_vulnerability", "frontolimbic_disconnection", "genetic_vulnerability"]),
            "reward_acquisition_bias": ("reward/habit-driven acquisition hypothesis", ["dopaminergic_control_dysregulation", "glutamatergic_association_bias", "object_safety_identity_binding", "neurodevelopmental_liability"]),
            "dlpfc": ("executive-control dysregulation", ["frontostriatal_control_failure", "dopaminergic_control_dysregulation", "stress_sensitive_neuroplastic_vulnerability"]),
            "acc": ("conflict/regulation dysregulation", ["frontolimbic_disconnection", "frontostriatal_control_failure", "stress_sensitive_neuroplastic_vulnerability"]),
            "amygdala": ("emotional reactivity burden", ["frontolimbic_disconnection", "noradrenergic_arousal", "object_safety_identity_binding"]),
            "hippocampus": ("context/association burden", ["object_safety_identity_binding", "glutamatergic_association_bias", "stress_sensitive_neuroplastic_vulnerability"]),
            "basal_ganglia_proxy": ("habit-gating dysregulation", ["dopaminergic_control_dysregulation", "frontostriatal_control_failure", "reward_acquisition_bias"]),
            "ofc_proxy": ("valuation dysregulation hypothesis", ["reward_acquisition_bias", "object_safety_identity_binding", "glutamatergic_association_bias"]),
            "insula_proxy": ("emotional/interoceptive salience hypothesis", ["object_safety_identity_binding", "noradrenergic_arousal", "frontolimbic_disconnection"]),
            "executive_dysfunction": ("planning/organization difficulty", ["frontostriatal_control_failure", "dlpfc", "acc", "adhd_comorbidity_load"]),
            "cognitive_inflexibility": ("inflexible decisions", ["frontostriatal_control_failure", "glutamatergic_association_bias", "dlpfc", "stress_sensitive_neuroplastic_vulnerability"]),
            "attention_disorganization": ("sorting/attention difficulty", ["dopaminergic_control_dysregulation", "executive_dysfunction", "basal_ganglia_proxy", "adhd_comorbidity_load"]),
            "distress_when_discarding": ("possession-related emotional distress", ["object_safety_identity_binding", "amygdala", "insula_proxy", "acc"]),
            "indecisiveness": ("keep/discard decision burden", ["executive_dysfunction", "cognitive_inflexibility", "distress_when_discarding", "dlpfc"]),
            "compulsive_saving": ("persistent retention burden", ["distress_when_discarding", "object_safety_identity_binding", "attention_disorganization", "basal_ganglia_proxy"]),
            "excessive_acquisition": ("acquisition pressure", ["reward_acquisition_bias", "ofc_proxy", "basal_ganglia_proxy", "frontostriatal_control_failure"]),
            "clutter_accumulation": ("downstream clutter burden", ["compulsive_saving", "indecisiveness", "executive_dysfunction", "excessive_acquisition"]),
        }
        self.edge_table = [
            {"source": source, "target": target, "relation": relation,
             "hd_change": "increased modeled burden", "evidence": "chapter-informed hypothesis", "coefficient_status": "assumed; not empirically estimated"}
            for target, (relation, sources) in pathways.items() for source in sources
        ]
        for target in ["stress_sensitive_neuroplastic_vulnerability", "dopaminergic_control_dysregulation", "glutamatergic_association_bias", "serotonergic_emotional_dysregulation", "noradrenergic_arousal", "frontostriatal_control_failure", "object_safety_identity_binding"]:
            self.edge_table.append({"source": "recovery_support", "target": target,
                                    "relation": "assumed support/learning buffer", "hd_change": "decreased modeled burden",
                                    "evidence": "chapter treatment concepts; magnitude assumed", "coefficient_status": "assumed; not empirically estimated"})
        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}
        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame(self.edge_table)
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None
        self._connectivity_feature = None
        self.connectivity_status = "not queried"

    @staticmethod
    def _clip01(x: float) -> float:
        value = float(x)
        if not -float("inf") < value < float("inf"):
            raise ValueError("Model inputs and scores must be finite numbers.")
        return round(max(0.0, min(1.0, value)), 4)

    @staticmethod
    def _name_of(obj: Any) -> str:
        return str(getattr(obj, "name", obj))

    @staticmethod
    def _name_key(obj: Any) -> str:
        return " ".join(str(getattr(obj, "name", obj)).lower().replace("-", " ").split())

    def _quiet(self):
        return getattr(siibra, "QUIET", nullcontext()) if siibra is not None else nullcontext()

    def _modality_candidates(self, kind: str) -> List[Any]:
        names = {"receptor": ("molecular", "ReceptorDensityFingerprint", "receptor density fingerprint"),
                 "gene": ("molecular", "GeneExpressions", "gene expressions"),
                 "connectivity": ("connectivity", "StreamlineCounts", "StreamlineCounts")}
        namespace, typename, fallback = names[kind]
        candidates: List[Any] = []
        try:
            candidates.append(getattr(getattr(siibra.features, namespace), typename))
        except (AttributeError, TypeError):
            pass
        return candidates + [fallback]

    def _safe_features_any(self, concept: Any, modalities: Sequence[Any], **kwargs: Any) -> List[Any]:
        if siibra is None or concept is None:
            return []
        for modality in modalities:
            try:
                with self._quiet():
                    features = list(siibra.features.get(concept, modality, **kwargs))
                if features:
                    return features
            except Exception:
                continue
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        if self.parcellation is None:
            return []
        try:
            matches = self.atlas.find_regions(query, all_versions=False, filter_children=False, find_topmost=False)
        except Exception:
            try:
                matches = self.parcellation.find(query)
            except Exception:
                return []
        chosen_id = getattr(self.parcellation, "id", getattr(self.parcellation, "identifier", None))
        output = []
        for region in matches:
            parcellation = getattr(region, "parcellation", None)
            region_id = getattr(parcellation, "id", getattr(parcellation, "identifier", None))
            if (chosen_id is not None and region_id == chosen_id) or (parcellation is self.parcellation):
                output.append(region)
        return output

    def _region_rank(self, region: Any) -> Tuple[int, int, int, str]:
        name = self._name_key(region)
        generic = name in {"amygdala", "hippocampus", "striatum", "basal ganglia", "insula", "cingulate", "anterior cingulate cortex", "middle frontal gyrus", "dorsolateral prefrontal cortex"}
        return (0 if "left" in name.split() else 1, 1 if generic else 0,
                0 if "area " in name or "(" in name else 1, name)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if self.parcellation is None:
            return None
        for candidate in candidates:
            matches = self._julich_matches(candidate)
            if matches:
                return sorted(matches, key=self._region_rank)[0]
            try:
                return self.parcellation.get_region(candidate)
            except Exception:
                pass
            try:
                return self.atlas.get_region(candidate, parcellation=self.parcellation)
            except Exception:
                pass
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows, seen = [], set()
        for region in sorted(self._julich_matches(keyword), key=self._region_rank):
            identity = getattr(region, "id", getattr(region, "identifier", self._name_of(region)))
            if str(identity) in seen:
                continue
            seen.add(str(identity))
            rows.append({"name": self._name_of(region), "identifier": identity,
                         "parcellation": self._name_of(getattr(region, "parcellation", ""))})
        return pd.DataFrame(rows, columns=["name", "identifier", "parcellation"]).head(max(0, limit))

    def _spatial_props_list(self, region: Any) -> List[Any]:
        if self.space is None:
            return []
        try:
            props = region.spatial_props(space=self.space)
        except Exception:
            return []
        if props is None:
            return []
        if isinstance(props, dict):
            return [props] if "volume" in props else list(props.values())
        if isinstance(props, (list, tuple)):
            return list(props)
        return list(props.components) if hasattr(props, "components") else [props]

    def _main_component(self, region: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        valid = []
        for component in self._spatial_props_list(region):
            try:
                volume = component.get("volume") if isinstance(component, dict) else getattr(component, "volume", None)
                volume = float(volume) if volume is not None else None
                if volume is not None and (not 0.0 <= volume < float("inf")):
                    volume = None
                valid.append((volume or 0.0, component, volume))
            except (TypeError, ValueError):
                continue
        if not valid:
            return None, None
        _, main, volume = max(valid, key=lambda row: row[0])
        centroid = main.get("centroid") if isinstance(main, dict) else getattr(main, "centroid", None)
        coordinates = getattr(centroid, "coordinate", centroid)
        try:
            xyz = tuple(float(value) for value in coordinates)
            xyz = xyz if len(xyz) == 3 and all(-float("inf") < value < float("inf") for value in xyz) else None
        except (TypeError, ValueError):
            xyz = None
        return xyz, volume

    def _region_volume(self, region: Any):
        if region is None or self.space is None:
            return None
        for options in ({"space": self.space, "maptype": "labelled"}, {"space": self.space}):
            try:
                return region.get_regional_mask(**options)
            except Exception:
                continue
        return None

    def _feature_df(self, feature: Any) -> pd.DataFrame:
        try:
            data = feature.data
            if isinstance(data, pd.DataFrame):
                return data.copy()
            regions = getattr(feature, "regions", None)
            if data is not None and regions is not None:
                return pd.DataFrame(data, index=regions, columns=regions)
        except Exception:
            pass
        return pd.DataFrame()

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        features = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not features:
            features = self._safe_features_any(self._region_volume(region), self._modality_candidates("receptor"))
        tables = [self._feature_df(feature) for feature in features]
        reset_tables = []
        for table in tables:
            if table.empty:
                continue
            try:
                reset_tables.append(table.reset_index())
            except (ValueError, TypeError):
                reset_tables.append(table.reset_index(drop=True))
        tables = reset_tables
        if not tables:
            return pd.DataFrame()
        table = pd.concat(tables, ignore_index=True)
        return table.rename(columns={"index": "receptor"}) if "receptor" not in table else table

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        tables = []
        # The official example accepts gene-symbol lists. Some versions also
        # accept metadata dictionaries; retain real probes, never fake means.
        for symbol in genes:
            features = self._safe_features_any(region, self._modality_candidates("gene"), gene=[symbol])
            if not features:
                features = self._safe_features_any(region, self._modality_candidates("gene"), gene={"symbol": symbol})
            for feature in features:
                table = self._feature_df(feature)
                if not table.empty:
                    table = table.copy()
                    table["query_gene"] = symbol
                    tables.append(table)
        if not tables:
            return pd.DataFrame()
        table = pd.concat(tables, ignore_index=True)
        columns = {str(column).lower(): column for column in table.columns}
        level = columns.get("level")
        zscore = columns.get("zscore")
        if level is None:
            return table
        table[level] = pd.to_numeric(table[level], errors="coerce")
        aggregation = {"level_mean": (level, "mean"), "level_std": (level, "std"), "probe_count": (level, "count")}
        if zscore is not None:
            table[zscore] = pd.to_numeric(table[zscore], errors="coerce")
            aggregation.update(zscore_mean=(zscore, "mean"), zscore_std=(zscore, "std"))
        return table.groupby("query_gene").agg(**aggregation).reset_index().rename(columns={"query_gene": "gene"})

    def _get_connectivity_feature(self) -> Any:
        if self._connectivity_feature is not None:
            return self._connectivity_feature
        features = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        for feature in features:
            if str(getattr(feature, "cohort", "")).casefold() == self.connectivity_cohort.casefold():
                self._connectivity_feature = feature
                self.connectivity_status = "matched requested cohort; reference connectivity only"
                return feature
        self.connectivity_status = "requested cohort unavailable; no substitute cohort used"
        return None

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        feature = self._get_connectivity_feature()
        if feature is None:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix
        # Compound .data is a real group aggregate when the API exposes it.
        table = self._feature_df(feature)
        if table.empty:
            element = None
            try:
                indices = list(feature.indices)
                if indices:
                    element = feature.get_element(indices[0])
            except Exception:
                pass
            if element is None:
                try:
                    element = feature[0]
                except Exception:
                    pass
            if element is not None:
                table = self._feature_df(element)
                if not table.empty:
                    self.connectivity_status += "; first available compound element (not group aggregate)"
        self._connectivity_matrix = table
        return table

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        name = self._name_key(region)
        exact = [label for label in labels if self._name_key(label) == name]
        if len(exact) == 1:
            return exact[0]
        identifier = getattr(region, "id", getattr(region, "identifier", None))
        if identifier is not None:
            exact = [label for label in labels if str(getattr(label, "id", getattr(label, "identifier", label))) == str(identifier)]
            if len(exact) == 1:
                return exact[0]
        # Only accept unique containment with compatible hemispheres; one shared
        # token like "left" or "Area" cannot identify a connectivity parcel.
        matches = []
        generic = {"area", "insula", "amygdala", "hippocampus", "striatum", "basal ganglia", "cingulate", "anterior cingulate cortex", "prefrontal cortex"}
        for label in labels:
            candidate = self._name_key(label)
            anatomy = " ".join(word for word in candidate.split() if word not in {"left", "right", "lh", "rh"})
            if len(candidate) < 5 or not anatomy or not any(character.isalpha() for character in candidate) or anatomy in generic:
                continue
            if ("left" in name.split() and "right" in candidate.split()) or ("right" in name.split() and "left" in candidate.split()):
                continue
            if name in candidate or candidate in name:
                matches.append(label)
        return matches[0] if len(matches) == 1 else None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        columns = ["connected_region", "value"]
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame(columns=columns)
        row = self._match_region_label(list(matrix.index), region)
        column = self._match_region_label(list(matrix.columns), region)
        if row is None and column is None:
            return pd.DataFrame(columns=columns)
        try:
            values = matrix.loc[row] if row is not None else matrix[column]
            values = pd.to_numeric(values, errors="coerce").dropna().sort_values(ascending=False)
            rows = [{"connected_region": self._name_of(label), "value": float(value)}
                    for label, value in values.items() if self._name_key(label) != self._name_key(region)]
            return pd.DataFrame(rows, columns=columns).head(max(0, max_rows))
        except Exception:
            return pd.DataFrame(columns=columns)

    def circuit_connectivity(self) -> pd.DataFrame:
        columns = ["source", "target", "value", "cohort"]
        matrix = self._get_connectivity_matrix()
        rows = []
        if matrix.empty:
            return pd.DataFrame(columns=columns)
        for source_key, target_key in itertools.combinations(self.region_objects, 2):
            source = self._match_region_label(list(matrix.index), self.region_objects[source_key])
            target = self._match_region_label(list(matrix.columns), self.region_objects[target_key])
            if source is None or target is None:
                continue
            try:
                value = float(matrix.loc[source, target])
                if value != value or value in (float("inf"), -float("inf")):
                    continue
                rows.append({"source": source_key, "target": target_key, "value": value, "cohort": self.connectivity_cohort})
            except (ValueError, TypeError, KeyError):
                continue
        return pd.DataFrame(rows, columns=columns)

    def build(self, gene_panel: Sequence[str] = DEFAULT_GENE_PANEL, connectivity_rows: int = 15) -> Dict[str, Any]:
        nodes = []
        self.region_objects = {}
        self.receptors, self.genes, self.connectivity_profiles = {}, {}, {}
        for node_type, descriptions in [("input", self.input_nodes), ("latent_biology", self.latent_nodes), ("symptom", self.symptom_nodes)]:
            for key, description in descriptions.items():
                nodes.append({"key": key, "label": key.replace("_", " ").title(), "node_type": node_type,
                              "is_proxy": False, "description": description, "atlas_region": None,
                              "region_identifier": None, "centroid_mni": None, "volume_mm3": None,
                              "receptor_available": False, "gene_available": False, "connectivity_available": False,
                              "feature_summary": None})
        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            if region is not None:
                self.region_objects[key] = region
                centroid, volume = self._main_component(region)
                try:
                    receptor = self._receptor_table(region)
                except Exception:
                    receptor = pd.DataFrame()
                try:
                    gene = self._gene_table(region, gene_panel)
                except Exception:
                    gene = pd.DataFrame()
                try:
                    connectivity = self._connectivity_profile(region, connectivity_rows)
                except Exception:
                    connectivity = pd.DataFrame()
            else:
                centroid = volume = None
                receptor = gene = connectivity = pd.DataFrame()
            self.receptors[key], self.genes[key], self.connectivity_profiles[key] = receptor, gene, connectivity
            nodes.append({"key": key, "label": self._name_of(region) if region is not None else key.replace("_", " ").title(),
                          "node_type": "region", "is_proxy": key.endswith("_proxy") or (key == "dlpfc" and region is not None and ("mfg" in self._name_key(region) or "middle frontal" in self._name_key(region))),
                          "description": self.region_node_descriptions[key],
                          "atlas_region": self._name_of(region) if region is not None else None,
                          "region_identifier": getattr(region, "id", getattr(region, "identifier", None)),
                          "centroid_mni": centroid, "volume_mm3": volume,
                          "receptor_available": not receptor.empty, "gene_available": not gene.empty,
                          "connectivity_available": not connectivity.empty,
                          "feature_summary": "unresolved/no atlas features" if region is None else f"receptors={not receptor.empty}; genes={not gene.empty}; connectivity={not connectivity.empty}"})
        self.nodes_df = pd.DataFrame(nodes)
        self.edges_df = pd.DataFrame(self.edge_table)
        return {"nodes": self.nodes_df, "edges": self.edges_df, "regions": self.region_objects,
                "receptors": self.receptors, "genes": self.genes, "connectivity_profiles": self.connectivity_profiles,
                "circuit_connectivity": self.circuit_connectivity(), "model_metadata": dict(MODEL_METADATA),
                "atlas_status": self.atlas_status, "connectivity_status": self.connectivity_status}

    def simulate(
        self,
        genetic_vulnerability: float = 0.55,
        stressful_life_events: float = 0.45,
        neurodevelopmental_liability: float = 0.45,
        adhd_comorbidity_load: float = 0.35,
        recovery_support: float = 0.25,
    ) -> Dict[str, pd.Series]:
        """Chapter-informed normalized burdens; coefficients are assumed, not fitted.

        Positive combinations sum to 1 so successive stages retain a consistent
        burden scale. Support subtracts only on selected latent pathways rather
        than being subtracted at every subsequent stage. The protective magnitude
        is a synthetic sensitivity choice, not an expected treatment effect.
        Regional values mean burden, including control failure in DLPFC/ACC;
        they are never interpreted as activation, volume or measured connectivity.
        """
        inputs = pd.Series({
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "stressful_life_events": self._clip01(stressful_life_events),
            "neurodevelopmental_liability": self._clip01(neurodevelopmental_liability),
            "adhd_comorbidity_load": self._clip01(adhd_comorbidity_load),
            "recovery_support": self._clip01(recovery_support),
        }, dtype=float, name="inputs")
        # Chapter: family/developmental liability plus stress-sensitive plasticity.
        latents = pd.Series(dtype=float, name="latents")
        latents["stress_sensitive_neuroplastic_vulnerability"] = self._clip01(
            0.40 * inputs["genetic_vulnerability"] + 0.40 * inputs["stressful_life_events"]
            + 0.20 * inputs["neurodevelopmental_liability"] - 0.15 * inputs["recovery_support"])
        latents["dopaminergic_control_dysregulation"] = self._clip01(
            0.35 * inputs["genetic_vulnerability"] + 0.30 * inputs["adhd_comorbidity_load"]
            + 0.20 * inputs["neurodevelopmental_liability"] + 0.15 * inputs["stressful_life_events"]
            - 0.10 * inputs["recovery_support"])
        latents["glutamatergic_association_bias"] = self._clip01(
            0.30 * inputs["genetic_vulnerability"] + 0.25 * inputs["stressful_life_events"]
            + 0.25 * inputs["neurodevelopmental_liability"] + 0.20 * latents["dopaminergic_control_dysregulation"]
            - 0.10 * inputs["recovery_support"])
        # Secondary mood/arousal routes are kept separate from the core control
        # and learning routes; the chapter's SSRI discussion does not establish
        # serotonin as a uniquely dominant cause of HD.
        latents["serotonergic_emotional_dysregulation"] = self._clip01(
            0.35 * inputs["genetic_vulnerability"] + 0.30 * inputs["stressful_life_events"]
            + 0.20 * inputs["neurodevelopmental_liability"] + 0.15 * latents["stress_sensitive_neuroplastic_vulnerability"]
            - 0.10 * inputs["recovery_support"])
        latents["noradrenergic_arousal"] = self._clip01(
            0.45 * inputs["stressful_life_events"] + 0.25 * latents["stress_sensitive_neuroplastic_vulnerability"]
            + 0.20 * latents["dopaminergic_control_dysregulation"] + 0.10 * inputs["genetic_vulnerability"]
            - 0.15 * inputs["recovery_support"])
        latents["frontostriatal_control_failure"] = self._clip01(
            0.45 * latents["dopaminergic_control_dysregulation"] + 0.20 * latents["glutamatergic_association_bias"]
            + 0.20 * inputs["neurodevelopmental_liability"] + 0.15 * latents["stress_sensitive_neuroplastic_vulnerability"]
            - 0.20 * inputs["recovery_support"])
        latents["frontolimbic_disconnection"] = self._clip01(
            0.40 * latents["stress_sensitive_neuroplastic_vulnerability"] + 0.30 * latents["frontostriatal_control_failure"]
            + 0.15 * latents["glutamatergic_association_bias"] + 0.15 * latents["serotonergic_emotional_dysregulation"])
        latents["object_safety_identity_binding"] = self._clip01(
            0.40 * latents["glutamatergic_association_bias"] + 0.25 * latents["stress_sensitive_neuroplastic_vulnerability"]
            + 0.20 * latents["frontolimbic_disconnection"] + 0.15 * inputs["genetic_vulnerability"]
            - 0.15 * inputs["recovery_support"])
        latents["reward_acquisition_bias"] = self._clip01(
            0.40 * latents["dopaminergic_control_dysregulation"] + 0.25 * latents["glutamatergic_association_bias"]
            + 0.20 * latents["object_safety_identity_binding"] + 0.15 * inputs["neurodevelopmental_liability"])

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["dlpfc"] = self._clip01(
            0.45 * latents["frontostriatal_control_failure"] + 0.30 * latents["dopaminergic_control_dysregulation"]
            + 0.25 * latents["stress_sensitive_neuroplastic_vulnerability"])
        regional_state["acc"] = self._clip01(
            0.40 * latents["frontolimbic_disconnection"] + 0.35 * latents["frontostriatal_control_failure"]
            + 0.25 * latents["stress_sensitive_neuroplastic_vulnerability"])
        regional_state["amygdala"] = self._clip01(
            0.40 * latents["frontolimbic_disconnection"] + 0.30 * latents["noradrenergic_arousal"]
            + 0.30 * latents["object_safety_identity_binding"])
        regional_state["hippocampus"] = self._clip01(
            0.45 * latents["object_safety_identity_binding"] + 0.30 * latents["glutamatergic_association_bias"]
            + 0.25 * latents["stress_sensitive_neuroplastic_vulnerability"])
        regional_state["basal_ganglia_proxy"] = self._clip01(
            0.40 * latents["dopaminergic_control_dysregulation"] + 0.30 * latents["frontostriatal_control_failure"]
            + 0.30 * latents["reward_acquisition_bias"])
        regional_state["ofc_proxy"] = self._clip01(
            0.40 * latents["reward_acquisition_bias"] + 0.35 * latents["object_safety_identity_binding"]
            + 0.25 * latents["glutamatergic_association_bias"])
        regional_state["insula_proxy"] = self._clip01(
            0.45 * latents["object_safety_identity_binding"] + 0.35 * latents["noradrenergic_arousal"]
            + 0.20 * latents["frontolimbic_disconnection"])

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["executive_dysfunction"] = self._clip01(
            0.40 * latents["frontostriatal_control_failure"] + 0.25 * regional_state["dlpfc"]
            + 0.20 * regional_state["acc"] + 0.15 * inputs["adhd_comorbidity_load"])
        symptoms["cognitive_inflexibility"] = self._clip01(
            0.35 * latents["frontostriatal_control_failure"] + 0.30 * latents["glutamatergic_association_bias"]
            + 0.20 * regional_state["dlpfc"] + 0.15 * latents["stress_sensitive_neuroplastic_vulnerability"])
        symptoms["attention_disorganization"] = self._clip01(
            0.40 * latents["dopaminergic_control_dysregulation"] + 0.25 * symptoms["executive_dysfunction"]
            + 0.20 * regional_state["basal_ganglia_proxy"] + 0.15 * inputs["adhd_comorbidity_load"])
        symptoms["distress_when_discarding"] = self._clip01(
            0.35 * latents["object_safety_identity_binding"] + 0.25 * regional_state["amygdala"]
            + 0.25 * regional_state["insula_proxy"] + 0.15 * regional_state["acc"])
        symptoms["indecisiveness"] = self._clip01(
            0.35 * symptoms["executive_dysfunction"] + 0.25 * symptoms["cognitive_inflexibility"]
            + 0.25 * symptoms["distress_when_discarding"] + 0.15 * regional_state["dlpfc"])
        symptoms["compulsive_saving"] = self._clip01(
            0.40 * symptoms["distress_when_discarding"] + 0.30 * latents["object_safety_identity_binding"]
            + 0.20 * symptoms["attention_disorganization"] + 0.10 * regional_state["basal_ganglia_proxy"])
        symptoms["excessive_acquisition"] = self._clip01(
            0.45 * latents["reward_acquisition_bias"] + 0.30 * regional_state["ofc_proxy"]
            + 0.15 * regional_state["basal_ganglia_proxy"] + 0.10 * latents["frontostriatal_control_failure"])
        symptoms["clutter_accumulation"] = self._clip01(
            0.35 * symptoms["compulsive_saving"] + 0.25 * symptoms["indecisiveness"]
            + 0.20 * symptoms["executive_dysfunction"] + 0.20 * symptoms["excessive_acquisition"])

        phenotypes = pd.Series({
            "control_deficit_profile": self._clip01((symptoms["executive_dysfunction"] + symptoms["cognitive_inflexibility"] + symptoms["attention_disorganization"] + symptoms["indecisiveness"]) / 4.0),
            "discard_anxiety_profile": self._clip01((symptoms["distress_when_discarding"] + latents["object_safety_identity_binding"] + regional_state["amygdala"]) / 3.0),
            "acquisition_profile": self._clip01((symptoms["excessive_acquisition"] + latents["reward_acquisition_bias"] + regional_state["ofc_proxy"]) / 3.0),
            "clutter_burden_profile": self._clip01((symptoms["compulsive_saving"] + symptoms["clutter_accumulation"] + symptoms["indecisiveness"]) / 3.0),
            "network_disconnection_profile": self._clip01((latents["frontostriatal_control_failure"] + latents["frontolimbic_disconnection"] + regional_state["dlpfc"] + regional_state["acc"]) / 4.0),
            "overall_hoarding_burden": self._clip01((symptoms["clutter_accumulation"] + symptoms["compulsive_saving"] + symptoms["distress_when_discarding"] + symptoms["executive_dysfunction"] + symptoms["excessive_acquisition"]) / 5.0),
        }, dtype=float, name="phenotypes")
        return {"inputs": inputs, "latents": latents, "regional_state": regional_state,
                "symptoms": symptoms, "phenotypes": phenotypes}

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        if siibra is None or self.parcellation is None:
            return pd.DataFrame()
        try:
            if self._pmap is None:
                with self._quiet():
                    self._pmap = siibra.get_map(parcellation=self.parcellation_spec, space=self.assignment_space, maptype="statistical")
            point = siibra.Point(tuple(xyz), space=self.assignment_space)
            with self._quiet():
                assignments = self._pmap.assign(point)
            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in assignments.columns:
                    assignments = assignments.sort_values(candidate, ascending=False)
                    break
            return assignments.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def region_mask(self, node_key: str):
        region = self.region_objects.get(node_key)
        if region is None:
            region = self._resolve_region(self.region_candidates.get(node_key, []))
        return self._region_volume(region)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chapter-informed Hoarding Disorder research scaffold")
    parser.add_argument("--atlas", action="store_true", help="Optionally initialize siibra and retrieve real atlas features; may need network access.")
    options = parser.parse_args()
    model = HoardingDisorderModel(enable_atlas=options.atlas)
    built = model.build(connectivity_rows=10)
    print(MODEL_METADATA["calibration_status"])
    print(MODEL_METADATA["output_interpretation"])
    print("Atlas:", built["atlas_status"])
    print("\nNODES\n", built["nodes"][["key", "node_type", "is_proxy", "atlas_region", "feature_summary"]].to_string(index=False))
    print("\nEDGES\n", built["edges"].to_string(index=False))
    print("\nCIRCUIT CONNECTIVITY\n", built["circuit_connectivity"].to_string(index=False))
    for key in ("amygdala", "dlpfc", "acc", "basal_ganglia_proxy"):
        for label, tables in (("RECEPTORS", built["receptors"]), ("GENES", built["genes"]), ("CONNECTIVITY", built["connectivity_profiles"])):
            table = tables[key]
            print(f"\n{key.upper()} {label}\n", table.head(10).to_string(index=False) if not table.empty else "No measured reference features available.")
    # An illustrative normalized scenario, not a real patient or fit target.
    simulation = model.simulate(genetic_vulnerability=0.70, stressful_life_events=0.65,
                                neurodevelopmental_liability=0.55, adhd_comorbidity_load=0.45,
                                recovery_support=0.25)
    for label, values in simulation.items():
        print(f"\n[{label}]\n", values.to_string())
    print("\nOptional atlas helpers: model.suggest_regions('insula'), model.assign_mni_point((-6, 28, 24)), model.region_mask('amygdala')")
