# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Inhalant Intoxication siibra scaffold.

This script turns a chapter-level summary of inhalant intoxication into a
transparent, atlas-grounded research scaffold. It is designed to be readable,
portable across evolving siibra APIs, and tolerant of missing multimodal data.

Important notes
---------------
- This is a research scaffold, not a diagnostic or treatment tool.
- The simulator is a faithful mechanistic interpretation of the supplied
  chapter, not a validated disease model.
- White-matter leukoencephalopathy is modeled mainly as a latent process rather
  than a precise Julich parcel because the chapter describes diffuse injury and
  Julich region availability is strongest for cytoarchitectonic gray-matter
  structures.
- The gene panel is intentionally heuristic: it reflects transmitter,
  oxidative-stress, excitotoxic, and myelin-related mechanisms described in the
  chapter, not validated inhalant-specific biomarkers.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra  # type: ignore
except Exception as exc:  # pragma: no cover - import guard for portability
    siibra = None
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - trivial branch
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_GENE_PANEL = [
    "DRD2",
    "SLC6A3",
    "SLC6A4",
    "HTR2A",
    "GABRA1",
    "GAD1",
    "GRIN2B",
    "BDNF",
    "MBP",
    "MOG",
    "OLIG2",
    "SOD2",
    "GPX1",
    "CAT",
]


class InhalantIntoxicationModel:
    """
    Atlas-grounded inhalant intoxication scaffold.

    Chapter logic encoded here emphasizes:
    - acute toxic encephalopathy,
    - serotonergic and broader transmitter dysregulation,
    - oxidative stress, excitotoxicity, and mitochondrial failure,
    - chronic white-matter injury / toxic leukoencephalopathy,
    - vulnerability of basal ganglia, thalamus, and hippocampus,
    - acute delirious states and chronic cognitive / motor sequelae.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
    ) -> None:
        if siibra is None:
            raise ImportError(
                "siibra is required to instantiate InhalantIntoxicationModel. "
                "Install siibra-python in your environment first."
            ) from _SIIBRA_IMPORT_ERROR

        self.atlas = siibra.atlases.get(atlas_spec)
        self.parcellation_spec = parcellation_spec
        self.parcellation = (
            self.atlas.get_parcellation(parcellation_spec)
            if hasattr(self.atlas, "get_parcellation")
            else self.atlas.parcellations.get(parcellation_spec)
        )
        self.space_spec = space_spec
        self.space = (
            self.atlas.get_space(space_spec)
            if hasattr(self.atlas, "get_space")
            else self.atlas.spaces.get(space_spec)
        )
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort

        self.region_candidates: Dict[str, List[str]] = {
            "hippocampus": [
                "Hippocampus left",
                "hippocampus left",
                "hippocampus",
            ],
            "thalamus": [
                "Thalamus left",
                "thalamus left",
                "thalamus",
            ],
            "putamen": [
                "Putamen left",
                "putamen left",
                "putamen",
                "striatum",
            ],
            "globus_pallidus": [
                "Globus pallidus left",
                "pallidum left",
                "globus pallidus",
                "pallidum",
            ],
        }

        self.region_notes: Dict[str, str] = {
            "hippocampus": "Named target in the chapter, used as a memory-vulnerability anchor.",
            "thalamus": "Named subcortical target linked to hypoxic-toxic burden and attentional slowing.",
            "putamen": "Named basal-ganglia component linked to toxic motor-circuit injury.",
            "globus_pallidus": "Named basal-ganglia component vulnerable to severe hypoxic-toxic injury.",
        }

        self.input_nodes: Dict[str, str] = {
            "acute_exposure_intensity": "Immediate inhalant intoxication burden from current exposure.",
            "chronic_exposure_burden": "Cumulative solvent exposure that amplifies delayed or persistent injury.",
            "overdose_hypoxia": "Hypoxic burden during severe intoxication or overdose.",
            "genetic_vulnerability": "Heritable liability affecting reward sensitivity, stress response, and toxic susceptibility.",
            "stress_reactivity": "Stress-related amplification of anxiety, dyscontrol, and negative affect.",
            "psychotomimetic_liability": "Tendency for serotonergic / psychedelic-like perceptual disruption with some inhalants.",
            "medical_stabilization": "Protective acute support such as oxygenation and medical stabilization.",
            "recovery_support": "Protective support that reduces repeated exposure and chronic burden.",
        }

        self.latent_nodes: Dict[str, str] = {
            "toxic_encephalopathy": "Diffuse acute toxic brain dysfunction underlying delirious intoxication.",
            "serotonergic_dysregulation": "Disrupted serotonin signaling affecting perception, mood, and sleep.",
            "dopamine_gaba_glutamate_disruption": "Interacting reward, inhibitory, and excitatory neurotransmitter dysregulation.",
            "oxidative_stress": "Free-radical burden from solvent metabolism and hypoxic-toxic injury.",
            "excitotoxicity": "Glutamate-mediated calcium overload and downstream cell damage.",
            "mitochondrial_energy_failure": "Impaired energy production from oxidative and toxic cellular injury.",
            "white_matter_injury": "Diffuse leukoencephalopathy / demyelinating burden disrupting long-range signaling.",
            "frontosubcortical_disconnect": "Disrupted cognitive-control connectivity from diffuse white-matter and subcortical injury.",
            "basal_ganglia_thalamic_burden": "Subcortical motor-cognitive circuit injury affecting movement and executive control.",
            "hippocampal_memory_burden": "Memory-system vulnerability from hypoxia and excitotoxicity.",
        }

        self.symptom_nodes: Dict[str, str] = {
            "dizziness": "Common acute intoxication symptom.",
            "disorientation": "Acute confusion and loss of situational orientation.",
            "ataxia": "Impaired coordination during intoxication or persistent motor sequelae.",
            "slurred_speech": "Motor-speech slowing / dysarthric intoxication effect.",
            "headache": "Nonspecific toxic symptom often seen acutely.",
            "irritability_belligerence": "Behavioral agitation and irritability in more severe intoxication.",
            "delirium": "Acute confusional state with impaired attention and fluctuating cognition.",
            "stupor_coma": "Severe depressed consciousness in life-threatening intoxication.",
            "seizures": "Severe excitotoxic or hypoxic complication.",
            "respiratory_depression": "Potentially fatal reduction in ventilatory drive.",
            "memory_impairment": "Downstream memory dysfunction, especially with hippocampal injury.",
            "slowed_processing": "Reduced processing speed from diffuse white-matter injury.",
            "attentional_deficit": "Reduced attention from delirium and circuit disconnection.",
            "executive_dysfunction": "Frontosubcortical impairment affecting planning and control.",
            "parkinsonism_dystonia": "Motor syndrome reflecting basal-ganglia injury.",
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "acute_exposure_intensity",
                "target": "toxic_encephalopathy",
                "relation": "drives acute diffuse toxic brain dysfunction",
                "inhalant_change": "increased",
                "weight": 0.55,
            },
            {
                "source": "overdose_hypoxia",
                "target": "toxic_encephalopathy",
                "relation": "worsens acute encephalopathic burden",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "acute_exposure_intensity",
                "target": "serotonergic_dysregulation",
                "relation": "perturbs serotonin-linked perception, mood, and sleep",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "psychotomimetic_liability",
                "target": "serotonergic_dysregulation",
                "relation": "amplifies psychedelic-like 5-HT-related effects",
                "inhalant_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "acute_exposure_intensity",
                "target": "dopamine_gaba_glutamate_disruption",
                "relation": "acutely disrupts reward, inhibition, and excitation balance",
                "inhalant_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "chronic_exposure_burden",
                "target": "oxidative_stress",
                "relation": "adds cumulative free-radical burden from solvent metabolism",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "overdose_hypoxia",
                "target": "oxidative_stress",
                "relation": "triggers additional hypoxic oxidative injury",
                "inhalant_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "oxidative_stress",
                "target": "mitochondrial_energy_failure",
                "relation": "impairs cellular energy production",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "overdose_hypoxia",
                "target": "excitotoxicity",
                "relation": "promotes glutamate-driven calcium overload",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "dopamine_gaba_glutamate_disruption",
                "target": "excitotoxicity",
                "relation": "feeds unstable excitatory-inhibitory signaling",
                "inhalant_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "chronic_exposure_burden",
                "target": "white_matter_injury",
                "relation": "drives toxic leukoencephalopathy and demyelination",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "oxidative_stress",
                "target": "white_matter_injury",
                "relation": "damages myelin and glial support systems",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "white_matter_injury",
                "target": "frontosubcortical_disconnect",
                "relation": "reduces long-range structural communication",
                "inhalant_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "oxidative_stress",
                "target": "basal_ganglia_thalamic_burden",
                "relation": "injures metabolically vulnerable subcortical nuclei",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "excitotoxicity",
                "target": "basal_ganglia_thalamic_burden",
                "relation": "adds calcium-mediated neuronal damage to motor-cognitive loops",
                "inhalant_change": "increased",
                "weight": 0.15,
            },
            {
                "source": "excitotoxicity",
                "target": "hippocampal_memory_burden",
                "relation": "damages memory-vulnerable hippocampal tissue",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "overdose_hypoxia",
                "target": "hippocampal_memory_burden",
                "relation": "adds hypoxic memory-system injury",
                "inhalant_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "toxic_encephalopathy",
                "target": "delirium",
                "relation": "produces the core acute confusional state",
                "inhalant_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "serotonergic_dysregulation",
                "target": "delirium",
                "relation": "adds perceptual and arousal instability",
                "inhalant_change": "increased",
                "weight": 0.15,
            },
            {
                "source": "toxic_encephalopathy",
                "target": "dizziness",
                "relation": "drives acute nonspecific neurologic symptoms",
                "inhalant_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "toxic_encephalopathy",
                "target": "disorientation",
                "relation": "impairs orientation and attentional state",
                "inhalant_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "basal_ganglia_thalamic_burden",
                "target": "ataxia",
                "relation": "impairs subcortical motor coordination",
                "inhalant_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "serotonergic_dysregulation",
                "target": "irritability_belligerence",
                "relation": "contributes to agitation and mood instability",
                "inhalant_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "excitotoxicity",
                "target": "seizures",
                "relation": "raises seizure risk in severe intoxication",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "overdose_hypoxia",
                "target": "respiratory_depression",
                "relation": "suppresses respiration in life-threatening intoxication",
                "inhalant_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "overdose_hypoxia",
                "target": "stupor_coma",
                "relation": "pushes severe depressed consciousness states",
                "inhalant_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "hippocampal_memory_burden",
                "target": "memory_impairment",
                "relation": "drives downstream memory dysfunction",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "white_matter_injury",
                "target": "slowed_processing",
                "relation": "slows distributed information transfer",
                "inhalant_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "white_matter_injury",
                "target": "attentional_deficit",
                "relation": "disrupts distributed attention-supporting pathways",
                "inhalant_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "frontosubcortical_disconnect",
                "target": "executive_dysfunction",
                "relation": "impairs planning, control, and goal maintenance",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "basal_ganglia_thalamic_burden",
                "target": "parkinsonism_dystonia",
                "relation": "produces movement disorder sequelae after severe toxic injury",
                "inhalant_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "medical_stabilization",
                "target": "toxic_encephalopathy",
                "relation": "reduces acute toxic burden",
                "inhalant_change": "decreased",
                "weight": -0.25,
            },
            {
                "source": "medical_stabilization",
                "target": "oxidative_stress",
                "relation": "reduces hypoxic-toxic escalation",
                "inhalant_change": "decreased",
                "weight": -0.20,
            },
            {
                "source": "recovery_support",
                "target": "white_matter_injury",
                "relation": "reduces ongoing cumulative exposure burden",
                "inhalant_change": "decreased",
                "weight": -0.15,
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}

        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    @staticmethod
    def _float_or_none(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            if isinstance(value, pd.Series):
                numeric = pd.to_numeric(value, errors="coerce")
                if numeric.notna().any():
                    return float(numeric.mean())
                return None
            return float(value)
        except Exception:
            try:
                return float(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0])
            except Exception:
                return None

    def _modality_candidates(self, kind: str) -> List[Any]:
        cands: List[Any] = []
        try:
            if kind == "receptor":
                cands.append(siibra.features.molecular.ReceptorDensityFingerprint)
            elif kind == "gene":
                cands.append(siibra.features.molecular.GeneExpressions)
            elif kind == "connectivity":
                cands.append(siibra.features.connectivity.StreamlineCounts)
        except Exception:
            pass

        if kind == "receptor":
            cands.append("receptor density fingerprint")
        elif kind == "gene":
            cands.append("gene expressions")
        elif kind == "connectivity":
            cands.append("StreamlineCounts")
        return cands

    def _safe_features_any(self, concept: Any, modalities: Sequence[Any], **kwargs: Any) -> List[Any]:
        for modality in modalities:
            try:
                with siibra.QUIET:
                    feats = siibra.features.get(concept, modality, **kwargs)
                if feats:
                    return list(feats)
            except Exception:
                continue
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        try:
            matches = self.atlas.find_regions(
                query,
                all_versions=False,
                filter_children=False,
                find_topmost=False,
            )
        except Exception:
            return []

        out = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if "julich" in str(parc_name).lower():
                out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {"hippocampus", "thalamus", "putamen", "globus pallidus"} else 0
        proxy_penalty = 1 if "proxy" in name else 0
        return (left_bonus, right_penalty, generic_penalty, proxy_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        for spec in candidates:
            try:
                return self.atlas.get_region(spec, parcellation=self.parcellation)
            except Exception:
                pass
            try:
                return self.parcellation.get_region(spec)
            except Exception:
                pass
            matches = self._julich_matches(spec)
            if matches:
                matches = sorted(matches, key=self._region_rank)
                return matches[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows = []
        seen = set()
        matches = self._julich_matches(keyword)
        for region in sorted(matches, key=self._region_rank):
            row = (
                self._name_of(region),
                getattr(region, "identifier", None),
                getattr(getattr(region, "parcellation", None), "name", ""),
            )
            if row in seen:
                continue
            seen.add(row)
            rows.append({"name": row[0], "identifier": row[1], "parcellation": row[2]})
            if len(rows) >= limit:
                break
        return pd.DataFrame(rows)

    def _spatial_props_list(self, region: Any) -> List[Any]:
        try:
            props = region.spatial_props(space=self.space)
        except Exception:
            return []
        if props is None:
            return []
        if isinstance(props, dict):
            return list(props.values())
        if isinstance(props, (list, tuple)):
            return list(props)
        if hasattr(props, "components"):
            return list(getattr(props, "components", []))
        return [props]

    def _main_component(self, region: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        props = self._spatial_props_list(region)
        if not props:
            return None, None
        main = max(props, key=lambda p: getattr(p, "volume", 0.0) or 0.0)
        centroid = getattr(main, "centroid", None)
        try:
            centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        except Exception:
            centroid_xyz = None
        try:
            volume_mm3 = float(getattr(main, "volume", float("nan")))
        except Exception:
            volume_mm3 = None
        return centroid_xyz, volume_mm3

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()
        try:
            df = feats[0].data.copy().reset_index()
            if "index" in df.columns and "receptor" not in df.columns:
                df = df.rename(columns={"index": "receptor"})
            return df
        except Exception:
            return pd.DataFrame()

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("gene"), gene=list(genes))
        if not feats:
            return pd.DataFrame()
        try:
            df = feats[0].data.copy()
        except Exception:
            return pd.DataFrame()
        lower_cols = {c.lower(): c for c in df.columns}
        required = {"gene", "level", "zscore"}
        if required.issubset(lower_cols):
            gene_col = lower_cols["gene"]
            level_col = lower_cols["level"]
            zscore_col = lower_cols["zscore"]
            return (
                df.groupby(gene_col, dropna=False)
                .agg(
                    level_mean=(level_col, "mean"),
                    level_std=(level_col, "std"),
                    probe_count=(level_col, "count"),
                    zscore_mean=(zscore_col, "mean"),
                    zscore_std=(zscore_col, "std"),
                )
                .reset_index()
                .rename(columns={gene_col: "gene"})
                .sort_values("gene")
                .reset_index(drop=True)
            )
        return df.reset_index(drop=True)

    def _choose_connectivity_feature(self, concept: Any) -> Optional[Any]:
        feats = self._safe_features_any(concept, self._modality_candidates("connectivity"))
        if not feats:
            return None

        cohort_matches = []
        for feat in feats:
            cohort_text = str(getattr(feat, "cohort", ""))
            name_text = str(getattr(feat, "name", ""))
            if self.connectivity_cohort.lower() in cohort_text.lower() or self.connectivity_cohort.lower() in name_text.lower():
                cohort_matches.append(feat)
        return cohort_matches[0] if cohort_matches else feats[0]

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feature = self._choose_connectivity_feature(self.parcellation)
        if feature is None:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        try:
            data = getattr(feature, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            first = feature[0]
            data = getattr(first, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == region.name]
        if exact:
            return exact[0]

        rn = region.name.lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        if fuzzy:
            return fuzzy[0]

        short_rn = (
            rn.replace("area ", "")
            .replace(" left", "")
            .replace(" right", "")
            .replace(" hemisphere", "")
        )
        fuzzy_short = [
            x
            for x in labels
            if short_rn and short_rn in self._name_of(x).lower().replace("area ", "")
        ]
        return fuzzy_short[0] if fuzzy_short else None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        row_label = self._match_region_label(list(matrix.index), region)
        col_label = self._match_region_label(list(matrix.columns), region)
        series = None

        if row_label is not None:
            try:
                series = matrix.loc[row_label]
            except Exception:
                series = None

        if series is None and col_label is not None:
            try:
                series = matrix[col_label]
            except Exception:
                series = None

        if series is None:
            return pd.DataFrame()

        try:
            if isinstance(series, pd.DataFrame):
                series = series.mean(axis=0)
            numeric = pd.to_numeric(series, errors="coerce")
            numeric = numeric.dropna().sort_values(ascending=False)
            df = numeric.reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def build(self, gene_panel: Sequence[str] = DEFAULT_GENE_PANEL, connectivity_rows: int = 15) -> dict:
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        nodes: List[Dict[str, Any]] = []

        for key, desc in self.input_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "input",
                    "description": desc,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            if region is None:
                warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region",
                        "description": self.region_notes.get(
                            key,
                            "Atlas-backed node that could not be resolved in this environment.",
                        ),
                        "atlas_region": None,
                        "region_identifier": None,
                        "centroid_mni": None,
                        "volume_mm3": None,
                        "feature_summary": "unresolved",
                    }
                )
                continue

            self.region_objects[key] = region
            centroid_mni, volume_mm3 = self._main_component(region)
            receptor_df = self._receptor_table(region)
            gene_df = self._gene_table(region, gene_panel)
            conn_df = self._connectivity_profile(region, max_rows=connectivity_rows)
            self.receptors[key] = receptor_df
            self.genes[key] = gene_df
            self.connectivity_profiles[key] = conn_df
            nodes.append(
                {
                    "key": key,
                    "label": region.name,
                    "node_type": "region",
                    "description": self.region_notes.get(key, "Atlas-backed circuit node."),
                    "atlas_region": region.name,
                    "region_identifier": getattr(region, "identifier", None),
                    "centroid_mni": centroid_mni,
                    "volume_mm3": volume_mm3,
                    "feature_summary": (
                        f"receptors={'yes' if not receptor_df.empty else 'no'}; "
                        f"genes={'yes' if not gene_df.empty else 'no'}; "
                        f"connectivity={'yes' if not conn_df.empty else 'no'}"
                    ),
                }
            )

        for key, desc in self.latent_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "latent_biology",
                    "description": desc,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        for key, desc in self.symptom_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "symptom",
                    "description": desc,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        self.nodes_df = pd.DataFrame(nodes)
        self.edges_df = pd.DataFrame(self.edge_table)
        return {
            "nodes": self.nodes_df,
            "edges": self.edges_df,
            "regions": self.region_objects,
            "receptors": self.receptors,
            "genes": self.genes,
            "connectivity_profiles": self.connectivity_profiles,
            "circuit_connectivity": self.circuit_connectivity(),
        }

    def circuit_connectivity(self) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        index_labels = list(matrix.index)
        column_labels = list(matrix.columns)

        for source_key, source_region in self.region_objects.items():
            src_row = self._match_region_label(index_labels, source_region)
            src_col = self._match_region_label(column_labels, source_region)
            for target_key, target_region in self.region_objects.items():
                if source_key == target_key:
                    continue
                tgt_row = self._match_region_label(index_labels, target_region)
                tgt_col = self._match_region_label(column_labels, target_region)
                value = None

                for lhs, rhs in ((src_row, tgt_col), (src_row, tgt_row), (src_col, tgt_col), (src_col, tgt_row)):
                    if lhs is None or rhs is None:
                        continue
                    try:
                        value = self._float_or_none(matrix.loc[lhs, rhs])
                    except Exception:
                        try:
                            value = self._float_or_none(matrix.loc[rhs, lhs])
                        except Exception:
                            value = None
                    if value is not None:
                        break

                if value is None:
                    continue
                rows.append(
                    {
                        "source_key": source_key,
                        "source_region": source_region.name,
                        "target_key": target_key,
                        "target_region": target_region.name,
                        "value": value,
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def simulate(
        self,
        acute_exposure_intensity: float = 0.8,
        chronic_exposure_burden: float = 0.6,
        overdose_hypoxia: float = 0.3,
        genetic_vulnerability: float = 0.4,
        stress_reactivity: float = 0.5,
        psychotomimetic_liability: float = 0.3,
        medical_stabilization: float = 0.4,
        recovery_support: float = 0.3,
    ) -> Dict[str, pd.Series]:
        """
        Run a one-pass normalized simulation.

        The calculation order is intentionally acyclic and transparent:
        inputs -> latent biology -> regional burden -> symptoms -> phenotype summaries
        """

        inputs = pd.Series(
            {
                "acute_exposure_intensity": self._clip01(acute_exposure_intensity),
                "chronic_exposure_burden": self._clip01(chronic_exposure_burden),
                "overdose_hypoxia": self._clip01(overdose_hypoxia),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "stress_reactivity": self._clip01(stress_reactivity),
                "psychotomimetic_liability": self._clip01(psychotomimetic_liability),
                "medical_stabilization": self._clip01(medical_stabilization),
                "recovery_support": self._clip01(recovery_support),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["toxic_encephalopathy"] = self._clip01(
            0.55 * inputs["acute_exposure_intensity"]
            + 0.15 * inputs["chronic_exposure_burden"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.25 * inputs["medical_stabilization"]
        )
        latents["serotonergic_dysregulation"] = self._clip01(
            0.35 * inputs["acute_exposure_intensity"]
            + 0.15 * inputs["chronic_exposure_burden"]
            + 0.20 * inputs["psychotomimetic_liability"]
            + 0.10 * inputs["stress_reactivity"]
            + 0.05 * inputs["genetic_vulnerability"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["dopamine_gaba_glutamate_disruption"] = self._clip01(
            0.30 * inputs["acute_exposure_intensity"]
            + 0.20 * inputs["chronic_exposure_burden"]
            + 0.15 * inputs["overdose_hypoxia"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["stress_reactivity"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["oxidative_stress"] = self._clip01(
            0.30 * inputs["acute_exposure_intensity"]
            + 0.25 * inputs["chronic_exposure_burden"]
            + 0.30 * inputs["overdose_hypoxia"]
            + 0.05 * inputs["genetic_vulnerability"]
            - 0.20 * inputs["medical_stabilization"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["excitotoxicity"] = self._clip01(
            0.35 * inputs["overdose_hypoxia"]
            + 0.25 * latents["oxidative_stress"]
            + 0.20 * latents["dopamine_gaba_glutamate_disruption"]
            + 0.10 * inputs["acute_exposure_intensity"]
            - 0.15 * inputs["medical_stabilization"]
        )
        latents["mitochondrial_energy_failure"] = self._clip01(
            0.35 * latents["oxidative_stress"]
            + 0.25 * latents["toxic_encephalopathy"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.05 * inputs["chronic_exposure_burden"]
            - 0.15 * inputs["medical_stabilization"]
        )
        latents["white_matter_injury"] = self._clip01(
            0.35 * inputs["chronic_exposure_burden"]
            + 0.25 * latents["oxidative_stress"]
            + 0.20 * latents["mitochondrial_energy_failure"]
            + 0.10 * inputs["overdose_hypoxia"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["frontosubcortical_disconnect"] = self._clip01(
            0.45 * latents["white_matter_injury"]
            + 0.20 * latents["toxic_encephalopathy"]
            + 0.15 * inputs["chronic_exposure_burden"]
            + 0.10 * inputs["overdose_hypoxia"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["basal_ganglia_thalamic_burden"] = self._clip01(
            0.25 * inputs["acute_exposure_intensity"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.25 * latents["oxidative_stress"]
            + 0.15 * latents["excitotoxicity"]
            + 0.10 * inputs["chronic_exposure_burden"]
            - 0.10 * inputs["medical_stabilization"]
        )
        latents["hippocampal_memory_burden"] = self._clip01(
            0.15 * inputs["acute_exposure_intensity"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.25 * latents["excitotoxicity"]
            + 0.20 * latents["oxidative_stress"]
            + 0.10 * inputs["chronic_exposure_burden"]
            - 0.05 * inputs["medical_stabilization"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["hippocampus"] = self._clip01(
            0.20 * inputs["acute_exposure_intensity"]
            + 0.20 * latents["oxidative_stress"]
            + 0.25 * latents["excitotoxicity"]
            + 0.25 * latents["hippocampal_memory_burden"]
            + 0.10 * latents["white_matter_injury"]
        )
        regional_state["thalamus"] = self._clip01(
            0.25 * latents["toxic_encephalopathy"]
            + 0.20 * latents["oxidative_stress"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.25 * latents["basal_ganglia_thalamic_burden"]
            + 0.10 * latents["white_matter_injury"]
        )
        regional_state["putamen"] = self._clip01(
            0.25 * inputs["acute_exposure_intensity"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.20 * latents["oxidative_stress"]
            + 0.25 * latents["basal_ganglia_thalamic_burden"]
            + 0.10 * latents["white_matter_injury"]
        )
        regional_state["globus_pallidus"] = self._clip01(
            0.20 * inputs["acute_exposure_intensity"]
            + 0.25 * inputs["overdose_hypoxia"]
            + 0.20 * latents["oxidative_stress"]
            + 0.25 * latents["basal_ganglia_thalamic_burden"]
            + 0.10 * latents["white_matter_injury"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["dizziness"] = self._clip01(
            0.45 * latents["toxic_encephalopathy"]
            + 0.20 * regional_state["thalamus"]
            + 0.10 * latents["serotonergic_dysregulation"]
            + 0.05 * inputs["acute_exposure_intensity"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["disorientation"] = self._clip01(
            0.40 * latents["toxic_encephalopathy"]
            + 0.15 * regional_state["thalamus"]
            + 0.15 * regional_state["hippocampus"]
            + 0.10 * latents["white_matter_injury"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["ataxia"] = self._clip01(
            0.25 * latents["toxic_encephalopathy"]
            + 0.20 * latents["white_matter_injury"]
            + 0.15 * regional_state["thalamus"]
            + 0.15 * regional_state["putamen"]
            + 0.10 * regional_state["globus_pallidus"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["slurred_speech"] = self._clip01(
            0.25 * latents["toxic_encephalopathy"]
            + 0.10 * latents["white_matter_injury"]
            + 0.15 * regional_state["thalamus"]
            + 0.10 * regional_state["putamen"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["headache"] = self._clip01(
            0.20 * inputs["acute_exposure_intensity"]
            + 0.20 * latents["oxidative_stress"]
            + 0.10 * inputs["overdose_hypoxia"]
        )
        symptoms["irritability_belligerence"] = self._clip01(
            0.25 * latents["serotonergic_dysregulation"]
            + 0.20 * latents["dopamine_gaba_glutamate_disruption"]
            + 0.15 * inputs["stress_reactivity"]
            + 0.10 * latents["toxic_encephalopathy"]
        )
        symptoms["delirium"] = self._clip01(
            0.40 * latents["toxic_encephalopathy"]
            + 0.15 * latents["serotonergic_dysregulation"]
            + 0.15 * latents["dopamine_gaba_glutamate_disruption"]
            + 0.10 * regional_state["thalamus"]
            + 0.10 * symptoms["disorientation"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["stupor_coma"] = self._clip01(
            0.25 * latents["toxic_encephalopathy"]
            + 0.30 * inputs["overdose_hypoxia"]
            + 0.15 * regional_state["thalamus"]
            + 0.10 * latents["oxidative_stress"]
            - 0.15 * inputs["medical_stabilization"]
        )
        symptoms["seizures"] = self._clip01(
            0.35 * latents["excitotoxicity"]
            + 0.20 * inputs["overdose_hypoxia"]
            + 0.15 * latents["oxidative_stress"]
            + 0.10 * latents["serotonergic_dysregulation"]
            - 0.10 * inputs["medical_stabilization"]
        )
        symptoms["respiratory_depression"] = self._clip01(
            0.25 * inputs["acute_exposure_intensity"]
            + 0.30 * inputs["overdose_hypoxia"]
            + 0.20 * latents["toxic_encephalopathy"]
            + 0.10 * symptoms["stupor_coma"]
            - 0.20 * inputs["medical_stabilization"]
        )
        symptoms["memory_impairment"] = self._clip01(
            0.35 * regional_state["hippocampus"]
            + 0.25 * latents["white_matter_injury"]
            + 0.15 * latents["frontosubcortical_disconnect"]
        )
        symptoms["slowed_processing"] = self._clip01(
            0.40 * latents["white_matter_injury"]
            + 0.25 * latents["frontosubcortical_disconnect"]
            + 0.15 * regional_state["thalamus"]
        )
        symptoms["attentional_deficit"] = self._clip01(
            0.30 * latents["white_matter_injury"]
            + 0.25 * latents["frontosubcortical_disconnect"]
            + 0.15 * symptoms["delirium"]
            + 0.10 * regional_state["thalamus"]
        )
        symptoms["executive_dysfunction"] = self._clip01(
            0.35 * latents["frontosubcortical_disconnect"]
            + 0.20 * latents["white_matter_injury"]
            + 0.15 * latents["basal_ganglia_thalamic_burden"]
        )
        symptoms["parkinsonism_dystonia"] = self._clip01(
            0.35 * regional_state["putamen"]
            + 0.35 * regional_state["globus_pallidus"]
            + 0.10 * regional_state["thalamus"]
            + 0.10 * inputs["overdose_hypoxia"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["acute_delirious_intoxication"] = self._clip01(
            0.30 * symptoms["delirium"]
            + 0.20 * symptoms["disorientation"]
            + 0.15 * symptoms["dizziness"]
            + 0.15 * symptoms["irritability_belligerence"]
            + 0.10 * symptoms["slurred_speech"]
        )
        phenotypes["hypoxic_excitotoxic_crisis"] = self._clip01(
            0.30 * symptoms["stupor_coma"]
            + 0.25 * symptoms["respiratory_depression"]
            + 0.20 * symptoms["seizures"]
            + 0.15 * latents["excitotoxicity"]
        )
        phenotypes["chronic_leukoencephalopathy_profile"] = self._clip01(
            0.25 * symptoms["slowed_processing"]
            + 0.25 * symptoms["attentional_deficit"]
            + 0.20 * symptoms["executive_dysfunction"]
            + 0.20 * symptoms["memory_impairment"]
            + 0.10 * latents["white_matter_injury"]
        )
        phenotypes["subcortical_motor_profile"] = self._clip01(
            0.30 * symptoms["parkinsonism_dystonia"]
            + 0.25 * symptoms["ataxia"]
            + 0.20 * symptoms["slurred_speech"]
            + 0.15 * latents["basal_ganglia_thalamic_burden"]
        )
        phenotypes["overall_neurotoxicity"] = self._clip01(
            0.25 * latents["toxic_encephalopathy"]
            + 0.25 * latents["oxidative_stress"]
            + 0.20 * latents["white_matter_injury"]
            + 0.15 * latents["basal_ganglia_thalamic_burden"]
            + 0.10 * latents["hippocampal_memory_burden"]
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        if self._pmap is None:
            with siibra.QUIET:
                self._pmap = siibra.get_map(
                    parcellation=self.parcellation_spec,
                    space=self.assignment_space,
                    maptype="statistical",
                )

        point = siibra.Point(tuple(float(x) for x in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        sort_priority = [
            "map value",
            "value",
            "correlation",
            "contains",
            "contained",
            "intersection over union",
        ]
        lower_cols = {str(c).lower(): c for c in assignments.columns}
        for candidate in sort_priority:
            if candidate in lower_cols:
                assignments = assignments.sort_values(lower_cols[candidate], ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str):
        region = self.region_objects.get(node_key)
        if region is None:
            candidates = self.region_candidates.get(node_key)
            if not candidates:
                return None
            region = self._resolve_region(candidates)
            if region is None:
                return None

        try:
            mask = region.get_regional_mask(space=self.assignment_space, maptype="labelled")
            return mask.fetch() if hasattr(mask, "fetch") else mask
        except Exception:
            pass

        try:
            return region.fetch_regional_map(space=self.assignment_space, maptype="labelled")
        except Exception:
            return None


if __name__ == "__main__":
    if siibra is None:
        print(
            "siibra is not installed in this environment. "
            "Install siibra-python to run the atlas-backed parts of this scaffold."
        )
    else:
        model = InhalantIntoxicationModel()
        bundle = model.build(connectivity_rows=10)

        print("\n=== Nodes ===")
        print(
            bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]]
            .fillna("")
            .to_string(index=False)
        )

        print("\n=== Edges (first 12) ===")
        print(bundle["edges"].head(12).to_string(index=False))

        print("\n=== Region suggestions for 'thalamus' ===")
        print(model.suggest_regions("thalamus").head(10).to_string(index=False))

        print("\n=== Example receptor / gene / connectivity tables ===")
        for region_key in ("hippocampus", "thalamus", "putamen", "globus_pallidus"):
            if region_key in bundle["regions"]:
                print(f"\n[{region_key}] receptor rows: {len(bundle['receptors'][region_key])}")
                print(f"[{region_key}] gene rows: {len(bundle['genes'][region_key])}")
                print(f"[{region_key}] connectivity rows: {len(bundle['connectivity_profiles'][region_key])}")

        print("\n=== Example simulation ===")
        sim = model.simulate(
            acute_exposure_intensity=0.85,
            chronic_exposure_burden=0.65,
            overdose_hypoxia=0.40,
            genetic_vulnerability=0.45,
            stress_reactivity=0.55,
            psychotomimetic_liability=0.35,
            medical_stabilization=0.30,
            recovery_support=0.20,
        )
        for name, series in sim.items():
            print(f"\n{name.upper()}")
            print(series.sort_values(ascending=False).to_string())

        print("\n=== Example MNI assignment ===")
        try:
            print(model.assign_mni_point((-24, -18, -12)).head(10).to_string(index=False))
        except Exception as exc:
            print(f"MNI assignment example skipped: {exc}")

        # Example region-mask retrieval:
        # hippocampal_mask = model.region_mask("hippocampus")
        # if hippocampal_mask is not None:
        #     print(type(hippocampal_mask))

    For retrieving microarray data, siibra connects to the web API of
    the Allen Brain Atlas (© 2015 Allen Institute for Brain Science),
    available from https://brain-map.org/api/index.html. Any use of the
    microarray data needs to be in accordance with their terms of use,
    as specified at https://alleninstitute.org/legal/terms-use/.
    

=== Nodes ===
                               key      node_type                                   atlas_region                            feature_summary
          acute_exposure_intensity          input                                                                                          
           chronic_exposure_burden          input                                                                                          
                  overdose_hypoxia          input                                                                                          
             genetic_vulnerability          input                                                                                          
                 stress_reactivity          input                                                                                          
         psychotomimetic_liability          input                                                                                          
             medical_stabilization          input                                                                                          
                  recovery_support          input                                                                                          
                       hippocampus         region                          DG (Hippocampus) left receptors=yes; genes=yes; connectivity=yes
                          thalamus         region               ZI (Thalamus, zona incerta) left  receptors=no; genes=yes; connectivity=yes
                           putamen         region FuP (Ventral Striatum, Fundus of Putamen) left  receptors=no; genes=yes; connectivity=yes
                   globus_pallidus         region                     VP (Ventral Pallidum) left  receptors=no; genes=yes; connectivity=yes
              toxic_encephalopathy latent_biology                                                                                          
        serotonergic_dysregulation latent_biology                                                                                          
dopamine_gaba_glutamate_disruption latent_biology                                                                                          
                  oxidative_stress latent_biology                                                                                          
                    excitotoxicity latent_biology                                                                                          
      mitochondrial_energy_failure latent_biology                                                                                          
               white_matter_injury latent_biology                                                                                          
      frontosubcortical_disconnect latent_biology                                                                                          
     basal_ganglia_thalamic_burden latent_biology                                                                                          
         hippocampal_memory_burden latent_biology                                                                                          
                         dizziness        symptom                                                                                          
                    disorientation        symptom                                                                                          
                            ataxia        symptom                                                                                          
                    slurred_speech        symptom                                                                                          
                          headache        symptom                                                                                          
         irritability_belligerence        symptom                                                                                          
                          delirium        symptom                                                                                          
                       stupor_coma        symptom                                                                                          
                          seizures        symptom                                                                                          
            respiratory_depression        symptom                                                                                          
                 memory_impairment        symptom                                                                                          
                 slowed_processing        symptom                                                                                          
               attentional_deficit        symptom                                                                                          
             executive_dysfunction        symptom                                                                                          
             parkinsonism_dystonia        symptom                                                                                          

=== Edges (first 12) ===
                            source                             target                                                    relation inhalant_change  weight
          acute_exposure_intensity               toxic_encephalopathy                drives acute diffuse toxic brain dysfunction       increased    0.55
                  overdose_hypoxia               toxic_encephalopathy                        worsens acute encephalopathic burden       increased    0.25
          acute_exposure_intensity         serotonergic_dysregulation       perturbs serotonin-linked perception, mood, and sleep       increased    0.35
         psychotomimetic_liability         serotonergic_dysregulation             amplifies psychedelic-like 5-HT-related effects       increased    0.20
          acute_exposure_intensity dopamine_gaba_glutamate_disruption acutely disrupts reward, inhibition, and excitation balance       increased    0.30
           chronic_exposure_burden                   oxidative_stress adds cumulative free-radical burden from solvent metabolism       increased    0.25
                  overdose_hypoxia                   oxidative_stress                triggers additional hypoxic oxidative injury       increased    0.30
                  oxidative_stress       mitochondrial_energy_failure                          impairs cellular energy production       increased    0.35
                  overdose_hypoxia                     excitotoxicity                  promotes glutamate-driven calcium overload       increased    0.35
dopamine_gaba_glutamate_disruption                     excitotoxicity              feeds unstable excitatory-inhibitory signaling       increased    0.20
           chronic_exposure_burden                white_matter_injury          drives toxic leukoencephalopathy and demyelination       increased    0.35
                  oxidative_stress                white_matter_injury                    damages myelin and glial support systems       increased    0.25

=== Region suggestions for 'thalamus' ===
                                    name identifier                                parcellation
   Rt (Thalamus, reticular Nucleus) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
        ZI (Thalamus, zona incerta) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
    PUm (Thalamus, medial pulvinar) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
    Li (Thalamus, limitans Nucleus) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
   Po (Thalamus, posterior Nucleus) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
   PUl (Thalamus, lateral pulvinar) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
  PUi (Thalamus, inferior pulvinar) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
  PUa (Thalamus, anterior pulvinar) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
 MD (Thalamus, mediodorsal Nucleus) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)
MV (Thalamus, medioventral Nucleus) left       None Julich-Brain Cytoarchitectonic Atlas (v3.1)

=== Example receptor / gene / connectivity tables ===

[hippocampus] receptor rows: 14
[hippocampus] gene rows: 14
[hippocampus] connectivity rows: 10

[thalamus] receptor rows: 0
[thalamus] gene rows: 14
[thalamus] connectivity rows: 10

[putamen] receptor rows: 0
[putamen] gene rows: 14
[putamen] connectivity rows: 10

[globus_pallidus] receptor rows: 0
[globus_pallidus] gene rows: 14
[globus_pallidus] connectivity rows: 10

=== Example simulation ===

INPUTS
acute_exposure_intensity     0.85
chronic_exposure_burden      0.65
stress_reactivity            0.55
genetic_vulnerability        0.45
overdose_hypoxia             0.40
psychotomimetic_liability    0.35
medical_stabilization        0.30
recovery_support             0.20

LATENTS
toxic_encephalopathy                  0.6150
dopamine_gaba_glutamate_disruption    0.5250
serotonergic_dysregulation            0.5225
basal_ganglia_thalamic_burden         0.5082
oxidative_stress                      0.4800
hippocampal_memory_burden             0.4548
frontosubcortical_disconnect          0.4364
white_matter_injury                   0.4354
excitotoxicity                        0.4050
mitochondrial_energy_failure          0.3893

REGIONAL_STATE
putamen            0.5591
globus_pallidus    0.5366
hippocampus        0.5245
thalamus           0.5003

SYMPTOMS
parkinsonism_dystonia        0.4735
delirium                     0.4645
dizziness                    0.4416
respiratory_depression       0.4307
ataxia                       0.4234
disorientation               0.4133
irritability_belligerence    0.3796
attentional_deficit          0.3594
slowed_processing            0.3583
memory_impairment            0.3579
stupor_coma                  0.3518
seizures                     0.3160
executive_dysfunction        0.3160
headache                     0.3060
slurred_speech               0.2982

PHENOTYPES
overall_neurotoxicity                  0.4825
subcortical_motor_profile              0.3838
acute_delirious_intoxication           0.3750
chronic_leukoencephalopathy_profile    0.3577
hypoxic_excitotoxic_crisis             0.3372

=== Example MNI assignment ===
 input structure              centroid  volume                                     region  map value
               0 (-24.0, -18.0, -12.0)     196       Frontal-to-Temporal-II (GapMap) left   0.486425
               0 (-24.0, -18.0, -12.0)     172                    CGL (Metathalamus) left   0.191584
               0 (-24.0, -18.0, -12.0)      24                     CA3 (Hippocampus) left   0.025836
               0 (-24.0, -18.0, -12.0)     100                        VTM (Amygdala) left   0.008757
               0 (-24.0, -18.0, -12.0)      23                     CA2 (Hippocampus) left   0.000112
               0 (-24.0, -18.0, -12.0)     128                         CM (Amygdala) left   0.000054
               0 (-24.0, -18.0, -12.0)      26                      DG (Hippocampus) left   0.000035
               0 (-24.0, -18.0, -12.0)     119                Ch 4 (Basal Forebrain) left   0.000003
               0 (-24.0, -18.0, -12.0)      92 Subc (Hippocampus, Subicular complex) left   0.000001
