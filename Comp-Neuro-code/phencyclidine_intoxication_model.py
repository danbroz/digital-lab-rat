# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Phencyclidine Intoxication atlas-grounded siibra scaffold.

This script translates a chapter-level discussion of phencyclidine (PCP)
intoxication into a transparent, research-oriented mechanistic graph. The
chapter emphasizes that PCP intoxication reflects a broad disruption of CNS
function rather than a single isolated mechanism. Key themes include:

- postsynaptic NMDA receptor blockade,
- dopamine reuptake inhibition with mesolimbic dopamine excess,
- lesser norepinephrine and serotonin dysregulation,
- sigma-1 receptor interactions,
- pharmacogenetic variability in medication metabolism,
- frontotemporal and medial temporal dysfunction,
- cortical association-area disturbance underlying derealization and
  depersonalization,
- potential developmental vulnerability during adolescence.

Important:
- This is a research scaffold, not a diagnostic or treatment tool.
- The simulator is a transparent heuristic model, not a validated disease model.
- Higher simulated values indicate greater intoxication burden, dysregulation,
  or symptom pressure unless explicitly noted otherwise.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra
except Exception as exc:  # pragma: no cover - environment dependent
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - environment dependent
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_PCP_GENE_PANEL = [
    "GRIN1",
    "GRIN2A",
    "GRIN2B",
    "SLC6A3",
    "DRD2",
    "SLC6A2",
    "SLC6A4",
    "HTR2A",
    "SIGMAR1",
    "COMT",
    "BDNF",
    "CYP2D6",
]


class PhencyclidineIntoxicationModel:
    """
    Atlas-grounded research scaffold for PCP intoxication.

    The chapter is strongly systems-level. Accordingly, this scaffold combines a
    few conservative atlas anchors with explicit proxy nodes for mesolimbic,
    frontotemporal, and association-cortex systems that may vary by siibra
    environment and parcellation label availability.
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
                "siibra is required to use this scaffold. Install it in your Python "
                "environment before running the model."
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
            "pfc_control": [
                "Area 9/46d left",
                "Area 46 left",
                "middle frontal gyrus left",
                "dorsolateral prefrontal cortex",
                "prefrontal cortex",
            ],
            "temporal_association_cortex_proxy": [
                "Area TGd left",
                "superior temporal gyrus left",
                "middle temporal gyrus left",
                "temporal cortex",
                "temporal lobe",
            ],
            "hippocampus": [
                "CA1 left",
                "Subiculum left",
                "hippocampus left",
                "hippocampus",
            ],
            "ventral_striatum_proxy": [
                "Nucleus accumbens left",
                "ventral striatum",
                "accumbens",
                "striatum",
            ],
            "association_cortex_proxy": [
                "Inferior parietal lobule left",
                "Area PGp left",
                "precuneus left",
                "association cortex",
                "parietal association cortex",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "pfc_control": (
                "Proxy for frontal-lobe executive and reality-testing circuitry implicated in PCP-related thought "
                "disorder and psychosis."
            ),
            "temporal_association_cortex_proxy": (
                "Proxy for temporal-lobe and frontotemporal language/perceptual circuitry implicated in psychosis "
                "and disorganized thought."
            ),
            "hippocampus": (
                "Medial temporal memory circuitry implicated by the chapter's emphasis on amnesia during intoxication."
            ),
            "ventral_striatum_proxy": (
                "Proxy for mesolimbic dopaminergic incentive-salience circuitry linked to reinforcement and psychosis."
            ),
            "association_cortex_proxy": (
                "Proxy for cortical association areas involved in sensory integration, depersonalization, and derealization."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "acute_pcp_exposure": (
                "Current intoxication load from PCP exposure that drives the acute pharmacological syndrome."
            ),
            "chronic_pcp_exposure_load": (
                "Repeated or sustained PCP exposure increasing prolonged circuit stress and maladaptive adaptation."
            ),
            "poor_metabolizer_liability": (
                "Pharmacogenetic or physiological liability for slower PCP clearance and longer effective exposure."
            ),
            "adolescent_neuroplastic_sensitivity": (
                "Developmental vulnerability of the adolescent brain to activity-dependent circuit disruption."
            ),
            "metabolic_clearance_support": (
                "Protective effective medication clearance reducing peak duration and total intoxication burden."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "prolonged_exposure_burden": (
                "Persistence of effective PCP exposure due to dose burden, repeated use, and slower metabolism."
            ),
            "nmda_receptor_blockade": (
                "Core dissociative mechanism produced by PCP blockade of postsynaptic NMDA receptors."
            ),
            "dopamine_reuptake_inhibition": (
                "Inhibition of dopamine transport that increases synaptic dopamine and psychostimulant pressure."
            ),
            "serotonergic_perceptual_modulation": (
                "Serotonergic perturbation contributing to hallucinogenic and perceptual-distorting effects."
            ),
            "noradrenergic_sympathomimetic_drive": (
                "Norepinephrine-linked autonomic drive underlying tachycardia and hypertension."
            ),
            "sigma1_receptor_modulation": (
                "Sigma-1 receptor interaction that may shape psychotomimetic and neuroplastic effects."
            ),
            "mesolimbic_dopamine_surplus": (
                "Mesolimbic dopamine excess amplifying salience, reinforcement, paranoia, and delusional pressure."
            ),
            "frontotemporal_circuit_dysfunction": (
                "Disruption of frontotemporal circuits supporting reality testing, executive control, and language."
            ),
            "medial_temporal_memory_disruption": (
                "Hippocampal and medial temporal dysfunction contributing to amnesia during intoxication."
            ),
            "cortical_association_detachment": (
                "Association-cortex integration failure contributing to depersonalization and derealization."
            ),
            "maladaptive_neuroplasticity": (
                "Potential longer-term circuit remodeling risk, especially with adolescent and repeated exposure."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "agitation_delirium": (
                "Agitation and delirium that helped curtail PCP's anesthetic use and complicate acute diagnosis."
            ),
            "psychosis_paranoia_delusions": (
                "Paranoid, delusional, or schizophrenia-like psychotic features emerging during intoxication."
            ),
            "hallucinations_perceptual_distortion": (
                "Visual or auditory hallucinations and broader perceptual distortion."
            ),
            "disorganized_thought_speech": (
                "Thought disorder and disorganized speech arising from frontotemporal dysfunction."
            ),
            "amnesia": (
                "Memory gap for the intoxication period linked to medial temporal disruption."
            ),
            "depersonalization_derealization": (
                "Dissociative detachment from self and reality."
            ),
            "tachycardia_hypertension": (
                "Sympathomimetic autonomic syndrome with tachycardia and hypertension."
            ),
            "persistent_cognitive_vulnerability": (
                "Longer-horizon cognitive vulnerability linked to repeated exposure and developmental plasticity disruption."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_pcp_exposure",
                "target": "prolonged_exposure_burden",
                "relation": "raises the effective acute intoxication burden",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "chronic_pcp_exposure_load",
                "target": "prolonged_exposure_burden",
                "relation": "adds cumulative exposure and extends overall circuit burden",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "poor_metabolizer_liability",
                "target": "prolonged_exposure_burden",
                "relation": "slows effective clearance and lengthens intoxication pressure",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "metabolic_clearance_support",
                "target": "prolonged_exposure_burden",
                "relation": "reduces the duration and intensity of effective exposure",
                "pcp_intoxication_change": "decreased",
            },
            {
                "source": "prolonged_exposure_burden",
                "target": "nmda_receptor_blockade",
                "relation": "extends NMDA antagonism across brain networks",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "prolonged_exposure_burden",
                "target": "dopamine_reuptake_inhibition",
                "relation": "prolongs DAT inhibition and dopaminergic excess",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "prolonged_exposure_burden",
                "target": "serotonergic_perceptual_modulation",
                "relation": "extends serotonergic perturbation contributing to perceptual distortion",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "prolonged_exposure_burden",
                "target": "noradrenergic_sympathomimetic_drive",
                "relation": "prolongs sympathomimetic autonomic activation",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "prolonged_exposure_burden",
                "target": "sigma1_receptor_modulation",
                "relation": "extends sigma-1 interaction with downstream signaling effects",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "dopamine_reuptake_inhibition",
                "target": "mesolimbic_dopamine_surplus",
                "relation": "raises mesolimbic dopamine transmission and salience pressure",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "nmda_receptor_blockade",
                "target": "frontotemporal_circuit_dysfunction",
                "relation": "disorganizes frontotemporal processing relevant to psychosis and language",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_surplus",
                "target": "frontotemporal_circuit_dysfunction",
                "relation": "adds salience-driven psychotic pressure onto frontotemporal systems",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "nmda_receptor_blockade",
                "target": "medial_temporal_memory_disruption",
                "relation": "weakens hippocampal-dependent memory formation during intoxication",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "nmda_receptor_blockade",
                "target": "cortical_association_detachment",
                "relation": "impairs sensory integration and cohesive self-representation",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "serotonergic_perceptual_modulation",
                "target": "cortical_association_detachment",
                "relation": "adds hallucinogenic and perceptual-distorting effects to association processing",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "sigma1_receptor_modulation",
                "target": "cortical_association_detachment",
                "relation": "may amplify psychotomimetic signaling and detachment-like effects",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "chronic_pcp_exposure_load",
                "target": "maladaptive_neuroplasticity",
                "relation": "increases risk of lasting circuit alteration from repeated use",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "adolescent_neuroplastic_sensitivity",
                "target": "maladaptive_neuroplasticity",
                "relation": "raises vulnerability of synaptic pruning and refinement processes",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "nmda_receptor_blockade",
                "target": "maladaptive_neuroplasticity",
                "relation": "interferes with activity-dependent plasticity and circuit refinement",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "frontotemporal_circuit_dysfunction",
                "target": "pfc_control",
                "relation": "raises dysfunction burden in frontal executive and reality-testing circuitry",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "frontotemporal_circuit_dysfunction",
                "target": "temporal_association_cortex_proxy",
                "relation": "raises dysfunction burden in temporal perceptual-language circuitry",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "medial_temporal_memory_disruption",
                "target": "hippocampus",
                "relation": "raises dysfunction burden in hippocampal memory circuitry",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_surplus",
                "target": "ventral_striatum_proxy",
                "relation": "raises dysfunction burden in mesolimbic salience and reinforcement circuitry",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "cortical_association_detachment",
                "target": "association_cortex_proxy",
                "relation": "raises dysfunction burden in multimodal association cortex",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "agitation_delirium",
                "relation": "executive and reality-testing failure contributes to agitation and delirium",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "ventral_striatum_proxy",
                "target": "psychosis_paranoia_delusions",
                "relation": "mesolimbic salience overload contributes to paranoia and delusions",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "psychosis_paranoia_delusions",
                "relation": "frontal reality-testing dysfunction supports psychosis emergence",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "temporal_association_cortex_proxy",
                "target": "hallucinations_perceptual_distortion",
                "relation": "temporal perceptual-language dysfunction contributes to hallucinations",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "association_cortex_proxy",
                "target": "hallucinations_perceptual_distortion",
                "relation": "association-cortex dysintegration amplifies perceptual distortion",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "temporal_association_cortex_proxy",
                "target": "disorganized_thought_speech",
                "relation": "frontotemporal language-network dysfunction contributes to disorganized thought and speech",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "disorganized_thought_speech",
                "relation": "executive disorganization worsens coherence of thought and language",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "amnesia",
                "relation": "medial temporal dysfunction produces memory gaps for intoxication",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "association_cortex_proxy",
                "target": "depersonalization_derealization",
                "relation": "sensory integration failure contributes to detachment from self and reality",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "noradrenergic_sympathomimetic_drive",
                "target": "tachycardia_hypertension",
                "relation": "drives the sympathomimetic autonomic syndrome",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "maladaptive_neuroplasticity",
                "target": "persistent_cognitive_vulnerability",
                "relation": "raises the risk of longer-term cognitive and psychiatric vulnerability",
                "pcp_intoxication_change": "increased",
            },
            {
                "source": "frontotemporal_circuit_dysfunction",
                "target": "persistent_cognitive_vulnerability",
                "relation": "adds enduring circuit stress when exposure is repeated or developmentally timed",
                "pcp_intoxication_change": "increased",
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

        out: List[Any] = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if "julich" in str(parc_name).lower():
                out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {
            "prefrontal cortex",
            "temporal cortex",
            "hippocampus",
            "striatum",
            "association cortex",
            "parietal cortex",
        } else 0
        proxy_penalty = 1 if "proxy" in name else 0
        return (left_bonus, right_penalty, generic_penalty, proxy_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        for spec in candidates:
            try:
                region = self.atlas.get_region(spec, parcellation=self.parcellation)
                if region is not None:
                    return region
            except Exception:
                pass
            try:
                region = self.parcellation.get_region(spec)
                if region is not None:
                    return region
            except Exception:
                pass
            matches = self._julich_matches(spec)
            if matches:
                return sorted(matches, key=self._region_rank)[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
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
            rows.append(
                {
                    "name": row[0],
                    "identifier": row[1],
                    "parcellation": row[2],
                }
            )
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
        centroid_xyz = tuple(float(v) for v in centroid) if centroid is not None else None
        volume = getattr(main, "volume", None)
        volume_mm3 = float(volume) if volume is not None else None
        return centroid_xyz, volume_mm3

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()

        for feat in feats:
            try:
                df = feat.data.copy().reset_index()
                if "index" in df.columns and "receptor" not in df.columns:
                    df = df.rename(columns={"index": "receptor"})
                return df
            except Exception:
                continue
        return pd.DataFrame()

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("gene"), gene=list(genes))
        if not feats:
            return pd.DataFrame()

        for feat in feats:
            try:
                df = feat.data.copy()
            except Exception:
                continue
            lower_cols = {str(c).lower(): c for c in df.columns}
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

        return pd.DataFrame()

    def _deduplicate_connectivity_matrix(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize connectivity labels to names and average duplicate row/column
        labels. Some siibra connectivity matrices expose repeated labels, which
        makes label-based selection return DataFrames instead of scalars.
        """
        if matrix.empty:
            return matrix

        out = matrix.copy()
        out.index = [self._name_of(x) for x in out.index]
        out.columns = [self._name_of(x) for x in out.columns]
        out = out.apply(pd.to_numeric, errors="coerce")

        if not out.index.is_unique:
            out = out.groupby(level=0, sort=False).mean()
        if not out.columns.is_unique:
            out = out.T.groupby(level=0, sort=False).mean().T
        return out

    @staticmethod
    def _connectivity_selection_to_series(selection: Any, axis: str) -> pd.Series:
        if isinstance(selection, pd.DataFrame):
            series = selection.mean(axis=0 if axis == "index" else 1)
        elif isinstance(selection, pd.Series):
            series = selection
        else:
            return pd.Series(dtype=float)
        return pd.to_numeric(series, errors="coerce").dropna()

    @staticmethod
    def _connectivity_selection_to_scalar(selection: Any) -> Optional[float]:
        if isinstance(selection, pd.DataFrame):
            stacked = selection.stack(dropna=True)
            numeric = pd.to_numeric(stacked, errors="coerce").dropna()
            if numeric.empty:
                return None
            return float(numeric.mean())
        if isinstance(selection, pd.Series):
            numeric = pd.to_numeric(selection, errors="coerce").dropna()
            if numeric.empty:
                return None
            return float(numeric.mean())
        try:
            value = float(selection)
        except Exception:
            return None
        return None if pd.isna(value) else value

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next((f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort), feats[0])

        try:
            data = getattr(compound, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = self._deduplicate_connectivity_matrix(data)
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            data = getattr(compound[0], "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = self._deduplicate_connectivity_matrix(data)
            else:
                self._connectivity_matrix = pd.DataFrame()
        except Exception:
            self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == region.name]
        if exact:
            return exact[0]
        rn = region.name.lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        return fuzzy[0] if fuzzy else None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        label = self._match_region_label(list(matrix.index), region)
        axis = "index"
        if label is None:
            label = self._match_region_label(list(matrix.columns), region)
            axis = "columns"
        if label is None:
            return pd.DataFrame()

        try:
            selection = matrix.loc[label] if axis == "index" else matrix[label]
            series = self._connectivity_selection_to_series(selection, axis=axis)
            if series.empty:
                return pd.DataFrame()
            if not series.index.is_unique:
                series = series.groupby(level=0, sort=False).mean()
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return pairwise connectivity values among the scaffold's resolved circuit nodes.
        Missing or unresolved regions are skipped.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        matched_rows: Dict[str, Any] = {}
        matched_cols: Dict[str, Any] = {}

        for key, region in self.region_objects.items():
            row_label = self._match_region_label(list(matrix.index), region)
            col_label = self._match_region_label(list(matrix.columns), region)
            if row_label is not None:
                matched_rows[key] = row_label
            if col_label is not None:
                matched_cols[key] = col_label

        keys = list(self.region_objects.keys())
        for src in keys:
            for dst in keys:
                if src == dst:
                    continue
                row_label = matched_rows.get(src)
                col_label = matched_cols.get(dst)
                if row_label is None or col_label is None:
                    continue
                try:
                    selection = matrix.loc[row_label, col_label]
                except Exception:
                    continue
                value = self._connectivity_selection_to_scalar(selection)
                if value is None:
                    continue
                rows.append(
                    {
                        "source_key": src,
                        "source_region": self.region_objects[src].name,
                        "target_key": dst,
                        "target_region": self.region_objects[dst].name,
                        "value": value,
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_PCP_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> dict:
        """
        Build the atlas-grounded graph and collect multimodal summaries.
        """
        nodes: List[Dict[str, Any]] = []
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self._connectivity_matrix = None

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
            desc = self.region_descriptions.get(key, "Atlas-backed circuit node")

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
                        "description": f"{desc} Unresolved in this siibra environment; keep as an explicit proxy.",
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
                    "description": desc,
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

    def simulate(
        self,
        acute_pcp_exposure: float = 0.72,
        chronic_pcp_exposure_load: float = 0.35,
        poor_metabolizer_liability: float = 0.40,
        adolescent_neuroplastic_sensitivity: float = 0.30,
        metabolic_clearance_support: float = 0.45,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator for the scaffold.

        Inputs are clipped to 0..1. Protective variables subtract from burden.
        The calculation is acyclic:
            inputs -> latent biology -> regional burden -> symptoms -> phenotypes
        """
        inputs = {
            "acute_pcp_exposure": self._clip01(acute_pcp_exposure),
            "chronic_pcp_exposure_load": self._clip01(chronic_pcp_exposure_load),
            "poor_metabolizer_liability": self._clip01(poor_metabolizer_liability),
            "adolescent_neuroplastic_sensitivity": self._clip01(adolescent_neuroplastic_sensitivity),
            "metabolic_clearance_support": self._clip01(metabolic_clearance_support),
        }

        latents = {
            "prolonged_exposure_burden": self._clip01(
                0.48 * inputs["acute_pcp_exposure"]
                + 0.18 * inputs["chronic_pcp_exposure_load"]
                + 0.22 * inputs["poor_metabolizer_liability"]
                - 0.26 * inputs["metabolic_clearance_support"]
            ),
        }

        latents["nmda_receptor_blockade"] = self._clip01(
            0.62 * latents["prolonged_exposure_burden"]
            + 0.10 * inputs["acute_pcp_exposure"]
            + 0.08 * inputs["chronic_pcp_exposure_load"]
        )
        latents["dopamine_reuptake_inhibition"] = self._clip01(
            0.52 * latents["prolonged_exposure_burden"]
            + 0.12 * inputs["acute_pcp_exposure"]
            - 0.06 * inputs["metabolic_clearance_support"]
        )
        latents["serotonergic_perceptual_modulation"] = self._clip01(
            0.38 * latents["prolonged_exposure_burden"]
            + 0.18 * latents["nmda_receptor_blockade"]
            + 0.10 * inputs["acute_pcp_exposure"]
            - 0.06 * inputs["metabolic_clearance_support"]
        )
        latents["noradrenergic_sympathomimetic_drive"] = self._clip01(
            0.44 * latents["prolonged_exposure_burden"]
            + 0.16 * inputs["acute_pcp_exposure"]
            + 0.10 * latents["dopamine_reuptake_inhibition"]
            - 0.08 * inputs["metabolic_clearance_support"]
        )
        latents["sigma1_receptor_modulation"] = self._clip01(
            0.30 * latents["prolonged_exposure_burden"]
            + 0.14 * inputs["acute_pcp_exposure"]
            + 0.10 * inputs["chronic_pcp_exposure_load"]
        )
        latents["mesolimbic_dopamine_surplus"] = self._clip01(
            0.54 * latents["dopamine_reuptake_inhibition"]
            + 0.14 * latents["nmda_receptor_blockade"]
            + 0.10 * inputs["acute_pcp_exposure"]
            - 0.06 * inputs["metabolic_clearance_support"]
        )
        latents["frontotemporal_circuit_dysfunction"] = self._clip01(
            0.34 * latents["nmda_receptor_blockade"]
            + 0.26 * latents["mesolimbic_dopamine_surplus"]
            + 0.16 * latents["serotonergic_perceptual_modulation"]
            + 0.08 * latents["sigma1_receptor_modulation"]
            + 0.06 * inputs["chronic_pcp_exposure_load"]
        )
        latents["medial_temporal_memory_disruption"] = self._clip01(
            0.42 * latents["nmda_receptor_blockade"]
            + 0.18 * latents["frontotemporal_circuit_dysfunction"]
            + 0.10 * latents["serotonergic_perceptual_modulation"]
            + 0.08 * inputs["acute_pcp_exposure"]
        )
        latents["cortical_association_detachment"] = self._clip01(
            0.34 * latents["nmda_receptor_blockade"]
            + 0.24 * latents["serotonergic_perceptual_modulation"]
            + 0.12 * latents["sigma1_receptor_modulation"]
            + 0.12 * latents["frontotemporal_circuit_dysfunction"]
        )
        latents["maladaptive_neuroplasticity"] = self._clip01(
            0.28 * inputs["chronic_pcp_exposure_load"]
            + 0.28 * inputs["adolescent_neuroplastic_sensitivity"]
            + 0.22 * latents["nmda_receptor_blockade"]
            + 0.12 * latents["sigma1_receptor_modulation"]
            - 0.08 * inputs["metabolic_clearance_support"]
        )

        regional_state = {
            "pfc_control": self._clip01(
                0.50 * latents["frontotemporal_circuit_dysfunction"]
                + 0.18 * latents["mesolimbic_dopamine_surplus"]
                + 0.10 * latents["nmda_receptor_blockade"]
            ),
            "temporal_association_cortex_proxy": self._clip01(
                0.42 * latents["frontotemporal_circuit_dysfunction"]
                + 0.22 * latents["serotonergic_perceptual_modulation"]
                + 0.14 * latents["cortical_association_detachment"]
            ),
            "hippocampus": self._clip01(
                0.56 * latents["medial_temporal_memory_disruption"]
                + 0.12 * latents["nmda_receptor_blockade"]
                + 0.08 * inputs["acute_pcp_exposure"]
            ),
            "ventral_striatum_proxy": self._clip01(
                0.56 * latents["mesolimbic_dopamine_surplus"]
                + 0.14 * latents["dopamine_reuptake_inhibition"]
                + 0.08 * latents["sigma1_receptor_modulation"]
            ),
            "association_cortex_proxy": self._clip01(
                0.48 * latents["cortical_association_detachment"]
                + 0.18 * latents["serotonergic_perceptual_modulation"]
                + 0.10 * latents["frontotemporal_circuit_dysfunction"]
            ),
        }

        symptoms = {
            "agitation_delirium": self._clip01(
                0.24 * regional_state["pfc_control"]
                + 0.20 * latents["noradrenergic_sympathomimetic_drive"]
                + 0.18 * latents["nmda_receptor_blockade"]
                + 0.14 * latents["mesolimbic_dopamine_surplus"]
                + 0.08 * inputs["acute_pcp_exposure"]
            ),
            "psychosis_paranoia_delusions": self._clip01(
                0.30 * regional_state["ventral_striatum_proxy"]
                + 0.22 * regional_state["pfc_control"]
                + 0.18 * regional_state["temporal_association_cortex_proxy"]
                + 0.16 * latents["mesolimbic_dopamine_surplus"]
                + 0.06 * latents["sigma1_receptor_modulation"]
            ),
            "hallucinations_perceptual_distortion": self._clip01(
                0.28 * regional_state["temporal_association_cortex_proxy"]
                + 0.26 * regional_state["association_cortex_proxy"]
                + 0.20 * latents["serotonergic_perceptual_modulation"]
                + 0.10 * latents["nmda_receptor_blockade"]
            ),
            "disorganized_thought_speech": self._clip01(
                0.28 * regional_state["pfc_control"]
                + 0.26 * regional_state["temporal_association_cortex_proxy"]
                + 0.20 * latents["frontotemporal_circuit_dysfunction"]
                + 0.10 * latents["mesolimbic_dopamine_surplus"]
            ),
            "amnesia": self._clip01(
                0.42 * regional_state["hippocampus"]
                + 0.22 * latents["medial_temporal_memory_disruption"]
                + 0.12 * latents["nmda_receptor_blockade"]
                + 0.08 * inputs["acute_pcp_exposure"]
            ),
            "depersonalization_derealization": self._clip01(
                0.36 * regional_state["association_cortex_proxy"]
                + 0.22 * regional_state["temporal_association_cortex_proxy"]
                + 0.18 * latents["cortical_association_detachment"]
                + 0.10 * latents["nmda_receptor_blockade"]
            ),
            "tachycardia_hypertension": self._clip01(
                0.54 * latents["noradrenergic_sympathomimetic_drive"]
                + 0.14 * inputs["acute_pcp_exposure"]
                + 0.08 * latents["mesolimbic_dopamine_surplus"]
            ),
            "persistent_cognitive_vulnerability": self._clip01(
                0.34 * latents["maladaptive_neuroplasticity"]
                + 0.24 * latents["frontotemporal_circuit_dysfunction"]
                + 0.18 * inputs["chronic_pcp_exposure_load"]
                + 0.12 * inputs["adolescent_neuroplastic_sensitivity"]
            ),
        }

        phenotypes = {
            "psychosis_vulnerable_intoxication": self._clip01(
                (
                    symptoms["psychosis_paranoia_delusions"]
                    + symptoms["hallucinations_perceptual_distortion"]
                    + symptoms["disorganized_thought_speech"]
                    + symptoms["agitation_delirium"]
                ) / 4.0
            ),
            "dissociative_amnestic_intoxication": self._clip01(
                (
                    symptoms["amnesia"]
                    + symptoms["depersonalization_derealization"]
                    + symptoms["hallucinations_perceptual_distortion"]
                ) / 3.0
            ),
            "sympathomimetic_intoxication_load": self._clip01(
                (
                    symptoms["tachycardia_hypertension"]
                    + symptoms["agitation_delirium"]
                    + latents["noradrenergic_sympathomimetic_drive"]
                ) / 3.0
            ),
            "developmental_circuit_risk": self._clip01(
                (
                    symptoms["persistent_cognitive_vulnerability"]
                    + latents["maladaptive_neuroplasticity"]
                    + inputs["adolescent_neuroplastic_sensitivity"]
                    + inputs["chronic_pcp_exposure_load"]
                ) / 4.0
            ),
        }

        return {
            "inputs": pd.Series(inputs, name="inputs"),
            "latents": pd.Series(latents, name="latents"),
            "regional_state": pd.Series(regional_state, name="regional_state"),
            "symptoms": pd.Series(symptoms, name="symptoms"),
            "phenotypes": pd.Series(phenotypes, name="phenotypes"),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Assign an MNI coordinate to Julich regions using a statistical map.
        """
        if self._pmap is None:
            try:
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )
            except Exception:
                with siibra.QUIET:
                    self._pmap = self.atlas.get_map(
                        parcellation=self.parcellation,
                        space=self.atlas.get_space(self.assignment_space),
                        maptype="statistical",
                    )

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break

        if "region" in assignments.columns:
            assignments = assignments.copy()
            assignments["region"] = assignments["region"].map(self._name_of)
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str):
        """
        Return a regional mask object for a resolved region node.

        Call `.fetch()` on the returned object to obtain the underlying image.
        Returns None for unresolved nodes.
        """
        region = self.region_objects.get(node_key)
        if region is None:
            return None
        try:
            return region.get_regional_mask(space=self.assignment_space, maptype="labelled")
        except Exception:
            try:
                return region.get_regional_mask(space=self.space, maptype="labelled")
            except Exception:
                return None


if __name__ == "__main__":
    if siibra is None:
        print(
            "siibra is not installed in this environment. Install siibra, then rerun "
            "this script to build the atlas-grounded PCP intoxication scaffold."
        )
        raise SystemExit(0)

    model = PhencyclidineIntoxicationModel()
    built = model.build(connectivity_rows=10)

    print("\n=== NODES ===")
    print(built["nodes"][["key", "node_type", "label", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== EDGES ===")
    print(built["edges"][["source", "target", "relation", "pcp_intoxication_change"]].to_string(index=False))

    print("\n=== REGION RESOLUTION ===")
    if model.region_objects:
        for key, region in model.region_objects.items():
            print(f"{key}: {region.name}")
    else:
        print("No regions resolved in this environment.")

    for node_key in [
        "pfc_control",
        "temporal_association_cortex_proxy",
        "hippocampus",
        "ventral_striatum_proxy",
        "association_cortex_proxy",
    ]:
        receptor_df = built["receptors"].get(node_key, pd.DataFrame())
        gene_df = built["genes"].get(node_key, pd.DataFrame())
        conn_df = built["connectivity_profiles"].get(node_key, pd.DataFrame())

        print(f"\n=== FEATURES: {node_key} ===")
        print("Receptors:")
        print(receptor_df.head().to_string(index=False) if not receptor_df.empty else "<none>")
        print("Genes:")
        print(gene_df.head().to_string(index=False) if not gene_df.empty else "<none>")
        print("Connectivity:")
        print(conn_df.head().to_string(index=False) if not conn_df.empty else "<none>")

    circuit_df = built["circuit_connectivity"]
    print("\n=== CIRCUIT CONNECTIVITY ===")
    print(circuit_df.head(12).to_string(index=False) if not circuit_df.empty else "<none>")

    sim = model.simulate(
        acute_pcp_exposure=0.82,
        chronic_pcp_exposure_load=0.46,
        poor_metabolizer_liability=0.55,
        adolescent_neuroplastic_sensitivity=0.35,
        metabolic_clearance_support=0.28,
    )

    print("\n=== SIMULATION: INPUTS ===")
    print(sim["inputs"].round(3).to_string())
    print("\n=== SIMULATION: LATENTS ===")
    print(sim["latents"].round(3).sort_values(ascending=False).to_string())
    print("\n=== SIMULATION: REGIONAL STATE ===")
    print(sim["regional_state"].round(3).sort_values(ascending=False).to_string())
    print("\n=== SIMULATION: SYMPTOMS ===")
    print(sim["symptoms"].round(3).sort_values(ascending=False).to_string())
    print("\n=== SIMULATION: PHENOTYPES ===")
    print(sim["phenotypes"].round(3).sort_values(ascending=False).to_string())

    # Example coordinate assignment for future use:
    # print(model.assign_mni_point((-30, 20, 30)).head())
    # mask = model.region_mask("hippocampus")
    # if mask is not None:
    #     nii = mask.fetch()
