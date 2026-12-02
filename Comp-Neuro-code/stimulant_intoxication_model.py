# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Stimulant Intoxication.

This script translates a chapter-level biological summary into a transparent
research scaffold. It is not a diagnostic or treatment tool. The model keeps a
simple, inspectable causal flow:

    inputs -> latent biology -> regional state -> symptoms -> phenotype summaries

The motivating chapter emphasizes several interacting mechanisms:
- acute stimulant intoxication reflects dose-dependent monoamine enhancement,
  especially dopamine, norepinephrine, and serotonin,
- cocaine-like transporter blockade, amphetamine-like monoamine release, and
  synthetic-cathinone potency can all feed the same sympathomimetic toxidrome,
- glutamate/GABA imbalance contributes to downstream excitation and seizure risk,
- autonomic and cerebrovascular burden emerges through vasoconstriction and
  hypertensive pressure, which can culminate in ischemic or hemorrhagic stroke,
- frontal hypoperfusion or hypofrontality contributes to impaired executive
  control, agitation, and psychosis vulnerability,
- chronic stimulant exposure can leave longer-lasting receptor/transporter,
  white-matter, frontal, and temporal burden that modulates later intoxication.

Conservative atlas choices:
- the chapter specifically names frontal and temporal lobe abnormalities and
  frontal hypometabolism, so those are represented as PFC and temporal
  association proxies,
- dopamine transporter/receptor adaptation is represented with a conservative
  striatal/basal-ganglia proxy,
- diffuse white-matter injury, vasculitis/RCVS, sympathomimetic autonomic drive,
  and transmitter chemistry remain latent biology rather than being forced into
  overly specific parcels.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import siibra


DEFAULT_GENE_PANEL = [
    "SLC6A3",  # dopamine transporter (DAT)
    "DRD2",    # dopaminergic intoxication and receptor adaptation
    "DRD4",    # impulsivity / stimulant sensitivity context
    "SLC6A2",  # norepinephrine transporter (NET)
    "SLC6A4",  # serotonin transporter
    "COMT",    # catecholamine catabolism / frontal control context
    "MAOA",    # monoamine catabolism
    "GRIN2B",  # excitatory signaling / seizure susceptibility context
    "GABRA1",  # inhibitory tone / seizure-threshold context
    "BCHE",    # cocaine metabolism context
    "CYP2D6",  # stimulant metabolism / toxicokinetic variability context
]


class StimulantIntoxicationModel:
    """
    Research scaffold for Stimulant Intoxication.

    The class interprets the chapter as a mechanistic graph centered on:
    - acute monoamine overflow,
    - sympathomimetic noradrenergic and vascular burden,
    - dopamine-driven euphoria, salience, and psychosis liability,
    - serotonin-linked perceptual and autonomic contribution,
    - glutamate/GABA imbalance and seizure-threshold lowering,
    - frontal hypoperfusion and cognitive-control failure,
    - cerebrovascular crisis risk,
    - chronic transporter/receptor adaptation and anhedonia/tolerance burden.

    The scaffold is intentionally conservative. It uses atlas-backed frontal,
    temporal, and striatal anchors where the chapter supports them and keeps the
    broader chemistry, vascular injury risk, autonomic drive, and diffuse white
    matter burden as latent constructs.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
    ) -> None:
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
                "Area 46 left",
                "Area 9/46d left",
                "Area 9/46v left",
                "middle frontal gyrus",
                "prefrontal cortex",
                "frontal",
            ],
            "temporal_association_proxy": [
                "Area TE 1.0 left",
                "Area TE 1.1 left",
                "Area TE 1.2 left",
                "middle temporal gyrus",
                "superior temporal gyrus",
                "temporal",
            ],
            "basal_ganglia_proxy": [
                "Putamen left",
                "Caudate nucleus left",
                "nucleus accumbens left",
                "putamen",
                "caudate",
                "striatum",
                "basal ganglia",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "stimulant_dose_load": "Overall acute stimulant dose and exposure intensity driving intoxication severity.",
            "cocaine_like_transporter_blockade": "Reuptake-blocking drive that elevates synaptic monoamines, especially relevant to cocaine-like intoxication.",
            "amphetamine_like_release_drive": "Transporter-reversing or monoamine-releasing drive characteristic of amphetamine-like stimulants.",
            "serotonergic_stimulant_load": "Serotonergic contribution to acute intoxication severity, perceptual change, and autonomic instability.",
            "synthetic_cathinone_potency": "High-potency designer-stimulant burden, included to capture agents such as α-PVP or related cathinones.",
            "chronic_stimulant_history": "History of repeated stimulant exposure that can leave structural and receptor-level burden.",
            "genetic_vulnerability": "Inherited liability affecting monoaminergic tone, impulsive temperament, and adverse-response risk.",
            "slow_metabolism_toxicokinetics": "Toxicokinetic liability that prolongs or intensifies exposure through slower metabolism or clearance.",
            "cardiovascular_vulnerability": "Baseline susceptibility to hypertensive, vasoconstrictive, and cerebrovascular complications.",
        }

        self.latent_nodes: Dict[str, str] = {
            "monoamine_overflow": "Acute synaptic overflow of dopamine, norepinephrine, and serotonin caused by stimulant action.",
            "dopaminergic_overdrive": "Dopamine-linked reward, salience, activation, and psychosis pressure during intoxication.",
            "noradrenergic_sympathetic_overdrive": "Sympathomimetic arousal and autonomic escalation driven largely by norepinephrine excess.",
            "serotonergic_pressure": "Serotonergic contribution to perceptual, affective, and autonomic disturbance during intoxication.",
            "glutamate_gaba_excitation_shift": "Net shift toward excitation due to increased glutamatergic pressure and reduced inhibitory restraint.",
            "opioid_reward_modulation": "Endogenous opioid contribution to the rewarding or reinforcing aspects of stimulant effects.",
            "vasoconstrictive_hypertensive_burden": "Acute vasoconstrictive and hypertensive load capable of injuring brain tissue and vessels.",
            "cerebrovascular_crisis_liability": "Risk of ischemic or hemorrhagic brain injury, including RCVS or vasculitic-like vascular crises.",
            "frontal_hypoperfusion_hypofrontality": "Reduced frontal blood flow or metabolism and impaired top-down control during intoxication or chronic exposure.",
            "dopamine_transporter_receptor_adaptation": "Transporter and receptor adaptation in chronic users, contributing to tolerance and anhedonia.",
            "white_matter_toxicity": "Diffuse myelinated-tract burden consistent with toxic leukoencephalopathy or other white-matter injury.",
            "psychosis_liability": "Liability toward paranoia, psychosis, or severe behavioral dyscontrol under stimulant-driven circuit stress.",
            "seizure_threshold_lowering": "Lowered seizure threshold during intoxication due to excessive excitation and insufficient inhibition.",
            "tolerance_anhedonia_pressure": "Chronic reward-system blunting linked to transporter/receptor changes and frontal dysfunction.",
        }

        self.symptom_nodes: Dict[str, str] = {
            "euphoria_activation": "Acute euphoric or activated state associated with stimulant intoxication.",
            "agitation_hypervigilance": "Marked agitation, hyperarousal, or behavioral overactivation.",
            "impaired_judgment_disinhibition": "Reduced executive control, unsafe decision-making, and behavioral disinhibition.",
            "cognitive_perceptual_disturbance": "Disturbance in consciousness, cognition, or perception during intoxication.",
            "paranoia_psychosis": "Paranoia, suspiciousness, or stimulant-induced psychosis-like symptoms.",
            "autonomic_instability": "Tachycardic, hypertensive, or otherwise unstable sympathomimetic physiology.",
            "seizure_risk": "Risk of convulsive events driven by excitation/inhibition imbalance.",
            "stroke_risk": "Risk of acute cerebrovascular accident from vasoconstriction and hypertension.",
            "tolerance_anhedonia_burden": "Longer-term tolerance and anhedonia burden reflected in altered dopamine transporter or receptor function.",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "stimulant_dose_load",
                "target": "monoamine_overflow",
                "relation": "higher acute dose drives broader monoamine elevation",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "cocaine_like_transporter_blockade",
                "target": "monoamine_overflow",
                "relation": "reuptake blockade acutely increases synaptic monoamine concentration",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "amphetamine_like_release_drive",
                "target": "monoamine_overflow",
                "relation": "monoamine release or transporter reversal acutely amplifies catecholamine overflow",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "synthetic_cathinone_potency",
                "target": "monoamine_overflow",
                "relation": "potent designer stimulants intensify the sympathomimetic toxidrome",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "slow_metabolism_toxicokinetics",
                "target": "monoamine_overflow",
                "relation": "slower clearance can prolong medication levels and toxicity",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "monoamine_overflow",
                "target": "dopaminergic_overdrive",
                "relation": "dopamine elevation drives salience, activation, and psychosis pressure",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "monoamine_overflow",
                "target": "noradrenergic_sympathetic_overdrive",
                "relation": "norepinephrine excess generates autonomic and sympathomimetic escalation",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "monoamine_overflow",
                "target": "serotonergic_pressure",
                "relation": "serotonin elevation contributes to affective, perceptual, and autonomic changes",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "monoamine_overflow",
                "target": "glutamate_gaba_excitation_shift",
                "relation": "monoamine excess destabilizes downstream excitation-inhibition balance",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "dopaminergic_overdrive",
                "target": "opioid_reward_modulation",
                "relation": "dopamine-linked reward states interact with endogenous opioid modulation",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "noradrenergic_sympathetic_overdrive",
                "target": "vasoconstrictive_hypertensive_burden",
                "relation": "sympathetic overdrive elevates vascular tone and blood pressure",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "vasoconstrictive_hypertensive_burden",
                "target": "cerebrovascular_crisis_liability",
                "relation": "vascular spasm and hypertension increase stroke and hemorrhage risk",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "vasoconstrictive_hypertensive_burden",
                "target": "frontal_hypoperfusion_hypofrontality",
                "relation": "vascular burden can reduce frontal perfusion and contribute to hypofrontality",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "glutamate_gaba_excitation_shift",
                "target": "seizure_threshold_lowering",
                "relation": "excess excitation and impaired inhibition lower seizure threshold",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "chronic_stimulant_history",
                "target": "dopamine_transporter_receptor_adaptation",
                "relation": "repeated stimulant exposure alters dopamine transporter and receptor availability",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "chronic_stimulant_history",
                "target": "white_matter_toxicity",
                "relation": "repeated exposure can contribute to diffuse white matter injury",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "chronic_stimulant_history",
                "target": "frontal_hypoperfusion_hypofrontality",
                "relation": "chronic use is associated with frontal metabolic or perfusion abnormalities",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "dopamine_transporter_receptor_adaptation",
                "target": "tolerance_anhedonia_pressure",
                "relation": "transporter or receptor adaptation contributes to tolerance and anhedonia",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "dopaminergic_overdrive",
                "target": "psychosis_liability",
                "relation": "dopamine excess increases paranoia and psychosis-like risk",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "serotonergic_pressure",
                "target": "psychosis_liability",
                "relation": "serotonergic disruption can intensify perceptual and affective dyscontrol",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "frontal_hypoperfusion_hypofrontality",
                "target": "impaired_judgment_disinhibition",
                "relation": "hypofrontality weakens executive control and safe decision-making",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "dopaminergic_overdrive",
                "target": "euphoria_activation",
                "relation": "dopamine excess drives euphoria and activated arousal",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "noradrenergic_sympathetic_overdrive",
                "target": "autonomic_instability",
                "relation": "sympathetic activation produces autonomic instability",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "glutamate_gaba_excitation_shift",
                "target": "seizure_risk",
                "relation": "excitatory dominance increases seizure risk",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "cerebrovascular_crisis_liability",
                "target": "stroke_risk",
                "relation": "vascular crisis liability raises acute stroke risk",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "psychosis_liability",
                "target": "paranoia_psychosis",
                "relation": "circuit instability manifests as paranoia or psychosis",
                "stimulant_intoxication_change": "increased",
            },
            {
                "source": "tolerance_anhedonia_pressure",
                "target": "tolerance_anhedonia_burden",
                "relation": "chronic reward-system blunting manifests as tolerance and anhedonia burden",
                "stimulant_intoxication_change": "increased",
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

    def _region_rank(self, region: Any) -> Tuple[int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {
            "prefrontal cortex",
            "frontal lobe",
            "temporal lobe",
            "striatum",
            "basal ganglia",
        } else 0
        return (left_bonus, right_penalty, generic_penalty)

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
        centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        volume_mm3 = float(getattr(main, "volume", float("nan")))
        return centroid_xyz, volume_mm3

    def _to_dataframe(self, obj: Any) -> pd.DataFrame:
        if obj is None:
            return pd.DataFrame()
        if isinstance(obj, pd.DataFrame):
            return obj.copy()
        data = getattr(obj, "data", None)
        if isinstance(data, pd.DataFrame):
            return data.copy()
        if data is not None:
            try:
                return data.copy()
            except Exception:
                pass
            try:
                if hasattr(data, "to_dataframe"):
                    return data.to_dataframe().copy()
            except Exception:
                pass
            try:
                return pd.DataFrame(data)
            except Exception:
                return pd.DataFrame()
        try:
            return pd.DataFrame(obj)
        except Exception:
            return pd.DataFrame()

    def _numeric_scalar(self, value: Any) -> Optional[float]:
        """
        Convert connectivity lookups to a single numeric value.

        Some siibra / pandas combinations return a Series or DataFrame when a
        label is duplicated. We conservatively collapse those selections by
        averaging available numeric values.
        """
        if value is None:
            return None
        if isinstance(value, pd.DataFrame):
            if value.empty:
                return None
            flattened = pd.to_numeric(pd.Series(value.to_numpy().ravel()), errors="coerce").dropna()
            return float(flattened.mean()) if not flattened.empty else None
        if isinstance(value, pd.Series):
            if value.empty:
                return None
            flattened = pd.to_numeric(value, errors="coerce").dropna()
            return float(flattened.mean()) if not flattened.empty else None
        try:
            return float(value)
        except Exception:
            try:
                flattened = pd.to_numeric(pd.Series(list(value)), errors="coerce").dropna()
                return float(flattened.mean()) if not flattened.empty else None
            except Exception:
                return None

    def _normalize_connectivity_matrix(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize connectivity matrices to string labels and unique axes.
        """
        if not isinstance(matrix, pd.DataFrame) or matrix.empty:
            return pd.DataFrame()

        df = matrix.copy()
        try:
            df.index = [self._name_of(label) for label in df.index]
        except Exception:
            pass
        try:
            df.columns = [self._name_of(label) for label in df.columns]
        except Exception:
            pass

        try:
            mapper = getattr(df, "map", None)
            df = mapper(self._numeric_scalar) if callable(mapper) else df.applymap(self._numeric_scalar)
        except Exception:
            pass
        try:
            df = df.apply(lambda col: pd.to_numeric(col, errors="coerce"))
        except Exception:
            return pd.DataFrame()

        try:
            if not df.index.is_unique:
                df = df.groupby(level=0, sort=False).mean()
        except Exception:
            pass
        try:
            if not df.columns.is_unique:
                df = df.T.groupby(level=0, sort=False).mean().T
        except Exception:
            pass
        return df

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()
        df = self._to_dataframe(feats[0])
        if df.empty:
            return df
        df = df.reset_index()
        if "index" in df.columns and "receptor" not in df.columns:
            df = df.rename(columns={"index": "receptor"})
        return df

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("gene"), gene=list(genes))
        if not feats:
            return pd.DataFrame()

        frames: List[pd.DataFrame] = []
        for feat in feats:
            df = self._to_dataframe(feat)
            if not df.empty:
                frames.append(df)
        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        lower_cols = {str(col).lower(): col for col in df.columns}
        required = {"gene", "level", "zscore"}
        if required.issubset(lower_cols):
            gene_col = lower_cols["gene"]
            level_col = lower_cols["level"]
            zscore_col = lower_cols["zscore"]
            grouped = (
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
            return grouped
        return df.reset_index(drop=True)

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next((feat for feat in feats if getattr(feat, "cohort", None) == self.connectivity_cohort), feats[0])

        def _accept(candidate: Any) -> Optional[pd.DataFrame]:
            if isinstance(candidate, pd.DataFrame):
                df = self._normalize_connectivity_matrix(candidate)
                return df if not df.empty else None
            return None

        for candidate in (compound, getattr(compound, "data", None)):
            accepted = _accept(candidate)
            if accepted is not None:
                self._connectivity_matrix = accepted
                return self._connectivity_matrix

        try:
            accepted = _accept(compound[0].data)
            if accepted is not None:
                self._connectivity_matrix = accepted
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            for item in compound:
                accepted = _accept(getattr(item, "data", None))
                if accepted is not None:
                    self._connectivity_matrix = accepted
                    return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [label for label in labels if self._name_of(label) == region.name]
        if exact:
            return exact[0]

        region_name = region.name.lower()
        fuzzy = [
            label
            for label in labels
            if region_name in self._name_of(label).lower() or self._name_of(label).lower() in region_name
        ]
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
            series = matrix.loc[label] if axis == "index" else matrix[label]
            if isinstance(series, pd.DataFrame):
                series = series.mean(axis=0 if axis == "index" else 1, numeric_only=True)
            if not isinstance(series, pd.Series):
                series = pd.Series(series)
            series = pd.to_numeric(series, errors="coerce").dropna()
            if series.empty:
                return pd.DataFrame()
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Pairwise connectivity among the scaffold's resolved circuit nodes.
        Returns an edge-style table for easier inspection.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame(columns=["source", "target", "value"])

        labels: Dict[str, Any] = {}
        for key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
            if label is not None:
                labels[key] = label

        rows: List[Dict[str, Any]] = []
        for source_key, source_label in labels.items():
            for target_key, target_label in labels.items():
                if source_key == target_key:
                    continue
                value = None
                try:
                    value = matrix.loc[source_label, target_label]
                except Exception:
                    try:
                        value = matrix[target_label].loc[source_label]
                    except Exception:
                        value = None
                value_scalar = self._numeric_scalar(value)
                if value_scalar is None:
                    continue
                rows.append(
                    {
                        "source": source_key,
                        "target": target_key,
                        "value": value_scalar,
                    }
                )

        if not rows:
            return pd.DataFrame(columns=["source", "target", "value"])
        return pd.DataFrame(rows).sort_values(["source", "value"], ascending=[True, False]).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}

        nodes: List[Dict[str, Any]] = []

        for key, description in self.input_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "input",
                    "description": description,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            if key == "pfc_control":
                region_description = "Conservative Julich proxy for frontal hypofrontality, impaired executive control, and altered frontal metabolism."
            elif key == "temporal_association_proxy":
                region_description = "Conservative temporal-lobe proxy for perceptual, cognitive, and structural burden described in the chapter."
            elif key == "basal_ganglia_proxy":
                region_description = "Conservative striatal or basal-ganglia proxy for monoaminergic overdrive and transporter or receptor adaptation."
            else:
                region_description = "Atlas-backed circuit node."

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
                        "description": f"{region_description} Unresolved in this siibra environment.",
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
                    "description": region_description,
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

        for key, description in self.latent_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "latent_biology",
                    "description": description,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        for key, description in self.symptom_nodes.items():
            nodes.append(
                {
                    "key": key,
                    "label": key.replace("_", " ").title(),
                    "node_type": "symptom",
                    "description": description,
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
        stimulant_dose_load: float = 0.0,
        cocaine_like_transporter_blockade: float = 0.0,
        amphetamine_like_release_drive: float = 0.0,
        serotonergic_stimulant_load: float = 0.0,
        synthetic_cathinone_potency: float = 0.0,
        chronic_stimulant_history: float = 0.0,
        genetic_vulnerability: float = 0.0,
        slow_metabolism_toxicokinetics: float = 0.0,
        cardiovascular_vulnerability: float = 0.0,
    ) -> Dict[str, pd.Series]:
        """
        Simulate the chapter's logic with normalized inputs in [0, 1].

        Larger values mean more of the named risk factor. This simulator is
        deliberately acyclic and transparent rather than clinically calibrated.
        """
        inputs = {
            "stimulant_dose_load": self._clip01(stimulant_dose_load),
            "cocaine_like_transporter_blockade": self._clip01(cocaine_like_transporter_blockade),
            "amphetamine_like_release_drive": self._clip01(amphetamine_like_release_drive),
            "serotonergic_stimulant_load": self._clip01(serotonergic_stimulant_load),
            "synthetic_cathinone_potency": self._clip01(synthetic_cathinone_potency),
            "chronic_stimulant_history": self._clip01(chronic_stimulant_history),
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "slow_metabolism_toxicokinetics": self._clip01(slow_metabolism_toxicokinetics),
            "cardiovascular_vulnerability": self._clip01(cardiovascular_vulnerability),
        }

        latents = {
            "monoamine_overflow": self._clip01(
                0.28 * inputs["stimulant_dose_load"]
                + 0.18 * inputs["cocaine_like_transporter_blockade"]
                + 0.18 * inputs["amphetamine_like_release_drive"]
                + 0.12 * inputs["synthetic_cathinone_potency"]
                + 0.12 * inputs["slow_metabolism_toxicokinetics"]
                + 0.08 * inputs["serotonergic_stimulant_load"]
                + 0.06 * inputs["chronic_stimulant_history"]
            ),
            "dopamine_transporter_receptor_adaptation": self._clip01(
                0.38 * inputs["chronic_stimulant_history"]
                + 0.16 * inputs["stimulant_dose_load"]
                + 0.16 * inputs["genetic_vulnerability"]
                + 0.12 * inputs["cocaine_like_transporter_blockade"]
                + 0.10 * inputs["amphetamine_like_release_drive"]
            ),
            "white_matter_toxicity": self._clip01(
                0.36 * inputs["chronic_stimulant_history"]
                + 0.20 * inputs["slow_metabolism_toxicokinetics"]
                + 0.18 * inputs["cardiovascular_vulnerability"]
                + 0.14 * inputs["synthetic_cathinone_potency"]
                + 0.10 * inputs["stimulant_dose_load"]
            ),
        }

        latents["dopaminergic_overdrive"] = self._clip01(
            0.44 * latents["monoamine_overflow"]
            + 0.18 * inputs["cocaine_like_transporter_blockade"]
            + 0.18 * inputs["amphetamine_like_release_drive"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.06 * inputs["synthetic_cathinone_potency"]
        )
        latents["noradrenergic_sympathetic_overdrive"] = self._clip01(
            0.42 * latents["monoamine_overflow"]
            + 0.18 * inputs["amphetamine_like_release_drive"]
            + 0.14 * inputs["synthetic_cathinone_potency"]
            + 0.14 * inputs["cardiovascular_vulnerability"]
            + 0.08 * inputs["slow_metabolism_toxicokinetics"]
        )
        latents["serotonergic_pressure"] = self._clip01(
            0.34 * latents["monoamine_overflow"]
            + 0.26 * inputs["serotonergic_stimulant_load"]
            + 0.14 * inputs["amphetamine_like_release_drive"]
            + 0.10 * inputs["synthetic_cathinone_potency"]
            + 0.08 * inputs["slow_metabolism_toxicokinetics"]
        )
        latents["glutamate_gaba_excitation_shift"] = self._clip01(
            0.28 * latents["monoamine_overflow"]
            + 0.22 * latents["dopaminergic_overdrive"]
            + 0.18 * latents["serotonergic_pressure"]
            + 0.14 * inputs["chronic_stimulant_history"]
            + 0.10 * inputs["genetic_vulnerability"]
        )
        latents["opioid_reward_modulation"] = self._clip01(
            0.42 * latents["dopaminergic_overdrive"]
            + 0.16 * inputs["stimulant_dose_load"]
            + 0.10 * inputs["chronic_stimulant_history"]
        )
        latents["vasoconstrictive_hypertensive_burden"] = self._clip01(
            0.42 * latents["noradrenergic_sympathetic_overdrive"]
            + 0.18 * inputs["cocaine_like_transporter_blockade"]
            + 0.14 * inputs["cardiovascular_vulnerability"]
            + 0.12 * inputs["synthetic_cathinone_potency"]
            + 0.08 * inputs["slow_metabolism_toxicokinetics"]
        )
        latents["cerebrovascular_crisis_liability"] = self._clip01(
            0.46 * latents["vasoconstrictive_hypertensive_burden"]
            + 0.18 * inputs["cardiovascular_vulnerability"]
            + 0.14 * latents["monoamine_overflow"]
            + 0.10 * inputs["slow_metabolism_toxicokinetics"]
            + 0.08 * inputs["chronic_stimulant_history"]
        )
        latents["frontal_hypoperfusion_hypofrontality"] = self._clip01(
            0.32 * latents["monoamine_overflow"]
            + 0.24 * latents["vasoconstrictive_hypertensive_burden"]
            + 0.18 * inputs["chronic_stimulant_history"]
            + 0.14 * latents["glutamate_gaba_excitation_shift"]
            + 0.08 * latents["white_matter_toxicity"]
        )
        latents["psychosis_liability"] = self._clip01(
            0.30 * latents["dopaminergic_overdrive"]
            + 0.20 * latents["serotonergic_pressure"]
            + 0.18 * latents["frontal_hypoperfusion_hypofrontality"]
            + 0.12 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["chronic_stimulant_history"]
        )
        latents["seizure_threshold_lowering"] = self._clip01(
            0.46 * latents["glutamate_gaba_excitation_shift"]
            + 0.18 * latents["monoamine_overflow"]
            + 0.14 * latents["serotonergic_pressure"]
            + 0.12 * inputs["slow_metabolism_toxicokinetics"]
            + 0.08 * inputs["genetic_vulnerability"]
        )
        latents["tolerance_anhedonia_pressure"] = self._clip01(
            0.42 * latents["dopamine_transporter_receptor_adaptation"]
            + 0.22 * inputs["chronic_stimulant_history"]
            + 0.16 * latents["frontal_hypoperfusion_hypofrontality"]
            + 0.10 * latents["white_matter_toxicity"]
        )

        regional_state = {
            "pfc_control": self._clip01(
                0.46 * latents["frontal_hypoperfusion_hypofrontality"]
                + 0.16 * latents["noradrenergic_sympathetic_overdrive"]
                + 0.14 * latents["glutamate_gaba_excitation_shift"]
                + 0.14 * latents["white_matter_toxicity"]
                + 0.08 * latents["psychosis_liability"]
            ),
            "temporal_association_proxy": self._clip01(
                0.28 * latents["monoamine_overflow"]
                + 0.22 * latents["serotonergic_pressure"]
                + 0.18 * latents["cerebrovascular_crisis_liability"]
                + 0.16 * latents["white_matter_toxicity"]
                + 0.10 * latents["psychosis_liability"]
            ),
            "basal_ganglia_proxy": self._clip01(
                0.38 * latents["dopaminergic_overdrive"]
                + 0.22 * latents["dopamine_transporter_receptor_adaptation"]
                + 0.14 * latents["glutamate_gaba_excitation_shift"]
                + 0.10 * latents["vasoconstrictive_hypertensive_burden"]
                + 0.10 * inputs["chronic_stimulant_history"]
            ),
        }

        symptoms = {
            "euphoria_activation": self._clip01(
                0.40 * latents["dopaminergic_overdrive"]
                + 0.24 * latents["monoamine_overflow"]
                + 0.12 * latents["opioid_reward_modulation"]
                + 0.10 * regional_state["basal_ganglia_proxy"]
            ),
            "agitation_hypervigilance": self._clip01(
                0.34 * latents["noradrenergic_sympathetic_overdrive"]
                + 0.22 * latents["dopaminergic_overdrive"]
                + 0.14 * regional_state["pfc_control"]
                + 0.12 * latents["serotonergic_pressure"]
                + 0.08 * latents["monoamine_overflow"]
            ),
            "impaired_judgment_disinhibition": self._clip01(
                0.42 * regional_state["pfc_control"]
                + 0.20 * latents["dopaminergic_overdrive"]
                + 0.12 * latents["monoamine_overflow"]
                + 0.10 * regional_state["basal_ganglia_proxy"]
            ),
            "cognitive_perceptual_disturbance": self._clip01(
                0.24 * latents["serotonergic_pressure"]
                + 0.22 * regional_state["temporal_association_proxy"]
                + 0.18 * latents["monoamine_overflow"]
                + 0.14 * latents["frontal_hypoperfusion_hypofrontality"]
                + 0.10 * latents["psychosis_liability"]
            ),
            "paranoia_psychosis": self._clip01(
                0.34 * latents["psychosis_liability"]
                + 0.20 * latents["dopaminergic_overdrive"]
                + 0.16 * regional_state["pfc_control"]
                + 0.12 * regional_state["temporal_association_proxy"]
                + 0.08 * latents["serotonergic_pressure"]
            ),
            "autonomic_instability": self._clip01(
                0.46 * latents["noradrenergic_sympathetic_overdrive"]
                + 0.22 * latents["vasoconstrictive_hypertensive_burden"]
                + 0.14 * latents["serotonergic_pressure"]
                + 0.10 * inputs["cardiovascular_vulnerability"]
            ),
            "seizure_risk": self._clip01(
                0.50 * latents["seizure_threshold_lowering"]
                + 0.18 * latents["glutamate_gaba_excitation_shift"]
                + 0.14 * regional_state["temporal_association_proxy"]
                + 0.10 * latents["monoamine_overflow"]
            ),
            "stroke_risk": self._clip01(
                0.50 * latents["cerebrovascular_crisis_liability"]
                + 0.22 * latents["vasoconstrictive_hypertensive_burden"]
                + 0.12 * regional_state["temporal_association_proxy"]
                + 0.08 * inputs["cardiovascular_vulnerability"]
            ),
            "tolerance_anhedonia_burden": self._clip01(
                0.44 * latents["tolerance_anhedonia_pressure"]
                + 0.22 * latents["dopamine_transporter_receptor_adaptation"]
                + 0.16 * latents["frontal_hypoperfusion_hypofrontality"]
                + 0.10 * inputs["chronic_stimulant_history"]
            ),
        }

        phenotypes = {
            "hyperadrenergic_toxidrome": self._clip01(
                0.36 * symptoms["autonomic_instability"]
                + 0.28 * symptoms["agitation_hypervigilance"]
                + 0.16 * latents["noradrenergic_sympathetic_overdrive"]
                + 0.10 * symptoms["euphoria_activation"]
            ),
            "psychosis_vulnerable_intoxication": self._clip01(
                0.38 * symptoms["paranoia_psychosis"]
                + 0.24 * symptoms["cognitive_perceptual_disturbance"]
                + 0.18 * regional_state["pfc_control"]
                + 0.10 * latents["dopaminergic_overdrive"]
            ),
            "neurovascular_crisis_profile": self._clip01(
                0.40 * symptoms["stroke_risk"]
                + 0.24 * symptoms["autonomic_instability"]
                + 0.20 * latents["vasoconstrictive_hypertensive_burden"]
                + 0.10 * latents["cerebrovascular_crisis_liability"]
            ),
            "seizure_prone_intoxication": self._clip01(
                0.42 * symptoms["seizure_risk"]
                + 0.24 * latents["glutamate_gaba_excitation_shift"]
                + 0.16 * regional_state["temporal_association_proxy"]
                + 0.10 * latents["monoamine_overflow"]
            ),
            "chronic_adaptation_burden": self._clip01(
                0.34 * symptoms["tolerance_anhedonia_burden"]
                + 0.24 * latents["dopamine_transporter_receptor_adaptation"]
                + 0.18 * latents["white_matter_toxicity"]
                + 0.14 * latents["frontal_hypoperfusion_hypofrontality"]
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
        if self._pmap is None:
            with siibra.QUIET:
                self._pmap = siibra.get_map(
                    parcellation=self.parcellation_spec,
                    space=self.assignment_space,
                    maptype="statistical",
                )

        point = siibra.Point(tuple(xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str) -> Any:
        """
        Return a region-specific map or mask object when available.
        The exact returned type depends on the siibra version.
        """
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        for method_name in ("get_regional_map", "fetch", "build_mask"):
            method = getattr(region, method_name, None)
            if callable(method):
                try:
                    with siibra.QUIET:
                        if method_name == "get_regional_map":
                            return method(space=self.space)
                        return method()
                except Exception:
                    continue

        try:
            with siibra.QUIET:
                pmap = siibra.get_map(
                    parcellation=self.parcellation_spec,
                    space=self.space_spec,
                    maptype="labelled",
                )
            return pmap.fetch(region)
        except Exception:
            return None


if __name__ == "__main__":
    model = StimulantIntoxicationModel()
    bundle = model.build()

    print("\n=== Nodes ===")
    print(bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== Edges ===")
    print(
        bundle["edges"][["source", "target", "relation", "stimulant_intoxication_change"]]
        .head(20)
        .to_string(index=False)
    )

    print("\n=== Region suggestions for 'temporal' ===")
    print(model.suggest_regions("temporal").head(10).to_string(index=False))

    print("\n=== Pairwise circuit connectivity ===")
    circuit_df = bundle["circuit_connectivity"]
    if circuit_df.empty:
        print("No connectivity matrix could be resolved in this environment.")
    else:
        print(circuit_df.to_string(index=False))

    print("\n=== Example receptor table: pfc_control ===")
    receptor_df = bundle["receptors"].get("pfc_control", pd.DataFrame())
    print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor data available.")

    print("\n=== Example gene table: basal_ganglia_proxy ===")
    gene_df = bundle["genes"].get("basal_ganglia_proxy", pd.DataFrame())
    print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene-expression data available.")

    print("\n=== Example connectivity profile: temporal_association_proxy ===")
    conn_df = bundle["connectivity_profiles"].get("temporal_association_proxy", pd.DataFrame())
    print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile available.")

    print("\n=== Example simulation ===")
    sim = model.simulate(
        stimulant_dose_load=0.85,
        cocaine_like_transporter_blockade=0.70,
        amphetamine_like_release_drive=0.55,
        serotonergic_stimulant_load=0.35,
        synthetic_cathinone_potency=0.50,
        chronic_stimulant_history=0.65,
        genetic_vulnerability=0.45,
        slow_metabolism_toxicokinetics=0.40,
        cardiovascular_vulnerability=0.55,
    )
    for name, series in sim.items():
        print(f"\n--- {name} ---")
        print(series.sort_values(ascending=False).to_string())

    # Example coordinate assignment:
    # print(model.assign_mni_point((-36, 42, 24)).head())
