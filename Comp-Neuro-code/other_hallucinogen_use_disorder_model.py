# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Other Hallucinogen Use Disorder.

This script translates a chapter-level biological summary into a transparent
research scaffold. It is not a diagnostic or treatment tool. The model keeps a
simple, inspectable causal flow:

    inputs -> latent biology -> regional state -> symptoms -> phenotype summaries

The motivating chapter emphasizes several interacting mechanisms:
- dissociative hallucinogens such as PCP and ketamine disrupt NMDA-mediated
  glutamatergic signaling,
- addiction vulnerability emerges through mesocorticolimbic reward circuitry,
  especially PFC-NAc interactions and cue-triggered salience,
- chronic exposure is associated with receptor adaptation, gene-expression
  change, synaptic plasticity, and relapse vulnerability,
- stress, early adversity, and epigenetic embedding can amplify long-term risk,
- some hallucinogen-related and broader substance-related structural findings
  implicate hippocampal and amygdala burden,
- hypofrontality weakens executive control and contributes to compulsive use.

Conservative atlas choices:
- the chapter clearly names PFC, amygdala, hippocampus, and nucleus accumbens,
  so those are kept as region nodes,
- VTA is represented as a proxy region because atlas labels vary and many
  siibra environments will not resolve it cleanly,
- glutamate, receptor adaptation, sensitization, ΔFosB-like transcriptional
  change, and epigenetic embedding remain latent biology rather than being
  forced into single parcels.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import siibra


DEFAULT_GENE_PANEL = [
    "GRIN1",   # NMDA receptor core subunit
    "GRIN2A",  # NMDA receptor signaling / plasticity
    "GRIN2B",  # dissociative / glutamatergic vulnerability context
    "SLC17A7", # glutamatergic transmission marker
    "FOSB",    # ΔFosB-like chronic medication exposure signal
    "BDNF",    # activity-dependent plasticity
    "DRD2",    # reward / salience / compulsive medication seeking context
    "SLC6A3",  # dopamine transporter
    "COMT",    # frontal dopamine regulation / control
    "SLC6A4",  # serotonin transporter / MDMA-related context
]


class OtherHallucinogenUseDisorderModel:
    """
    Research scaffold for Other Hallucinogen Use Disorder.

    The class interprets the chapter as a mechanistic graph centered on:
    - dissociative NMDA antagonism and glutamatergic dysregulation,
    - mesocorticolimbic reward sensitization,
    - PFC-NAc plasticity underlying cue-triggered craving and relapse,
    - receptor adaptation and tolerance,
    - gene-expression and synaptic-plasticity change with repeated use,
    - epigenetic embedding of stress-related risk,
    - downstream craving, compulsive use, loss of control, perceptual and
      cognitive disturbance, and relapse vulnerability.

    The scaffold is intentionally conservative. It uses atlas-backed limbic and
    frontal anchors where the chapter supports them and leaves broader reward,
    dopaminergic, glutamatergic, and transcriptional mechanisms as latent or
    proxy constructs.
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

        # Conservative anatomical anchors based directly on the chapter.
        self.region_candidates: Dict[str, List[str]] = {
            "pfc_control": [
                "Area 46 left",
                "Area 9/46d left",
                "Area 9/46v left",
                "middle frontal gyrus",
                "prefrontal cortex",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala",
            ],
            "hippocampus": [
                "CA1 left",
                "CA2 left",
                "Subiculum left",
                "hippocampus",
            ],
            "nucleus_accumbens_proxy": [
                "AcbM left",
                "AcbC left",
                "nucleus accumbens left",
                "nucleus accumbens",
                "ventral striatum",
            ],
            "vta_proxy": [
                "ventral tegmental area",
                "VTA",
                "midbrain tegmentum",
                "midbrain",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_vulnerability": "Polygenic liability for addictive behavior and altered reward, control, and plasticity responses.",
            "chronic_hallucinogen_exposure": "Overall repeated hallucinogen exposure load contributing to long-term neuroadaptation.",
            "dissociative_nmda_blockade": "NMDA receptor antagonism characteristic of dissociative hallucinogens such as PCP and ketamine.",
            "cue_exposure": "Medication-related cues or contexts that can reactivate craving and relapse circuitry.",
            "stress_adversity_load": "Current psychosocial stress burden that amplifies reward-stress dysregulation.",
            "early_life_adversity": "Earlier adversity that may become biologically embedded and increase later addiction vulnerability.",
            "serotonergic_hallucinogen_load": "Subtype-specific serotonergic toxic load, included to capture MDMA-related serotonin-system risk mentioned in the chapter.",
            "recovery_support": "Protective treatment, structure, monitoring, and recovery support.",
            "natural_reward_engagement": "Protective access to non-medication reward, social reinforcement, and healthier behavioral alternatives.",
        }

        self.latent_nodes: Dict[str, str] = {
            "nmda_glutamate_disruption": "Dissociative hallucinogen-driven disruption of NMDA-mediated glutamatergic signaling.",
            "mesocorticolimbic_salience_sensitization": "Medication-related cues gain exaggerated motivational salience within reward circuitry.",
            "pfc_nac_glutamate_plasticity": "Maladaptive glutamatergic plasticity linking prefrontal control systems with nucleus accumbens-driven medication seeking.",
            "frontostriatal_control_failure": "Reduced top-down executive control over reward-driven impulses and decisions.",
            "cue_craving_relapse_circuit": "A learned memory-salience loop linking cues, craving, and renewed medication seeking.",
            "receptor_adaptation_tolerance": "Compensatory receptor-level adaptation that can produce tolerance and altered withdrawal sensitivity.",
            "deltafosb_transcriptional_switch": "Persistent gene-expression bias consistent with chronic-medication transcriptional sensitization.",
            "synaptic_plasticity_scarring": "Lasting LTP/LTD and dendritic-spine level changes that stabilize medication-seeking habits.",
            "epigenetic_embedding_of_risk": "Stress and medication exposure produce durable epigenetic changes in reward and stress pathways.",
            "natural_reward_blunting": "Blunted responsiveness to non-medication rewards contributing to anhedonia and continued use.",
            "serotonin_system_damage": "Possible long-term serotonergic burden relevant to some club-medication or mixed-hallucinogen exposure patterns.",
            "negative_reinforcement_state": "Stress- and dysphoria-linked motivation to resume use when non-medication reward is insufficient.",
            "psychotomimetic_liability": "Liability toward anxiety, paranoia, or psychosis-like experiences under hallucinogen-related circuit instability.",
        }

        self.symptom_nodes: Dict[str, str] = {
            "craving": "Subjective urge or wanting for further medication use.",
            "compulsive_medication_seeking": "Persistent medication-directed behavior despite harm or changing goals.",
            "loss_of_control": "Impaired ability to regulate amount, timing, or stopping of use.",
            "tolerance_escalation": "Need for more medication or altered dosing to achieve prior effects.",
            "relapse_vulnerability": "High tendency to return to use after abstinence or partial recovery.",
            "anxiety_paranoia_psychosis_sensitivity": "Sensitivity to anxiety, paranoia, and psychosis-like reactions.",
            "perceptual_distortion_dissociation": "Altered perception, dissociation, or related hallucinogen-style intoxication experiences.",
            "memory_cognitive_disturbance": "Memory or broader cognitive disturbance linked to limbic and frontal dysfunction.",
            "anhedonia": "Reduced capacity to experience natural reward, contributing to continued use.",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "dissociative_nmda_blockade",
                "target": "nmda_glutamate_disruption",
                "relation": "directly disrupts NMDA-mediated glutamatergic signaling",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "chronic_hallucinogen_exposure",
                "target": "mesocorticolimbic_salience_sensitization",
                "relation": "repeated exposure sensitizes reward-related salience and motivation circuits",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "cue_exposure",
                "target": "cue_craving_relapse_circuit",
                "relation": "medication-related cues reactivate craving and relapse circuitry",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "nmda_glutamate_disruption",
                "target": "pfc_nac_glutamate_plasticity",
                "relation": "glutamatergic dysregulation reshapes PFC-NAc signaling",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "mesocorticolimbic_salience_sensitization",
                "target": "cue_craving_relapse_circuit",
                "relation": "exaggerated cue salience strengthens craving and relapse pressure",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "chronic_hallucinogen_exposure",
                "target": "receptor_adaptation_tolerance",
                "relation": "persistent medication exposure drives compensatory receptor adaptation and tolerance",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "chronic_hallucinogen_exposure",
                "target": "deltafosb_transcriptional_switch",
                "relation": "repeated medication exposure biases transcriptional programs associated with sensitization",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "deltafosb_transcriptional_switch",
                "target": "synaptic_plasticity_scarring",
                "relation": "persistent transcriptional change stabilizes maladaptive synaptic plasticity",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "early_life_adversity",
                "target": "epigenetic_embedding_of_risk",
                "relation": "early adversity can become biologically embedded in stress and reward systems",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "stress_adversity_load",
                "target": "epigenetic_embedding_of_risk",
                "relation": "stress can reinforce durable molecular changes in addiction-relevant pathways",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "serotonergic_hallucinogen_load",
                "target": "serotonin_system_damage",
                "relation": "subtype-specific serotonergic burden may contribute to longer-term serotonergic dysfunction",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "pfc_nac_glutamate_plasticity",
                "target": "frontostriatal_control_failure",
                "relation": "maladaptive plasticity weakens executive control over reward-driven behavior",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "receptor_adaptation_tolerance",
                "target": "negative_reinforcement_state",
                "relation": "adaptation and opposing-system rebound can contribute to dysphoria and relief-seeking",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "natural_reward_blunting",
                "target": "anhedonia",
                "relation": "blunted non-medication reward contributes to an anhedonic state",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "cue_craving_relapse_circuit",
                "target": "craving",
                "relation": "cue-conditioned learning drives subjective craving",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "frontostriatal_control_failure",
                "target": "loss_of_control",
                "relation": "impaired executive control undermines regulation of use",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "craving",
                "target": "compulsive_medication_seeking",
                "relation": "intense wanting promotes persistent medication-directed behavior",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "synaptic_plasticity_scarring",
                "target": "relapse_vulnerability",
                "relation": "lasting medication-memory plasticity heightens relapse risk",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "nmda_glutamate_disruption",
                "target": "perceptual_distortion_dissociation",
                "relation": "dissociative glutamatergic disruption contributes to altered perception and dissociation",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "anxiety_paranoia_psychosis_sensitivity",
                "relation": "circuit instability increases psychosis-like and anxiety-linked reactivity",
                "other_hallucinogen_ud_change": "increased",
            },
            {
                "source": "recovery_support",
                "target": "frontostriatal_control_failure",
                "relation": "supportive recovery conditions reduce dysregulated control burden",
                "other_hallucinogen_ud_change": "decreased",
            },
            {
                "source": "natural_reward_engagement",
                "target": "natural_reward_blunting",
                "relation": "healthy non-medication reward can offset blunting and reduce medication exclusivity",
                "other_hallucinogen_ud_change": "decreased",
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
        generic_penalty = 1 if name in {"amygdala", "hippocampus", "prefrontal cortex", "midbrain"} else 0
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
                region_description = "Conservative Julich proxy for chapter-level PFC hypofrontality and executive-control burden."
            elif key == "amygdala":
                region_description = "Atlas-backed limbic node for cue salience, affective reactivity, and medication-cue hypersensitivity."
            elif key == "hippocampus":
                region_description = "Atlas-backed limbic-memory node for cognitive disturbance and structural vulnerability mentioned in the chapter."
            elif key == "nucleus_accumbens_proxy":
                region_description = "Conservative ventral-striatal proxy for the reward node highlighted in mesocorticolimbic addiction circuitry."
            elif key == "vta_proxy":
                region_description = "Conservative midbrain reward-source proxy for VTA-related salience and reinforcement processes."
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
        genetic_vulnerability: float = 0.0,
        chronic_hallucinogen_exposure: float = 0.0,
        dissociative_nmda_blockade: float = 0.0,
        cue_exposure: float = 0.0,
        stress_adversity_load: float = 0.0,
        early_life_adversity: float = 0.0,
        serotonergic_hallucinogen_load: float = 0.0,
        recovery_support: float = 0.0,
        natural_reward_engagement: float = 0.0,
    ) -> Dict[str, pd.Series]:
        """
        Simulate the chapter's logic with normalized inputs in [0, 1].

        Larger values mean more of the named factor. ``recovery_support`` and
        ``natural_reward_engagement`` are protective and reduce downstream
        burden where appropriate.
        """
        inputs = {
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "chronic_hallucinogen_exposure": self._clip01(chronic_hallucinogen_exposure),
            "dissociative_nmda_blockade": self._clip01(dissociative_nmda_blockade),
            "cue_exposure": self._clip01(cue_exposure),
            "stress_adversity_load": self._clip01(stress_adversity_load),
            "early_life_adversity": self._clip01(early_life_adversity),
            "serotonergic_hallucinogen_load": self._clip01(serotonergic_hallucinogen_load),
            "recovery_support": self._clip01(recovery_support),
            "natural_reward_engagement": self._clip01(natural_reward_engagement),
        }

        protective_buffer = self._clip01(
            0.55 * inputs["recovery_support"] + 0.45 * inputs["natural_reward_engagement"]
        )

        latents = {
            "nmda_glutamate_disruption": self._clip01(
                0.42 * inputs["dissociative_nmda_blockade"]
                + 0.22 * inputs["chronic_hallucinogen_exposure"]
                + 0.14 * inputs["stress_adversity_load"]
                + 0.10 * inputs["cue_exposure"]
                - 0.10 * inputs["recovery_support"]
            ),
            "mesocorticolimbic_salience_sensitization": self._clip01(
                0.30 * inputs["chronic_hallucinogen_exposure"]
                + 0.22 * inputs["cue_exposure"]
                + 0.18 * inputs["genetic_vulnerability"]
                + 0.14 * inputs["stress_adversity_load"]
                + 0.10 * inputs["dissociative_nmda_blockade"]
                - 0.12 * inputs["natural_reward_engagement"]
            ),
            "epigenetic_embedding_of_risk": self._clip01(
                0.34 * inputs["early_life_adversity"]
                + 0.24 * inputs["stress_adversity_load"]
                + 0.18 * inputs["genetic_vulnerability"]
                + 0.12 * inputs["chronic_hallucinogen_exposure"]
                - 0.08 * inputs["recovery_support"]
            ),
            "serotonin_system_damage": self._clip01(
                0.45 * inputs["serotonergic_hallucinogen_load"]
                + 0.16 * inputs["chronic_hallucinogen_exposure"]
                + 0.10 * inputs["stress_adversity_load"]
                - 0.08 * inputs["recovery_support"]
            ),
        }

        latents["deltafosb_transcriptional_switch"] = self._clip01(
            0.36 * inputs["chronic_hallucinogen_exposure"]
            + 0.24 * latents["mesocorticolimbic_salience_sensitization"]
            + 0.16 * inputs["cue_exposure"]
            + 0.10 * inputs["stress_adversity_load"]
            - 0.08 * inputs["recovery_support"]
        )

        latents["pfc_nac_glutamate_plasticity"] = self._clip01(
            0.34 * latents["nmda_glutamate_disruption"]
            + 0.28 * inputs["chronic_hallucinogen_exposure"]
            + 0.16 * inputs["cue_exposure"]
            + 0.10 * latents["deltafosb_transcriptional_switch"]
            - 0.10 * inputs["recovery_support"]
        )

        latents["receptor_adaptation_tolerance"] = self._clip01(
            0.40 * inputs["chronic_hallucinogen_exposure"]
            + 0.28 * latents["nmda_glutamate_disruption"]
            + 0.12 * inputs["serotonergic_hallucinogen_load"]
            - 0.10 * inputs["recovery_support"]
        )

        latents["synaptic_plasticity_scarring"] = self._clip01(
            0.30 * latents["pfc_nac_glutamate_plasticity"]
            + 0.22 * latents["deltafosb_transcriptional_switch"]
            + 0.20 * inputs["chronic_hallucinogen_exposure"]
            + 0.14 * inputs["stress_adversity_load"]
            - 0.10 * inputs["recovery_support"]
        )

        latents["frontostriatal_control_failure"] = self._clip01(
            0.32 * latents["pfc_nac_glutamate_plasticity"]
            + 0.22 * latents["mesocorticolimbic_salience_sensitization"]
            + 0.18 * latents["epigenetic_embedding_of_risk"]
            + 0.12 * inputs["genetic_vulnerability"]
            - 0.14 * inputs["recovery_support"]
            - 0.10 * inputs["natural_reward_engagement"]
        )

        latents["cue_craving_relapse_circuit"] = self._clip01(
            0.28 * inputs["cue_exposure"]
            + 0.24 * latents["mesocorticolimbic_salience_sensitization"]
            + 0.20 * latents["pfc_nac_glutamate_plasticity"]
            + 0.14 * latents["deltafosb_transcriptional_switch"]
            + 0.10 * inputs["stress_adversity_load"]
            - 0.12 * inputs["recovery_support"]
        )

        latents["natural_reward_blunting"] = self._clip01(
            0.30 * latents["mesocorticolimbic_salience_sensitization"]
            + 0.24 * latents["receptor_adaptation_tolerance"]
            + 0.16 * latents["synaptic_plasticity_scarring"]
            + 0.12 * inputs["stress_adversity_load"]
            - 0.14 * inputs["natural_reward_engagement"]
        )

        latents["negative_reinforcement_state"] = self._clip01(
            0.26 * inputs["stress_adversity_load"]
            + 0.24 * latents["natural_reward_blunting"]
            + 0.18 * latents["receptor_adaptation_tolerance"]
            + 0.12 * latents["epigenetic_embedding_of_risk"]
            - 0.10 * inputs["recovery_support"]
            - 0.10 * inputs["natural_reward_engagement"]
        )

        latents["psychotomimetic_liability"] = self._clip01(
            0.30 * latents["nmda_glutamate_disruption"]
            + 0.20 * latents["mesocorticolimbic_salience_sensitization"]
            + 0.16 * inputs["stress_adversity_load"]
            + 0.14 * latents["serotonin_system_damage"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.08 * inputs["recovery_support"]
        )

        regional_state = {
            # Interpreted as dysfunction burden rather than simple activation.
            "pfc_control": self._clip01(
                0.42 * latents["frontostriatal_control_failure"]
                + 0.24 * latents["pfc_nac_glutamate_plasticity"]
                + 0.14 * latents["negative_reinforcement_state"]
                + 0.10 * latents["serotonin_system_damage"]
                - 0.14 * inputs["recovery_support"]
                - 0.10 * inputs["natural_reward_engagement"]
            ),
            "amygdala": self._clip01(
                0.32 * latents["cue_craving_relapse_circuit"]
                + 0.22 * inputs["stress_adversity_load"]
                + 0.18 * latents["psychotomimetic_liability"]
                + 0.12 * latents["natural_reward_blunting"]
                - 0.08 * inputs["recovery_support"]
            ),
            "hippocampus": self._clip01(
                0.30 * latents["synaptic_plasticity_scarring"]
                + 0.22 * latents["serotonin_system_damage"]
                + 0.16 * inputs["chronic_hallucinogen_exposure"]
                + 0.14 * inputs["stress_adversity_load"]
                + 0.10 * latents["psychotomimetic_liability"]
                - 0.08 * inputs["recovery_support"]
            ),
            "nucleus_accumbens_proxy": self._clip01(
                0.40 * latents["mesocorticolimbic_salience_sensitization"]
                + 0.24 * latents["deltafosb_transcriptional_switch"]
                + 0.18 * latents["natural_reward_blunting"]
                + 0.10 * latents["cue_craving_relapse_circuit"]
                - 0.10 * inputs["natural_reward_engagement"]
            ),
            "vta_proxy": self._clip01(
                0.38 * latents["mesocorticolimbic_salience_sensitization"]
                + 0.24 * latents["cue_craving_relapse_circuit"]
                + 0.18 * latents["deltafosb_transcriptional_switch"]
                + 0.10 * inputs["stress_adversity_load"]
                - 0.08 * inputs["recovery_support"]
            ),
        }

        symptoms = {
            "craving": self._clip01(
                0.36 * latents["cue_craving_relapse_circuit"]
                + 0.24 * regional_state["nucleus_accumbens_proxy"]
                + 0.18 * latents["mesocorticolimbic_salience_sensitization"]
                + 0.10 * latents["negative_reinforcement_state"]
                - 0.12 * inputs["recovery_support"]
                - 0.10 * inputs["natural_reward_engagement"]
            ),
            "compulsive_medication_seeking": self._clip01(
                0.32 * regional_state["nucleus_accumbens_proxy"]
                + 0.24 * latents["frontostriatal_control_failure"]
                + 0.18 * latents["deltafosb_transcriptional_switch"]
                + 0.14 * latents["cue_craving_relapse_circuit"]
                - 0.10 * inputs["recovery_support"]
            ),
            "loss_of_control": self._clip01(
                0.38 * regional_state["pfc_control"]
                + 0.24 * latents["frontostriatal_control_failure"]
                + 0.14 * latents["cue_craving_relapse_circuit"]
                + 0.10 * latents["negative_reinforcement_state"]
                - 0.10 * inputs["recovery_support"]
            ),
            "tolerance_escalation": self._clip01(
                0.48 * latents["receptor_adaptation_tolerance"]
                + 0.18 * latents["nmda_glutamate_disruption"]
                + 0.14 * latents["serotonin_system_damage"]
                + 0.10 * inputs["chronic_hallucinogen_exposure"]
                - 0.08 * inputs["recovery_support"]
            ),
            "relapse_vulnerability": self._clip01(
                0.30 * latents["cue_craving_relapse_circuit"]
                + 0.22 * latents["synaptic_plasticity_scarring"]
                + 0.18 * latents["negative_reinforcement_state"]
                + 0.12 * latents["epigenetic_embedding_of_risk"]
                + 0.10 * regional_state["amygdala"]
                - 0.12 * inputs["recovery_support"]
                - 0.08 * inputs["natural_reward_engagement"]
            ),
            "anxiety_paranoia_psychosis_sensitivity": self._clip01(
                0.32 * latents["psychotomimetic_liability"]
                + 0.20 * regional_state["amygdala"]
                + 0.16 * inputs["stress_adversity_load"]
                + 0.12 * latents["serotonin_system_damage"]
                + 0.10 * latents["nmda_glutamate_disruption"]
                - 0.08 * inputs["recovery_support"]
            ),
            "perceptual_distortion_dissociation": self._clip01(
                0.44 * latents["nmda_glutamate_disruption"]
                + 0.20 * latents["psychotomimetic_liability"]
                + 0.14 * latents["serotonin_system_damage"]
                + 0.10 * inputs["chronic_hallucinogen_exposure"]
                - 0.06 * inputs["recovery_support"]
            ),
            "memory_cognitive_disturbance": self._clip01(
                0.28 * regional_state["hippocampus"]
                + 0.22 * latents["nmda_glutamate_disruption"]
                + 0.16 * regional_state["pfc_control"]
                + 0.12 * latents["serotonin_system_damage"]
                + 0.10 * latents["synaptic_plasticity_scarring"]
                - 0.08 * inputs["recovery_support"]
            ),
            "anhedonia": self._clip01(
                0.40 * latents["natural_reward_blunting"]
                + 0.24 * regional_state["nucleus_accumbens_proxy"]
                + 0.14 * latents["negative_reinforcement_state"]
                + 0.10 * latents["serotonin_system_damage"]
                - 0.12 * inputs["natural_reward_engagement"]
            ),
        }

        phenotypes = {
            "compulsive_use_profile": self._clip01(
                (
                    symptoms["craving"]
                    + symptoms["compulsive_medication_seeking"]
                    + symptoms["loss_of_control"]
                )
                / 3.0
            ),
            "relapse_liability_profile": self._clip01(
                (
                    symptoms["relapse_vulnerability"]
                    + latents["cue_craving_relapse_circuit"]
                    + latents["negative_reinforcement_state"]
                )
                / 3.0
            ),
            "dissociative_acute_effect_profile": self._clip01(
                (
                    symptoms["perceptual_distortion_dissociation"]
                    + symptoms["memory_cognitive_disturbance"]
                    + latents["nmda_glutamate_disruption"]
                )
                / 3.0
            ),
            "affective_psychosis_sensitivity_profile": self._clip01(
                (
                    symptoms["anxiety_paranoia_psychosis_sensitivity"]
                    + symptoms["anhedonia"]
                    + latents["psychotomimetic_liability"]
                )
                / 3.0
            ),
            "overall_other_hallucinogen_use_disorder_profile": self._clip01(
                (
                    symptoms["craving"]
                    + symptoms["compulsive_medication_seeking"]
                    + symptoms["loss_of_control"]
                    + symptoms["tolerance_escalation"]
                    + symptoms["relapse_vulnerability"]
                    + symptoms["anxiety_paranoia_psychosis_sensitivity"]
                    + symptoms["memory_cognitive_disturbance"]
                    + symptoms["anhedonia"]
                )
                / 8.0
            ),
            "functional_recovery_buffer": protective_buffer,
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
    model = OtherHallucinogenUseDisorderModel()
    bundle = model.build()

    print("\n=== Nodes ===")
    print(bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== Edges ===")
    print(
        bundle["edges"][["source", "target", "relation", "other_hallucinogen_ud_change"]]
        .head(20)
        .to_string(index=False)
    )

    print("\n=== Region suggestions for 'accumbens' ===")
    print(model.suggest_regions("accumbens").head(10).to_string(index=False))

    print("\n=== Pairwise circuit connectivity ===")
    circuit_df = bundle["circuit_connectivity"]
    if circuit_df.empty:
        print("No connectivity matrix could be resolved in this environment.")
    else:
        print(circuit_df.to_string(index=False))

    print("\n=== Example receptor table: amygdala ===")
    receptor_df = bundle["receptors"].get("amygdala", pd.DataFrame())
    print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor data available.")

    print("\n=== Example gene table: pfc_control ===")
    gene_df = bundle["genes"].get("pfc_control", pd.DataFrame())
    print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene-expression data available.")

    print("\n=== Example connectivity profile: nucleus_accumbens_proxy ===")
    conn_df = bundle["connectivity_profiles"].get("nucleus_accumbens_proxy", pd.DataFrame())
    print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile available.")

    print("\n=== Example simulation ===")
    sim = model.simulate(
        genetic_vulnerability=0.55,
        chronic_hallucinogen_exposure=0.80,
        dissociative_nmda_blockade=0.75,
        cue_exposure=0.70,
        stress_adversity_load=0.60,
        early_life_adversity=0.45,
        serotonergic_hallucinogen_load=0.30,
        recovery_support=0.35,
        natural_reward_engagement=0.25,
    )
    for name, series in sim.items():
        print(f"\n--- {name} ---")
        print(series.sort_values(ascending=False).to_string())

    # Example coordinate assignment:
    # print(model.assign_mni_point((-8, 12, -8)).head())
