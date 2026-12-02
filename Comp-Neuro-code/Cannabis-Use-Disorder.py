# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import siibra


# Cannabis Use Disorder-oriented panel:
# - endocannabinoid signaling
# - dopamine / reward reinforcement
# - glutamate / cognitive and compulsive-use mechanisms
# - GABA / excitatory-inhibitory balance
# - stress / psychosis vulnerability / plasticity
DEFAULT_GENE_PANEL = [
    "CNR1",    # CB1 receptor
    "FAAH",    # endocannabinoid degradation
    "MGLL",    # 2-AG metabolism
    "DRD2",    # dopamine receptor
    "SLC6A3",  # dopamine transporter
    "COMT",    # dopamine metabolism / psychosis moderation
    "AKT1",    # candidate moderator of cannabis-psychosis risk
    "SLC6A4",  # serotonin transporter
    "SLC6A2",  # norepinephrine transporter
    "DBH",     # norepinephrine synthesis step
    "GABRA2",  # GABA-A receptor
    "GABRB2",  # GABA-A receptor
    "GAD1",    # GABA synthesis
    "GRIN2B",  # NMDA receptor subunit
    "SLC1A1",  # glutamate transport
    "NR3C1",   # glucocorticoid receptor
    "FKBP5",   # stress responsivity
    "BDNF",    # neuroplasticity
]


class CannabisUseDisorderModel:
    """
    Atlas-grounded mechanistic scaffold for Cannabis Use Disorder (CUD).

    What it does:
      1) Resolves CUD-relevant anatomy to Julich regions when possible.
      2) Pulls receptor, gene-expression, and structural-connectivity evidence.
      3) Builds a node/edge graph from the chapter text.
      4) Simulates compulsive use, craving, loss of control, withdrawal-negative
         affect, cognitive burden, and psychosis vulnerability.

    This is a research scaffold, not a clinical diagnostic tool.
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
        self.parcellation = self.atlas.get_parcellation(parcellation_spec)
        self.space_spec = space_spec
        self.space = self.atlas.get_space(space_spec)
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort

        # Chapter-consistent chronic cannabis circuit:
        # hippocampus / neocortex-PFC / basal ganglia-striatum / cerebellum / amygdala
        # PFC is used as a practical neocortical executive proxy.
        self.region_candidates: Dict[str, List[str]] = {
            "hippocampus": [
                "CA1 (Hippocampus) left",
                "DG (Hippocampus) left",
                "CA3 (Hippocampus) left",
                "hippocampus",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala",
            ],
            "pfc_control": [
                "Area 8v1 (MFG) left",
                "Area 8v2 (MFG) left",
                "Area 8d1 (SFG) left",
                "Area Fp2 (FPole) left",
                "Area Fp1 (FPole) left",
                "prefrontal",
                "frontal",
            ],
            "striatum_proxy": [
                "nucleus accumbens",
                "accumbens",
                "caudate",
                "putamen",
                "striatum",
                "basal ganglia",
            ],
            "cerebellum_proxy": [
                "Fastigial Nucleus (Cerebellum) left",
                "Ventral Dentate Nucleus (Cerebellum) left",
                "Interposed Nucleus (Cerebellum) left",
                "cerebellum",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_vulnerability": "Heritable liability for cannabis use, abuse, and dependence",
            "adolescent_onset": "Early/developmental exposure during vulnerable neurodevelopmental periods",
            "high_thc_low_cbd_exposure": "Exposure to high-potency THC products with low protective CBD",
            "chronic_cannabis_exposure": "Repeated heavy cannabis exposure producing neuroadaptation",
            "positive_subjective_response": "Strong euphoric/positive reaction increasing dependence risk",
            "aversive_subjective_response": "Confusion, memory loss, or paranoia-like reactions that may be partly protective",
            "recovery_support": "Protective support and stabilizing recovery structure",
        }

        self.latent_nodes: Dict[str, str] = {
            "adolescent_neurodevelopmental_vulnerability": "Developmental susceptibility of the maturing brain",
            "endocannabinoid_system_adaptation": "Chronic adaptation of cannabinoid signaling systems",
            "glutamate_homeostasis_disruption": "Disrupted glutamatergic control relevant to cognition and compulsive use",
            "gaba_glutamate_imbalance": "Broader excitatory-inhibitory imbalance from chronic THC exposure",
            "dopamine_reward_sensitization": "Reinforcement and salience bias favoring continued use",
            "subjective_reward_reinforcement": "Positive subjective effects reinforcing progression toward dependence",
            "executive_control_weakening": "Weakening of top-down regulatory and decision-control processes",
            "amygdala_hippocampus_pfc_disconnect": "Disrupted emotional-memory regulation across limbic-prefrontal circuits",
            "mood_anxiety_circuit_dysregulation": "Circuit instability linked to mood/anxiety comorbidity",
            "psychosis_vulnerability": "Lowered threshold for cannabis-related psychotic outcomes",
            "negative_affect_withdrawal": "Negative emotional state that helps maintain compulsive use",
        }

        self.symptom_nodes: Dict[str, str] = {
            "craving": "Salience and urge to use cannabis",
            "compulsive_use": "Persistent use despite difficulty controlling behavior",
            "loss_of_control": "Impaired control over quantity or frequency of use",
            "withdrawal_negative_affect": "Negative emotional state during abstinence/withdrawal",
            "cognitive_impairment": "Attention, learning, memory, and executive difficulties",
            "mood_anxiety_comorbidity": "Mood and anxiety burden linked to chronic cannabis use",
            "psychosis_sensitivity": "Sensitivity to cannabis-related psychotic symptoms",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "genetic_vulnerability",
                "target": "adolescent_neurodevelopmental_vulnerability",
                "relation": "raises vulnerability of the developing brain to cannabis effects",
                "cud_change": "increased susceptibility",
            },
            {
                "source": "genetic_vulnerability",
                "target": "dopamine_reward_sensitization",
                "relation": "raises vulnerability to reinforcing subjective medication effects",
                "cud_change": "increased susceptibility",
            },
            {
                "source": "genetic_vulnerability",
                "target": "psychosis_vulnerability",
                "relation": "raises vulnerability to psychosis-related outcomes",
                "cud_change": "increased susceptibility",
            },
            {
                "source": "adolescent_onset",
                "target": "adolescent_neurodevelopmental_vulnerability",
                "relation": "loads a uniquely sensitive developmental period",
                "cud_change": "increased",
            },
            {
                "source": "adolescent_onset",
                "target": "glutamate_homeostasis_disruption",
                "relation": "increases long-term vulnerability of cognitive-plasticity systems",
                "cud_change": "increased",
            },
            {
                "source": "adolescent_onset",
                "target": "psychosis_vulnerability",
                "relation": "raises long-term psychosis risk under cannabis exposure",
                "cud_change": "increased",
            },
            {
                "source": "high_thc_low_cbd_exposure",
                "target": "endocannabinoid_system_adaptation",
                "relation": "amplifies chronic THC-driven ECS burden",
                "cud_change": "increased",
            },
            {
                "source": "high_thc_low_cbd_exposure",
                "target": "psychosis_vulnerability",
                "relation": "raises risk by increasing THC burden and reducing CBD buffering",
                "cud_change": "increased",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "endocannabinoid_system_adaptation",
                "relation": "drives chronic neuroadaptation within cannabinoid systems",
                "cud_change": "increased",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "glutamate_homeostasis_disruption",
                "relation": "disrupts glutamatergic modulation and cognitive plasticity",
                "cud_change": "increased",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "executive_control_weakening",
                "relation": "reduces decision control and self-regulation with persistent use",
                "cud_change": "increased",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "negative_affect_withdrawal",
                "relation": "promotes the negative emotional state that maintains compulsive use",
                "cud_change": "increased",
            },
            {
                "source": "positive_subjective_response",
                "target": "subjective_reward_reinforcement",
                "relation": "strengthens reinforcement from euphoria and happiness",
                "cud_change": "increased",
            },
            {
                "source": "positive_subjective_response",
                "target": "compulsive_use",
                "relation": "positive subjective effects promote progression toward dependence",
                "cud_change": "increased",
            },
            {
                "source": "aversive_subjective_response",
                "target": "subjective_reward_reinforcement",
                "relation": "can reduce reinforcement from cannabis",
                "cud_change": "protective",
            },
            {
                "source": "aversive_subjective_response",
                "target": "compulsive_use",
                "relation": "can reduce progression toward dependence",
                "cud_change": "protective",
            },
            {
                "source": "recovery_support",
                "target": "executive_control_weakening",
                "relation": "buffers loss of top-down control",
                "cud_change": "protective",
            },
            {
                "source": "recovery_support",
                "target": "withdrawal_negative_affect",
                "relation": "buffers the negative emotional state during abstinence",
                "cud_change": "protective",
            },
            {
                "source": "endocannabinoid_system_adaptation",
                "target": "glutamate_homeostasis_disruption",
                "relation": "disrupted cannabinoid modulation destabilizes glutamate systems",
                "cud_change": "increased",
            },
            {
                "source": "endocannabinoid_system_adaptation",
                "target": "gaba_glutamate_imbalance",
                "relation": "destabilizes broader excitatory-inhibitory balance",
                "cud_change": "increased",
            },
            {
                "source": "glutamate_homeostasis_disruption",
                "target": "executive_control_weakening",
                "relation": "impairs cognitive control and decision-making systems",
                "cud_change": "increased",
            },
            {
                "source": "glutamate_homeostasis_disruption",
                "target": "cognitive_impairment",
                "relation": "impairs learning, memory, and cognition",
                "cud_change": "increased",
            },
            {
                "source": "gaba_glutamate_imbalance",
                "target": "cognitive_impairment",
                "relation": "destabilizes cortical balance needed for normal cognition",
                "cud_change": "increased",
            },
            {
                "source": "dopamine_reward_sensitization",
                "target": "striatum_proxy",
                "relation": "loads reward and motivational circuitry",
                "cud_change": "increased dysregulation",
            },
            {
                "source": "dopamine_reward_sensitization",
                "target": "craving",
                "relation": "amplifies salience and wanting",
                "cud_change": "increased",
            },
            {
                "source": "subjective_reward_reinforcement",
                "target": "craving",
                "relation": "reinforces incentive value of cannabis use",
                "cud_change": "increased",
            },
            {
                "source": "subjective_reward_reinforcement",
                "target": "compulsive_use",
                "relation": "promotes persistence of use and dependence",
                "cud_change": "increased",
            },
            {
                "source": "executive_control_weakening",
                "target": "pfc_control",
                "relation": "burdens neocortical-prefrontal self-regulation systems",
                "cud_change": "reduced function",
            },
            {
                "source": "executive_control_weakening",
                "target": "loss_of_control",
                "relation": "reduces top-down control over cannabis use",
                "cud_change": "increased",
            },
            {
                "source": "amygdala_hippocampus_pfc_disconnect",
                "target": "amygdala",
                "relation": "destabilizes emotional regulation circuitry",
                "cud_change": "increased dysregulation",
            },
            {
                "source": "amygdala_hippocampus_pfc_disconnect",
                "target": "hippocampus",
                "relation": "destabilizes memory and stress-regulation circuitry",
                "cud_change": "increased dysregulation",
            },
            {
                "source": "amygdala_hippocampus_pfc_disconnect",
                "target": "pfc_control",
                "relation": "weakens prefrontal regulation of mood and memory",
                "cud_change": "reduced function",
            },
            {
                "source": "amygdala_hippocampus_pfc_disconnect",
                "target": "mood_anxiety_circuit_dysregulation",
                "relation": "supports mood and anxiety comorbidity",
                "cud_change": "increased",
            },
            {
                "source": "mood_anxiety_circuit_dysregulation",
                "target": "amygdala",
                "relation": "loads fear/anxiety reactivity",
                "cud_change": "increased dysregulation",
            },
            {
                "source": "mood_anxiety_circuit_dysregulation",
                "target": "mood_anxiety_comorbidity",
                "relation": "supports comorbid mood and anxiety symptoms",
                "cud_change": "increased",
            },
            {
                "source": "psychosis_vulnerability",
                "target": "amygdala",
                "relation": "amplifies threat salience and paranoia vulnerability",
                "cud_change": "increased dysregulation",
            },
            {
                "source": "psychosis_vulnerability",
                "target": "psychosis_sensitivity",
                "relation": "raises risk for cannabis-linked psychotic symptoms",
                "cud_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "cognitive_impairment",
                "relation": "hippocampal burden contributes to memory deficits",
                "cud_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "loss_of_control",
                "relation": "reduced frontal control weakens regulation of use",
                "cud_change": "increased",
            },
            {
                "source": "striatum_proxy",
                "target": "craving",
                "relation": "reward-circuit activation reinforces wanting",
                "cud_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "cognitive_impairment",
                "relation": "cerebellar burden contributes to broader neurocognitive dysfunction",
                "cud_change": "increased",
            },
            {
                "source": "craving",
                "target": "compulsive_use",
                "relation": "craving promotes repeated and persistent use",
                "cud_change": "increased",
            },
            {
                "source": "compulsive_use",
                "target": "loss_of_control",
                "relation": "persistent use entrenches impaired control",
                "cud_change": "increased",
            },
            {
                "source": "negative_affect_withdrawal",
                "target": "withdrawal_negative_affect",
                "relation": "drives the negative emotional state during abstinence",
                "cud_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "compulsive_use",
                "relation": "negative reinforcement promotes continued use",
                "cud_change": "increased",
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

    def _region_rank(self, region: Any) -> Tuple[int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {
            "hippocampus",
            "amygdala",
            "prefrontal cortex",
            "striatum",
            "basal ganglia",
            "cerebellum",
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
        """
        Helper for refining proxy searches against the atlas.
        Useful for tuning striatal or cerebellar candidates.
        """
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

    def _main_component(
        self,
        region: Any,
    ) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        props = self._spatial_props_list(region)
        if not props:
            return None, None

        main = max(props, key=lambda p: getattr(p, "volume", 0.0) or 0.0)

        centroid = getattr(main, "centroid", None)
        if centroid is not None:
            try:
                centroid_xyz = tuple(float(x) for x in centroid)
            except Exception:
                centroid_xyz = None
        else:
            centroid_xyz = None

        try:
            volume_mm3 = float(getattr(main, "volume", float("nan")))
        except Exception:
            volume_mm3 = None

        return centroid_xyz, volume_mm3

    def _safe_features(self, concept: Any, modality: Any, **kwargs: Any) -> List[Any]:
        try:
            with siibra.QUIET:
                feats = siibra.features.get(concept, modality, **kwargs)
            return list(feats) if feats else []
        except Exception:
            return []

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features(region, "receptor density fingerprint")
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
        feats = self._safe_features(region, "gene expressions", gene=list(genes))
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

            summary = (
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
            )
            return summary

        return df.reset_index(drop=True)

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features(self.parcellation, "StreamlineCounts")
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next(
            (f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort),
            feats[0],
        )

        try:
            data = getattr(compound, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            self._connectivity_matrix = compound[0].data.copy()
        except Exception:
            self._connectivity_matrix = pd.DataFrame()

        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == region.name]
        if exact:
            return exact[0]

        rn = region.name.lower()
        fuzzy = [
            x
            for x in labels
            if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn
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
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(
        self,
        node_keys: Sequence[str] = (
            "hippocampus",
            "amygdala",
            "pfc_control",
            "striatum_proxy",
            "cerebellum_proxy",
        ),
    ) -> pd.DataFrame:
        """
        Extract a representative structural-connectivity submatrix for the CUD circuit.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        labels = []
        names = []

        for key in node_keys:
            region = self.region_objects.get(key)
            if region is None:
                continue

            match = self._match_region_label(list(matrix.index), region)
            if match is None:
                continue

            labels.append(match)
            names.append(region.name)

        if not labels:
            return pd.DataFrame()

        try:
            sub = matrix.loc[labels, labels].copy()
            sub.index = names
            sub.columns = names
            return sub
        except Exception:
            return pd.DataFrame()

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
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
                warnings.warn(f"Could not resolve a Julich region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.upper(),
                        "node_type": "region",
                        "description": "Atlas-backed node (unresolved in this environment)",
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
                    "description": "Atlas-backed CUD circuit node",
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
        genetic_vulnerability: float,
        adolescent_onset: float,
        high_thc_low_cbd_exposure: float,
        chronic_cannabis_exposure: float,
        positive_subjective_response: float,
        aversive_subjective_response: float,
        recovery_support: float,
    ) -> Dict[str, pd.Series]:
        """
        Simple normalized 0..1 simulator.

        Higher values mean stronger dysregulation / symptom burden.
        aversive_subjective_response and recovery_support are protective in some paths.
        """
        g = self._clip01(genetic_vulnerability)
        a = self._clip01(adolescent_onset)
        p = self._clip01(high_thc_low_cbd_exposure)
        c = self._clip01(chronic_cannabis_exposure)
        pos = self._clip01(positive_subjective_response)
        av = self._clip01(aversive_subjective_response)
        r = self._clip01(recovery_support)

        # Latent biology
        adolescent_neurodevelopmental_vulnerability = self._clip01(
            0.45 * a + 0.10 * g
        )
        endocannabinoid_system_adaptation = self._clip01(
            0.35 * c + 0.20 * p + 0.15 * adolescent_neurodevelopmental_vulnerability - 0.15 * r
        )
        glutamate_homeostasis_disruption = self._clip01(
            0.35 * endocannabinoid_system_adaptation
            + 0.20 * c
            + 0.15 * adolescent_neurodevelopmental_vulnerability
            - 0.10 * r
        )
        gaba_glutamate_imbalance = self._clip01(
            0.30 * glutamate_homeostasis_disruption + 0.20 * endocannabinoid_system_adaptation
        )
        dopamine_reward_sensitization = self._clip01(
            0.25 * endocannabinoid_system_adaptation
            + 0.25 * pos
            + 0.15 * p
            + 0.10 * g
            - 0.20 * av
        )
        subjective_reward_reinforcement = self._clip01(
            0.35 * pos + 0.25 * dopamine_reward_sensitization - 0.25 * av
        )
        executive_control_weakening = self._clip01(
            0.30 * c
            + 0.25 * glutamate_homeostasis_disruption
            + 0.15 * adolescent_neurodevelopmental_vulnerability
            - 0.25 * r
        )
        amygdala_hippocampus_pfc_disconnect = self._clip01(
            0.30 * c
            + 0.20 * glutamate_homeostasis_disruption
            + 0.15 * adolescent_neurodevelopmental_vulnerability
            - 0.20 * r
        )
        mood_anxiety_circuit_dysregulation = self._clip01(
            0.30 * amygdala_hippocampus_pfc_disconnect
            + 0.20 * c
            + 0.10 * adolescent_neurodevelopmental_vulnerability
        )
        psychosis_vulnerability = self._clip01(
            0.25 * g
            + 0.25 * p
            + 0.20 * dopamine_reward_sensitization
            + 0.10 * adolescent_neurodevelopmental_vulnerability
            + 0.10 * c
            - 0.20 * av
        )
        negative_affect_withdrawal = self._clip01(
            0.30 * c
            + 0.20 * executive_control_weakening
            + 0.20 * mood_anxiety_circuit_dysregulation
            - 0.20 * r
        )

        # Regional state proxies
        hippocampus = self._clip01(
            0.35 * glutamate_homeostasis_disruption
            + 0.25 * amygdala_hippocampus_pfc_disconnect
            + 0.10 * c
        )
        amygdala = self._clip01(
            0.35 * mood_anxiety_circuit_dysregulation
            + 0.20 * psychosis_vulnerability
            + 0.10 * p
        )
        pfc_control = self._clip01(
            0.45 * executive_control_weakening
            + 0.20 * amygdala_hippocampus_pfc_disconnect
            - 0.15 * r
        )
        striatum_proxy = self._clip01(
            0.40 * dopamine_reward_sensitization
            + 0.25 * subjective_reward_reinforcement
            + 0.10 * c
        )
        cerebellum_proxy = self._clip01(
            0.30 * c
            + 0.20 * glutamate_homeostasis_disruption
            + 0.10 * adolescent_neurodevelopmental_vulnerability
        )

        # Symptoms / behavior
        craving = self._clip01(
            0.35 * subjective_reward_reinforcement
            + 0.25 * striatum_proxy
            + 0.10 * p
            - 0.10 * av
        )
        compulsive_use = self._clip01(
            0.35 * craving
            + 0.25 * c
            + 0.20 * subjective_reward_reinforcement
            + 0.10 * negative_affect_withdrawal
            - 0.15 * av
            - 0.15 * r
        )
        loss_of_control = self._clip01(
            0.35 * executive_control_weakening
            + 0.25 * craving
            + 0.20 * compulsive_use
            - 0.15 * r
        )
        withdrawal_negative_affect = self._clip01(
            0.45 * negative_affect_withdrawal
            + 0.20 * mood_anxiety_circuit_dysregulation
            - 0.15 * r
        )
        cognitive_impairment = self._clip01(
            0.35 * hippocampus
            + 0.30 * pfc_control
            + 0.15 * glutamate_homeostasis_disruption
            + 0.10 * cerebellum_proxy
        )
        mood_anxiety_comorbidity = self._clip01(
            0.35 * amygdala
            + 0.25 * mood_anxiety_circuit_dysregulation
            + 0.15 * withdrawal_negative_affect
            - 0.10 * r
        )
        psychosis_sensitivity = self._clip01(
            0.40 * psychosis_vulnerability
            + 0.25 * amygdala
            + 0.15 * p
            - 0.15 * av
        )

        return {
            "inputs": pd.Series(
                {
                    "genetic_vulnerability": g,
                    "adolescent_onset": a,
                    "high_thc_low_cbd_exposure": p,
                    "chronic_cannabis_exposure": c,
                    "positive_subjective_response": pos,
                    "aversive_subjective_response": av,
                    "recovery_support": r,
                }
            ),
            "latents": pd.Series(
                {
                    "endocannabinoid_system_adaptation": endocannabinoid_system_adaptation,
                    "glutamate_homeostasis_disruption": glutamate_homeostasis_disruption,
                    "dopamine_reward_sensitization": dopamine_reward_sensitization,
                    "executive_control_weakening": executive_control_weakening,
                    "amygdala_hippocampus_pfc_disconnect": amygdala_hippocampus_pfc_disconnect,
                    "negative_affect_withdrawal": negative_affect_withdrawal,
                    "psychosis_vulnerability": psychosis_vulnerability,
                    "mood_anxiety_circuit_dysregulation": mood_anxiety_circuit_dysregulation,
                    "gaba_glutamate_imbalance": gaba_glutamate_imbalance,
                    "subjective_reward_reinforcement": subjective_reward_reinforcement,
                    "adolescent_neurodevelopmental_vulnerability": adolescent_neurodevelopmental_vulnerability,
                    "gene_environment_sensitization": self._clip01(0.30 * g + 0.20 * a + 0.20 * c),
                }
            ).sort_values(ascending=False),
            "regional_state": pd.Series(
                {
                    "hippocampus": hippocampus,
                    "amygdala": amygdala,
                    "pfc_control": pfc_control,
                    "striatum_proxy": striatum_proxy,
                    "cerebellum_proxy": cerebellum_proxy,
                }
            ).sort_values(ascending=False),
            "symptoms": pd.Series(
                {
                    "compulsive_use": compulsive_use,
                    "loss_of_control": loss_of_control,
                    "craving": craving,
                    "withdrawal_negative_affect": withdrawal_negative_affect,
                    "cognitive_impairment": cognitive_impairment,
                    "mood_anxiety_comorbidity": mood_anxiety_comorbidity,
                    "psychosis_sensitivity": psychosis_sensitivity,
                }
            ).sort_values(ascending=False),
            "phenotypes": pd.Series(
                {
                    "adolescent_high_potency_profile": self._clip01(
                        0.40 * adolescent_neurodevelopmental_vulnerability
                        + 0.30 * p
                        + 0.20 * psychosis_sensitivity
                    ),
                    "reward_reinforced_cud_profile": self._clip01(
                        0.45 * subjective_reward_reinforcement
                        + 0.30 * compulsive_use
                        + 0.10 * pos
                    ),
                    "withdrawal_negative_affect_profile": self._clip01(
                        0.45 * withdrawal_negative_affect
                        + 0.25 * negative_affect_withdrawal
                        + 0.20 * compulsive_use
                    ),
                    "psychosis_vulnerable_cud_profile": self._clip01(
                        0.45 * psychosis_sensitivity
                        + 0.25 * psychosis_vulnerability
                        + 0.15 * p
                    ),
                }
            ).sort_values(ascending=False),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Map an MNI coordinate into probabilistic Julich assignments.

        Example:
            model.assign_mni_point((-22, -10, -12)).head(10)
        """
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
        return assignments

    def region_mask(self, node_key: str):
        """
        Return a siibra regional mask object for a resolved node.
        Use .fetch() to obtain the NIfTI image.
        """
        region = self.region_objects[node_key]
        return region.get_regional_mask(self.space, maptype="labelled")


if __name__ == "__main__":
    model = CannabisUseDisorderModel()

    # Build atlas-backed graph + evidence tables
    bundle = model.build()

    print("\n=== NODES ===")
    print(
        bundle["nodes"][
            ["key", "node_type", "atlas_region", "centroid_mni", "feature_summary"]
        ].to_string(index=False)
    )

    print("\n=== EDGES ===")
    print(
        bundle["edges"][["source", "target", "relation", "cud_change"]].to_string(index=False)
    )

    print("\n=== CIRCUIT CONNECTIVITY SUBMATRIX ===")
    if not bundle["circuit_connectivity"].empty:
        print(bundle["circuit_connectivity"].to_string())
    else:
        print("No circuit connectivity submatrix available.")

    for key in ["hippocampus", "amygdala", "pfc_control", "striatum_proxy", "cerebellum_proxy"]:
        print(f"\n=== {key.upper()} : receptor fingerprint ===")
        if not bundle["receptors"][key].empty:
            print(bundle["receptors"][key].head(10).to_string(index=False))
        else:
            print("No receptor fingerprint available for this node.")

        print(f"\n=== {key.upper()} : gene panel summary ===")
        if not bundle["genes"][key].empty:
            print(bundle["genes"][key].to_string(index=False))
        else:
            print("No gene-expression summary available for this node.")

        print(f"\n=== {key.upper()} : top structural connectivity ===")
        if not bundle["connectivity_profiles"][key].empty:
            print(bundle["connectivity_profiles"][key].head(10).to_string(index=False))
        else:
            print("No connectivity profile available for this node.")

    # Example simulation
    sim = model.simulate(
        genetic_vulnerability=0.70,
        adolescent_onset=0.80,
        high_thc_low_cbd_exposure=0.85,
        chronic_cannabis_exposure=0.75,
        positive_subjective_response=0.80,
        aversive_subjective_response=0.20,
        recovery_support=0.20,
    )

    print("\n=== LATENT BIOLOGY ===")
    print(sim["latents"].to_string())

    print("\n=== REGIONAL STATE ===")
    print(sim["regional_state"].to_string())

    print("\n=== SYMPTOMS ===")
    print(sim["symptoms"].to_string())

    print("\n=== PHENOTYPES ===")
    print(sim["phenotypes"].to_string())

    # Example coordinate assignment:
    # print(model.assign_mni_point((-22, -10, -12)).head(10))

    # Example proxy tuning:
    # print(model.suggest_regions("accumbens").to_string(index=False))
    # print(model.suggest_regions("cerebellum").to_string(index=False))
