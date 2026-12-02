# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import siibra


# Cannabis intoxication-oriented panel:
# - cannabinoid signaling
# - dopamine / salience / psychosis risk
# - GABA / glutamate balance
# - stress responsivity / psychosis vulnerability
DEFAULT_GENE_PANEL = [
    "CNR1",    # CB1 receptor
    "FAAH",    # endocannabinoid degradation
    "MGLL",    # 2-AG metabolism
    "DRD2",    # dopamine receptor
    "SLC6A3",  # dopamine transporter
    "COMT",    # dopamine metabolism / psychosis moderation
    "AKT1",    # cannabis-psychosis moderation candidate
    "SLC6A4",  # serotonin transporter
    "DBH",     # norepinephrine synthesis step
    "GABRA2",  # GABA-A receptor
    "GABRB2",  # GABA-A receptor
    "GAD1",    # GABA synthesis
    "GRIN2B",  # NMDA receptor subunit
    "SLC1A1",  # glutamate transport
    "NR3C1",   # glucocorticoid receptor
    "FKBP5",   # stress responsivity
    "BDNF",    # plasticity
]


class CannabisIntoxicationModel:
    """
    Atlas-grounded mechanistic scaffold for Cannabis Intoxication.

    What it does:
      1) Resolves cannabis-intoxication-relevant anatomy to Julich regions when possible.
      2) Pulls receptor, gene-expression, and structural-connectivity evidence.
      3) Builds a node/edge graph from the chapter text.
      4) Simulates acute intoxication, cognitive impairment, anxiety/paranoia,
         motor incoordination, and psychotomimetic reactions.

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
        self.parcellation = self.atlas.parcellations.get(parcellation_spec)
        self.space_spec = space_spec
        self.space = self.atlas.spaces.get(space_spec)
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort

        # Chapter-consistent circuit: hippocampus, amygdala, prefrontal cortex,
        # striatum/basal ganglia, cerebellum.
        # Striatum and cerebellum are proxies because exact labels vary.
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
            "thc_load": "Acute THC exposure/intoxication load",
            "cbd_buffer": "Protective cannabidiol buffering against psychotomimetic effects",
            "genetic_psychosis_vulnerability": "Genetic vulnerability to cannabis-induced psychosis",
            "chronic_cannabis_exposure": "Longer-term exposure shaping structural and functional vulnerability",
            "naive_anxious_context": "Naive use, anxiety-prone state, or threatening setting increasing adverse reactions",
        }

        self.latent_nodes: Dict[str, str] = {
            "cb1_overactivation": "Sustained THC-like activation of the endogenous cannabinoid signaling system",
            "retrograde_signaling_override": "Global override of normal endocannabinoid retrograde modulation",
            "gaba_release_suppression": "Presynaptic suppression of GABA release",
            "glutamate_release_suppression": "Presynaptic suppression of glutamate release",
            "excitatory_inhibitory_disruption": "Network imbalance from simultaneous GABA/glutamate disruption",
            "dopamine_disinhibition": "Downstream disinhibition of dopamine-linked salience circuitry",
            "hippocampal_memory_disruption": "Memory and learning disruption in hippocampal systems",
            "amygdala_anxiety_reactivity": "Heightened fear/anxiety/paranoia vulnerability",
            "psychotomimetic_liability": "Acute vulnerability to paranoia, altered perception, and psychotic-like effects",
            "frontal_cognitive_control_disruption": "Impaired executive control, attention, and working regulation",
        }

        self.symptom_nodes: Dict[str, str] = {
            "euphoria_relaxation": "Relaxation and euphoria",
            "attention_learning_memory_impairment": "Deficits in attention, learning, and memory",
            "altered_perception": "Mild hallucinogenic or perceptual disturbance",
            "anxiety_paranoia": "Anxiety, panic, dysphoria, or paranoia",
            "motor_incoordination": "Sedation and impaired motor coordination",
            "psychotomimetic_reaction": "Acute psychotic-like intoxication state",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "thc_load",
                "target": "cb1_overactivation",
                "relation": "mimics endogenous cannabinoid signaling in a widespread and sustained way",
                "cannabis_change": "increased",
            },
            {
                "source": "thc_load",
                "target": "retrograde_signaling_override",
                "relation": "overrides normal on-demand retrograde signaling",
                "cannabis_change": "increased",
            },
            {
                "source": "cbd_buffer",
                "target": "psychotomimetic_liability",
                "relation": "buffers THC-linked psychotomimetic burden",
                "cannabis_change": "protective",
            },
            {
                "source": "cbd_buffer",
                "target": "anxiety_paranoia",
                "relation": "buffers adverse psychological effects",
                "cannabis_change": "protective",
            },
            {
                "source": "genetic_psychosis_vulnerability",
                "target": "psychotomimetic_liability",
                "relation": "raises vulnerability to cannabis-induced psychotic-like reactions",
                "cannabis_change": "increased susceptibility",
            },
            {
                "source": "genetic_psychosis_vulnerability",
                "target": "dopamine_disinhibition",
                "relation": "raises vulnerability of salience systems to THC-related dysregulation",
                "cannabis_change": "increased susceptibility",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "amygdala",
                "relation": "is associated with chronic structural/functional burden in emotional circuitry",
                "cannabis_change": "increased burden",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "pfc_control",
                "relation": "is associated with chronic frontal cognitive burden",
                "cannabis_change": "increased burden",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "striatum_proxy",
                "relation": "is associated with chronic reward-processing burden",
                "cannabis_change": "increased burden",
            },
            {
                "source": "chronic_cannabis_exposure",
                "target": "cerebellum_proxy",
                "relation": "is associated with chronic motor-control burden",
                "cannabis_change": "increased burden",
            },
            {
                "source": "naive_anxious_context",
                "target": "amygdala_anxiety_reactivity",
                "relation": "increases vulnerability to adverse affective reactions",
                "cannabis_change": "increased",
            },
            {
                "source": "naive_anxious_context",
                "target": "anxiety_paranoia",
                "relation": "biases intoxication toward panic and paranoia",
                "cannabis_change": "increased",
            },
            {
                "source": "cb1_overactivation",
                "target": "gaba_release_suppression",
                "relation": "suppresses presynaptic GABA release",
                "cannabis_change": "increased",
            },
            {
                "source": "cb1_overactivation",
                "target": "glutamate_release_suppression",
                "relation": "suppresses presynaptic glutamate release",
                "cannabis_change": "increased",
            },
            {
                "source": "retrograde_signaling_override",
                "target": "excitatory_inhibitory_disruption",
                "relation": "globally disrupts normative synaptic balance",
                "cannabis_change": "increased",
            },
            {
                "source": "gaba_release_suppression",
                "target": "dopamine_disinhibition",
                "relation": "disinhibits downstream dopamine-linked circuits",
                "cannabis_change": "increased",
            },
            {
                "source": "gaba_release_suppression",
                "target": "excitatory_inhibitory_disruption",
                "relation": "destabilizes inhibitory control",
                "cannabis_change": "increased",
            },
            {
                "source": "glutamate_release_suppression",
                "target": "excitatory_inhibitory_disruption",
                "relation": "destabilizes excitatory signaling needed for normal cognition",
                "cannabis_change": "increased",
            },
            {
                "source": "glutamate_release_suppression",
                "target": "hippocampal_memory_disruption",
                "relation": "impairs memory and learning-related signaling",
                "cannabis_change": "increased",
            },
            {
                "source": "excitatory_inhibitory_disruption",
                "target": "attention_learning_memory_impairment",
                "relation": "disrupts attention, learning, and memory during intoxication",
                "cannabis_change": "increased",
            },
            {
                "source": "excitatory_inhibitory_disruption",
                "target": "motor_incoordination",
                "relation": "contributes to sedation and impaired coordination",
                "cannabis_change": "increased",
            },
            {
                "source": "hippocampal_memory_disruption",
                "target": "hippocampus",
                "relation": "burdens hippocampal memory circuitry",
                "cannabis_change": "increased dysregulation",
            },
            {
                "source": "hippocampal_memory_disruption",
                "target": "attention_learning_memory_impairment",
                "relation": "drives memory and learning deficits",
                "cannabis_change": "increased",
            },
            {
                "source": "dopamine_disinhibition",
                "target": "striatum_proxy",
                "relation": "loads reward and salience circuits",
                "cannabis_change": "increased dysregulation",
            },
            {
                "source": "dopamine_disinhibition",
                "target": "euphoria_relaxation",
                "relation": "supports the sought-after rewarding effects",
                "cannabis_change": "increased",
            },
            {
                "source": "dopamine_disinhibition",
                "target": "altered_perception",
                "relation": "can contribute to altered salience and perceptual changes",
                "cannabis_change": "increased",
            },
            {
                "source": "dopamine_disinhibition",
                "target": "psychotomimetic_liability",
                "relation": "can lower the threshold for psychotic-like experiences",
                "cannabis_change": "increased",
            },
            {
                "source": "amygdala_anxiety_reactivity",
                "target": "amygdala",
                "relation": "loads fear and anxiety circuitry",
                "cannabis_change": "increased dysregulation",
            },
            {
                "source": "amygdala_anxiety_reactivity",
                "target": "anxiety_paranoia",
                "relation": "drives panic, dysphoria, and paranoia",
                "cannabis_change": "increased",
            },
            {
                "source": "frontal_cognitive_control_disruption",
                "target": "pfc_control",
                "relation": "burdens prefrontal executive regulation",
                "cannabis_change": "reduced function",
            },
            {
                "source": "frontal_cognitive_control_disruption",
                "target": "attention_learning_memory_impairment",
                "relation": "worsens attention and executive control deficits",
                "cannabis_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "psychotomimetic_liability",
                "relation": "normally constrains aberrant salience and interpretation",
                "cannabis_change": "reduced inhibition",
            },
            {
                "source": "striatum_proxy",
                "target": "euphoria_relaxation",
                "relation": "supports reward-related intoxication effects",
                "cannabis_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "motor_incoordination",
                "relation": "cerebellar burden contributes to coordination problems",
                "cannabis_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "altered_perception",
                "relation": "raises likelihood of hallucinogenic-like alterations",
                "cannabis_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "psychotomimetic_reaction",
                "relation": "supports acute psychotic-like intoxication states",
                "cannabis_change": "increased",
            },
            {
                "source": "altered_perception",
                "target": "psychotomimetic_reaction",
                "relation": "contributes to acute psychotic-like presentation",
                "cannabis_change": "increased",
            },
            {
                "source": "anxiety_paranoia",
                "target": "psychotomimetic_reaction",
                "relation": "contributes to adverse high-paranoia intoxication states",
                "cannabis_change": "increased",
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
    def _name_of(obj: Any) -> str:
        """
        Best-effort string label for region-like or index-like objects.
        """
        if obj is None:
            return ""

        if isinstance(obj, str):
            return obj

        name = getattr(obj, "name", None)
        if isinstance(name, str) and name:
            return name

        label = getattr(obj, "label", None)
        if isinstance(label, str) and label:
            return label

        identifier = getattr(obj, "identifier", None)
        if isinstance(identifier, str) and identifier:
            return identifier

        if isinstance(obj, tuple):
            parts = [str(x) for x in obj if x is not None and str(x) != ""]
            return " | ".join(parts)

        return str(obj)

    @staticmethod
    def _clip01(value: Any) -> float:
        """
        Clamp a numeric input to the closed interval [0, 1].
        Non-numeric or missing values fall back to 0.0.
        """
        try:
            x = float(value)
        except Exception:
            return 0.0

        if pd.isna(x):
            return 0.0

        return max(0.0, min(1.0, x))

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
        Extract a representative structural-connectivity submatrix for the cannabis intoxication circuit.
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
                    "description": "Atlas-backed cannabis intoxication circuit node",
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
        thc_load: float,
        cbd_buffer: float,
        genetic_psychosis_vulnerability: float,
        chronic_cannabis_exposure: float,
        naive_anxious_context: float,
    ) -> Dict[str, pd.Series]:
        """
        Simple normalized 0..1 simulator.

        Higher values mean stronger intoxication-related dysregulation / symptom burden.
        Higher cbd_buffer is protective.
        """
        thc = self._clip01(thc_load)
        cbd = self._clip01(cbd_buffer)
        gpv = self._clip01(genetic_psychosis_vulnerability)
        chronic = self._clip01(chronic_cannabis_exposure)
        ctx = self._clip01(naive_anxious_context)

        # Latent biology
        cb1_overactivation = self._clip01(0.60 * thc + 0.10 * chronic - 0.25 * cbd)
        retrograde_signaling_override = self._clip01(0.45 * thc + 0.20 * cb1_overactivation - 0.20 * cbd)
        gaba_release_suppression = self._clip01(0.45 * cb1_overactivation + 0.15 * thc)
        glutamate_release_suppression = self._clip01(0.45 * cb1_overactivation + 0.15 * thc)
        excitatory_inhibitory_disruption = self._clip01(
            0.25 * retrograde_signaling_override
            + 0.25 * gaba_release_suppression
            + 0.25 * glutamate_release_suppression
            + 0.10 * chronic
            - 0.10 * cbd
        )
        dopamine_disinhibition = self._clip01(
            0.35 * gaba_release_suppression
            + 0.25 * cb1_overactivation
            + 0.10 * gpv
            - 0.10 * cbd
        )
        hippocampal_memory_disruption = self._clip01(
            0.35 * glutamate_release_suppression
            + 0.25 * excitatory_inhibitory_disruption
            + 0.10 * thc
        )
        amygdala_anxiety_reactivity = self._clip01(
            0.35 * ctx
            + 0.20 * thc
            + 0.15 * cb1_overactivation
            + 0.10 * chronic
            - 0.20 * cbd
        )
        psychotomimetic_liability = self._clip01(
            0.30 * gpv
            + 0.25 * dopamine_disinhibition
            + 0.15 * amygdala_anxiety_reactivity
            + 0.10 * chronic
            + 0.10 * thc
            - 0.25 * cbd
        )
        frontal_cognitive_control_disruption = self._clip01(
            0.25 * excitatory_inhibitory_disruption
            + 0.20 * dopamine_disinhibition
            + 0.15 * hippocampal_memory_disruption
            + 0.10 * chronic
            - 0.15 * cbd
        )

        # Regional state proxies
        hippocampus = self._clip01(0.50 * hippocampal_memory_disruption + 0.10 * thc)
        amygdala = self._clip01(0.45 * amygdala_anxiety_reactivity + 0.10 * psychotomimetic_liability)
        pfc_control = self._clip01(
            0.45 * frontal_cognitive_control_disruption
            + 0.15 * chronic
            - 0.10 * cbd
        )
        striatum_proxy = self._clip01(
            0.40 * dopamine_disinhibition
            + 0.20 * psychotomimetic_liability
            + 0.10 * chronic
        )
        cerebellum_proxy = self._clip01(
            0.35 * excitatory_inhibitory_disruption
            + 0.20 * chronic
            + 0.10 * thc
        )

        # Symptoms
        euphoria_relaxation = self._clip01(
            0.35 * dopamine_disinhibition
            + 0.20 * cb1_overactivation
            + 0.15 * striatum_proxy
            - 0.05 * ctx
        )
        attention_learning_memory_impairment = self._clip01(
            0.35 * hippocampal_memory_disruption
            + 0.25 * frontal_cognitive_control_disruption
            + 0.15 * glutamate_release_suppression
        )
        altered_perception = self._clip01(
            0.35 * psychotomimetic_liability
            + 0.20 * dopamine_disinhibition
            + 0.10 * thc
        )
        anxiety_paranoia = self._clip01(
            0.35 * amygdala_anxiety_reactivity
            + 0.25 * psychotomimetic_liability
            + 0.15 * ctx
            - 0.20 * cbd
        )
        motor_incoordination = self._clip01(
            0.35 * cerebellum_proxy
            + 0.20 * excitatory_inhibitory_disruption
            + 0.10 * thc
        )
        psychotomimetic_reaction = self._clip01(
            0.40 * altered_perception
            + 0.30 * anxiety_paranoia
            + 0.20 * psychotomimetic_liability
            - 0.10 * cbd
        )

        return {
            "inputs": pd.Series(
                {
                    "thc_load": thc,
                    "cbd_buffer": cbd,
                    "genetic_psychosis_vulnerability": gpv,
                    "chronic_cannabis_exposure": chronic,
                    "naive_anxious_context": ctx,
                }
            ),
            "latents": pd.Series(
                {
                    "cb1_overactivation": cb1_overactivation,
                    "retrograde_signaling_override": retrograde_signaling_override,
                    "gaba_release_suppression": gaba_release_suppression,
                    "glutamate_release_suppression": glutamate_release_suppression,
                    "excitatory_inhibitory_disruption": excitatory_inhibitory_disruption,
                    "dopamine_disinhibition": dopamine_disinhibition,
                    "hippocampal_memory_disruption": hippocampal_memory_disruption,
                    "amygdala_anxiety_reactivity": amygdala_anxiety_reactivity,
                    "psychotomimetic_liability": psychotomimetic_liability,
                    "frontal_cognitive_control_disruption": frontal_cognitive_control_disruption,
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
                    "psychotomimetic_reaction": psychotomimetic_reaction,
                    "anxiety_paranoia": anxiety_paranoia,
                    "attention_learning_memory_impairment": attention_learning_memory_impairment,
                    "altered_perception": altered_perception,
                    "motor_incoordination": motor_incoordination,
                    "euphoria_relaxation": euphoria_relaxation,
                }
            ).sort_values(ascending=False),
            "phenotypes": pd.Series(
                {
                    "reward_relaxation_profile": self._clip01(
                        0.45 * euphoria_relaxation
                        + 0.25 * cb1_overactivation
                        + 0.15 * striatum_proxy
                    ),
                    "anxious_paranoid_high": self._clip01(
                        0.45 * anxiety_paranoia
                        + 0.25 * amygdala_anxiety_reactivity
                        + 0.20 * psychotomimetic_liability
                    ),
                    "cognitive_intoxication_profile": self._clip01(
                        0.50 * attention_learning_memory_impairment
                        + 0.20 * hippocampal_memory_disruption
                        + 0.15 * frontal_cognitive_control_disruption
                    ),
                    "psychosis_vulnerable_intoxication": self._clip01(
                        0.45 * psychotomimetic_reaction
                        + 0.25 * psychotomimetic_liability
                        + 0.15 * genetic_psychosis_vulnerability
                    ),
                }
            ).sort_values(ascending=False),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Map an MNI coordinate into probabilistic Julich assignments.

        Example:
            model.assign_mni_point((-20, -10, -14)).head(10)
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
    model = CannabisIntoxicationModel()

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
        bundle["edges"][["source", "target", "relation", "cannabis_change"]].to_string(index=False)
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
        thc_load=0.90,
        cbd_buffer=0.10,
        genetic_psychosis_vulnerability=0.60,
        chronic_cannabis_exposure=0.45,
        naive_anxious_context=0.70,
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
    # print(model.assign_mni_point((-20, -10, -14)).head(10))

    # Example proxy tuning:
    # print(model.suggest_regions("accumbens").to_string(index=False))
    # print(model.suggest_regions("cerebellum").to_string(index=False))
