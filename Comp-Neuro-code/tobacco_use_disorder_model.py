# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Tobacco Use Disorder siibra scaffold.

This script turns a chapter-level biological summary of Tobacco Use Disorder
into a transparent, atlas-grounded mechanistic scaffold using siibra. It is
intended for research prototyping, feature exploration, and educational
modeling.

It is not a diagnostic, prognostic, or treatment tool.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra  # type: ignore
except Exception as exc:  # pragma: no cover - environment dependent
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - environment dependent
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_TUD_GENE_PANEL = [
    # Nicotinic acetylcholine receptor cluster most emphasized in the chapter
    "CHRNA5",
    "CHRNA3",
    "CHRNB4",
    "CHRNA4",
    "CHRNB2",
    # Dopamine / reward signaling
    "DRD2",
    "SLC6A3",
    "COMT",
    # Stress, mood, and withdrawal modulation
    "DBH",
    "SLC6A4",
    # Endogenous opioid reinforcement / analgesia
    "OPRM1",
    # Excitatory / inhibitory balance
    "GRIN2B",
    "GABRA2",
    # Plasticity / long-term adaptation
    "BDNF",
]


class TobaccoUseDisorderModel:
    """
    Atlas-grounded mechanistic scaffold for Tobacco Use Disorder.

    Conceptual flow
    ---------------
    inputs -> latent biology -> regional state -> symptoms -> phenotype summaries

    Modeling choices
    ----------------
    - Treats chronic nicotine exposure as the main upstream pharmacologic driver.
    - Keeps nicotinic receptor pharmacology, dopamine reward, glutamate/GABA
      modulation, norepinephrine, serotonin, endogenous opioids, and dependence
      neuroadaptation primarily as latent biology rather than forcing them into
      parcels.
    - Atlas-anchors only the chapter's named or strongly implied nodes:
      VTA proxy, nucleus accumbens / ventral striatum proxy, amygdala,
      hippocampus, and prefrontal control.
    - Models chronic smoking as a competition between bottom-up reward/cue drive
      and top-down prefrontal control.
    - Represents cessation support as a protective factor that can reduce
      withdrawal burden, cue reactivity, and relapse pressure.
    - Uses normalized 0..1 values for interpretability.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        assignment_space_spec: str = "mni152",
        connectivity_cohort: str = "HCP",
    ) -> None:
        if siibra is None:  # pragma: no cover - depends on runtime environment
            raise ImportError(
                "siibra is required to use TobaccoUseDisorderModel. "
                "Install siibra in your environment before running this scaffold."
            ) from _SIIBRA_IMPORT_ERROR

        self.atlas_spec = atlas_spec
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space_spec = assignment_space_spec
        self.connectivity_cohort = connectivity_cohort

        # Compatibility-first initialization.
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
        try:
            self.assignment_space = (
                self.atlas.get_space(assignment_space_spec)
                if hasattr(self.atlas, "get_space")
                else self.atlas.spaces.get(assignment_space_spec)
            )
        except Exception:
            self.assignment_space = assignment_space_spec

        self.region_candidates: Dict[str, List[str]] = {
            "vta_proxy": [
                "ventral tegmental area left",
                "ventral tegmental area",
                "tegmental area",
                "midbrain left",
                "midbrain",
            ],
            "nucleus_accumbens_proxy": [
                "nucleus accumbens left",
                "accumbens left",
                "nucleus accumbens",
                "accumbens",
                "ventral striatum left",
                "ventral striatum",
                "striatum left",
                "striatum",
            ],
            "pfc_control": [
                "Area 46 left",
                "Area 9 left",
                "Area Fp1 left",
                "Area Fp2 left",
                "prefrontal cortex left",
                "prefrontal cortex",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala left",
                "amygdala",
            ],
            "hippocampus": [
                "CA1 left",
                "CA3 left",
                "DG left",
                "hippocampus left",
                "hippocampus",
            ],
        }

        self.region_node_notes: Dict[str, str] = {
            "vta_proxy": (
                "Conservative mesencephalic dopamine-origin proxy for nicotine-sensitive VTA reward drive."
            ),
            "nucleus_accumbens_proxy": (
                "Conservative ventral-striatal reinforcement proxy for nicotine reward and craving."
            ),
            "pfc_control": (
                "Conservative prefrontal top-down control node; lower simulated values indicate weaker inhibitory control."
            ),
            "amygdala": (
                "Emotional salience and threat/stress node contributing to cue-reactivity and withdrawal anxiety."
            ),
            "hippocampus": (
                "Context-memory and cue-association node that can reactivate smoking habits and relapse risk."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "chronic_nicotine_exposure": (
                "Cumulative nicotine intake driving receptor activation, reinforcement, and long-term dependence."
            ),
            "genetic_vulnerability": (
                "Inherited liability affecting nicotinic receptor function, reward sensitivity, and dependence risk."
            ),
            "environmental_cue_load": (
                "Smoking-related cues and contexts that can reactivate nicotine wanting and habitual use."
            ),
            "withdrawal_state": (
                "Current abstinence-related withdrawal burden including irritability, tension, and dysphoria."
            ),
            "psychosocial_stress": (
                "Stress load that amplifies smoking motivation, arousal, and negative affect."
            ),
            "cessation_treatment_support": (
                "Protective cessation support such as pharmacotherapy, structure, and behavioral treatment."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "nachr_genetic_liability": (
                "Nicotinic receptor subunit vulnerability, especially CHRNA5-A3-B4 and CHRNA4-related dependence liability."
            ),
            "nicotinic_receptor_drive": (
                "Direct nicotine engagement of nAChRs that initiates reinforcing pharmacology."
            ),
            "glutamate_facilitation": (
                "Nicotine-enhanced glutamatergic excitation onto dopamine neurons."
            ),
            "gaba_disinhibition": (
                "Reduced inhibitory braking within nicotine-sensitive reward circuitry."
            ),
            "dopaminergic_reward_drive": (
                "Mesolimbic dopamine amplification underlying reinforcement and craving."
            ),
            "noradrenergic_arousal": (
                "Nicotine- and withdrawal-linked norepinephrine activation supporting alertness and tension."
            ),
            "serotonergic_withdrawal_dysregulation": (
                "Mood-related serotonergic imbalance contributing to dysphoria during withdrawal."
            ),
            "endogenous_opioid_amplification": (
                "Endorphin-related pleasure and analgesic enhancement during smoking."
            ),
            "dependence_neuroadaptation": (
                "Chronic neuroadaptation that sustains compulsive smoking and makes cessation difficult."
            ),
            "withdrawal_negative_affect": (
                "Composite withdrawal distress including anxiety, irritability, and low mood."
            ),
            "cue_reactivity": (
                "Conditioned reactivity to smoking cues and contexts that pulls behavior toward relapse."
            ),
            "prefrontal_control_failure": (
                "Reduced top-down PFC regulation over reward-related and cue-driven tobacco seeking."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "craving": (
                "Subjective nicotine wanting and incentive salience."
            ),
            "compulsive_tobacco_use": (
                "Persistent smoking behavior despite harms and stated intentions to quit."
            ),
            "withdrawal_anxiety": (
                "Tension, anxiety, and autonomic arousal during abstinence."
            ),
            "withdrawal_dysphoria": (
                "Low mood and diminished well-being during nicotine withdrawal."
            ),
            "alertness_concentration_pull": (
                "Nicotine-linked stimulant effect that can reinforce continued smoking."
            ),
            "heavy_smoking_propensity": (
                "Tendency toward heavier smoking and stronger dependence burden."
            ),
            "relapse_vulnerability": (
                "Likelihood that cue exposure and withdrawal distress trigger resumed smoking."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "chronic_nicotine_exposure",
                "target": "nicotinic_receptor_drive",
                "relation": "chronically activates nicotinic acetylcholine receptors that start the reinforcing cascade",
                "tud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "nachr_genetic_liability",
                "relation": "captures heritable receptor-subunit liability linked to nicotine dependence",
                "tud_change": "increased",
            },
            {
                "source": "nachr_genetic_liability",
                "target": "heavy_smoking_propensity",
                "relation": "less aversive braking at higher nicotine levels can permit heavier smoking",
                "tud_change": "increased",
            },
            {
                "source": "nachr_genetic_liability",
                "target": "nicotinic_receptor_drive",
                "relation": "alters nicotine sensitivity and reinforcing response",
                "tud_change": "increased",
            },
            {
                "source": "nicotinic_receptor_drive",
                "target": "glutamate_facilitation",
                "relation": "enhances excitatory glutamatergic input onto dopamine neurons",
                "tud_change": "increased",
            },
            {
                "source": "nicotinic_receptor_drive",
                "target": "gaba_disinhibition",
                "relation": "reduces inhibitory GABAergic restraint in reward circuitry",
                "tud_change": "increased",
            },
            {
                "source": "glutamate_facilitation",
                "target": "dopaminergic_reward_drive",
                "relation": "amplifies dopamine release in mesolimbic reward pathways",
                "tud_change": "increased",
            },
            {
                "source": "gaba_disinhibition",
                "target": "dopaminergic_reward_drive",
                "relation": "permits stronger nicotine-triggered dopamine firing",
                "tud_change": "increased",
            },
            {
                "source": "nicotinic_receptor_drive",
                "target": "noradrenergic_arousal",
                "relation": "supports stimulant-like alertness and arousal",
                "tud_change": "increased",
            },
            {
                "source": "withdrawal_state",
                "target": "noradrenergic_arousal",
                "relation": "withdrawal recruits stress-related arousal systems",
                "tud_change": "increased",
            },
            {
                "source": "withdrawal_state",
                "target": "serotonergic_withdrawal_dysregulation",
                "relation": "abstinence destabilizes mood-linked serotonergic regulation",
                "tud_change": "increased",
            },
            {
                "source": "nicotinic_receptor_drive",
                "target": "endogenous_opioid_amplification",
                "relation": "nicotine promotes endorphin-mediated pleasure and analgesic reinforcement",
                "tud_change": "increased",
            },
            {
                "source": "chronic_nicotine_exposure",
                "target": "dependence_neuroadaptation",
                "relation": "repeated nicotine exposure produces long-term dependence biology",
                "tud_change": "increased",
            },
            {
                "source": "dopaminergic_reward_drive",
                "target": "dependence_neuroadaptation",
                "relation": "repeated reward surges strengthen dependence-related learning",
                "tud_change": "increased",
            },
            {
                "source": "environmental_cue_load",
                "target": "cue_reactivity",
                "relation": "conditioned smoking cues reactivate tobacco-seeking circuitry",
                "tud_change": "increased",
            },
            {
                "source": "dependence_neuroadaptation",
                "target": "cue_reactivity",
                "relation": "chronic dependence strengthens cue-triggered response patterns",
                "tud_change": "increased",
            },
            {
                "source": "psychosocial_stress",
                "target": "withdrawal_negative_affect",
                "relation": "stress worsens abstinence-related discomfort and distress",
                "tud_change": "increased",
            },
            {
                "source": "serotonergic_withdrawal_dysregulation",
                "target": "withdrawal_negative_affect",
                "relation": "mood dysregulation contributes to dysphoria and irritability",
                "tud_change": "increased",
            },
            {
                "source": "noradrenergic_arousal",
                "target": "withdrawal_negative_affect",
                "relation": "arousal and tension intensify the aversive withdrawal state",
                "tud_change": "increased",
            },
            {
                "source": "gaba_disinhibition",
                "target": "withdrawal_negative_affect",
                "relation": "loss of inhibitory buffering can increase withdrawal anxiety and hyperexcitability",
                "tud_change": "increased",
            },
            {
                "source": "dependence_neuroadaptation",
                "target": "prefrontal_control_failure",
                "relation": "chronic dependence weakens top-down resistance to tobacco seeking",
                "tud_change": "increased",
            },
            {
                "source": "prefrontal_control_failure",
                "target": "pfc_control",
                "relation": "reduces executive inhibitory control over smoking impulses",
                "tud_change": "decreased",
            },
            {
                "source": "vta_proxy",
                "target": "nucleus_accumbens_proxy",
                "relation": "mesolimbic dopamine projections relay nicotine reward signals",
                "tud_change": "increased",
            },
            {
                "source": "dopaminergic_reward_drive",
                "target": "nucleus_accumbens_proxy",
                "relation": "strengthens ventral-striatal reinforcement signaling",
                "tud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "amygdala",
                "relation": "cue salience and conditioned affective responses engage the amygdala",
                "tud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "hippocampus",
                "relation": "context memory and smoking-associated cues reactivate hippocampal traces",
                "tud_change": "increased",
            },
            {
                "source": "nucleus_accumbens_proxy",
                "target": "craving",
                "relation": "ventral-striatal incentive salience drives subjective wanting",
                "tud_change": "increased",
            },
            {
                "source": "amygdala",
                "target": "craving",
                "relation": "negative affect and cue salience intensify urges to smoke",
                "tud_change": "increased",
            },
            {
                "source": "prefrontal_control_failure",
                "target": "compulsive_tobacco_use",
                "relation": "weaker top-down control allows bottom-up medication seeking to dominate behavior",
                "tud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "relapse_vulnerability",
                "relation": "conditioned cue exposure can precipitate resumed smoking",
                "tud_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "withdrawal_anxiety",
                "relation": "withdrawal distress presents as persistent tension and anxiety",
                "tud_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "withdrawal_dysphoria",
                "relation": "withdrawal distress presents as low mood and dysphoria",
                "tud_change": "increased",
            },
            {
                "source": "noradrenergic_arousal",
                "target": "alertness_concentration_pull",
                "relation": "nicotine's arousal system supports perceived focus and performance benefits",
                "tud_change": "increased",
            },
            {
                "source": "cessation_treatment_support",
                "target": "withdrawal_negative_affect",
                "relation": "treatment and support can dampen the aversive withdrawal state",
                "tud_change": "decreased",
            },
            {
                "source": "cessation_treatment_support",
                "target": "relapse_vulnerability",
                "relation": "structured cessation support can reduce recurrence of smoking behavior",
                "tud_change": "decreased",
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
        generic_penalty = 1 if name in {
            "amygdala",
            "hippocampus",
            "prefrontal cortex",
            "basal ganglia",
            "cerebellum",
            "midbrain",
            "striatum",
        } else 0
        proxy_penalty = 1 if any(token in name for token in ["cortex", "brain", "lobe"]) and "area" not in name else 0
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
        rows: List[Dict[str, Any]] = []
        seen = set()
        for region in sorted(self._julich_matches(keyword), key=self._region_rank):
            record = (
                self._name_of(region),
                getattr(region, "identifier", None),
                getattr(getattr(region, "parcellation", None), "name", ""),
            )
            if record in seen:
                continue
            seen.add(record)
            rows.append(
                {
                    "name": record[0],
                    "identifier": record[1],
                    "parcellation": record[2],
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
        centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        volume_mm3 = getattr(main, "volume", None)
        return centroid_xyz, (float(volume_mm3) if volume_mm3 is not None else None)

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
                out = (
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
                return out.reset_index(drop=True)
            return df.reset_index(drop=True)
        return pd.DataFrame()

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next(
            (
                f
                for f in feats
                if str(getattr(f, "cohort", "")).lower() == self.connectivity_cohort.lower()
            ),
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
            first = compound[0]
            first_data = getattr(first, "data", None)
            if isinstance(first_data, pd.DataFrame):
                self._connectivity_matrix = first_data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = self._name_of(region)
        region_id = getattr(region, "identifier", None)

        exact = [x for x in labels if self._name_of(x) == region_name]
        if exact:
            return exact[0]

        if region_id is not None:
            id_matches = [x for x in labels if getattr(x, "identifier", None) == region_id]
            if id_matches:
                return id_matches[0]

        rn = region_name.lower()
        fuzzy = [
            x
            for x in labels
            if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn
        ]
        if fuzzy:
            return fuzzy[0]

        return None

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
            df = pd.DataFrame(
                {
                    "connected_region": [self._name_of(idx) for idx in series.index],
                    "value": pd.to_numeric(series.values, errors="coerce"),
                }
            )
            df = df[df["connected_region"] != region.name]
            df = df.dropna(subset=["value"]).sort_values("value", ascending=False)
            return df.head(max_rows).reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """Return a compact pairwise connectivity view for resolved circuit nodes."""
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        keys = list(self.region_objects.keys())
        for i, src_key in enumerate(keys):
            src = self.region_objects[src_key]
            src_label = self._match_region_label(list(matrix.index), src)
            if src_label is None:
                src_label = self._match_region_label(list(matrix.columns), src)
            if src_label is None:
                continue

            for dst_key in keys[i + 1 :]:
                dst = self.region_objects[dst_key]
                dst_label = self._match_region_label(list(matrix.columns), dst)
                if dst_label is None:
                    dst_label = self._match_region_label(list(matrix.index), dst)
                if dst_label is None:
                    continue

                value = None
                try:
                    value = matrix.loc[src_label, dst_label]
                except Exception:
                    try:
                        value = matrix.loc[dst_label, src_label]
                    except Exception:
                        value = None
                if value is None:
                    continue
                try:
                    value = float(value)
                except Exception:
                    continue

                rows.append(
                    {
                        "source_key": src_key,
                        "source_region": self._name_of(src),
                        "target_key": dst_key,
                        "target_region": self._name_of(dst),
                        "value": value,
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_TUD_GENE_PANEL,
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
            note = self.region_node_notes.get(key, "Atlas-backed circuit node or conservative proxy.")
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
                        "description": f"{note} Unresolved in this runtime.",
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
                    "description": note,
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

    def region_mask(self, node_key: str) -> Any:
        """Return a regional mask if the node resolved to an atlas region."""
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        space_candidates = [self.assignment_space, self.assignment_space_spec, self.space, self.space_spec]
        for space in space_candidates:
            try:
                return region.get_regional_mask(space)
            except Exception:
                continue
        return None

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI coordinate to Julich regions.

        Uses a statistical/probabilistic parcellation map when available.
        """
        if len(xyz) != 3:
            raise ValueError("xyz must contain exactly three coordinates.")

        if self._pmap is None:
            try:
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space_spec,
                        maptype="statistical",
                    )
            except Exception:
                with siibra.QUIET:
                    self._pmap = self.atlas.get_map(
                        space=self.assignment_space,
                        parcellation=self.parcellation,
                        maptype="statistical",
                    )

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space_spec)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        if isinstance(assignments, pd.DataFrame):
            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in assignments.columns:
                    return assignments.sort_values(candidate, ascending=False).reset_index(drop=True)
            return assignments.reset_index(drop=True)

        try:
            df = pd.DataFrame(assignments)
            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in df.columns:
                    return df.sort_values(candidate, ascending=False).reset_index(drop=True)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()


    def simulate(
        self,
        chronic_nicotine_exposure: float = 0.75,
        genetic_vulnerability: float = 0.45,
        environmental_cue_load: float = 0.60,
        withdrawal_state: float = 0.55,
        psychosocial_stress: float = 0.45,
        cessation_treatment_support: float = 0.20,
    ) -> Dict[str, pd.Series]:
        """
        Run a transparent one-pass simulation on normalized 0..1 inputs.

        High values indicate more dysregulation / burden, except for pfc_control,
        where higher values indicate relatively preserved top-down regulation.
        """
        inputs = pd.Series(
            {
                "chronic_nicotine_exposure": self._clip01(chronic_nicotine_exposure),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "environmental_cue_load": self._clip01(environmental_cue_load),
                "withdrawal_state": self._clip01(withdrawal_state),
                "psychosocial_stress": self._clip01(psychosocial_stress),
                "cessation_treatment_support": self._clip01(cessation_treatment_support),
            },
            name="value",
        )

        nachr_genetic_liability = self._clip01(
            0.70 * inputs["genetic_vulnerability"]
            + 0.20 * inputs["chronic_nicotine_exposure"]
            + 0.10 * inputs["environmental_cue_load"]
        )

        nicotinic_receptor_drive = self._clip01(
            0.45 * inputs["chronic_nicotine_exposure"]
            + 0.25 * nachr_genetic_liability
            + 0.15 * inputs["environmental_cue_load"]
            + 0.10 * inputs["withdrawal_state"]
            + 0.05 * inputs["psychosocial_stress"]
        )

        glutamate_facilitation = self._clip01(
            0.45 * nicotinic_receptor_drive
            + 0.20 * inputs["chronic_nicotine_exposure"]
            + 0.15 * inputs["environmental_cue_load"]
            + 0.10 * inputs["psychosocial_stress"]
            + 0.10 * nachr_genetic_liability
        )

        gaba_disinhibition = self._clip01(
            0.35 * nicotinic_receptor_drive
            + 0.25 * inputs["withdrawal_state"]
            + 0.15 * inputs["chronic_nicotine_exposure"]
            + 0.15 * inputs["psychosocial_stress"]
            + 0.10 * nachr_genetic_liability
        )

        dopaminergic_reward_drive = self._clip01(
            0.35 * nicotinic_receptor_drive
            + 0.25 * glutamate_facilitation
            + 0.15 * gaba_disinhibition
            + 0.15 * inputs["environmental_cue_load"]
            + 0.10 * nachr_genetic_liability
        )

        noradrenergic_arousal = self._clip01(
            0.30 * nicotinic_receptor_drive
            + 0.30 * inputs["withdrawal_state"]
            + 0.20 * inputs["psychosocial_stress"]
            + 0.10 * inputs["environmental_cue_load"]
            + 0.10 * inputs["chronic_nicotine_exposure"]
        )

        serotonergic_withdrawal_dysregulation = self._clip01(
            0.35 * inputs["withdrawal_state"]
            + 0.20 * inputs["psychosocial_stress"]
            + 0.20 * inputs["genetic_vulnerability"]
            + 0.15 * inputs["chronic_nicotine_exposure"]
            + 0.10 * inputs["environmental_cue_load"]
        )

        endogenous_opioid_amplification = self._clip01(
            0.55 * nicotinic_receptor_drive
            + 0.20 * inputs["chronic_nicotine_exposure"]
            + 0.15 * dopaminergic_reward_drive
            + 0.10 * inputs["environmental_cue_load"]
        )

        dependence_neuroadaptation = self._clip01(
            0.35 * inputs["chronic_nicotine_exposure"]
            + 0.20 * dopaminergic_reward_drive
            + 0.15 * nachr_genetic_liability
            + 0.15 * glutamate_facilitation
            + 0.10 * inputs["environmental_cue_load"]
            + 0.05 * endogenous_opioid_amplification
            - 0.10 * inputs["cessation_treatment_support"]
        )

        withdrawal_negative_affect = self._clip01(
            0.35 * inputs["withdrawal_state"]
            + 0.20 * serotonergic_withdrawal_dysregulation
            + 0.15 * noradrenergic_arousal
            + 0.15 * gaba_disinhibition
            + 0.10 * dependence_neuroadaptation
            + 0.05 * inputs["psychosocial_stress"]
            - 0.20 * inputs["cessation_treatment_support"]
        )

        cue_reactivity = self._clip01(
            0.30 * inputs["environmental_cue_load"]
            + 0.25 * dopaminergic_reward_drive
            + 0.20 * dependence_neuroadaptation
            + 0.15 * withdrawal_negative_affect
            + 0.10 * nachr_genetic_liability
            - 0.10 * inputs["cessation_treatment_support"]
        )

        prefrontal_control_failure = self._clip01(
            0.30 * dependence_neuroadaptation
            + 0.20 * withdrawal_negative_affect
            + 0.20 * inputs["psychosocial_stress"]
            + 0.15 * cue_reactivity
            + 0.15 * dopaminergic_reward_drive
            - 0.20 * inputs["cessation_treatment_support"]
        )

        latents = pd.Series(
            {
                "nachr_genetic_liability": nachr_genetic_liability,
                "nicotinic_receptor_drive": nicotinic_receptor_drive,
                "glutamate_facilitation": glutamate_facilitation,
                "gaba_disinhibition": gaba_disinhibition,
                "dopaminergic_reward_drive": dopaminergic_reward_drive,
                "noradrenergic_arousal": noradrenergic_arousal,
                "serotonergic_withdrawal_dysregulation": serotonergic_withdrawal_dysregulation,
                "endogenous_opioid_amplification": endogenous_opioid_amplification,
                "dependence_neuroadaptation": dependence_neuroadaptation,
                "withdrawal_negative_affect": withdrawal_negative_affect,
                "cue_reactivity": cue_reactivity,
                "prefrontal_control_failure": prefrontal_control_failure,
            },
            name="value",
        )

        pfc_control_load = self._clip01(
            0.45 * prefrontal_control_failure
            + 0.20 * withdrawal_negative_affect
            + 0.20 * cue_reactivity
            + 0.15 * inputs["psychosocial_stress"]
            - 0.15 * inputs["cessation_treatment_support"]
        )

        regional_state = pd.Series(
            {
                "vta_proxy": self._clip01(
                    0.55 * nicotinic_receptor_drive
                    + 0.25 * glutamate_facilitation
                    + 0.20 * gaba_disinhibition
                ),
                "nucleus_accumbens_proxy": self._clip01(
                    0.45 * dopaminergic_reward_drive
                    + 0.20 * endogenous_opioid_amplification
                    + 0.20 * cue_reactivity
                    + 0.15 * dependence_neuroadaptation
                ),
                "pfc_control": self._clip01(1.0 - pfc_control_load),
                "amygdala": self._clip01(
                    0.35 * withdrawal_negative_affect
                    + 0.25 * noradrenergic_arousal
                    + 0.20 * cue_reactivity
                    + 0.20 * inputs["psychosocial_stress"]
                ),
                "hippocampus": self._clip01(
                    0.40 * cue_reactivity
                    + 0.25 * dependence_neuroadaptation
                    + 0.20 * withdrawal_negative_affect
                    + 0.15 * inputs["chronic_nicotine_exposure"]
                ),
            },
            name="value",
        )

        craving = self._clip01(
            0.35 * regional_state["nucleus_accumbens_proxy"]
            + 0.20 * cue_reactivity
            + 0.20 * regional_state["amygdala"]
            + 0.15 * withdrawal_negative_affect
            + 0.10 * (1.0 - regional_state["pfc_control"])
            - 0.10 * inputs["cessation_treatment_support"]
        )

        compulsive_tobacco_use = self._clip01(
            0.30 * craving
            + 0.20 * dependence_neuroadaptation
            + 0.20 * dopaminergic_reward_drive
            + 0.15 * cue_reactivity
            + 0.15 * (1.0 - regional_state["pfc_control"])
            - 0.15 * inputs["cessation_treatment_support"]
        )

        withdrawal_anxiety = self._clip01(
            0.40 * regional_state["amygdala"]
            + 0.25 * noradrenergic_arousal
            + 0.20 * withdrawal_negative_affect
            + 0.15 * gaba_disinhibition
            - 0.10 * inputs["cessation_treatment_support"]
        )

        withdrawal_dysphoria = self._clip01(
            0.40 * withdrawal_negative_affect
            + 0.20 * serotonergic_withdrawal_dysregulation
            + 0.20 * regional_state["amygdala"]
            + 0.20 * (1.0 - regional_state["pfc_control"])
            - 0.10 * inputs["cessation_treatment_support"]
        )

        alertness_concentration_pull = self._clip01(
            0.40 * noradrenergic_arousal
            + 0.25 * dopaminergic_reward_drive
            + 0.20 * nicotinic_receptor_drive
            + 0.15 * inputs["chronic_nicotine_exposure"]
        )

        heavy_smoking_propensity = self._clip01(
            0.30 * compulsive_tobacco_use
            + 0.25 * dependence_neuroadaptation
            + 0.20 * nachr_genetic_liability
            + 0.15 * dopaminergic_reward_drive
            + 0.10 * inputs["chronic_nicotine_exposure"]
            - 0.15 * inputs["cessation_treatment_support"]
        )

        relapse_vulnerability = self._clip01(
            0.30 * craving
            + 0.20 * cue_reactivity
            + 0.20 * withdrawal_negative_affect
            + 0.15 * regional_state["hippocampus"]
            + 0.15 * (1.0 - regional_state["pfc_control"])
            - 0.20 * inputs["cessation_treatment_support"]
        )

        symptoms = pd.Series(
            {
                "craving": craving,
                "compulsive_tobacco_use": compulsive_tobacco_use,
                "withdrawal_anxiety": withdrawal_anxiety,
                "withdrawal_dysphoria": withdrawal_dysphoria,
                "alertness_concentration_pull": alertness_concentration_pull,
                "heavy_smoking_propensity": heavy_smoking_propensity,
                "relapse_vulnerability": relapse_vulnerability,
            },
            name="value",
        )

        phenotypes = pd.Series(
            {
                "reinforcement_dependence_profile": self._clip01(
                    (
                        dopaminergic_reward_drive
                        + craving
                        + compulsive_tobacco_use
                    )
                    / 3.0
                ),
                "withdrawal_distress_profile": self._clip01(
                    (
                        withdrawal_negative_affect
                        + withdrawal_anxiety
                        + withdrawal_dysphoria
                    )
                    / 3.0
                ),
                "cue_triggered_relapse_profile": self._clip01(
                    (
                        cue_reactivity
                        + relapse_vulnerability
                        + regional_state["hippocampus"]
                    )
                    / 3.0
                ),
                "heavy_smoking_genetic_profile": self._clip01(
                    (
                        heavy_smoking_propensity
                        + nachr_genetic_liability
                        + dependence_neuroadaptation
                    )
                    / 3.0
                ),
                "pfc_reward_imbalance_profile": self._clip01(
                    (
                        (1.0 - regional_state["pfc_control"])
                        + regional_state["nucleus_accumbens_proxy"]
                        + craving
                    )
                    / 3.0
                ),
            },
            name="value",
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }


if __name__ == "__main__":  # pragma: no cover - example usage
    try:
        model = TobaccoUseDisorderModel()
    except ImportError as exc:
        print(exc)
        raise SystemExit(1)

    print("Building Tobacco Use Disorder scaffold...\n")
    bundle = model.build(connectivity_rows=10)

    print("NODES")
    print(bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\nEDGES")
    print(bundle["edges"][["source", "target", "relation", "tud_change"]].to_string(index=False))

    if "hippocampus" in bundle["receptors"] and not bundle["receptors"]["hippocampus"].empty:
        print("\nHIPPOCAMPUS RECEPTOR FINGERPRINT (head)")
        print(bundle["receptors"]["hippocampus"].head().to_string(index=False))

    if "pfc_control" in bundle["genes"] and not bundle["genes"]["pfc_control"].empty:
        print("\nPFC CONTROL GENE SUMMARY (head)")
        print(bundle["genes"]["pfc_control"].head().to_string(index=False))

    if (
        "nucleus_accumbens_proxy" in bundle["connectivity_profiles"]
        and not bundle["connectivity_profiles"]["nucleus_accumbens_proxy"].empty
    ):
        print("\nNUCLEUS ACCUMBENS PROXY CONNECTIVITY PROFILE (head)")
        print(
            bundle["connectivity_profiles"]["nucleus_accumbens_proxy"]
            .head(10)
            .to_string(index=False)
        )

    sim = model.simulate(
        chronic_nicotine_exposure=0.85,
        genetic_vulnerability=0.55,
        environmental_cue_load=0.70,
        withdrawal_state=0.65,
        psychosocial_stress=0.45,
        cessation_treatment_support=0.25,
    )

    print("\nSIMULATED LATENTS")
    print(sim["latents"].sort_values(ascending=False).to_string())

    print("\nSIMULATED REGIONAL STATE")
    print(sim["regional_state"].sort_values(ascending=False).to_string())

    print("\nSIMULATED SYMPTOMS")
    print(sim["symptoms"].sort_values(ascending=False).to_string())

    print("\nSIMULATED PHENOTYPES")
    print(sim["phenotypes"].sort_values(ascending=False).to_string())

    # Example:
    # print(model.assign_mni_point((-10, 12, -8)).head())
