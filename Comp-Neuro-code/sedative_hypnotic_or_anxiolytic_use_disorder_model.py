# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Sedative, Hypnotic, or Anxiolytic Use Disorder.

This script turns a chapter-level biological summary into a transparent mechanistic
research scaffold. It is intended for hypothesis generation, teaching, and iterative
refinement against atlas-backed evidence. It is not a diagnostic or treatment tool.

The chapter frames Sedative, Hypnotic, or Anxiolytic Use Disorder within the modern
addiction triad of reward deficit, stress surfeit, and executive dysfunction, while
emphasizing a sedative-specific twist: chronic potentiation of GABAergic inhibition
and the corresponding glutamatergic hyperexcitability of withdrawal. It also points
to extended-amygdala stress circuitry, nucleus-accumbens/amygdala cue reactivity,
basal-ganglia habit circuitry, prefrontal hypoactivation, altered resting-state
connectivity, neuroinflammatory and neurotrophic dysregulation, and heritable /
epigenetic risk.

Important modeling note:
The chapter explicitly presents several treatment-oriented mechanisms as promising
future targets rather than established long-term therapies. For that reason, the
simulator encodes stress-system modulation, glutamatergic stabilization, and
neuroplasticity support as conservative protective supports rather than validated
standard-of-care effects.

The scaffold is compatibility-first and degrades gracefully when:
- siibra is not installed,
- a requested Julich region cannot be resolved,
- receptor, gene-expression, or connectivity features are unavailable,
- connectivity matrices expose duplicate labels that return Series/DataFrame slices.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:  # pragma: no cover - optional dependency in authoring environments
    import siibra  # type: ignore
except Exception:  # pragma: no cover
    siibra = None


DEFAULT_GENE_PANEL = [
    "GABRA1",  # GABA-A receptor alpha-1 subunit
    "GABRA2",  # GABA-A receptor alpha-2 subunit
    "GABRB2",  # GABA-A receptor beta-2 subunit
    "GABRG2",  # GABA-A receptor gamma-2 subunit
    "GAD1",    # GABA synthesis
    "SLC6A1",  # GABA transporter
    "GRIN2B",  # NMDA receptor subunit
    "GRM5",    # metabotropic glutamate signaling
    "CRHR1",   # corticotropin releasing hormone receptor
    "BDNF",    # neurotrophic / plasticity signaling
    "DRD2",    # dopamine receptor in reward circuitry
    "SLC6A3",  # dopamine transporter
    "COMT",    # catecholamine metabolism / control processes
    "FKBP5",   # stress-system regulation / gene-environment sensitivity
]


class SedativeHypnoticOrAnxiolyticUseDisorderModel:
    """
    Mechanistic siibra scaffold for Sedative, Hypnotic, or Anxiolytic Use Disorder.

    Main chapter-derived logic:
    1) chronic sedative exposure drives GABAergic adaptation,
    2) withdrawal unmasks glutamatergic hyperexcitability,
    3) stress circuitry sensitization and reward deficit increase negative reinforcement,
    4) cue reactivity, habit-network bias, and prefrontal dysfunction promote loss of control,
    5) relapse vulnerability emerges through a one-pass cascade:
       inputs -> latent biology -> regional dysfunction burden -> symptoms -> phenotypes.

    Regional-state values in this simulator represent *dysregulation burden*
    rather than raw neural firing. Higher values mean greater regional/pathway
    dysfunction relevant to the disorder.

    This is a research scaffold, not a validated disease model.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
    ) -> None:
        self.atlas_spec = atlas_spec
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort
        self.siibra_available = siibra is not None

        self.atlas = None
        self.parcellation = None
        self.space = None
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

        if self.siibra_available:
            try:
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
            except Exception as exc:
                warnings.warn(
                    f"siibra is installed but atlas initialization failed: {exc}. "
                    "Atlas-backed methods will return empty results."
                )
        else:
            warnings.warn(
                "siibra is not installed in this environment. "
                "Atlas-backed methods will return empty results, but simulate() still works."
            )

        # The chapter names amygdala, nucleus accumbens, basal ganglia,
        # extended amygdala, and prefrontal cortex. Proxies are used where
        # the chapter is systems-level or where Julich label variability is expected.
        self.region_candidates: Dict[str, List[str]] = {
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala left",
                "amygdala",
            ],
            "nucleus_accumbens_proxy": [
                "nucleus accumbens left",
                "accumbens left",
                "ventral striatum left",
                "striatum left",
            ],
            "basal_ganglia_proxy": [
                "caudate nucleus left",
                "putamen left",
                "pallidum left",
                "striatum left",
                "basal ganglia left",
            ],
            "extended_amygdala_proxy": [
                "CM (Amygdala) left",
                "amygdala left",
                "substantia innominata left",
                "bed nucleus left",
                "extended amygdala",
            ],
            "pfc_control_proxy": [
                "Area 9/46d left",
                "Area 9/46v left",
                "Area 10 left",
                "middle frontal gyrus left",
                "prefrontal cortex left",
            ],
        }

        self.region_node_descriptions: Dict[str, str] = {
            "amygdala": (
                "Amygdala anchor for cue-linked salience, emotional reactivity, and stress-amplified craving."
            ),
            "nucleus_accumbens_proxy": (
                "Reward-circuit proxy for nucleus accumbens / ventral-striatal involvement in incentive salience, "
                "craving, and hedonic deficit."
            ),
            "basal_ganglia_proxy": (
                "Basal-ganglia proxy for habitization, compulsive medication seeking, and strengthened reward/habit-network bias."
            ),
            "extended_amygdala_proxy": (
                "Extended-amygdala proxy for negative reinforcement, CRF-linked stress sensitization, and withdrawal-related affective burden."
            ),
            "pfc_control_proxy": (
                "Prefrontal-control proxy for executive dysfunction, hypofrontality, and impaired inhibitory control during addiction."
            ),
        }
        self.proxy_region_keys = {
            "nucleus_accumbens_proxy",
            "basal_ganglia_proxy",
            "extended_amygdala_proxy",
            "pfc_control_proxy",
        }

        self.input_nodes: Dict[str, str] = {
            "chronic_sedative_exposure": (
                "Cumulative sedative-hypnotic exposure burden promoting tolerance, dependence, and neuroadaptation."
            ),
            "withdrawal_burden": (
                "Current withdrawal-related excitability and distress burden after dose reduction or discontinuation."
            ),
            "medication_cue_exposure": (
                "Exposure to medication-associated cues that can provoke craving and cue-triggered salience."
            ),
            "stress_negative_affect_load": (
                "Current stress, dysphoria, and negative affect that can drive negative reinforcement and relapse."
            ),
            "genetic_vulnerability": (
                "Polygenic liability affecting addiction risk, reward sensitivity, and stress responsivity."
            ),
            "impulsivity_novelty_seeking": (
                "Trait impulsivity / novelty seeking associated with higher misuse risk and weaker control."
            ),
            "early_life_stress_epigenetic_load": (
                "Early adversity and epigenetic burden that can leave enduring stress- and reward-related molecular scars."
            ),
            "neuroinflammatory_burden": (
                "Inflammatory or neurotrophic-disruption burden contributing to plasticity dysfunction."
            ),
            "recovery_support": (
                "General protective recovery support, structure, monitoring, and treatment engagement."
            ),
            "stress_system_modulation_support": (
                "Protective support reflecting reduced stress-circuit reactivity or future stress-targeted intervention benefit."
            ),
            "glutamatergic_stabilization_support": (
                "Protective support reflecting withdrawal excitability dampening or glutamatergic stabilization."
            ),
            "neuroplasticity_support": (
                "Protective support reflecting anti-inflammatory or neurotrophic restoration of healthy plasticity."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "chronic_gabaergic_adaptation": (
                "Persistent neuroadaptation to chronic potentiation of GABAergic inhibition."
            ),
            "withdrawal_glutamate_hyperexcitability": (
                "Withdrawal-linked glutamatergic hyperactivity and excitatory rebound."
            ),
            "stress_system_sensitization": (
                "Sensitized stress circuitry driving negative reinforcement and relapse pressure."
            ),
            "neuroinflammatory_neurotrophic_disruption": (
                "Combined inflammatory burden and neurotrophic dysregulation impairing recovery and plasticity."
            ),
            "reward_deficit": (
                "Reduced reward sensitivity / hedonic tone contributing to allostatic addiction burden."
            ),
            "executive_control_failure": (
                "Prefrontal hypofrontality and impaired cognitive control over medication use."
            ),
            "cue_reactivity": (
                "Exaggerated motivational response to medication-related cues in reward and limbic circuits."
            ),
            "network_rebiasing": (
                "Altered resting-state and frontostriatal balance with weaker executive control and stronger habit/reward bias."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "craving": "Cue- or stress-linked craving and preoccupation with sedative use.",
            "withdrawal_negative_affect": "Withdrawal-related dysphoria, irritability, stress, and negative affect.",
            "loss_of_control_over_use": "Compulsive or poorly controlled sedative use despite consequences.",
            "executive_impairment": "Reduced decision-making, inhibitory control, and executive regulation.",
            "relapse_vulnerability": "Heightened likelihood of relapse under stress, cues, or withdrawal burden.",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "chronic_sedative_exposure",
                "target": "chronic_gabaergic_adaptation",
                "relation": "chronic potentiation of GABAergic inhibition drives long-term neuroadaptation",
                "shaud_change": "increased",
            },
            {
                "source": "withdrawal_burden",
                "target": "withdrawal_glutamate_hyperexcitability",
                "relation": "withdrawal unmasks excitatory rebound and glutamatergic hyperactivity",
                "shaud_change": "increased",
            },
            {
                "source": "stress_negative_affect_load",
                "target": "stress_system_sensitization",
                "relation": "stress and negative affect sensitize addiction-related stress systems",
                "shaud_change": "increased",
            },
            {
                "source": "early_life_stress_epigenetic_load",
                "target": "stress_system_sensitization",
                "relation": "epigenetic scars from early adversity can increase later addiction vulnerability",
                "shaud_change": "increased",
            },
            {
                "source": "neuroinflammatory_burden",
                "target": "neuroinflammatory_neurotrophic_disruption",
                "relation": "inflammation and trophic dysregulation burden synaptic plasticity and recovery",
                "shaud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "executive_control_failure",
                "relation": "heritable liability can weaken control systems and increase addiction risk",
                "shaud_change": "increased",
            },
            {
                "source": "impulsivity_novelty_seeking",
                "target": "executive_control_failure",
                "relation": "trait impulsivity weakens inhibitory control over sedative use",
                "shaud_change": "increased",
            },
            {
                "source": "chronic_gabaergic_adaptation",
                "target": "reward_deficit",
                "relation": "allostatic adaptation to chronic sedation contributes to reward deficit",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_sensitization",
                "target": "reward_deficit",
                "relation": "stress surfeit interacts with reward dysfunction in addiction",
                "shaud_change": "increased",
            },
            {
                "source": "neuroinflammatory_neurotrophic_disruption",
                "target": "reward_deficit",
                "relation": "plasticity disruption can blunt healthy reward function and recovery",
                "shaud_change": "increased",
            },
            {
                "source": "chronic_gabaergic_adaptation",
                "target": "executive_control_failure",
                "relation": "chronic sedative adaptation may alter long-term prefrontal function",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_sensitization",
                "target": "executive_control_failure",
                "relation": "stress burden impairs executive regulation and decision-making",
                "shaud_change": "increased",
            },
            {
                "source": "medication_cue_exposure",
                "target": "cue_reactivity",
                "relation": "medication-associated cues trigger salience and craving responses",
                "shaud_change": "increased",
            },
            {
                "source": "reward_deficit",
                "target": "cue_reactivity",
                "relation": "reward deficit amplifies motivational value of medication cues",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_sensitization",
                "target": "cue_reactivity",
                "relation": "stress-sensitized circuits intensify cue-evoked craving",
                "shaud_change": "increased",
            },
            {
                "source": "reward_deficit",
                "target": "network_rebiasing",
                "relation": "weakened reward homeostasis biases the brain toward compulsive medication seeking",
                "shaud_change": "increased",
            },
            {
                "source": "executive_control_failure",
                "target": "network_rebiasing",
                "relation": "hypofrontality weakens executive networks relative to reward/habit systems",
                "shaud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "network_rebiasing",
                "relation": "stronger cue salience reinforces reward and habit-network dominance",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_sensitization",
                "target": "extended_amygdala_proxy",
                "relation": "sensitized stress circuitry concentrates burden in extended-amygdala systems",
                "shaud_change": "increased",
            },
            {
                "source": "withdrawal_glutamate_hyperexcitability",
                "target": "extended_amygdala_proxy",
                "relation": "withdrawal excitability burdens stress and negative-reinforcement circuits",
                "shaud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "amygdala",
                "relation": "medication cues heighten amygdala salience and emotional reactivity",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_sensitization",
                "target": "amygdala",
                "relation": "stress surfeit amplifies amygdala responsivity",
                "shaud_change": "increased",
            },
            {
                "source": "cue_reactivity",
                "target": "nucleus_accumbens_proxy",
                "relation": "medication cues exaggerate activation of reward and motivation regions",
                "shaud_change": "increased",
            },
            {
                "source": "reward_deficit",
                "target": "nucleus_accumbens_proxy",
                "relation": "reward deficit distorts accumbens-driven incentive valuation",
                "shaud_change": "increased",
            },
            {
                "source": "network_rebiasing",
                "target": "basal_ganglia_proxy",
                "relation": "habit-network strengthening increases basal-ganglia burden",
                "shaud_change": "increased",
            },
            {
                "source": "executive_control_failure",
                "target": "pfc_control_proxy",
                "relation": "prefrontal hypoactivation localizes to executive-control circuitry",
                "shaud_change": "increased",
            },
            {
                "source": "nucleus_accumbens_proxy",
                "target": "craving",
                "relation": "reward-circuit dysfunction drives craving and incentive salience",
                "shaud_change": "increased",
            },
            {
                "source": "amygdala",
                "target": "craving",
                "relation": "amygdala cue reactivity amplifies craving under emotional salience",
                "shaud_change": "increased",
            },
            {
                "source": "extended_amygdala_proxy",
                "target": "withdrawal_negative_affect",
                "relation": "stress-circuit burden contributes to withdrawal dysphoria and distress",
                "shaud_change": "increased",
            },
            {
                "source": "withdrawal_glutamate_hyperexcitability",
                "target": "withdrawal_negative_affect",
                "relation": "withdrawal excitability intensifies negative affect and distress",
                "shaud_change": "increased",
            },
            {
                "source": "basal_ganglia_proxy",
                "target": "loss_of_control_over_use",
                "relation": "habit circuitry promotes compulsive and poorly controlled use",
                "shaud_change": "increased",
            },
            {
                "source": "craving",
                "target": "loss_of_control_over_use",
                "relation": "strong craving increases the likelihood of uncontrolled medication-seeking",
                "shaud_change": "increased",
            },
            {
                "source": "pfc_control_proxy",
                "target": "executive_impairment",
                "relation": "prefrontal dysfunction weakens executive performance and inhibition",
                "shaud_change": "increased",
            },
            {
                "source": "craving",
                "target": "relapse_vulnerability",
                "relation": "cue-driven craving raises relapse risk",
                "shaud_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "relapse_vulnerability",
                "relation": "negative reinforcement and distress drive relapse",
                "shaud_change": "increased",
            },
            {
                "source": "loss_of_control_over_use",
                "target": "relapse_vulnerability",
                "relation": "compulsive use patterns increase relapse vulnerability",
                "shaud_change": "increased",
            },
            {
                "source": "executive_impairment",
                "target": "relapse_vulnerability",
                "relation": "impaired control reduces the ability to resist reuse",
                "shaud_change": "increased",
            },
            {
                "source": "stress_system_modulation_support",
                "target": "stress_system_sensitization",
                "relation": "stress-targeted support may reduce sensitized stress-circuit burden",
                "shaud_change": "decreased",
            },
            {
                "source": "glutamatergic_stabilization_support",
                "target": "withdrawal_glutamate_hyperexcitability",
                "relation": "glutamatergic stabilization may damp withdrawal-related excitability",
                "shaud_change": "decreased",
            },
            {
                "source": "neuroplasticity_support",
                "target": "neuroinflammatory_neurotrophic_disruption",
                "relation": "plasticity-focused support may reduce inflammatory and trophic dysregulation",
                "shaud_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "executive_control_failure",
                "relation": "recovery structure and treatment engagement can support executive control",
                "shaud_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "cue_reactivity",
                "relation": "recovery engagement can reduce cue-triggered craving pressure",
                "shaud_change": "decreased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}
        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    @staticmethod
    def _numeric_mean(value: Any) -> Optional[float]:
        try:
            if isinstance(value, pd.DataFrame):
                if value.empty:
                    return None
                numeric = value.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float).ravel()
                numeric = numeric[pd.notna(numeric)]
                if numeric.size == 0:
                    return None
                return float(numeric.mean())
            if isinstance(value, pd.Series):
                numeric = pd.to_numeric(value, errors="coerce").to_numpy(dtype=float).ravel()
                numeric = numeric[pd.notna(numeric)]
                if numeric.size == 0:
                    return None
                return float(numeric.mean())
            numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(numeric):
                return None
            return float(numeric)
        except Exception:
            return None

    def _modality_candidates(self, kind: str) -> List[Any]:
        if not self.siibra_available:
            return []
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
        if not self.siibra_available or concept is None:
            return []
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
        if not self.siibra_available or self.atlas is None:
            return []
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
        right_bonus = 0 if "right" in name else 1
        generic_penalty = 1 if name in {"amygdala", "prefrontal cortex", "striatum", "basal ganglia"} else 0
        cyto_bonus = 0 if "area " in name or "(" in name else 1
        return (left_bonus, right_bonus, generic_penalty, cyto_bonus)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if not self.siibra_available or self.atlas is None or self.parcellation is None:
            return None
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
            rows.append({
                "name": row[0],
                "identifier": row[1],
                "parcellation": row[2],
            })
            if len(rows) >= limit:
                break
        return pd.DataFrame(rows)

    def _spatial_props_list(self, region: Any) -> List[Any]:
        if region is None or self.space is None:
            return []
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
        try:
            df = feats[0].data.copy()
        except Exception:
            return pd.DataFrame()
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

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        if not self.siibra_available or self.parcellation is None:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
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
        exact = [x for x in labels if self._name_of(x) == getattr(region, "name", None)]
        if exact:
            return exact[0]
        rn = getattr(region, "name", "").lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        return fuzzy[0] if fuzzy else None

    def _collapse_connectivity_vector(self, value: Any, axis: str) -> Optional[pd.Series]:
        try:
            if isinstance(value, pd.Series):
                series = pd.to_numeric(value, errors="coerce")
                return series.dropna()
            if isinstance(value, pd.DataFrame):
                numeric = value.apply(pd.to_numeric, errors="coerce")
                if numeric.empty:
                    return None
                series = numeric.mean(axis=0) if axis == "index" else numeric.mean(axis=1)
                series = pd.to_numeric(series, errors="coerce").dropna()
                return series if not series.empty else None
        except Exception:
            return None
        return None

    def _connectivity_scalar(self, value: Any) -> Optional[float]:
        return self._numeric_mean(value)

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
            raw = matrix.loc[label] if axis == "index" else matrix[label]
            series = self._collapse_connectivity_vector(raw, axis=axis)
            if series is not None and not series.empty:
                df = series.reset_index()
                df.columns = ["connected_region", "value"]
                df["connected_region"] = df["connected_region"].map(self._name_of)
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df = df.dropna(subset=["value"])
                df = (
                    df.groupby("connected_region", as_index=False)["value"]
                    .mean()
                    .sort_values("value", ascending=False)
                )
                df = df[df["connected_region"] != getattr(region, "name", None)].head(max_rows)
                return df.reset_index(drop=True)
        except Exception:
            pass

        feats = self._safe_features_any(region, self._modality_candidates("connectivity"))
        if not feats:
            return pd.DataFrame()
        for feat in feats:
            try:
                data = getattr(feat, "data", None)
                if isinstance(data, pd.DataFrame):
                    out = data.copy().reset_index(drop=False)
                    out.columns = [str(c) for c in out.columns]
                    return out.head(max_rows)
            except Exception:
                continue
        return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return a pairwise connectivity table among resolved regional circuit nodes.

        Duplicate labels in siibra connectivity matrices can cause a pandas lookup to
        return a Series or DataFrame rather than a scalar. In that case, the helper
        collapses the numeric values by averaging them.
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
        keys = list(labels.keys())
        for i, source in enumerate(keys):
            for target in keys[i + 1 :]:
                s_label = labels[source]
                t_label = labels[target]
                raw_value = None
                try:
                    raw_value = matrix.loc[s_label, t_label]
                except Exception:
                    try:
                        raw_value = matrix.loc[t_label, s_label]
                    except Exception:
                        try:
                            raw_value = matrix[s_label][t_label]
                        except Exception:
                            raw_value = None
                scalar = self._connectivity_scalar(raw_value)
                if scalar is not None:
                    rows.append({"source": source, "target": target, "value": scalar})

        if not rows:
            return pd.DataFrame(columns=["source", "target", "value"])
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
        """
        Resolve atlas regions when possible and gather receptor / gene / connectivity summaries.
        """
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self._connectivity_matrix = None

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
            desc = self.region_node_descriptions.get(key, "Atlas-backed circuit node.")
            if region is None:
                if self.siibra_available:
                    warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy" if key in self.proxy_region_keys else "region",
                        "description": f"{desc} Unresolved in the current environment.",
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
                    "label": getattr(region, "name", key.replace("_", " ").title()),
                    "node_type": "region_proxy" if key in self.proxy_region_keys else "region",
                    "description": desc,
                    "atlas_region": getattr(region, "name", None),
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

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI152 point to Julich regions using a statistical map.
        """
        if not self.siibra_available:
            return pd.DataFrame()

        if self._pmap is None:
            try:
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )
            except Exception:
                return pd.DataFrame()

        try:
            point = siibra.Point(tuple(float(v) for v in xyz[:3]), space=self.assignment_space)
            with siibra.QUIET:
                assignments = self._pmap.assign(point)
        except Exception:
            return pd.DataFrame()

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str):
        """
        Return a region mask or map representation when available.
        """
        if not self.siibra_available:
            return None
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        try:
            if hasattr(region, "get_regional_mask"):
                mask = region.get_regional_mask(space=self.assignment_space, maptype="labelled")
                try:
                    return mask.fetch()
                except Exception:
                    return mask
        except Exception:
            pass

        try:
            if hasattr(region, "get_regional_map"):
                regional_map = region.get_regional_map(self.assignment_space, "statistical")
                try:
                    return regional_map.fetch()
                except Exception:
                    return regional_map
        except Exception:
            pass

        try:
            pmap = siibra.get_map(
                parcellation=self.parcellation_spec,
                space=self.assignment_space,
                maptype="statistical",
            )
            try:
                return pmap.fetch(region=region)
            except Exception:
                return pmap
        except Exception:
            return None

    def simulate(
        self,
        chronic_sedative_exposure: float = 0.60,
        withdrawal_burden: float = 0.35,
        medication_cue_exposure: float = 0.40,
        stress_negative_affect_load: float = 0.45,
        genetic_vulnerability: float = 0.30,
        impulsivity_novelty_seeking: float = 0.30,
        early_life_stress_epigenetic_load: float = 0.25,
        neuroinflammatory_burden: float = 0.20,
        recovery_support: float = 0.30,
        stress_system_modulation_support: float = 0.20,
        glutamatergic_stabilization_support: float = 0.20,
        neuroplasticity_support: float = 0.20,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator.

        Inputs are clipped to [0, 1]. Protective variables subtract from pathological
        latent states and downstream symptoms.
        """
        inputs = {
            "chronic_sedative_exposure": self._clip01(chronic_sedative_exposure),
            "withdrawal_burden": self._clip01(withdrawal_burden),
            "medication_cue_exposure": self._clip01(medication_cue_exposure),
            "stress_negative_affect_load": self._clip01(stress_negative_affect_load),
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "impulsivity_novelty_seeking": self._clip01(impulsivity_novelty_seeking),
            "early_life_stress_epigenetic_load": self._clip01(early_life_stress_epigenetic_load),
            "neuroinflammatory_burden": self._clip01(neuroinflammatory_burden),
            "recovery_support": self._clip01(recovery_support),
            "stress_system_modulation_support": self._clip01(stress_system_modulation_support),
            "glutamatergic_stabilization_support": self._clip01(glutamatergic_stabilization_support),
            "neuroplasticity_support": self._clip01(neuroplasticity_support),
        }

        support_mean = self._clip01(
            (
                inputs["recovery_support"]
                + inputs["stress_system_modulation_support"]
                + inputs["glutamatergic_stabilization_support"]
                + inputs["neuroplasticity_support"]
            )
            / 4.0
        )

        latents: Dict[str, float] = {}
        latents["chronic_gabaergic_adaptation"] = self._clip01(
            0.55 * inputs["chronic_sedative_exposure"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["stress_negative_affect_load"]
            + 0.05 * inputs["early_life_stress_epigenetic_load"]
            - 0.20 * inputs["recovery_support"]
        )
        latents["withdrawal_glutamate_hyperexcitability"] = self._clip01(
            0.45 * inputs["withdrawal_burden"]
            + 0.25 * latents["chronic_gabaergic_adaptation"]
            + 0.15 * inputs["stress_negative_affect_load"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.30 * inputs["glutamatergic_stabilization_support"]
        )
        latents["stress_system_sensitization"] = self._clip01(
            0.35 * inputs["stress_negative_affect_load"]
            + 0.20 * inputs["withdrawal_burden"]
            + 0.20 * inputs["early_life_stress_epigenetic_load"]
            + 0.10 * inputs["medication_cue_exposure"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.25 * inputs["stress_system_modulation_support"]
        )
        latents["neuroinflammatory_neurotrophic_disruption"] = self._clip01(
            0.40 * inputs["neuroinflammatory_burden"]
            + 0.20 * inputs["chronic_sedative_exposure"]
            + 0.15 * inputs["stress_negative_affect_load"]
            + 0.10 * inputs["early_life_stress_epigenetic_load"]
            - 0.25 * inputs["neuroplasticity_support"]
        )
        latents["reward_deficit"] = self._clip01(
            0.30 * latents["chronic_gabaergic_adaptation"]
            + 0.25 * latents["stress_system_sensitization"]
            + 0.20 * latents["neuroinflammatory_neurotrophic_disruption"]
            + 0.10 * inputs["withdrawal_burden"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["executive_control_failure"] = self._clip01(
            0.25 * inputs["impulsivity_novelty_seeking"]
            + 0.20 * inputs["genetic_vulnerability"]
            + 0.20 * latents["stress_system_sensitization"]
            + 0.20 * latents["chronic_gabaergic_adaptation"]
            + 0.10 * latents["reward_deficit"]
            - 0.20 * inputs["recovery_support"]
        )
        latents["cue_reactivity"] = self._clip01(
            0.35 * inputs["medication_cue_exposure"]
            + 0.25 * latents["reward_deficit"]
            + 0.20 * latents["stress_system_sensitization"]
            + 0.10 * inputs["withdrawal_burden"]
            + 0.05 * inputs["impulsivity_novelty_seeking"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["network_rebiasing"] = self._clip01(
            0.25 * latents["reward_deficit"]
            + 0.25 * latents["executive_control_failure"]
            + 0.20 * latents["cue_reactivity"]
            + 0.15 * latents["chronic_gabaergic_adaptation"]
            + 0.10 * latents["stress_system_sensitization"]
            - 0.15 * support_mean
        )

        regional_state = {
            "amygdala": self._clip01(
                0.40 * latents["cue_reactivity"]
                + 0.30 * latents["stress_system_sensitization"]
                + 0.15 * inputs["stress_negative_affect_load"]
                + 0.10 * inputs["medication_cue_exposure"]
                - 0.10 * inputs["stress_system_modulation_support"]
            ),
            "nucleus_accumbens_proxy": self._clip01(
                0.40 * latents["reward_deficit"]
                + 0.30 * latents["cue_reactivity"]
                + 0.10 * latents["network_rebiasing"]
                + 0.10 * inputs["chronic_sedative_exposure"]
                - 0.10 * inputs["recovery_support"]
            ),
            "basal_ganglia_proxy": self._clip01(
                0.45 * latents["network_rebiasing"]
                + 0.20 * latents["cue_reactivity"]
                + 0.15 * latents["chronic_gabaergic_adaptation"]
                + 0.10 * inputs["impulsivity_novelty_seeking"]
                - 0.10 * inputs["recovery_support"]
            ),
            "extended_amygdala_proxy": self._clip01(
                0.40 * latents["stress_system_sensitization"]
                + 0.30 * latents["withdrawal_glutamate_hyperexcitability"]
                + 0.15 * inputs["withdrawal_burden"]
                + 0.10 * inputs["stress_negative_affect_load"]
                - 0.10 * inputs["stress_system_modulation_support"]
            ),
            "pfc_control_proxy": self._clip01(
                0.45 * latents["executive_control_failure"]
                + 0.20 * latents["network_rebiasing"]
                + 0.15 * inputs["impulsivity_novelty_seeking"]
                + 0.10 * latents["stress_system_sensitization"]
                - 0.15 * inputs["recovery_support"]
            ),
        }

        symptoms: Dict[str, float] = {}
        symptoms["craving"] = self._clip01(
            0.35 * regional_state["nucleus_accumbens_proxy"]
            + 0.25 * regional_state["amygdala"]
            + 0.20 * latents["cue_reactivity"]
            + 0.10 * latents["reward_deficit"]
            - 0.15 * inputs["recovery_support"]
        )
        symptoms["withdrawal_negative_affect"] = self._clip01(
            0.35 * regional_state["extended_amygdala_proxy"]
            + 0.25 * latents["withdrawal_glutamate_hyperexcitability"]
            + 0.20 * latents["stress_system_sensitization"]
            + 0.10 * inputs["withdrawal_burden"]
            - 0.15 * inputs["stress_system_modulation_support"]
            - 0.10 * inputs["glutamatergic_stabilization_support"]
        )
        symptoms["loss_of_control_over_use"] = self._clip01(
            0.30 * regional_state["basal_ganglia_proxy"]
            + 0.25 * symptoms["craving"]
            + 0.20 * regional_state["pfc_control_proxy"]
            + 0.10 * latents["network_rebiasing"]
            + 0.10 * latents["executive_control_failure"]
            - 0.15 * inputs["recovery_support"]
        )
        symptoms["executive_impairment"] = self._clip01(
            0.40 * regional_state["pfc_control_proxy"]
            + 0.25 * latents["executive_control_failure"]
            + 0.15 * latents["network_rebiasing"]
            + 0.10 * inputs["impulsivity_novelty_seeking"]
            - 0.15 * inputs["recovery_support"]
        )
        symptoms["relapse_vulnerability"] = self._clip01(
            0.25 * symptoms["craving"]
            + 0.25 * symptoms["withdrawal_negative_affect"]
            + 0.20 * symptoms["loss_of_control_over_use"]
            + 0.15 * symptoms["executive_impairment"]
            + 0.10 * latents["stress_system_sensitization"]
            - 0.15 * support_mean
        )

        phenotypes = {
            "reward_deficit_compulsive_use_profile": self._clip01(
                0.30 * symptoms["craving"]
                + 0.25 * symptoms["loss_of_control_over_use"]
                + 0.25 * latents["reward_deficit"]
                + 0.20 * regional_state["nucleus_accumbens_proxy"]
            ),
            "stress_negative_reinforcement_profile": self._clip01(
                0.30 * symptoms["withdrawal_negative_affect"]
                + 0.25 * regional_state["extended_amygdala_proxy"]
                + 0.25 * latents["stress_system_sensitization"]
                + 0.20 * latents["withdrawal_glutamate_hyperexcitability"]
            ),
            "executive_dysfunction_profile": self._clip01(
                0.35 * symptoms["executive_impairment"]
                + 0.25 * regional_state["pfc_control_proxy"]
                + 0.25 * latents["executive_control_failure"]
                + 0.15 * symptoms["loss_of_control_over_use"]
            ),
            "global_sedative_use_disorder_profile": self._clip01(
                (
                    symptoms["craving"]
                    + symptoms["withdrawal_negative_affect"]
                    + symptoms["loss_of_control_over_use"]
                    + symptoms["executive_impairment"]
                    + symptoms["relapse_vulnerability"]
                )
                / 5.0
            ),
        }

        return {
            "inputs": pd.Series(inputs, name="value"),
            "latents": pd.Series(latents, name="value"),
            "regional_state": pd.Series(regional_state, name="value"),
            "symptoms": pd.Series(symptoms, name="value"),
            "phenotypes": pd.Series(phenotypes, name="value"),
        }


if __name__ == "__main__":
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)

    model = SedativeHypnoticOrAnxiolyticUseDisorderModel()
    scaffold = model.build()

    print("\n=== Nodes ===")
    print(scaffold["nodes"].head(30).to_string(index=False))

    print("\n=== Edges ===")
    print(scaffold["edges"].head(25).to_string(index=False))

    print("\n=== Resolved regions ===")
    resolved = sorted(scaffold["regions"].keys())
    print(resolved if resolved else "No regions resolved in this environment.")

    for key in ["amygdala", "nucleus_accumbens_proxy", "pfc_control_proxy"]:
        receptor_df = scaffold["receptors"].get(key, pd.DataFrame())
        gene_df = scaffold["genes"].get(key, pd.DataFrame())
        conn_df = scaffold["connectivity_profiles"].get(key, pd.DataFrame())

        print(f"\n=== {key}: receptor summary ===")
        print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor fingerprint available.")

        print(f"\n=== {key}: gene summary ===")
        print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene-expression summary available.")

        print(f"\n=== {key}: connectivity profile ===")
        print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile available.")

    print("\n=== Pairwise circuit connectivity ===")
    pairwise = scaffold["circuit_connectivity"]
    print(pairwise.head(20).to_string(index=False) if not pairwise.empty else "No circuit connectivity available.")

    sim = model.simulate(
        chronic_sedative_exposure=0.80,
        withdrawal_burden=0.55,
        medication_cue_exposure=0.60,
        stress_negative_affect_load=0.65,
        genetic_vulnerability=0.35,
        impulsivity_novelty_seeking=0.40,
        early_life_stress_epigenetic_load=0.30,
        neuroinflammatory_burden=0.25,
        recovery_support=0.30,
        stress_system_modulation_support=0.20,
        glutamatergic_stabilization_support=0.25,
        neuroplasticity_support=0.25,
    )

    print("\n=== Simulation: inputs ===")
    print(sim["inputs"].to_string())

    print("\n=== Simulation: latents ===")
    print(sim["latents"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: regional dysfunction burden ===")
    print(sim["regional_state"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: symptoms ===")
    print(sim["symptoms"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: phenotypes ===")
    print(sim["phenotypes"].sort_values(ascending=False).to_string())

    # Optional coordinate examples for later exploration:
    # print(model.assign_mni_point((-22, -4, -16)).head(10))  # amygdala / ventral striatal neighborhood
    # mask_img = model.region_mask("amygdala")
