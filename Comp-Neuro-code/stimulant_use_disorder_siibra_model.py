# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Stimulant use disorder (SUD) siibra scaffold.

This script translates a short chapter on the biology of stimulant use

disorder into an atlas-grounded, multimodal research scaffold.

The model is intentionally conservative and only encodes mechanisms clearly
named or strongly implied in the source chapter:

- acute monoamine reuptake blockade plus transporter reversal and release,
- dopamine-linked salience overload, euphoria, and psychomotor activation,
- glutamate-dependent plasticity in PFC-amygdala-NAc pathways,
- persistent molecular adaptation involving CREB, ΔFosB, and epigenetic change,
- chronic rewiring of reward / stress circuitry,
- striatal dopamine D2 downregulation,
- hypofrontality and a limbic "go" versus cortical "stop" imbalance,
- frontal and temporal cortical dysfunction,
- downstream craving, compulsive medication seeking, impaired decision making,
  impulsive-compulsive behavior, relapse vulnerability, and broader
  neuropsychiatric burden.

This is a mechanistic research scaffold, not a validated disease model and
not a tool for diagnosis or treatment.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra
except Exception as exc:  # pragma: no cover - dependency may be absent locally
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - exercised only where siibra is installed
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_SUD_GENE_PANEL = [
    "SLC6A3",  # dopamine transporter
    "DRD2",
    "DRD3",
    "SLC6A2",  # norepinephrine transporter
    "SLC6A4",  # serotonin transporter
    "GRIN2B",
    "GRIA1",
    "BDNF",
    "CREB1",
    "FOSB",
    "TENM4",
    "COMT",
    "MAOA",
]


class StimulantUseDisorderModel:
    """
    Atlas-grounded scaffold for stimulant use disorder.

    Notes
    -----
    - Larger simulator values represent greater dysregulation or symptom
      burden.
    - Several anatomical nodes are explicit proxies because the chapter names
      systems or regions at a level that may not map cleanly to one Julich
      parcel in every siibra environment.
    - Empty receptor, gene, or connectivity tables are acceptable and do not
      imply a script failure.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
    ) -> None:
        if siibra is None:  # pragma: no cover - environment dependent
            raise ImportError(
                "siibra is required to instantiate StimulantUseDisorderModel. "
                "Install siibra and try again."
            ) from _SIIBRA_IMPORT_ERROR

        self.atlas_spec = atlas_spec
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort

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

        # Conservative region choices: explicitly named structures plus proxy
        # nodes where the chapter stays at a systems level.
        self.region_candidates: Dict[str, List[str]] = {
            "nucleus_accumbens_proxy": [
                "Nucleus accumbens left",
                "Accumbens left",
                "Nucleus accumbens",
                "Accumbens",
                "ventral striatum left",
                "ventral striatum",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "Amygdala left",
                "amygdala left",
                "Amygdala",
                "amygdala",
            ],
            "pfc_control": [
                "Area 46 left",
                "Area 45 left",
                "Area 9 left",
                "Area 10 left",
                "Area Fp1 left",
                "prefrontal cortex left",
                "prefrontal cortex",
            ],
            "striatum_proxy": [
                "Putamen left",
                "putamen left",
                "Caudate nucleus left",
                "caudate nucleus left",
                "Striatum left",
                "striatum left",
                "Striatum",
                "striatum",
                "Putamen",
                "putamen",
            ],
            "temporal_cortex_proxy": [
                "Area TE 1.0 left",
                "Area TE 1.1 left",
                "superior temporal gyrus left",
                "middle temporal gyrus left",
                "temporal cortex left",
                "temporal cortex",
            ],
        }
        self.region_node_notes: Dict[str, str] = {
            "nucleus_accumbens_proxy": (
                "Proxy for the nucleus accumbens / ventral striatum reward hub named by the chapter."
            ),
            "amygdala": (
                "Amygdala node for cue-triggered emotional salience and limbic 'go' recruitment."
            ),
            "pfc_control": (
                "Proxy for the chapter's inhibitory prefrontal 'stop' system and hypofrontality finding."
            ),
            "striatum_proxy": (
                "Proxy for striatal dopamine D2 downregulation and frontostriatal compulsivity."
            ),
            "temporal_cortex_proxy": (
                "Proxy for the temporal-cortical abnormalities linked to neuropsychiatric symptoms."
            ),
        }
        self.region_is_proxy: Dict[str, bool] = {
            "nucleus_accumbens_proxy": True,
            "amygdala": False,
            "pfc_control": True,
            "striatum_proxy": True,
            "temporal_cortex_proxy": True,
        }

        self.input_nodes: Dict[str, str] = {
            "acute_stimulant_load": (
                "Current stimulant burden producing immediate monoamine surges and acute reinforcement."
            ),
            "chronic_stimulant_exposure": (
                "Repeated stimulant exposure driving enduring neural plasticity and compulsive use."
            ),
            "medication_cue_exposure": (
                "Exposure to medication-associated cues that recruit craving and relapse circuitry."
            ),
            "genetic_vulnerability": (
                "Polygenic liability affecting reward, stress, monoamine handling, and plasticity pathways."
            ),
            "environmental_risk_load": (
                "Environmental and contextual risk burden contributing to initiation and progression of use."
            ),
            "adolescent_neurodevelopmental_vulnerability": (
                "Developmental susceptibility that can amplify the transition toward compulsive use."
            ),
            "recovery_support": (
                "Protective treatment, structure, and recovery support that reduces chronic burden."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "monoamine_release_reuptake_reversal": (
                "Combined blockade of monoamine reuptake plus stimulant-driven release from presynaptic terminals."
            ),
            "dopamine_salience_overload": (
                "Excess dopaminergic incentive salience linked to euphoria, psychomotor activation, and reinforcement."
            ),
            "glutamate_dependent_plasticity": (
                "Maladaptive glutamatergic plasticity in PFC-amygdala-NAc pathways strengthening medication memories."
            ),
            "transcriptional_epigenetic_adaptation": (
                "Persistent molecular adaptation involving CREB, ΔFosB, and epigenetic change."
            ),
            "reward_stress_allostatic_shift": (
                "Chronic rewiring of reward and stress systems that supports relapsing compulsive use."
            ),
            "striatal_d2_receptor_downregulation": (
                "Reduced striatal dopamine D2 receptor function associated with impulsivity and compulsivity."
            ),
            "hypofrontality_executive_failure": (
                "Reduced PFC activity and weakened executive control, impulse regulation, and decision making."
            ),
            "frontolimbic_go_stop_imbalance": (
                "Hyperactive limbic reward / motivation drive with insufficient cortical inhibitory control."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "euphoria_psychomotor_activation": (
                "Acute reinforcing euphoria and psychomotor stimulation during stimulant intoxication."
            ),
            "cue_induced_craving": (
                "Craving elicited by medication-associated cues and maladaptive motivational salience."
            ),
            "compulsive_medication_seeking": (
                "Compulsive prioritization of medication seeking and consumption over competing goals."
            ),
            "impaired_decision_making": (
                "Poor executive control and impaired decision making linked to hypofrontality."
            ),
            "impulsivity_compulsivity": (
                "Impulsive and compulsive behavioral style associated with frontostriatal dysfunction."
            ),
            "relapse_vulnerability": (
                "Heightened vulnerability to reinstatement and relapse after cue or stress challenge."
            ),
            "neuropsychiatric_symptom_burden": (
                "Broader neuropsychiatric burden linked to frontal and temporal cortical dysfunction."
            ),
        }

        # Conceptual graph extracted from the chapter. The simulator below
        # remains acyclic even though the conceptual graph is richer.
        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_stimulant_load",
                "target": "monoamine_release_reuptake_reversal",
                "relation": "stimulants block monoamine reuptake and can reverse transport to release monoamines",
                "sud_change": "increased",
            },
            {
                "source": "acute_stimulant_load",
                "target": "euphoria_psychomotor_activation",
                "relation": "intense dopamine release underlies acute euphoria and psychomotor activation",
                "sud_change": "increased",
            },
            {
                "source": "chronic_stimulant_exposure",
                "target": "glutamate_dependent_plasticity",
                "relation": "chronic stimulant exposure alters glutamate transmission and maladaptive plasticity",
                "sud_change": "increased",
            },
            {
                "source": "chronic_stimulant_exposure",
                "target": "transcriptional_epigenetic_adaptation",
                "relation": "repeated exposure drives CREB, ΔFosB, and lasting epigenetic modifications",
                "sud_change": "increased",
            },
            {
                "source": "chronic_stimulant_exposure",
                "target": "striatal_d2_receptor_downregulation",
                "relation": "chronic use is associated with reduced striatal D2 receptor availability",
                "sud_change": "increased",
            },
            {
                "source": "chronic_stimulant_exposure",
                "target": "hypofrontality_executive_failure",
                "relation": "long-term use contributes to reduced prefrontal activity and executive dysfunction",
                "sud_change": "increased",
            },
            {
                "source": "medication_cue_exposure",
                "target": "amygdala",
                "relation": "medication cues strongly activate limbic salience circuits including the amygdala",
                "sud_change": "increased",
            },
            {
                "source": "medication_cue_exposure",
                "target": "nucleus_accumbens_proxy",
                "relation": "medication cues recruit reward and motivation circuits including the nucleus accumbens",
                "sud_change": "increased",
            },
            {
                "source": "medication_cue_exposure",
                "target": "cue_induced_craving",
                "relation": "medication-associated cues can trigger craving and relapse pressure",
                "sud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "reward_stress_allostatic_shift",
                "relation": "heritable traits influence baseline vulnerability in reward and stress systems",
                "sud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "transcriptional_epigenetic_adaptation",
                "relation": "genetic risk shapes molecular pathways that translate exposure into chronic adaptation",
                "sud_change": "increased",
            },
            {
                "source": "environmental_risk_load",
                "target": "reward_stress_allostatic_shift",
                "relation": "environmental burden interacts with biological vulnerability to intensify addiction risk",
                "sud_change": "increased",
            },
            {
                "source": "adolescent_neurodevelopmental_vulnerability",
                "target": "hypofrontality_executive_failure",
                "relation": "developmental susceptibility can weaken top-down control during transition to compulsive use",
                "sud_change": "increased",
            },
            {
                "source": "adolescent_neurodevelopmental_vulnerability",
                "target": "transcriptional_epigenetic_adaptation",
                "relation": "developmental vulnerability may amplify durable molecular and synaptic adaptation",
                "sud_change": "increased",
            },
            {
                "source": "recovery_support",
                "target": "reward_stress_allostatic_shift",
                "relation": "treatment and recovery support can reduce chronic reward-stress burden",
                "sud_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "hypofrontality_executive_failure",
                "relation": "recovery support can strengthen executive control and reduce dyscontrol",
                "sud_change": "decreased",
            },
            {
                "source": "monoamine_release_reuptake_reversal",
                "target": "dopamine_salience_overload",
                "relation": "large monoamine surges produce strong dopaminergic salience and reinforcement",
                "sud_change": "increased",
            },
            {
                "source": "monoamine_release_reuptake_reversal",
                "target": "nucleus_accumbens_proxy",
                "relation": "acute monoamine surges heavily burden reward circuitry anchored on the accumbens",
                "sud_change": "increased",
            },
            {
                "source": "monoamine_release_reuptake_reversal",
                "target": "striatum_proxy",
                "relation": "stimulant-driven monoamine excess burdens striatal reinforcement circuitry",
                "sud_change": "increased",
            },
            {
                "source": "dopamine_salience_overload",
                "target": "euphoria_psychomotor_activation",
                "relation": "dopamine salience overload drives euphoria and psychomotor activation",
                "sud_change": "increased",
            },
            {
                "source": "dopamine_salience_overload",
                "target": "nucleus_accumbens_proxy",
                "relation": "incentive salience is expressed through ventral striatal reward circuitry",
                "sud_change": "increased",
            },
            {
                "source": "glutamate_dependent_plasticity",
                "target": "amygdala",
                "relation": "maladaptive glutamatergic plasticity strengthens emotional salience and medication memories",
                "sud_change": "increased",
            },
            {
                "source": "glutamate_dependent_plasticity",
                "target": "nucleus_accumbens_proxy",
                "relation": "PFC-amygdala-NAc glutamatergic plasticity increases motivational salience of cues",
                "sud_change": "increased",
            },
            {
                "source": "glutamate_dependent_plasticity",
                "target": "cue_induced_craving",
                "relation": "glutamate-dependent plasticity is a key mechanism underlying craving",
                "sud_change": "increased",
            },
            {
                "source": "glutamate_dependent_plasticity",
                "target": "relapse_vulnerability",
                "relation": "maladaptive plasticity is a key mechanism underlying relapse",
                "sud_change": "increased",
            },
            {
                "source": "transcriptional_epigenetic_adaptation",
                "target": "reward_stress_allostatic_shift",
                "relation": "molecular adaptation rewires motivational circuitry toward chronic relapse-prone use",
                "sud_change": "increased",
            },
            {
                "source": "transcriptional_epigenetic_adaptation",
                "target": "temporal_cortex_proxy",
                "relation": "persistent neural adaptation contributes to broader cortical dysfunction",
                "sud_change": "increased",
            },
            {
                "source": "transcriptional_epigenetic_adaptation",
                "target": "striatum_proxy",
                "relation": "persistent molecular adaptation stabilizes striatal compulsive-use circuitry",
                "sud_change": "increased",
            },
            {
                "source": "striatal_d2_receptor_downregulation",
                "target": "striatum_proxy",
                "relation": "reduced D2 function anchors chronic striatal dysfunction",
                "sud_change": "increased",
            },
            {
                "source": "striatal_d2_receptor_downregulation",
                "target": "hypofrontality_executive_failure",
                "relation": "striatal D2 downregulation correlates with reduced prefrontal metabolic activity",
                "sud_change": "increased",
            },
            {
                "source": "striatal_d2_receptor_downregulation",
                "target": "impulsivity_compulsivity",
                "relation": "reduced striatal D2 signaling is linked to impulsivity and compulsivity",
                "sud_change": "increased",
            },
            {
                "source": "hypofrontality_executive_failure",
                "target": "pfc_control",
                "relation": "hypofrontality expresses the chapter's reduced PFC control signal",
                "sud_change": "increased",
            },
            {
                "source": "hypofrontality_executive_failure",
                "target": "impaired_decision_making",
                "relation": "reduced PFC activity weakens executive control and decision making",
                "sud_change": "increased",
            },
            {
                "source": "hypofrontality_executive_failure",
                "target": "compulsive_medication_seeking",
                "relation": "executive failure permits persistent compulsive medication seeking",
                "sud_change": "increased",
            },
            {
                "source": "frontolimbic_go_stop_imbalance",
                "target": "amygdala",
                "relation": "the chapter's hyperactive limbic go system loads the amygdala",
                "sud_change": "increased",
            },
            {
                "source": "frontolimbic_go_stop_imbalance",
                "target": "nucleus_accumbens_proxy",
                "relation": "the go system recruits reward-motivation circuitry in ventral striatum",
                "sud_change": "increased",
            },
            {
                "source": "frontolimbic_go_stop_imbalance",
                "target": "cue_induced_craving",
                "relation": "limbic-go versus cortical-stop imbalance intensifies craving pressure",
                "sud_change": "increased",
            },
            {
                "source": "frontolimbic_go_stop_imbalance",
                "target": "compulsive_medication_seeking",
                "relation": "insufficient inhibitory control allows hypermotivated medication seeking",
                "sud_change": "increased",
            },
            {
                "source": "reward_stress_allostatic_shift",
                "target": "compulsive_medication_seeking",
                "relation": "allostatic rewiring prioritizes medication seeking and consumption",
                "sud_change": "increased",
            },
            {
                "source": "reward_stress_allostatic_shift",
                "target": "relapse_vulnerability",
                "relation": "reward-stress rewiring contributes to the chronic relapsing course",
                "sud_change": "increased",
            },
            {
                "source": "temporal_cortex_proxy",
                "target": "neuropsychiatric_symptom_burden",
                "relation": "temporal-cortical abnormalities contribute to neuropsychiatric symptoms",
                "sud_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "impaired_decision_making",
                "relation": "weakened PFC inhibitory control worsens decision-making impairment",
                "sud_change": "increased",
            },
            {
                "source": "cue_induced_craving",
                "target": "relapse_vulnerability",
                "relation": "craving increases reinstatement and relapse risk",
                "sud_change": "increased",
            },
            {
                "source": "impulsivity_compulsivity",
                "target": "compulsive_medication_seeking",
                "relation": "impulsive-compulsive style strengthens compulsive use patterns",
                "sud_change": "increased",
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
    def _normalize_string(text: Any) -> str:
        return str(text).strip().lower()

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return round(sum(float(v) for v in values) / len(values), 4)

    def _modality_candidates(self, kind: str) -> List[Any]:
        cands: List[Any] = []
        try:  # pragma: no cover - depends on siibra version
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

    def _safe_features_any(
        self,
        concept: Any,
        modalities: Sequence[Any],
        **kwargs: Any,
    ) -> List[Any]:
        for modality in modalities:
            try:
                with siibra.QUIET:
                    feats = siibra.features.get(concept, modality, **kwargs)
                if feats:
                    return list(feats)
            except Exception:
                continue
        return []

    def _try_find_regions(self, query: str) -> List[Any]:
        finders = [
            getattr(self.atlas, "find_regions", None),
            getattr(self.parcellation, "find", None),
        ]
        for finder in finders:
            if finder is None:
                continue
            attempts = [
                {
                    "query": query,
                    "all_versions": False,
                    "filter_children": False,
                    "find_topmost": False,
                },
                {
                    "regionspec": query,
                    "filter_children": False,
                    "find_topmost": False,
                },
                {"regionspec": query},
                {"query": query},
                {},
            ]
            for params in attempts:
                try:
                    found = finder(**params) if params else finder(query)
                    if found:
                        return list(found)
                except Exception:
                    continue
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        matches = self._try_find_regions(query)
        out: List[Any] = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if not parc_name or "julich" in str(parc_name).lower():
                out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._normalize_string(self._name_of(region))
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {
            "amygdala",
            "nucleus accumbens",
            "striatum",
            "prefrontal cortex",
            "temporal cortex",
        } else 0
        lobar_penalty = 1 if "cortex" in name and "area" not in name else 0
        return (left_bonus, right_penalty, generic_penalty, lobar_penalty)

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
                return sorted(matches, key=self._region_rank)[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        seen = set()
        for region in sorted(self._julich_matches(keyword), key=self._region_rank):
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
        centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        volume_mm3 = getattr(main, "volume", None)
        try:
            volume_mm3 = float(volume_mm3) if volume_mm3 is not None else None
        except Exception:
            volume_mm3 = None
        return centroid_xyz, volume_mm3

    @staticmethod
    def _dataframe_from_feature_data(data: Any) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data.copy()
        if isinstance(data, pd.Series):
            return data.reset_index(name="value")
        if isinstance(data, dict):
            return pd.DataFrame(data)
        return pd.DataFrame()

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        for feat in feats:
            df = self._dataframe_from_feature_data(getattr(feat, "data", None))
            if df.empty:
                continue
            df = df.reset_index(drop=True)
            if "index" in df.columns and "receptor" not in df.columns:
                df = df.rename(columns={"index": "receptor"})
            if df.columns.tolist() == ["index", "value"]:
                df = df.rename(columns={"index": "receptor"})
            return df
        return pd.DataFrame()

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        query_attempts = [
            {"gene": list(genes)},
            {"genes": list(genes)},
            {},
        ]
        feats: List[Any] = []
        for qkwargs in query_attempts:
            feats = self._safe_features_any(region, self._modality_candidates("gene"), **qkwargs)
            if feats:
                break
        for feat in feats:
            df = self._dataframe_from_feature_data(getattr(feat, "data", None))
            if df.empty:
                continue
            lower_cols = {str(c).lower(): c for c in df.columns}
            if "gene" in lower_cols:
                gene_col = lower_cols["gene"]
                df = df[df[gene_col].astype(str).isin(list(genes))].copy()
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

    def _extract_matrix_from_connectivity_feature(self, feature: Any) -> pd.DataFrame:
        data = getattr(feature, "data", None)
        if isinstance(data, pd.DataFrame):
            return data.copy()
        try:
            first = feature[0]
            data = getattr(first, "data", None)
            if isinstance(data, pd.DataFrame):
                return data.copy()
        except Exception:
            pass
        try:
            for elem in feature:
                data = getattr(elem, "data", None)
                if isinstance(data, pd.DataFrame):
                    return data.copy()
        except Exception:
            pass
        return pd.DataFrame()

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        selected = None
        for feat in feats:
            if getattr(feat, "cohort", None) == self.connectivity_cohort:
                selected = feat
                break
        if selected is None:
            selected = feats[0]

        self._connectivity_matrix = self._extract_matrix_from_connectivity_feature(selected)
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = self._normalize_string(region.name)
        region_id = self._normalize_string(getattr(region, "identifier", ""))

        for label in labels:
            if label is region:
                return label

        exact = [label for label in labels if self._normalize_string(self._name_of(label)) == region_name]
        if exact:
            return exact[0]

        if region_id:
            exact_id = [
                label
                for label in labels
                if self._normalize_string(getattr(label, "identifier", "")) == region_id
            ]
            if exact_id:
                return exact_id[0]

        fuzzy = []
        for label in labels:
            label_name = self._normalize_string(self._name_of(label))
            if region_name in label_name or label_name in region_name:
                fuzzy.append(label)
        if fuzzy:
            return fuzzy[0]
        return None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        row_label = self._match_region_label(list(matrix.index), region)
        if row_label is not None:
            try:
                series = matrix.loc[row_label]
            except Exception:
                series = None
        else:
            series = None

        if series is None:
            col_label = self._match_region_label(list(matrix.columns), region)
            if col_label is None:
                return pd.DataFrame()
            try:
                series = matrix[col_label]
            except Exception:
                return pd.DataFrame()

        try:
            df = series.sort_values(ascending=False).reset_index()
        except Exception:
            return pd.DataFrame()
        df.columns = ["connected_region", "value"]
        df["connected_region"] = df["connected_region"].map(self._name_of)
        df = df[df["connected_region"] != region.name]
        df = df[pd.notnull(df["value"])]
        return df.head(max_rows).reset_index(drop=True)

    def circuit_connectivity(self) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        label_map: Dict[str, Any] = {}
        for key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
            if label is not None:
                label_map[key] = label

        if len(label_map) < 2:
            return pd.DataFrame()

        ordered_keys = list(label_map.keys())
        ordered_labels = [label_map[k] for k in ordered_keys]
        try:
            sub = matrix.loc[ordered_labels, ordered_labels].copy()
        except Exception:
            try:
                sub = matrix.reindex(index=ordered_labels, columns=ordered_labels).copy()
            except Exception:
                return pd.DataFrame()
        sub.index = ordered_keys
        sub.columns = ordered_keys
        return sub

    def _get_map(self, maptype: str = "labelled", space_spec: Optional[str] = None) -> Any:
        target_space = space_spec or self.space_spec
        try:
            with siibra.QUIET:
                return siibra.get_map(
                    parcellation=self.parcellation_spec,
                    space=target_space,
                    maptype=maptype,
                )
        except Exception:
            try:
                fallback_space = (
                    self.atlas.get_space(target_space)
                    if hasattr(self.atlas, "get_space")
                    else self.atlas.spaces.get(target_space)
                )
            except Exception:
                fallback_space = self.space if target_space == self.space_spec else target_space
            with siibra.QUIET:
                return self.atlas.get_map(
                    space=fallback_space,
                    parcellation=self.parcellation,
                    maptype=maptype,
                )

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_SUD_GENE_PANEL,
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
                    "is_proxy": False,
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
                        "description": self.region_node_notes.get(
                            key, "Atlas-backed or proxy circuit node unresolved in this environment."
                        ),
                        "atlas_region": None,
                        "region_identifier": None,
                        "centroid_mni": None,
                        "volume_mm3": None,
                        "feature_summary": "unresolved",
                        "is_proxy": self.region_is_proxy.get(key, False),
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
                    "description": self.region_node_notes.get(key, "Atlas-backed circuit node."),
                    "atlas_region": region.name,
                    "region_identifier": getattr(region, "identifier", None),
                    "centroid_mni": centroid_mni,
                    "volume_mm3": volume_mm3,
                    "feature_summary": (
                        f"receptors={'yes' if not receptor_df.empty else 'no'}; "
                        f"genes={'yes' if not gene_df.empty else 'no'}; "
                        f"connectivity={'yes' if not conn_df.empty else 'no'}"
                    ),
                    "is_proxy": self.region_is_proxy.get(key, False),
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
                    "is_proxy": False,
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
                    "is_proxy": False,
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
        acute_stimulant_load: float = 0.8,
        chronic_stimulant_exposure: float = 0.75,
        medication_cue_exposure: float = 0.7,
        genetic_vulnerability: float = 0.55,
        environmental_risk_load: float = 0.5,
        adolescent_neurodevelopmental_vulnerability: float = 0.45,
        recovery_support: float = 0.25,
    ) -> Dict[str, pd.Series]:
        """
        Run a transparent normalized simulation of chapter logic.

        Returns
        -------
        dict[str, pd.Series]
            Named series for inputs, latent biology, regional state, symptoms,
            and phenotype summaries.
        """
        inputs = pd.Series(
            {
                "acute_stimulant_load": self._clip01(acute_stimulant_load),
                "chronic_stimulant_exposure": self._clip01(chronic_stimulant_exposure),
                "medication_cue_exposure": self._clip01(medication_cue_exposure),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "environmental_risk_load": self._clip01(environmental_risk_load),
                "adolescent_neurodevelopmental_vulnerability": self._clip01(
                    adolescent_neurodevelopmental_vulnerability
                ),
                "recovery_support": self._clip01(recovery_support),
            },
            dtype=float,
        )

        latents = pd.Series(dtype=float)
        latents["monoamine_release_reuptake_reversal"] = self._clip01(
            0.6 * inputs["acute_stimulant_load"]
            + 0.2 * inputs["chronic_stimulant_exposure"]
            + 0.1 * inputs["genetic_vulnerability"]
            + 0.1 * inputs["environmental_risk_load"]
        )
        latents["dopamine_salience_overload"] = self._clip01(
            0.55 * latents["monoamine_release_reuptake_reversal"]
            + 0.15 * inputs["chronic_stimulant_exposure"]
            + 0.15 * inputs["medication_cue_exposure"]
            + 0.15 * inputs["adolescent_neurodevelopmental_vulnerability"]
            - 0.1 * inputs["recovery_support"]
        )
        latents["glutamate_dependent_plasticity"] = self._clip01(
            0.35 * inputs["chronic_stimulant_exposure"]
            + 0.25 * inputs["medication_cue_exposure"]
            + 0.2 * latents["dopamine_salience_overload"]
            + 0.1 * inputs["genetic_vulnerability"]
            + 0.1 * inputs["environmental_risk_load"]
            - 0.1 * inputs["recovery_support"]
        )
        latents["transcriptional_epigenetic_adaptation"] = self._clip01(
            0.35 * inputs["chronic_stimulant_exposure"]
            + 0.2 * inputs["genetic_vulnerability"]
            + 0.2 * latents["glutamate_dependent_plasticity"]
            + 0.15 * inputs["acute_stimulant_load"]
            + 0.1 * inputs["adolescent_neurodevelopmental_vulnerability"]
            - 0.1 * inputs["recovery_support"]
        )
        latents["reward_stress_allostatic_shift"] = self._clip01(
            0.3 * inputs["chronic_stimulant_exposure"]
            + 0.2 * inputs["genetic_vulnerability"]
            + 0.2 * latents["transcriptional_epigenetic_adaptation"]
            + 0.15 * inputs["environmental_risk_load"]
            + 0.15 * latents["dopamine_salience_overload"]
            - 0.2 * inputs["recovery_support"]
        )
        latents["striatal_d2_receptor_downregulation"] = self._clip01(
            0.45 * inputs["chronic_stimulant_exposure"]
            + 0.25 * latents["dopamine_salience_overload"]
            + 0.15 * latents["transcriptional_epigenetic_adaptation"]
            + 0.1 * inputs["genetic_vulnerability"]
            + 0.05 * inputs["acute_stimulant_load"]
            - 0.1 * inputs["recovery_support"]
        )
        latents["hypofrontality_executive_failure"] = self._clip01(
            0.35 * inputs["chronic_stimulant_exposure"]
            + 0.25 * latents["striatal_d2_receptor_downregulation"]
            + 0.15 * latents["reward_stress_allostatic_shift"]
            + 0.15 * inputs["adolescent_neurodevelopmental_vulnerability"]
            + 0.1 * inputs["environmental_risk_load"]
            - 0.25 * inputs["recovery_support"]
        )
        latents["frontolimbic_go_stop_imbalance"] = self._clip01(
            0.35 * latents["dopamine_salience_overload"]
            + 0.25 * latents["glutamate_dependent_plasticity"]
            + 0.2 * latents["hypofrontality_executive_failure"]
            + 0.1 * latents["reward_stress_allostatic_shift"]
            + 0.1 * inputs["medication_cue_exposure"]
        )

        regional_state = pd.Series(dtype=float)
        regional_state["nucleus_accumbens_proxy"] = self._clip01(
            0.45 * latents["dopamine_salience_overload"]
            + 0.3 * latents["glutamate_dependent_plasticity"]
            + 0.15 * latents["monoamine_release_reuptake_reversal"]
            + 0.1 * inputs["medication_cue_exposure"]
        )
        regional_state["amygdala"] = self._clip01(
            0.4 * inputs["medication_cue_exposure"]
            + 0.3 * latents["glutamate_dependent_plasticity"]
            + 0.2 * latents["frontolimbic_go_stop_imbalance"]
            + 0.1 * latents["reward_stress_allostatic_shift"]
        )
        regional_state["pfc_control"] = self._clip01(
            0.6 * latents["hypofrontality_executive_failure"]
            + 0.2 * latents["striatal_d2_receptor_downregulation"]
            + 0.1 * latents["frontolimbic_go_stop_imbalance"]
            + 0.1 * latents["reward_stress_allostatic_shift"]
        )
        regional_state["striatum_proxy"] = self._clip01(
            0.45 * latents["striatal_d2_receptor_downregulation"]
            + 0.25 * latents["dopamine_salience_overload"]
            + 0.15 * latents["reward_stress_allostatic_shift"]
            + 0.15 * latents["transcriptional_epigenetic_adaptation"]
        )
        regional_state["temporal_cortex_proxy"] = self._clip01(
            0.35 * inputs["chronic_stimulant_exposure"]
            + 0.25 * latents["transcriptional_epigenetic_adaptation"]
            + 0.2 * latents["reward_stress_allostatic_shift"]
            + 0.1 * latents["glutamate_dependent_plasticity"]
            + 0.1 * inputs["environmental_risk_load"]
        )

        symptoms = pd.Series(dtype=float)
        symptoms["euphoria_psychomotor_activation"] = self._clip01(
            0.5 * latents["dopamine_salience_overload"]
            + 0.25 * latents["monoamine_release_reuptake_reversal"]
            + 0.15 * regional_state["nucleus_accumbens_proxy"]
            + 0.1 * regional_state["striatum_proxy"]
        )
        symptoms["cue_induced_craving"] = self._clip01(
            0.3 * inputs["medication_cue_exposure"]
            + 0.25 * latents["glutamate_dependent_plasticity"]
            + 0.15 * regional_state["nucleus_accumbens_proxy"]
            + 0.15 * regional_state["amygdala"]
            + 0.15 * latents["frontolimbic_go_stop_imbalance"]
            - 0.1 * inputs["recovery_support"]
        )
        symptoms["impaired_decision_making"] = self._clip01(
            0.45 * latents["hypofrontality_executive_failure"]
            + 0.2 * regional_state["pfc_control"]
            + 0.15 * latents["striatal_d2_receptor_downregulation"]
            + 0.1 * latents["reward_stress_allostatic_shift"]
            + 0.1 * regional_state["temporal_cortex_proxy"]
            - 0.1 * inputs["recovery_support"]
        )
        symptoms["impulsivity_compulsivity"] = self._clip01(
            0.3 * latents["striatal_d2_receptor_downregulation"]
            + 0.25 * latents["hypofrontality_executive_failure"]
            + 0.2 * latents["frontolimbic_go_stop_imbalance"]
            + 0.15 * latents["dopamine_salience_overload"]
            + 0.1 * symptoms["cue_induced_craving"]
            - 0.1 * inputs["recovery_support"]
        )
        symptoms["compulsive_medication_seeking"] = self._clip01(
            0.25 * symptoms["cue_induced_craving"]
            + 0.2 * latents["frontolimbic_go_stop_imbalance"]
            + 0.2 * latents["reward_stress_allostatic_shift"]
            + 0.15 * latents["hypofrontality_executive_failure"]
            + 0.1 * regional_state["striatum_proxy"]
            + 0.1 * regional_state["nucleus_accumbens_proxy"]
            - 0.15 * inputs["recovery_support"]
        )
        symptoms["relapse_vulnerability"] = self._clip01(
            0.3 * symptoms["cue_induced_craving"]
            + 0.25 * latents["glutamate_dependent_plasticity"]
            + 0.2 * symptoms["compulsive_medication_seeking"]
            + 0.15 * latents["reward_stress_allostatic_shift"]
            + 0.1 * regional_state["amygdala"]
            - 0.2 * inputs["recovery_support"]
        )
        symptoms["neuropsychiatric_symptom_burden"] = self._clip01(
            0.35 * regional_state["temporal_cortex_proxy"]
            + 0.2 * latents["reward_stress_allostatic_shift"]
            + 0.2 * latents["hypofrontality_executive_failure"]
            + 0.15 * regional_state["amygdala"]
            + 0.1 * inputs["chronic_stimulant_exposure"]
            - 0.1 * inputs["recovery_support"]
        )

        phenotypes = pd.Series(
            {
                "acute_reinforcement_intoxication_profile": self._clip01(
                    self._mean(
                        [
                            symptoms["euphoria_psychomotor_activation"],
                            latents["dopamine_salience_overload"],
                            regional_state["nucleus_accumbens_proxy"],
                        ]
                    )
                ),
                "cue_relapse_profile": self._clip01(
                    self._mean(
                        [
                            symptoms["cue_induced_craving"],
                            symptoms["relapse_vulnerability"],
                            latents["glutamate_dependent_plasticity"],
                            regional_state["amygdala"],
                        ]
                    )
                ),
                "compulsive_addiction_profile": self._clip01(
                    self._mean(
                        [
                            symptoms["compulsive_medication_seeking"],
                            symptoms["impulsivity_compulsivity"],
                            latents["reward_stress_allostatic_shift"],
                            regional_state["striatum_proxy"],
                        ]
                    )
                ),
                "executive_dyscontrol_profile": self._clip01(
                    self._mean(
                        [
                            symptoms["impaired_decision_making"],
                            regional_state["pfc_control"],
                            latents["hypofrontality_executive_failure"],
                            symptoms["neuropsychiatric_symptom_burden"],
                        ]
                    )
                ),
            },
            dtype=float,
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        if len(tuple(xyz)) != 3:
            raise ValueError("xyz must be a 3-element sequence in MNI152 space.")
        if self._pmap is None:
            with siibra.QUIET:
                self._pmap = self._get_map(maptype="statistical", space_spec=self.assignment_space)

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(
        self,
        node_key: str,
        maptype: str = "labelled",
        threshold: float = 0.2,
        fetch: bool = True,
    ) -> Any:
        region = self.region_objects.get(node_key)
        if region is None:
            raise KeyError(f"Region node '{node_key}' is unresolved or build() has not been run.")

        if hasattr(region, "get_regional_mask"):
            try:
                mask = region.get_regional_mask(self.space, maptype=maptype)
                return mask.fetch() if fetch and hasattr(mask, "fetch") else mask
            except Exception:
                pass

        if hasattr(region, "fetch_regional_map"):
            try:
                mask = region.fetch_regional_map(self.space, maptype=maptype, threshold=threshold)
            except TypeError:
                try:
                    mask = region.fetch_regional_map(self.space, maptype=maptype)
                except Exception as exc:
                    raise RuntimeError(f"Could not fetch mask for node '{node_key}'.") from exc
            return mask.fetch() if fetch and hasattr(mask, "fetch") else mask

        raise RuntimeError(
            f"Region '{region.name}' does not expose a compatible regional mask method in this siibra version."
        )


if __name__ == "__main__":
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)

    if siibra is None:  # pragma: no cover - environment dependent
        print(
            "siibra is not installed in this environment, so the atlas queries cannot run here. "
            "The script is still ready to use once siibra is available."
        )
    else:
        model = StimulantUseDisorderModel()
        built = model.build()

        print("\n=== NODES (head) ===")
        print(built["nodes"].head(20).to_string(index=False))

        print("\n=== EDGES (head) ===")
        print(built["edges"].head(25).to_string(index=False))

        print("\n=== CIRCUIT CONNECTIVITY ===")
        circuit_df = built["circuit_connectivity"]
        if circuit_df.empty:
            print("No circuit connectivity matrix available in this environment.")
        else:
            print(circuit_df)

        for key in [
            "nucleus_accumbens_proxy",
            "amygdala",
            "pfc_control",
            "striatum_proxy",
        ]:
            print(f"\n=== REGION: {key} ===")
            receptor_df = built["receptors"].get(key, pd.DataFrame())
            gene_df = built["genes"].get(key, pd.DataFrame())
            conn_df = built["connectivity_profiles"].get(key, pd.DataFrame())
            print("Receptors:")
            print(receptor_df.head(10) if not receptor_df.empty else "No receptor fingerprint available.")
            print("Genes:")
            print(gene_df.head(10) if not gene_df.empty else "No gene-expression table available.")
            print("Connectivity:")
            print(conn_df.head(10) if not conn_df.empty else "No connectivity profile available.")

        sim = model.simulate(
            acute_stimulant_load=0.9,
            chronic_stimulant_exposure=0.85,
            medication_cue_exposure=0.8,
            genetic_vulnerability=0.65,
            environmental_risk_load=0.55,
            adolescent_neurodevelopmental_vulnerability=0.7,
            recovery_support=0.2,
        )
        print("\n=== SIMULATION ===")
        for name, series in sim.items():
            print(f"\n{name.upper()}")
            print(series.sort_values(ascending=False).to_string())

        # Example coordinate assignment:
        # print(model.assign_mni_point((10, 12, -8)).head())
