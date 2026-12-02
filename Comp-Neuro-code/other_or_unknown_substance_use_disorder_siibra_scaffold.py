# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Other (or Unknown) Substance Use Disorder siibra scaffold.

This script translates a chapter-level summary of other / unknown substance use
disorder into a transparent, atlas-grounded research scaffold. It is designed
to be readable, portable across evolving siibra APIs, and tolerant of missing
multimodal data.

Important notes
---------------
- This is a research scaffold, not a diagnostic or treatment tool.
- The simulator is a faithful mechanistic interpretation of the supplied
  chapter, not a validated disease model.
- The chapter describes broad addiction systems spanning reward, stress, and
  executive-control circuitry. Therefore, several nodes are modeled
  conservatively as proxies rather than over-precise parcels.
- The extended amygdala is represented with an amygdala-anchored proxy because
  the chapter names the larger stress system rather than a single Julich parcel.
- Diffuse atrophy and white-matter abnormalities are modeled mainly as latent
  neurotoxic burden rather than as a precise atlas parcel, because the chapter
  emphasizes distributed injury.
- The gene panel is intentionally heuristic: it reflects dopamine, GABA,
  glutamate, norepinephrine, cholinergic, cannabinoid, opioid, stress, and
  plasticity mechanisms discussed or strongly implied by the chapter, not
  validated disorder-specific biomarkers.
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
    "DRD1",
    "DRD2",
    "SLC6A3",
    "GABRA1",
    "GABRB2",
    "GAD1",
    "GRIN1",
    "GRIN2B",
    "SLC1A2",
    "SLC6A2",
    "ADRA2A",
    "CHRM1",
    "CHRM2",
    "CNR1",
    "FAAH",
    "OPRM1",
    "OPRK1",
    "CREB1",
    "BDNF",
    "FOSB",
    "NR3C1",
    "CRHR1",
    "FKBP5",
    "MBP",
]


class OtherOrUnknownSubstanceUseDisorderModel:
    """
    Atlas-grounded scaffold for other / unknown substance use disorder.

    Chapter logic encoded here emphasizes:
    - a shared addiction architecture built from reward, stress, and executive
      dysfunction;
    - GABA/glutamate destabilization and withdrawal hyperexcitability;
    - catecholaminergic arousal and anticholinergic dysregulation in selected
      substance classes;
    - endocannabinoid and endogenous-opioid modulation of reward and stress;
    - cAMP/CREB-linked neuroadaptation and synaptic plasticity;
    - prefrontal hypofrontality, basal-ganglia habit bias, insula-mediated
      craving, and extended-amygdala negative affect;
    - chronic neurotoxic exposure leading to diffuse atrophy and white-matter
      abnormalities in severe phenotypes.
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
                "siibra is required to instantiate "
                "OtherOrUnknownSubstanceUseDisorderModel. "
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
            "pfc_control": [
                "Area 46 left",
                "Area 9/46d left",
                "Area 9/46v left",
                "prefrontal cortex",
                "frontal pole",
                "frontal",
            ],
            "insula": [
                "insula left",
                "insula",
                "posterior insula",
                "anterior insula",
            ],
            "basal_ganglia_proxy": [
                "Nucleus accumbens left",
                "Putamen left",
                "Caudate nucleus left",
                "striatum",
                "basal ganglia",
            ],
            "extended_amygdala_proxy": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala",
            ],
        }

        self.region_notes: Dict[str, str] = {
            "pfc_control": (
                "Proxy for the chapter's prefrontal executive-control system and "
                "hypofrontality in chronic use."
            ),
            "insula": (
                "Named in the chapter as a key mediator of conscious craving and "
                "preoccupation / anticipation."
            ),
            "basal_ganglia_proxy": (
                "Proxy for the broad reward / habit circuitry the chapter places "
                "in the basal ganglia."
            ),
            "extended_amygdala_proxy": (
                "Amygdala-anchored proxy for the chapter's broader extended "
                "amygdala stress and negative-affect system."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "repeated_substance_exposure": (
                "Cumulative repeated exposure driving tolerance, dependence, and "
                "neuroadaptation across substance classes."
            ),
            "reward_reinforcement_potency": (
                "How strongly the substance engages reinforcing reward processes."
            ),
            "abstinence_pressure": (
                "Current withdrawal / abstinence load contributing to negative "
                "affect and relapse risk."
            ),
            "gabaergic_sedative_burden": (
                "Sedative-hypnotic or GHB-like burden that shifts inhibitory tone "
                "and can rebound into hyperexcitability."
            ),
            "dissociative_nmda_burden": (
                "Ketamine/PCP-like NMDA antagonism contributing to glutamatergic "
                "maladaptation and dissociative reinforcement."
            ),
            "stimulant_noradrenergic_burden": (
                "Cocaine/amphetamine/synthetic-cathinone-like catecholaminergic "
                "arousal burden."
            ),
            "anticholinergic_burden": (
                "Muscarinic blockade burden relevant to trihexyphenidyl-like "
                "misuse and withdrawal instability."
            ),
            "genetic_vulnerability": (
                "Heritable liability affecting reward sensitivity, stress "
                "reactivity, and loss-of-control risk."
            ),
            "stress_load": (
                "Stress burden that amplifies negative reinforcement and relapse "
                "pressure."
            ),
            "chronic_toxicity_burden": (
                "Diffuse neurotoxic burden from severe chronic exposure, atrophy, "
                "and white-matter injury."
            ),
            "recovery_support": (
                "Protective treatment, structure, and recovery support reducing "
                "relapse and ongoing exposure."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "reward_circuit_dysregulation": (
                "Shared dysregulation of reinforcing reward circuitry across "
                "substances."
            ),
            "gaba_glutamate_imbalance": (
                "Instability between inhibitory and excitatory signaling that "
                "supports intoxication shifts and withdrawal rebound."
            ),
            "catecholamine_arousal": (
                "Norepinephrine-linked vigilance and autonomic activation."
            ),
            "anticholinergic_instability": (
                "Muscarinic disruption and receptor hypersensitivity relevant to "
                "motor and mood withdrawal effects."
            ),
            "endocannabinoid_opioid_modulation": (
                "Common cannabinoid/opioid gating of dopamine, reward, pain, and "
                "stress responses."
            ),
            "camp_creb_neuroadaptation": (
                "cAMP/CREB-linked molecular adaptation supporting tolerance and "
                "physical dependence."
            ),
            "withdrawal_hyperexcitability": (
                "Post-exposure CNS rebound with anxiety, insomnia, and seizure "
                "vulnerability."
            ),
            "reward_deficit_stress_surfeit": (
                "Negative-reinforcement state marked by dysphoria, stress, and "
                "aversive abstinence."
            ),
            "frontostriatal_control_failure": (
                "Impaired top-down control from prefrontal systems over reward "
                "and stress circuitry."
            ),
            "cue_craving_relapse_circuit": (
                "Learned craving / relapse pressure built from salience, plasticity, "
                "insula awareness, and negative affect."
            ),
            "white_matter_neurotoxicity": (
                "Diffuse atrophy and white-matter burden producing cognitive and "
                "executive slowing in severe chronic exposure."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "tolerance_dependence": (
                "Escalating adaptation and dependence with repeated exposure."
            ),
            "withdrawal_hyperexcitability_symptoms": (
                "Withdrawal anxiety, insomnia, and seizure-prone hyperexcitability."
            ),
            "craving": "Conscious urge to use the substance.",
            "loss_of_control": (
                "Impaired decision-making and inability to limit intake."
            ),
            "compulsive_use": (
                "Habit-like medication seeking and continued use despite adverse outcomes."
            ),
            "negative_affect_abstinence": (
                "Aversive emotional state during abstinence or withdrawal."
            ),
            "relapse_vulnerability": (
                "Heightened probability of returning to use under cue or stress load."
            ),
            "sympathomimetic_overarousal": (
                "Catecholamine-linked autonomic activation such as tachycardia and "
                "hypertension."
            ),
            "motor_mood_withdrawal_instability": (
                "Motor and mood disruption associated with anticholinergic rebound."
            ),
            "cognitive_impairment": (
                "Processing, attentional, and executive inefficiency from chronic "
                "neurotoxicity."
            ),
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "repeated_substance_exposure",
                "target": "reward_circuit_dysregulation",
                "relation": "repeated use progressively dysregulates common addiction circuitry",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "reward_reinforcement_potency",
                "target": "reward_circuit_dysregulation",
                "relation": "stronger reinforcing effects deepen reward-system capture",
                "other_unknown_sud_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "gabaergic_sedative_burden",
                "target": "gaba_glutamate_imbalance",
                "relation": "alters inhibitory tone and provokes compensatory excitatory shifts",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "dissociative_nmda_burden",
                "target": "gaba_glutamate_imbalance",
                "relation": "adds NMDA-antagonist-driven glutamatergic dysregulation",
                "other_unknown_sud_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "stimulant_noradrenergic_burden",
                "target": "catecholamine_arousal",
                "relation": "raises norepinephrine-linked arousal and vigilance",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "anticholinergic_burden",
                "target": "anticholinergic_instability",
                "relation": "blocks muscarinic signaling and primes rebound instability",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "reward_reinforcement_potency",
                "target": "endocannabinoid_opioid_modulation",
                "relation": "engages endogenous cannabinoid and opioid reward gating",
                "other_unknown_sud_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "repeated_substance_exposure",
                "target": "camp_creb_neuroadaptation",
                "relation": "drives cAMP/CREB-mediated adaptation, tolerance, and dependence",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "abstinence_pressure",
                "target": "withdrawal_hyperexcitability",
                "relation": "unmasks compensatory hyperexcitable rebound during cessation",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "gaba_glutamate_imbalance",
                "target": "withdrawal_hyperexcitability",
                "relation": "feeds anxiety, insomnia, and seizure vulnerability after cessation",
                "other_unknown_sud_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "abstinence_pressure",
                "target": "reward_deficit_stress_surfeit",
                "relation": "creates the negative emotional state of abstinence",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "stress_load",
                "target": "reward_deficit_stress_surfeit",
                "relation": "amplifies stress-driven negative reinforcement",
                "other_unknown_sud_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "genetic_vulnerability",
                "target": "reward_circuit_dysregulation",
                "relation": "biases reward sensitivity and susceptibility to dependence",
                "other_unknown_sud_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "genetic_vulnerability",
                "target": "frontostriatal_control_failure",
                "relation": "raises vulnerability to impaired inhibitory control",
                "other_unknown_sud_change": "increased",
                "weight": 0.15,
            },
            {
                "source": "stress_load",
                "target": "frontostriatal_control_failure",
                "relation": "weakens executive control under stress",
                "other_unknown_sud_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "chronic_toxicity_burden",
                "target": "white_matter_neurotoxicity",
                "relation": "drives diffuse atrophy and white-matter abnormalities",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "white_matter_neurotoxicity",
                "target": "frontostriatal_control_failure",
                "relation": "disrupts cognitive-control circuitry and processing efficiency",
                "other_unknown_sud_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "reward_circuit_dysregulation",
                "target": "camp_creb_neuroadaptation",
                "relation": "repeated reward-system capture consolidates molecular adaptation",
                "other_unknown_sud_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "endocannabinoid_opioid_modulation",
                "target": "reward_circuit_dysregulation",
                "relation": "modulates dopamine-linked reward signaling across substances",
                "other_unknown_sud_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "camp_creb_neuroadaptation",
                "target": "reward_deficit_stress_surfeit",
                "relation": "supports dysphoric and dependent states during withdrawal",
                "other_unknown_sud_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "reward_circuit_dysregulation",
                "target": "cue_craving_relapse_circuit",
                "relation": "strengthens incentive salience and cue-driven seeking",
                "other_unknown_sud_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "reward_deficit_stress_surfeit",
                "target": "cue_craving_relapse_circuit",
                "relation": "makes craving and relapse more likely under negative affect",
                "other_unknown_sud_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "frontostriatal_control_failure",
                "target": "cue_craving_relapse_circuit",
                "relation": "reduces the ability to resist urges and medication cues",
                "other_unknown_sud_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "dissociative_nmda_burden",
                "target": "cue_craving_relapse_circuit",
                "relation": "adds maladaptive glutamatergic plasticity relevant to compulsive seeking",
                "other_unknown_sud_change": "increased",
                "weight": 0.15,
            },
            {
                "source": "camp_creb_neuroadaptation",
                "target": "tolerance_dependence",
                "relation": "supports tolerance and physical dependence",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "withdrawal_hyperexcitability",
                "target": "withdrawal_hyperexcitability_symptoms",
                "relation": "produces anxiety, insomnia, and seizure-prone withdrawal",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "cue_craving_relapse_circuit",
                "target": "craving",
                "relation": "drives conscious wanting and preoccupation",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "frontostriatal_control_failure",
                "target": "loss_of_control",
                "relation": "impairs decision-making and inhibitory control",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "reward_circuit_dysregulation",
                "target": "compulsive_use",
                "relation": "biases behavior toward continued medication seeking",
                "other_unknown_sud_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "reward_deficit_stress_surfeit",
                "target": "negative_affect_abstinence",
                "relation": "produces dysphoria and stress during withdrawal",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "cue_craving_relapse_circuit",
                "target": "relapse_vulnerability",
                "relation": "links cue salience to recurrent return to use",
                "other_unknown_sud_change": "increased",
                "weight": 0.35,
            },
            {
                "source": "catecholamine_arousal",
                "target": "sympathomimetic_overarousal",
                "relation": "produces stimulant-like autonomic and vigilance symptoms",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "anticholinergic_instability",
                "target": "motor_mood_withdrawal_instability",
                "relation": "can yield severe motor and mood symptoms on withdrawal",
                "other_unknown_sud_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "white_matter_neurotoxicity",
                "target": "cognitive_impairment",
                "relation": "slows information processing and weakens executive function",
                "other_unknown_sud_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "recovery_support",
                "target": "frontostriatal_control_failure",
                "relation": "supports sustained top-down control and recovery structure",
                "other_unknown_sud_change": "decreased",
                "weight": -0.20,
            },
            {
                "source": "recovery_support",
                "target": "reward_deficit_stress_surfeit",
                "relation": "reduces stress-driven abstinence burden",
                "other_unknown_sud_change": "decreased",
                "weight": -0.15,
            },
            {
                "source": "recovery_support",
                "target": "cue_craving_relapse_circuit",
                "relation": "reduces cue exposure and relapse pressure",
                "other_unknown_sud_change": "decreased",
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
        generic_penalty = 1 if name in {
            "amygdala",
            "insula",
            "prefrontal cortex",
            "striatum",
            "basal ganglia",
            "putamen",
            "caudate nucleus",
        } else 0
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
        centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        volume_mm3 = self._float_or_none(getattr(main, "volume", float("nan")))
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
            .replace(" proxy", "")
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
        repeated_substance_exposure: float = 0.8,
        reward_reinforcement_potency: float = 0.7,
        abstinence_pressure: float = 0.5,
        gabaergic_sedative_burden: float = 0.4,
        dissociative_nmda_burden: float = 0.3,
        stimulant_noradrenergic_burden: float = 0.3,
        anticholinergic_burden: float = 0.2,
        genetic_vulnerability: float = 0.4,
        stress_load: float = 0.5,
        chronic_toxicity_burden: float = 0.3,
        recovery_support: float = 0.3,
    ) -> Dict[str, pd.Series]:
        """
        Run a one-pass normalized simulation.

        The calculation order is intentionally acyclic and transparent:
        inputs -> latent biology -> regional state -> symptoms -> phenotype summaries
        """

        inputs = pd.Series(
            {
                "repeated_substance_exposure": self._clip01(repeated_substance_exposure),
                "reward_reinforcement_potency": self._clip01(reward_reinforcement_potency),
                "abstinence_pressure": self._clip01(abstinence_pressure),
                "gabaergic_sedative_burden": self._clip01(gabaergic_sedative_burden),
                "dissociative_nmda_burden": self._clip01(dissociative_nmda_burden),
                "stimulant_noradrenergic_burden": self._clip01(stimulant_noradrenergic_burden),
                "anticholinergic_burden": self._clip01(anticholinergic_burden),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "stress_load": self._clip01(stress_load),
                "chronic_toxicity_burden": self._clip01(chronic_toxicity_burden),
                "recovery_support": self._clip01(recovery_support),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["reward_circuit_dysregulation"] = self._clip01(
            0.35 * inputs["repeated_substance_exposure"]
            + 0.30 * inputs["reward_reinforcement_potency"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["stress_load"]
            + 0.10 * inputs["stimulant_noradrenergic_burden"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["gaba_glutamate_imbalance"] = self._clip01(
            0.35 * inputs["gabaergic_sedative_burden"]
            + 0.25 * inputs["dissociative_nmda_burden"]
            + 0.15 * inputs["repeated_substance_exposure"]
            + 0.05 * inputs["abstinence_pressure"]
        )
        latents["catecholamine_arousal"] = self._clip01(
            0.45 * inputs["stimulant_noradrenergic_burden"]
            + 0.15 * inputs["stress_load"]
            + 0.10 * inputs["reward_reinforcement_potency"]
        )
        latents["anticholinergic_instability"] = self._clip01(
            0.45 * inputs["anticholinergic_burden"]
            + 0.15 * inputs["repeated_substance_exposure"]
            + 0.10 * inputs["abstinence_pressure"]
        )
        latents["endocannabinoid_opioid_modulation"] = self._clip01(
            0.25 * inputs["reward_reinforcement_potency"]
            + 0.20 * inputs["repeated_substance_exposure"]
            + 0.15 * latents["reward_circuit_dysregulation"]
            + 0.10 * inputs["stress_load"]
        )
        latents["camp_creb_neuroadaptation"] = self._clip01(
            0.35 * inputs["repeated_substance_exposure"]
            + 0.20 * latents["reward_circuit_dysregulation"]
            + 0.15 * inputs["abstinence_pressure"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["withdrawal_hyperexcitability"] = self._clip01(
            0.30 * inputs["abstinence_pressure"]
            + 0.30 * latents["gaba_glutamate_imbalance"]
            + 0.20 * latents["camp_creb_neuroadaptation"]
            + 0.05 * inputs["stress_load"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["reward_deficit_stress_surfeit"] = self._clip01(
            0.30 * inputs["abstinence_pressure"]
            + 0.20 * inputs["stress_load"]
            + 0.20 * latents["camp_creb_neuroadaptation"]
            + 0.10 * latents["endocannabinoid_opioid_modulation"]
            + 0.10 * latents["catecholamine_arousal"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["white_matter_neurotoxicity"] = self._clip01(
            0.45 * inputs["chronic_toxicity_burden"]
            + 0.20 * inputs["repeated_substance_exposure"]
            + 0.10 * latents["reward_circuit_dysregulation"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["frontostriatal_control_failure"] = self._clip01(
            0.25 * inputs["repeated_substance_exposure"]
            + 0.20 * inputs["stress_load"]
            + 0.20 * latents["white_matter_neurotoxicity"]
            + 0.15 * latents["reward_circuit_dysregulation"]
            + 0.10 * inputs["genetic_vulnerability"]
            - 0.20 * inputs["recovery_support"]
        )
        latents["cue_craving_relapse_circuit"] = self._clip01(
            0.25 * latents["reward_circuit_dysregulation"]
            + 0.20 * latents["reward_deficit_stress_surfeit"]
            + 0.20 * latents["frontostriatal_control_failure"]
            + 0.10 * inputs["dissociative_nmda_burden"]
            + 0.10 * inputs["abstinence_pressure"]
            - 0.10 * inputs["recovery_support"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["pfc_control"] = self._clip01(
            0.40 * latents["frontostriatal_control_failure"]
            + 0.20 * latents["white_matter_neurotoxicity"]
            + 0.10 * inputs["stress_load"]
            + 0.10 * inputs["repeated_substance_exposure"]
            - 0.15 * inputs["recovery_support"]
        )
        regional_state["insula"] = self._clip01(
            0.35 * latents["cue_craving_relapse_circuit"]
            + 0.20 * latents["reward_deficit_stress_surfeit"]
            + 0.15 * inputs["abstinence_pressure"]
            + 0.10 * inputs["stress_load"]
        )
        regional_state["basal_ganglia_proxy"] = self._clip01(
            0.35 * latents["reward_circuit_dysregulation"]
            + 0.20 * latents["camp_creb_neuroadaptation"]
            + 0.10 * inputs["reward_reinforcement_potency"]
            + 0.10 * inputs["repeated_substance_exposure"]
        )
        regional_state["extended_amygdala_proxy"] = self._clip01(
            0.35 * latents["reward_deficit_stress_surfeit"]
            + 0.20 * inputs["stress_load"]
            + 0.15 * inputs["abstinence_pressure"]
            + 0.10 * latents["cue_craving_relapse_circuit"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["tolerance_dependence"] = self._clip01(
            0.35 * latents["camp_creb_neuroadaptation"]
            + 0.25 * latents["reward_circuit_dysregulation"]
            + 0.15 * inputs["repeated_substance_exposure"]
        )
        symptoms["withdrawal_hyperexcitability_symptoms"] = self._clip01(
            0.40 * latents["withdrawal_hyperexcitability"]
            + 0.20 * latents["gaba_glutamate_imbalance"]
            + 0.10 * inputs["abstinence_pressure"]
        )
        symptoms["craving"] = self._clip01(
            0.30 * latents["cue_craving_relapse_circuit"]
            + 0.20 * regional_state["insula"]
            + 0.15 * regional_state["basal_ganglia_proxy"]
            + 0.10 * regional_state["extended_amygdala_proxy"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["loss_of_control"] = self._clip01(
            0.35 * latents["frontostriatal_control_failure"]
            + 0.20 * regional_state["pfc_control"]
            + 0.15 * symptoms["craving"]
            + 0.10 * regional_state["basal_ganglia_proxy"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["compulsive_use"] = self._clip01(
            0.25 * regional_state["basal_ganglia_proxy"]
            + 0.25 * symptoms["loss_of_control"]
            + 0.20 * latents["reward_circuit_dysregulation"]
            + 0.10 * symptoms["craving"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["negative_affect_abstinence"] = self._clip01(
            0.30 * latents["reward_deficit_stress_surfeit"]
            + 0.20 * regional_state["extended_amygdala_proxy"]
            + 0.15 * inputs["abstinence_pressure"]
            + 0.10 * inputs["stress_load"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["relapse_vulnerability"] = self._clip01(
            0.30 * symptoms["craving"]
            + 0.20 * symptoms["loss_of_control"]
            + 0.20 * symptoms["negative_affect_abstinence"]
            + 0.10 * latents["cue_craving_relapse_circuit"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["sympathomimetic_overarousal"] = self._clip01(
            0.40 * latents["catecholamine_arousal"]
            + 0.20 * inputs["stimulant_noradrenergic_burden"]
            + 0.10 * inputs["stress_load"]
        )
        symptoms["motor_mood_withdrawal_instability"] = self._clip01(
            0.35 * latents["anticholinergic_instability"]
            + 0.15 * inputs["abstinence_pressure"]
            + 0.10 * inputs["anticholinergic_burden"]
        )
        symptoms["cognitive_impairment"] = self._clip01(
            0.35 * latents["white_matter_neurotoxicity"]
            + 0.20 * regional_state["pfc_control"]
            + 0.10 * latents["frontostriatal_control_failure"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["sedative_withdrawal_profile"] = self._clip01(
            0.30 * symptoms["withdrawal_hyperexcitability_symptoms"]
            + 0.25 * symptoms["negative_affect_abstinence"]
            + 0.20 * symptoms["tolerance_dependence"]
            + 0.10 * inputs["gabaergic_sedative_burden"]
        )
        phenotypes["dissociative_compulsive_seeking_profile"] = self._clip01(
            0.25 * symptoms["craving"]
            + 0.20 * symptoms["compulsive_use"]
            + 0.15 * symptoms["loss_of_control"]
            + 0.10 * inputs["dissociative_nmda_burden"]
            + 0.10 * latents["cue_craving_relapse_circuit"]
        )
        phenotypes["stimulant_stress_craving_profile"] = self._clip01(
            0.30 * symptoms["sympathomimetic_overarousal"]
            + 0.20 * symptoms["craving"]
            + 0.20 * symptoms["negative_affect_abstinence"]
            + 0.10 * latents["catecholamine_arousal"]
        )
        phenotypes["chronic_neurotoxic_use_profile"] = self._clip01(
            0.30 * symptoms["cognitive_impairment"]
            + 0.20 * latents["white_matter_neurotoxicity"]
            + 0.20 * regional_state["pfc_control"]
            + 0.10 * inputs["chronic_toxicity_burden"]
        )
        phenotypes["overall_addiction_severity"] = self._clip01(
            0.20 * symptoms["compulsive_use"]
            + 0.20 * symptoms["relapse_vulnerability"]
            + 0.15 * symptoms["negative_affect_abstinence"]
            + 0.15 * symptoms["craving"]
            + 0.10 * symptoms["tolerance_dependence"]
            + 0.10 * symptoms["loss_of_control"]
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
        model = OtherOrUnknownSubstanceUseDisorderModel()
        bundle = model.build(connectivity_rows=10)

        print("\n=== Nodes ===")
        print(
            bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]]
            .fillna("")
            .to_string(index=False)
        )

        print("\n=== Edges (first 14) ===")
        print(bundle["edges"].head(14).to_string(index=False))

        print("\n=== Region suggestions for 'insula' ===")
        print(model.suggest_regions("insula").head(10).to_string(index=False))

        print("\n=== Example receptor / gene / connectivity tables ===")
        for region_key in (
            "pfc_control",
            "insula",
            "basal_ganglia_proxy",
            "extended_amygdala_proxy",
        ):
            if region_key in bundle["regions"]:
                print(f"\n[{region_key}] receptor rows: {len(bundle['receptors'][region_key])}")
                print(f"[{region_key}] gene rows: {len(bundle['genes'][region_key])}")
                print(f"[{region_key}] connectivity rows: {len(bundle['connectivity_profiles'][region_key])}")

        print("\n=== Example simulation ===")
        sim = model.simulate(
            repeated_substance_exposure=0.82,
            reward_reinforcement_potency=0.74,
            abstinence_pressure=0.58,
            gabaergic_sedative_burden=0.42,
            dissociative_nmda_burden=0.28,
            stimulant_noradrenergic_burden=0.33,
            anticholinergic_burden=0.16,
            genetic_vulnerability=0.46,
            stress_load=0.57,
            chronic_toxicity_burden=0.32,
            recovery_support=0.30,
        )
        for name, series in sim.items():
            print(f"\n-- {name} --")
            print(series.sort_values(ascending=False).to_string())

        # Example coordinate assignment:
        # print(model.assign_mni_point((-34, 20, 6)).head())
