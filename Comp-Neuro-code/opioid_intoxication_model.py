# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Opioid Intoxication atlas-grounded siibra scaffold.

This script translates a chapter-level biological discussion of opioid
intoxication into a transparent, research-oriented mechanistic graph. The
chapter frames intoxication as one point on a continuum extending from acute
rewarded exposure to chronic neuroadaptation, cue-driven reinforcement, and
severe overdose-related neurological injury.

The scaffold centers on the chapter's main biological themes:
- mu-opioid receptor effects on inhibitory GABA interneurons and downstream
  mesolimbic dopamine release,
- NMDA/glutamatergic plasticity driving tolerance and opioid-induced
  hyperalgesia,
- heritable variation in opioid receptors, reward systems, and metabolic
  enzymes affecting toxicity and abuse liability,
- hippocampal and amygdala contributions to cue memory and emotional valence,
- frontal, cingulate, insular, and white-matter burden affecting executive
  control and decision making,
- globus pallidus and hippocampal vulnerability in severe overdose/hypoxic
  injury.

Important:
- This is a research scaffold, not a diagnostic, treatment, or dosing tool.
- The simulator is a transparent heuristic model, not a validated disease
  model.
- Higher simulated values indicate greater intoxication burden, neuroadaptation,
  toxicity, or symptom pressure unless explicitly noted otherwise.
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


DEFAULT_OPIOID_INTOXICATION_GENE_PANEL = [
    "OPRM1",   # mu-opioid receptor; chapter-highlighted risk locus
    "OPRK1",   # kappa-opioid receptor; opioid-system balance
    "OPRD1",   # delta-opioid receptor
    "OPRL1",   # nociceptin/orphanin receptor; opioid-system modulation
    "PENK",    # proenkephalin
    "PDYN",    # prodynorphin
    "SLC6A3",  # dopamine transporter
    "DRD2",    # dopamine D2 receptor
    "COMT",    # catecholamine metabolism / impulsivity-executive control
    "GRIN1",   # NMDA receptor subunit
    "GRIN2B",  # NMDA receptor subunit / plasticity context
    "GABRA2",  # inhibitory signaling context
    "BDNF",    # neuroplasticity
    "CYP2D6",  # opioid metabolism
    "CYP3A4",  # opioid metabolism
    "ABCB1",   # blood-brain barrier / pharmacokinetic variability
]


class OpioidIntoxicationModel:
    """
    Atlas-grounded research scaffold for Opioid Intoxication.

    The motivating chapter emphasizes acute mu-opioid receptor-mediated reward
    and sedation, chronic NMDA-linked neuroadaptation, limbic cue learning, and
    structural burden affecting frontal, cingulate, insular, hippocampal,
    pallidal, and white-matter systems. Because the chapter is partly
    systems-level rather than parcel-specific, this scaffold deliberately mixes
    atlas-backed regions with explicit proxy nodes.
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

        # Conservative atlas anchors reflecting the chapter's named circuitry.
        # VTA, ventral striatum, pallidum, and white matter are explicit proxies
        # because exact Julich labels can vary across siibra environments.
        self.region_candidates: Dict[str, List[str]] = {
            "vta_proxy": [
                "ventral tegmental area left",
                "VTA left",
                "substantia nigra left",
                "substantia nigra pars compacta left",
                "midbrain",
            ],
            "ventral_striatum_proxy": [
                "nucleus accumbens left",
                "accumbens left",
                "caudate left",
                "putamen left",
                "striatum",
                "basal ganglia",
            ],
            "pfc_control": [
                "Area 46 left",
                "Area 9/46d left",
                "Area 9 left",
                "Area 45 left",
                "prefrontal cortex",
                "frontal cortex",
            ],
            "acc": [
                "Area p32 (pACC) left",
                "Area a24pr left",
                "Area s24 left",
                "anterior cingulate cortex",
                "anterior cingulate",
            ],
            "insula": [
                "Area Id1 left",
                "Area Ig2 left",
                "insula left",
                "insula",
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
                "hippocampus left",
                "hippocampus",
            ],
            "globus_pallidus_proxy": [
                "pallidum left",
                "globus pallidus left",
                "globus pallidus",
                "basal ganglia",
            ],
            "cerebral_white_matter_proxy": [
                "white matter",
                "internal capsule left",
                "corona radiata left",
                "corpus callosum",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "vta_proxy": (
                "Proxy for the ventral tegmental area / midbrain dopaminergic origin of the chapter's reward circuit."
            ),
            "ventral_striatum_proxy": (
                "Proxy for nucleus accumbens / ventral-striatal circuitry mediating incentive salience and reinforcement."
            ),
            "pfc_control": (
                "Prefrontal control node representing frontal executive regulation and decision control."
            ),
            "acc": (
                "Anterior cingulate node representing conflict monitoring, control allocation, and addiction-linked frontal burden."
            ),
            "insula": (
                "Insula node representing interoceptive awareness and the self-awareness burden highlighted by structural imaging."
            ),
            "amygdala": (
                "Amygdala node representing emotional valence tagging of opioid experiences and cue-triggered motivational bias."
            ),
            "hippocampus": (
                "Hippocampal node representing contextual medication memory and the chapter's amnestic vulnerability signal."
            ),
            "globus_pallidus_proxy": (
                "Proxy for globus pallidus vulnerability in severe overdose-related hypoxic or ischemic injury."
            ),
            "cerebral_white_matter_proxy": (
                "Proxy for white-matter integrity and connectivity burden linked to chronic opioid exposure."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "acute_opioid_receptor_load": (
                "Immediate opioid exposure intensity driving acute receptor occupancy, intoxication, euphoria, and sedation."
            ),
            "chronic_opioid_adaptation_load": (
                "Cumulative opioid exposure and neuroadaptation burden that strengthens tolerance, control failure, and structural change."
            ),
            "genetic_opioid_response_liability": (
                "Inherited liability affecting opioid receptor signaling, reward response, impulsivity traits, and dependence vulnerability."
            ),
            "metabolic_clearance_vulnerability": (
                "Pharmacokinetic vulnerability from metabolism or transport differences that can increase exposure and toxicity."
            ),
            "pain_nociceptive_drive": (
                "Ongoing noxious stimulation or pain burden that can amplify NMDA-linked sensitization and hyperalgesia."
            ),
            "cue_associative_load": (
                "Medication-cue and context learning burden that can later precipitate craving and relapse-like motivational pull."
            ),
            "overdose_hypoxia_burden": (
                "Severe intoxication or overdose burden predisposing to hypoxic or ischemic neurological injury."
            ),
            "executive_recovery_support": (
                "Protective top-down regulation, treatment engagement, structure, and recovery supports that buffer control failure."
            ),
            "medical_safety_support": (
                "Protective medical monitoring and safety support that reduce severe sedative or hypoxic intoxication burden."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "mu_receptor_gaba_disinhibition": (
                "Mu-opioid receptor effects on inhibitory GABA neurons that disinhibit dopamine signaling in the reward circuit."
            ),
            "mesolimbic_dopamine_surge": (
                "Dopamine burst in the mesocorticolimbic pathway driving rush, euphoria, and reinforcement."
            ),
            "nmda_glutamatergic_upregulation": (
                "Glutamatergic/NMDA plasticity burden supporting tolerance and sensitization."
            ),
            "opioid_tolerance_pressure": (
                "Escalation pressure created when chronic exposure reduces effect at prior doses."
            ),
            "opioid_induced_hyperalgesia_sensitization": (
                "Paradoxical pain amplification emerging from chronic opioid-linked sensitization mechanisms."
            ),
            "limbic_cue_memory_encoding": (
                "Hippocampal-amygdala encoding of cue, context, and emotional valence associated with opioid experiences."
            ),
            "sedative_respiratory_burden": (
                "Acute intoxicating burden affecting arousal, cognition, and respiratory safety."
            ),
            "hypoxic_ischemic_injury_burden": (
                "Neural injury burden associated with severe overdose and oxygen deprivation."
            ),
            "white_matter_disconnection": (
                "Reduced white-matter integrity and network connectivity burden associated with chronic exposure or injury."
            ),
            "frontoinsular_control_failure": (
                "Failure of frontal, cingulate, and insular regulation supporting impaired judgment and compulsive use transition."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "euphoria_reinforcement": (
                "Rush-like euphoric reinforcement that strengthens repeated opioid use."
            ),
            "sedation_cognitive_impairment": (
                "Sedation, slowed cognition, and acute intoxication-related neurocognitive dulling."
            ),
            "impaired_decision_making": (
                "Reduced executive control and poor decision making characteristic of addiction-related frontal burden."
            ),
            "cue_triggered_craving_vulnerability": (
                "Conditioned cue-reactivity and craving pressure arising from contextual medication memory."
            ),
            "tolerance_escalation_pressure": (
                "Pressure toward dose escalation as tolerance develops."
            ),
            "hyperalgesia_pain_amplification": (
                "Paradoxical increase in pain sensitivity linked to opioid-induced hyperalgesia."
            ),
            "memory_impairment_amnesia": (
                "Memory disruption, including anterograde amnestic risk in severe opioid-related states."
            ),
            "respiratory_depression_risk": (
                "Risk of clinically dangerous respiratory suppression during intoxication."
            ),
            "overdose_neurologic_risk": (
                "Risk of severe neurological injury during overdose, especially under hypoxic conditions."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_opioid_receptor_load",
                "target": "mu_receptor_gaba_disinhibition",
                "relation": "increases acute opioid receptor occupancy and disinhibition of reward-circuit dopamine neurons",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "acute_opioid_receptor_load",
                "target": "sedative_respiratory_burden",
                "relation": "increases acute sedative and respiratory suppression burden",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "acute_opioid_receptor_load",
                "target": "nmda_glutamatergic_upregulation",
                "relation": "contributes to glutamatergic counter-adaptation at larger or repeated doses",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "chronic_opioid_adaptation_load",
                "target": "nmda_glutamatergic_upregulation",
                "relation": "drives chronic glutamatergic plasticity underlying tolerance and sensitization",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "chronic_opioid_adaptation_load",
                "target": "opioid_tolerance_pressure",
                "relation": "increases neuroadaptive pressure toward higher required doses",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "chronic_opioid_adaptation_load",
                "target": "white_matter_disconnection",
                "relation": "increases long-term structural connectivity burden",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "genetic_opioid_response_liability",
                "target": "mu_receptor_gaba_disinhibition",
                "relation": "modifies opioid receptor signaling and subjective response",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "genetic_opioid_response_liability",
                "target": "mesolimbic_dopamine_surge",
                "relation": "biases the rewarding intensity of opioid exposure",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "genetic_opioid_response_liability",
                "target": "sedative_respiratory_burden",
                "relation": "can increase vulnerability to severe side effects including respiratory depression",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "metabolic_clearance_vulnerability",
                "target": "sedative_respiratory_burden",
                "relation": "raises effective exposure through slower clearance or altered bioavailability",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "metabolic_clearance_vulnerability",
                "target": "hypoxic_ischemic_injury_burden",
                "relation": "raises toxicity burden when exposure accumulates",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "pain_nociceptive_drive",
                "target": "nmda_glutamatergic_upregulation",
                "relation": "supports NMDA-linked sensitization during intense or persistent nociceptive stimulation",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "pain_nociceptive_drive",
                "target": "opioid_induced_hyperalgesia_sensitization",
                "relation": "amplifies paradoxical pain-sensitization burden",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "cue_associative_load",
                "target": "limbic_cue_memory_encoding",
                "relation": "strengthens hippocampal-amygdala memory traces linking opioids to context and affect",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "overdose_hypoxia_burden",
                "target": "hypoxic_ischemic_injury_burden",
                "relation": "raises the risk of pallidal, hippocampal, and diffuse injury under overdose conditions",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "executive_recovery_support",
                "target": "frontoinsular_control_failure",
                "relation": "buffers executive collapse and preserves top-down control",
                "opioid_intoxication_change": "decreased",
            },
            {
                "source": "medical_safety_support",
                "target": "sedative_respiratory_burden",
                "relation": "reduces severe sedative and respiratory toxicity burden",
                "opioid_intoxication_change": "decreased",
            },
            {
                "source": "medical_safety_support",
                "target": "hypoxic_ischemic_injury_burden",
                "relation": "reduces severe hypoxic and ischemic injury burden",
                "opioid_intoxication_change": "decreased",
            },
            {
                "source": "mu_receptor_gaba_disinhibition",
                "target": "mesolimbic_dopamine_surge",
                "relation": "disinhibits dopamine neurons and produces a reward-pathway dopamine surge",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "nmda_glutamatergic_upregulation",
                "target": "opioid_tolerance_pressure",
                "relation": "supports counter-adaptation and tolerance",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "nmda_glutamatergic_upregulation",
                "target": "opioid_induced_hyperalgesia_sensitization",
                "relation": "supports central sensitization and paradoxical hyperalgesia",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "sedative_respiratory_burden",
                "target": "hypoxic_ischemic_injury_burden",
                "relation": "can progress to oxygen deprivation and diffuse neural injury when severe",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_injury_burden",
                "target": "white_matter_disconnection",
                "relation": "can leave diffuse white-matter injury and disconnection burden",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "sedative_respiratory_burden",
                "target": "frontoinsular_control_failure",
                "relation": "impairs cognition and weakens executive regulation during intoxication",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "limbic_cue_memory_encoding",
                "target": "hippocampus",
                "relation": "loads contextual medication memory circuitry",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "limbic_cue_memory_encoding",
                "target": "amygdala",
                "relation": "loads affective salience circuitry linked to pleasure, dysphoria, and craving",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "mu_receptor_gaba_disinhibition",
                "target": "vta_proxy",
                "relation": "loads the midbrain reward-origin node through opioid disinhibition mechanisms",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_surge",
                "target": "ventral_striatum_proxy",
                "relation": "loads ventral-striatal reward circuitry with incentive salience and reinforcement",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "frontoinsular_control_failure",
                "target": "pfc_control",
                "relation": "loads prefrontal executive-control circuitry",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "frontoinsular_control_failure",
                "target": "acc",
                "relation": "loads anterior cingulate control and conflict-monitoring circuitry",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "frontoinsular_control_failure",
                "target": "insula",
                "relation": "loads insular self-awareness and interoceptive circuitry",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "white_matter_disconnection",
                "target": "cerebral_white_matter_proxy",
                "relation": "loads network disconnection burden into white-matter circuitry",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_injury_burden",
                "target": "globus_pallidus_proxy",
                "relation": "loads pallidal injury vulnerability in severe overdose states",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_injury_burden",
                "target": "hippocampus",
                "relation": "loads hippocampal injury vulnerability and amnestic risk",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_surge",
                "target": "euphoria_reinforcement",
                "relation": "drives rush-like euphoria and reinforcement",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "sedative_respiratory_burden",
                "target": "sedation_cognitive_impairment",
                "relation": "drives sedation and cognitive slowing",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "frontoinsular_control_failure",
                "target": "impaired_decision_making",
                "relation": "weakens judgment and executive control",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "limbic_cue_memory_encoding",
                "target": "cue_triggered_craving_vulnerability",
                "relation": "links medication cues to later craving pressure",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "opioid_tolerance_pressure",
                "target": "tolerance_escalation_pressure",
                "relation": "raises pressure toward dose escalation",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "opioid_induced_hyperalgesia_sensitization",
                "target": "hyperalgesia_pain_amplification",
                "relation": "drives paradoxical pain amplification",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "memory_impairment_amnesia",
                "relation": "links hippocampal burden to memory impairment and amnestic presentations",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "sedative_respiratory_burden",
                "target": "respiratory_depression_risk",
                "relation": "raises the risk of clinically significant respiratory suppression",
                "opioid_intoxication_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_injury_burden",
                "target": "overdose_neurologic_risk",
                "relation": "raises the risk of pallidal, hippocampal, and diffuse neurological injury",
                "opioid_intoxication_change": "increased",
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
            "amygdala",
            "hippocampus",
            "insula",
            "anterior cingulate cortex",
            "frontal cortex",
            "prefrontal cortex",
            "white matter",
            "basal ganglia",
            "striatum",
            "globus pallidus",
            "midbrain",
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

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()

        for feat in feats:
            try:
                df = feat.data.copy().reset_index()
            except Exception:
                continue
            if "index" in df.columns and "receptor" not in df.columns:
                df = df.rename(columns={"index": "receptor"})
            return df.reset_index(drop=True)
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

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next((f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort), feats[0])

        def _accept(candidate: Any) -> Optional[pd.DataFrame]:
            if isinstance(candidate, pd.DataFrame):
                df = self._normalize_connectivity_matrix(candidate)
                return df if not df.empty else None
            return None

        for candidate in (compound, getattr(compound, "data", None), getattr(compound, "matrix", None)):
            accepted = _accept(candidate)
            if accepted is not None:
                self._connectivity_matrix = accepted
                return self._connectivity_matrix

        try:
            element = compound[0]
            accepted = _accept(getattr(element, "data", None))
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
        region_name = region.name.lower()
        region_id = str(getattr(region, "identifier", "")).lower()

        def as_name(label: Any) -> str:
            return self._name_of(label).lower()

        for label in labels:
            if as_name(label) == region_name:
                return label

        if region_id:
            for label in labels:
                lname = as_name(label)
                if region_id == lname or region_id in lname:
                    return label

        fuzzy = [
            label
            for label in labels
            if region_name in as_name(label) or as_name(label) in region_name
        ]
        return fuzzy[0] if fuzzy else None

    def _normalize_connectivity_matrix(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize connectivity matrices to stable string labels and unique axes.

        siibra connectivity matrices commonly use region objects for row/column
        labels and can expose duplicated labels after averaging compound
        features. Converting axes to region names and collapsing duplicates keeps
        downstream profile extraction and pairwise lookups scalar.
        """
        if not isinstance(matrix, pd.DataFrame) or matrix.empty:
            return pd.DataFrame()

        df = matrix.copy()
        try:
            df.index = [self._name_of(label) for label in df.index]
        except Exception:
            df.index = [str(label) for label in df.index]
        try:
            df.columns = [self._name_of(label) for label in df.columns]
        except Exception:
            df.columns = [str(label) for label in df.columns]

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

    def _numeric_scalar(self, value: Any) -> Optional[float]:
        if value is None:
            return None

        if isinstance(value, pd.DataFrame):
            stacked = value.apply(pd.to_numeric, errors="coerce").stack(dropna=True)
            if stacked.empty:
                return None
            return float(stacked.mean())

        if isinstance(value, pd.Series):
            numeric = pd.to_numeric(value, errors="coerce").dropna()
            if numeric.empty:
                return None
            return float(numeric.mean())

        try:
            return float(value)
        except Exception:
            try:
                coerced = pd.to_numeric(value, errors="coerce")
                if pd.isna(coerced):
                    return None
                return float(coerced)
            except Exception:
                return None

    def _connectivity_selection_to_series(self, selection: Any, axis: str) -> pd.Series:
        if isinstance(selection, pd.DataFrame):
            numeric = selection.apply(pd.to_numeric, errors="coerce")
            series = numeric.mean(axis=0 if axis == "index" else 1)
        elif isinstance(selection, pd.Series):
            series = pd.to_numeric(selection, errors="coerce")
        else:
            try:
                series = pd.Series(selection)
                series = pd.to_numeric(series, errors="coerce")
            except Exception:
                return pd.Series(dtype=float)

        if not isinstance(series, pd.Series):
            try:
                series = pd.Series(series)
            except Exception:
                return pd.Series(dtype=float)

        return pd.to_numeric(series, errors="coerce").dropna()

    def _pairwise_connectivity_value(self, matrix: pd.DataFrame, row_label: Any, col_label: Any) -> Optional[float]:
        accessors = [
            lambda: matrix.loc[row_label, col_label],
            lambda: matrix.loc[col_label, row_label],
            lambda: matrix[col_label].loc[row_label],
            lambda: matrix[row_label].loc[col_label],
        ]
        for accessor in accessors:
            try:
                value = accessor()
            except Exception:
                continue
            scalar = self._numeric_scalar(value)
            if scalar is not None:
                return scalar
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
            selection = matrix.loc[label] if axis == "index" else matrix[label]
            series = self._connectivity_selection_to_series(selection, axis=axis)
            if series.empty:
                return pd.DataFrame()
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["value"])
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
            return pd.DataFrame(columns=["source_key", "source_region", "target_key", "target_region", "value"])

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
                value = self._pairwise_connectivity_value(matrix, row_label, col_label)
                if value is None:
                    continue
                rows.append(
                    {
                        "source_key": src,
                        "source_region": self.region_objects[src].name,
                        "target_key": dst,
                        "target_region": self.region_objects[dst].name,
                        "value": float(value),
                    }
                )

        if not rows:
            return pd.DataFrame(columns=["source_key", "source_region", "target_key", "target_region", "value"])
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_OPIOID_INTOXICATION_GENE_PANEL,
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
                if not key.endswith("_proxy"):
                    warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy" if key.endswith("_proxy") else "region",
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
        acute_opioid_receptor_load: float = 0.70,
        chronic_opioid_adaptation_load: float = 0.45,
        genetic_opioid_response_liability: float = 0.50,
        metabolic_clearance_vulnerability: float = 0.35,
        pain_nociceptive_drive: float = 0.40,
        cue_associative_load: float = 0.55,
        overdose_hypoxia_burden: float = 0.20,
        executive_recovery_support: float = 0.35,
        medical_safety_support: float = 0.45,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator for the scaffold.

        Inputs are clipped to 0..1. Protective variables subtract from
        dysregulation. The calculation is acyclic:
            inputs -> latent biology -> regional burden -> symptoms -> phenotypes
        """
        inputs = {
            "acute_opioid_receptor_load": self._clip01(acute_opioid_receptor_load),
            "chronic_opioid_adaptation_load": self._clip01(chronic_opioid_adaptation_load),
            "genetic_opioid_response_liability": self._clip01(genetic_opioid_response_liability),
            "metabolic_clearance_vulnerability": self._clip01(metabolic_clearance_vulnerability),
            "pain_nociceptive_drive": self._clip01(pain_nociceptive_drive),
            "cue_associative_load": self._clip01(cue_associative_load),
            "overdose_hypoxia_burden": self._clip01(overdose_hypoxia_burden),
            "executive_recovery_support": self._clip01(executive_recovery_support),
            "medical_safety_support": self._clip01(medical_safety_support),
        }

        latents = {
            "mu_receptor_gaba_disinhibition": self._clip01(
                0.48 * inputs["acute_opioid_receptor_load"]
                + 0.18 * inputs["genetic_opioid_response_liability"]
                + 0.12 * inputs["metabolic_clearance_vulnerability"]
                - 0.10 * inputs["medical_safety_support"]
            ),
            "nmda_glutamatergic_upregulation": self._clip01(
                0.36 * inputs["chronic_opioid_adaptation_load"]
                + 0.24 * inputs["pain_nociceptive_drive"]
                + 0.16 * inputs["acute_opioid_receptor_load"]
                + 0.12 * inputs["genetic_opioid_response_liability"]
                - 0.08 * inputs["medical_safety_support"]
            ),
            "sedative_respiratory_burden": self._clip01(
                0.38 * inputs["acute_opioid_receptor_load"]
                + 0.22 * inputs["metabolic_clearance_vulnerability"]
                + 0.18 * inputs["overdose_hypoxia_burden"]
                + 0.12 * inputs["genetic_opioid_response_liability"]
                - 0.24 * inputs["medical_safety_support"]
            ),
        }

        latents["mesolimbic_dopamine_surge"] = self._clip01(
            0.46 * latents["mu_receptor_gaba_disinhibition"]
            + 0.18 * inputs["acute_opioid_receptor_load"]
            + 0.14 * inputs["cue_associative_load"]
            + 0.10 * inputs["genetic_opioid_response_liability"]
            - 0.08 * inputs["executive_recovery_support"]
        )
        latents["opioid_tolerance_pressure"] = self._clip01(
            0.42 * latents["nmda_glutamatergic_upregulation"]
            + 0.30 * inputs["chronic_opioid_adaptation_load"]
            + 0.10 * inputs["pain_nociceptive_drive"]
            + 0.08 * inputs["genetic_opioid_response_liability"]
        )
        latents["opioid_induced_hyperalgesia_sensitization"] = self._clip01(
            0.42 * latents["nmda_glutamatergic_upregulation"]
            + 0.28 * inputs["pain_nociceptive_drive"]
            + 0.18 * inputs["chronic_opioid_adaptation_load"]
            + 0.08 * inputs["acute_opioid_receptor_load"]
        )
        latents["limbic_cue_memory_encoding"] = self._clip01(
            0.36 * inputs["cue_associative_load"]
            + 0.22 * latents["mesolimbic_dopamine_surge"]
            + 0.18 * inputs["chronic_opioid_adaptation_load"]
            + 0.10 * inputs["acute_opioid_receptor_load"]
        )
        latents["hypoxic_ischemic_injury_burden"] = self._clip01(
            0.42 * inputs["overdose_hypoxia_burden"]
            + 0.28 * latents["sedative_respiratory_burden"]
            + 0.14 * inputs["metabolic_clearance_vulnerability"]
            + 0.08 * inputs["acute_opioid_receptor_load"]
            - 0.22 * inputs["medical_safety_support"]
        )
        latents["white_matter_disconnection"] = self._clip01(
            0.34 * inputs["chronic_opioid_adaptation_load"]
            + 0.24 * latents["hypoxic_ischemic_injury_burden"]
            + 0.16 * latents["sedative_respiratory_burden"]
            + 0.10 * inputs["metabolic_clearance_vulnerability"]
            - 0.12 * inputs["executive_recovery_support"]
        )
        latents["frontoinsular_control_failure"] = self._clip01(
            0.30 * inputs["chronic_opioid_adaptation_load"]
            + 0.22 * latents["mesolimbic_dopamine_surge"]
            + 0.18 * latents["sedative_respiratory_burden"]
            + 0.16 * latents["white_matter_disconnection"]
            + 0.10 * inputs["genetic_opioid_response_liability"]
            - 0.24 * inputs["executive_recovery_support"]
        )

        regional_state = {
            "vta_proxy": self._clip01(
                0.54 * latents["mu_receptor_gaba_disinhibition"]
                + 0.24 * latents["mesolimbic_dopamine_surge"]
                + 0.08 * inputs["acute_opioid_receptor_load"]
            ),
            "ventral_striatum_proxy": self._clip01(
                0.48 * latents["mesolimbic_dopamine_surge"]
                + 0.22 * latents["limbic_cue_memory_encoding"]
                + 0.12 * inputs["chronic_opioid_adaptation_load"]
                + 0.08 * inputs["genetic_opioid_response_liability"]
            ),
            "pfc_control": self._clip01(
                0.48 * latents["frontoinsular_control_failure"]
                + 0.18 * latents["sedative_respiratory_burden"]
                + 0.14 * latents["white_matter_disconnection"]
                + 0.08 * inputs["chronic_opioid_adaptation_load"]
                - 0.14 * inputs["executive_recovery_support"]
            ),
            "acc": self._clip01(
                0.42 * latents["frontoinsular_control_failure"]
                + 0.20 * latents["white_matter_disconnection"]
                + 0.10 * inputs["chronic_opioid_adaptation_load"]
                - 0.10 * inputs["executive_recovery_support"]
            ),
            "insula": self._clip01(
                0.40 * latents["frontoinsular_control_failure"]
                + 0.18 * latents["sedative_respiratory_burden"]
                + 0.16 * latents["white_matter_disconnection"]
                - 0.08 * inputs["executive_recovery_support"]
            ),
            "amygdala": self._clip01(
                0.40 * latents["limbic_cue_memory_encoding"]
                + 0.20 * latents["mesolimbic_dopamine_surge"]
                + 0.12 * inputs["chronic_opioid_adaptation_load"]
            ),
            "hippocampus": self._clip01(
                0.36 * latents["limbic_cue_memory_encoding"]
                + 0.28 * latents["hypoxic_ischemic_injury_burden"]
                + 0.14 * latents["sedative_respiratory_burden"]
            ),
            "globus_pallidus_proxy": self._clip01(
                0.56 * latents["hypoxic_ischemic_injury_burden"]
                + 0.18 * latents["sedative_respiratory_burden"]
                + 0.08 * inputs["chronic_opioid_adaptation_load"]
            ),
            "cerebral_white_matter_proxy": self._clip01(
                0.58 * latents["white_matter_disconnection"]
                + 0.18 * latents["hypoxic_ischemic_injury_burden"]
                + 0.08 * inputs["chronic_opioid_adaptation_load"]
            ),
        }

        symptoms = {
            "euphoria_reinforcement": self._clip01(
                0.46 * latents["mesolimbic_dopamine_surge"]
                + 0.20 * regional_state["ventral_striatum_proxy"]
                + 0.14 * regional_state["vta_proxy"]
                + 0.08 * inputs["acute_opioid_receptor_load"]
            ),
            "sedation_cognitive_impairment": self._clip01(
                0.42 * latents["sedative_respiratory_burden"]
                + 0.18 * regional_state["pfc_control"]
                + 0.14 * regional_state["insula"]
                + 0.12 * regional_state["hippocampus"]
            ),
            "impaired_decision_making": self._clip01(
                0.40 * latents["frontoinsular_control_failure"]
                + 0.20 * regional_state["pfc_control"]
                + 0.16 * regional_state["acc"]
                + 0.08 * regional_state["ventral_striatum_proxy"]
            ),
            "cue_triggered_craving_vulnerability": self._clip01(
                0.40 * latents["limbic_cue_memory_encoding"]
                + 0.22 * regional_state["ventral_striatum_proxy"]
                + 0.14 * regional_state["amygdala"]
                + 0.08 * inputs["chronic_opioid_adaptation_load"]
            ),
            "hyperalgesia_pain_amplification": self._clip01(
                0.52 * latents["opioid_induced_hyperalgesia_sensitization"]
                + 0.18 * inputs["pain_nociceptive_drive"]
                + 0.10 * latents["opioid_tolerance_pressure"]
            ),
            "memory_impairment_amnesia": self._clip01(
                0.38 * regional_state["hippocampus"]
                + 0.22 * latents["sedative_respiratory_burden"]
                + 0.18 * latents["hypoxic_ischemic_injury_burden"]
                + 0.08 * latents["limbic_cue_memory_encoding"]
            ),
            "respiratory_depression_risk": self._clip01(
                0.52 * latents["sedative_respiratory_burden"]
                + 0.18 * inputs["acute_opioid_receptor_load"]
                + 0.14 * inputs["metabolic_clearance_vulnerability"]
                + 0.10 * inputs["overdose_hypoxia_burden"]
                - 0.20 * inputs["medical_safety_support"]
            ),
        }

        # Finish symptoms in an acyclic, readable order.
        symptoms["tolerance_escalation_pressure"] = self._clip01(
            0.46 * latents["opioid_tolerance_pressure"]
            + 0.18 * inputs["pain_nociceptive_drive"]
            + 0.12 * symptoms["impaired_decision_making"]
            + 0.08 * inputs["chronic_opioid_adaptation_load"]
        )
        symptoms["overdose_neurologic_risk"] = self._clip01(
            0.42 * latents["hypoxic_ischemic_injury_burden"]
            + 0.22 * symptoms["respiratory_depression_risk"]
            + 0.14 * regional_state["globus_pallidus_proxy"]
            + 0.10 * regional_state["hippocampus"]
            - 0.12 * inputs["medical_safety_support"]
        )

        phenotypes = {
            "acute_rewarded_intoxication_profile": self._clip01(
                0.38 * symptoms["euphoria_reinforcement"]
                + 0.28 * symptoms["sedation_cognitive_impairment"]
                + 0.16 * symptoms["respiratory_depression_risk"]
                + 0.10 * regional_state["vta_proxy"]
            ),
            "compulsive_use_transition_profile": self._clip01(
                0.28 * symptoms["cue_triggered_craving_vulnerability"]
                + 0.28 * symptoms["tolerance_escalation_pressure"]
                + 0.18 * symptoms["impaired_decision_making"]
                + 0.12 * regional_state["ventral_striatum_proxy"]
                + 0.08 * inputs["chronic_opioid_adaptation_load"]
            ),
            "amnestic_toxicity_profile": self._clip01(
                0.42 * symptoms["memory_impairment_amnesia"]
                + 0.24 * regional_state["hippocampus"]
                + 0.18 * latents["hypoxic_ischemic_injury_burden"]
                + 0.10 * latents["sedative_respiratory_burden"]
            ),
            "hypoxic_overdose_injury_profile": self._clip01(
                0.36 * symptoms["respiratory_depression_risk"]
                + 0.32 * symptoms["overdose_neurologic_risk"]
                + 0.18 * regional_state["globus_pallidus_proxy"]
                + 0.10 * latents["hypoxic_ischemic_injury_burden"]
            ),
            "hyperalgesic_dependence_profile": self._clip01(
                0.36 * symptoms["hyperalgesia_pain_amplification"]
                + 0.28 * symptoms["tolerance_escalation_pressure"]
                + 0.18 * latents["nmda_glutamatergic_upregulation"]
                + 0.10 * inputs["pain_nociceptive_drive"]
            ),
            "withdrawal_negative_affect_risk": self._clip01(
                0.34 * latents["opioid_tolerance_pressure"]
                + 0.20 * regional_state["amygdala"]
                + 0.18 * symptoms["cue_triggered_craving_vulnerability"]
                + 0.12 * inputs["chronic_opioid_adaptation_load"]
                - 0.10 * inputs["executive_recovery_support"]
            ),
        }

        return {
            "inputs": pd.Series(inputs, dtype=float),
            "latents": pd.Series(latents, dtype=float),
            "regional_state": pd.Series(regional_state, dtype=float),
            "symptoms": pd.Series(symptoms, dtype=float),
            "phenotypes": pd.Series(phenotypes, dtype=float),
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
            "this script to build the atlas-grounded opioid intoxication scaffold."
        )
        raise SystemExit(0)

    model = OpioidIntoxicationModel()
    built = model.build(connectivity_rows=10)

    print("\n=== NODES ===")
    print(built["nodes"][["key", "node_type", "label", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== EDGES ===")
    print(built["edges"][["source", "target", "relation", "opioid_intoxication_change"]].to_string(index=False))

    print("\n=== REGION RESOLUTION ===")
    if model.region_objects:
        for key, region in model.region_objects.items():
            print(f"{key}: {region.name}")
    else:
        print("No regions resolved in this environment.")

    for node_key in [
        "vta_proxy",
        "ventral_striatum_proxy",
        "hippocampus",
        "acc",
        "insula",
        "globus_pallidus_proxy",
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
        acute_opioid_receptor_load=0.82,
        chronic_opioid_adaptation_load=0.66,
        genetic_opioid_response_liability=0.58,
        metabolic_clearance_vulnerability=0.42,
        pain_nociceptive_drive=0.50,
        cue_associative_load=0.68,
        overdose_hypoxia_burden=0.28,
        executive_recovery_support=0.30,
        medical_safety_support=0.38,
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
    # print(model.assign_mni_point((-18, 10, -8)).head())
    # mask = model.region_mask("hippocampus")
    # if mask is not None:
    #     nii = mask.fetch()
