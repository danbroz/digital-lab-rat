# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Opioid Use Disorder siibra scaffold.

This script translates an Opioid Use Disorder (OUD) chapter into a transparent,
atlas-grounded research scaffold using siibra. It is a mechanistic
interpretation of chapter logic, not a validated disease model, diagnostic
instrument, or treatment recommender.

The source chapter emphasizes several linked biological themes:
- opioid effects at opioid receptors with GABA-mediated disinhibition of VTA
  dopamine neurons,
- a shift from reward-driven opioid use to withdrawal-driven negative
  reinforcement,
- chronic recruitment of stress systems including the HPA axis and extended
  amygdala with CRF/dynorphin involvement,
- cue-reactive activation of ventral striatal, amygdalar, and hippocampal
  systems,
- reduced frontal executive control and altered prefrontal structure/function,
- polygenic and epigenetic vulnerability involving opioid, dopamine, stress,
  and medication-metabolism systems,
- elevated overdose risk when opioids are combined with sedative medications such as
  benzodiazepines.

To stay conservative, the scaffold anchors only regions named or strongly
implied by the chapter and uses proxy nodes where exact Julich labels may vary
across siibra versions.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra
except Exception as exc:  # pragma: no cover - depends on user environment
    siibra = None
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - depends on user environment
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_OPIOID_USE_DISORDER_GENE_PANEL = [
    "OPRM1",    # mu-opioid receptor
    "OPRD1",    # delta-opioid receptor
    "OPRK1",    # kappa-opioid receptor
    "PENK",     # enkephalin precursor
    "PDYN",     # dynorphin precursor
    "DRD2",     # dopamine receptor signaling
    "DRD3",     # dopamine receptor signaling
    "SLC6A3",   # dopamine transporter
    "COMT",     # catecholamine metabolism
    "GAD1",     # GABA synthesis
    "GAD2",     # GABA synthesis
    "SLC32A1",  # vesicular GABA transporter
    "GRIN2B",   # glutamatergic signaling
    "SLC1A2",   # glutamate transport
    "CRH",      # corticotropin-releasing hormone
    "CRHR1",    # CRF receptor signaling
    "NR3C1",    # glucocorticoid receptor / HPA axis
    "FKBP5",    # stress-response regulation
    "CYP2D6",   # medication metabolism candidate
    "CYP3A4",   # medication metabolism candidate
]


class OpioidUseDisorderModel:
    """
    Atlas-grounded research scaffold for Opioid Use Disorder.

    The model follows a one-pass transparent order:
        inputs -> latent biology -> regional dysfunction burden -> symptoms -> phenotypes

    Important caveats
    -----------------
    - Higher `regional_state` values indicate modeled dysfunction burden or
      maladaptive circuit recruitment, not healthy activation.
    - `medication_support` and `recovery_support` are modeled as protective
      modifiers that reduce expressed burden but do not erase the underlying
      addiction circuitry.
    - This is a chapter-faithful research scaffold, not a clinically validated
      causal model.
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
                "siibra is required for this scaffold. Install siibra-python in the "
                "target environment before instantiating the model."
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
            "vta_proxy": [
                "VTA left",
                "ventral tegmental area left",
                "ventral tegmental area",
                "midbrain",
            ],
            "ventral_striatum_proxy": [
                "Nucleus accumbens left",
                "Accumbens left",
                "Acb left",
                "nucleus accumbens",
                "accumbens",
                "ventral striatum",
                "striatum",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala left",
                "amygdala",
            ],
            "hippocampus": [
                "CA1 (Hippocampus) left",
                "CA3 (Hippocampus) left",
                "DG (Hippocampus) left",
                "hippocampus left",
                "hippocampus",
            ],
            "pfc_control": [
                "Area 8v1 (MFG) left",
                "Area 8v2 (MFG) left",
                "MFG1 left",
                "MFG2 left",
                "middle frontal gyrus left",
                "dorsolateral prefrontal cortex",
                "prefrontal cortex",
                "frontal cortex",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "vta_proxy": (
                "Midbrain VTA reward-trigger proxy representing opioid-driven "
                "GABA disinhibition of dopamine neurons."
            ),
            "ventral_striatum_proxy": (
                "Ventral striatal / nucleus accumbens proxy capturing incentive "
                "salience and cue-triggered reward recruitment."
            ),
            "amygdala": (
                "Amygdala node serving as the chapter's affective / stress hub and a "
                "conservative proxy for extended-amygdala recruitment."
            ),
            "hippocampus": (
                "Hippocampal contextual-memory node reflecting cue-linked episodic "
                "and associative memory contribution to craving."
            ),
            "pfc_control": (
                "Prefrontal control proxy representing frontal executive regions that "
                "normally provide top-down regulation over reward seeking."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "opioid_exposure_load": (
                "Cumulative opioid exposure driving receptor adaptation, tolerance, "
                "dependence, and addiction neuroplasticity."
            ),
            "acute_withdrawal_state": (
                "Current withdrawal burden increasing hyperexcitability, dysphoria, "
                "and opioid seeking through negative reinforcement."
            ),
            "cue_exposure": (
                "Exposure to medication-associated cues that can reactivate craving and "
                "seeking long after detoxification."
            ),
            "acute_stress_trigger": (
                "Immediate stressor load that can recruit stress circuitry and "
                "reinstate medication seeking."
            ),
            "chronic_pain_stress_load": (
                "Chronic pain and persistent stress burden that dysregulate the "
                "mesolimbic pathway and kappa-opioid stress systems."
            ),
            "genetic_vulnerability": (
                "Polygenic liability involving opioid, dopamine, stress, and "
                "pharmacokinetic systems."
            ),
            "early_life_stress_epigenetic_load": (
                "Environmental stress history capable of inducing durable epigenetic "
                "vulnerability."
            ),
            "sedative_co_use_risk": (
                "Risk load from benzodiazepine or related sedative co-use increasing "
                "respiratory-depression hazard."
            ),
            "medication_support": (
                "Biologically informed medication support that can reduce withdrawal, "
                "craving, and relapse expression."
            ),
            "recovery_support": (
                "Psychosocial structure, monitoring, and recovery support buffering "
                "stress-driven relapse and compulsive use."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "epigenetic_vulnerability": (
                "Durable molecular vulnerability induced by genes plus stress/medication "
                "exposure without changing DNA sequence."
            ),
            "mu_opioid_receptor_drive": (
                "Primary opioid-receptor pharmacologic drive underlying acute reward, "
                "tolerance, and dependence."
            ),
            "vta_gaba_disinhibition": (
                "GABA-mediated disinhibition of VTA dopamine neurons following opioid "
                "effects."
            ),
            "dopamine_incentive_sensitization": (
                "Mesolimbic dopamine-mediated salience and wanting process."
            ),
            "gaba_rebound_hyperexcitability": (
                "Withdrawal-associated loss of inhibitory tone and rebound CNS "
                "hyperexcitability."
            ),
            "hpa_axis_dysregulation": (
                "Stress-axis dysregulation that amplifies negative affect and relapse "
                "risk."
            ),
            "extended_amygdala_stress_recruitment": (
                "Recruitment of stress circuitry in the extended amygdala during the "
                "negative-affect stage of addiction."
            ),
            "dynorphin_crf_hyperkatifeia": (
                "Dysphoric negative-affect state driven by dynorphin/CRF systems and "
                "central to withdrawal-related negative reinforcement."
            ),
            "cue_memory_reinstatement": (
                "Cue- and context-triggered reinstatement process integrating reward, "
                "memory, and stress systems."
            ),
            "frontostriatal_control_failure": (
                "Compromised top-down executive regulation over reward seeking and "
                "stress-driven opioid use."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "tolerance_dependence_burden": (
                "Tolerance and physiological dependence burden produced by chronic "
                "opioid exposure."
            ),
            "withdrawal_negative_affect": (
                "Withdrawal-state dysphoria, anxiety, irritability, and anhedonia."
            ),
            "craving": (
                "Subjective opioid wanting intensified by cues, stress, and salience "
                "recruitment."
            ),
            "compulsive_opioid_seeking": (
                "Persistent opioid seeking and taking despite loss of control."
            ),
            "relapse_vulnerability": (
                "Propensity to resume opioid use under cue or stress challenge."
            ),
            "overdose_respiratory_risk": (
                "Hazard of fatal respiratory depression, especially with sedative "
                "co-use."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "opioid_exposure_load",
                "target": "mu_opioid_receptor_drive",
                "relation": "repeated opioid use increases direct opioid-receptor drive",
                "oud_change": "increased",
            },
            {
                "source": "opioid_exposure_load",
                "target": "tolerance_dependence_burden",
                "relation": "chronic opioid use drives tolerance and dependence",
                "oud_change": "increased",
            },
            {
                "source": "opioid_exposure_load",
                "target": "gaba_rebound_hyperexcitability",
                "relation": "chronic use and cessation foster rebound hyperexcitability during withdrawal",
                "oud_change": "increased",
            },
            {
                "source": "opioid_exposure_load",
                "target": "hpa_axis_dysregulation",
                "relation": "chronic opioid exposure dysregulates brain stress systems",
                "oud_change": "increased",
            },
            {
                "source": "opioid_exposure_load",
                "target": "frontostriatal_control_failure",
                "relation": "long-term opioid use contributes to compromised frontal control",
                "oud_change": "increased",
            },
            {
                "source": "acute_withdrawal_state",
                "target": "gaba_rebound_hyperexcitability",
                "relation": "withdrawal unmasks reduced inhibitory tone and hyperexcitability",
                "oud_change": "increased",
            },
            {
                "source": "acute_withdrawal_state",
                "target": "dynorphin_crf_hyperkatifeia",
                "relation": "withdrawal intensifies dysphoric negative affect",
                "oud_change": "increased",
            },
            {
                "source": "cue_exposure",
                "target": "cue_memory_reinstatement",
                "relation": "medication-associated cues reinstate opioid memories and seeking",
                "oud_change": "increased",
            },
            {
                "source": "cue_exposure",
                "target": "craving",
                "relation": "cue exposure elicits subjective craving",
                "oud_change": "increased",
            },
            {
                "source": "acute_stress_trigger",
                "target": "hpa_axis_dysregulation",
                "relation": "stress acutely activates relapse-relevant stress systems",
                "oud_change": "increased",
            },
            {
                "source": "acute_stress_trigger",
                "target": "relapse_vulnerability",
                "relation": "stress is a potent trigger for relapse",
                "oud_change": "increased",
            },
            {
                "source": "chronic_pain_stress_load",
                "target": "extended_amygdala_stress_recruitment",
                "relation": "chronic pain and stress dysregulate the mesolimbic pathway and kappa systems",
                "oud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "epigenetic_vulnerability",
                "relation": "polygenic liability contributes to durable addiction vulnerability",
                "oud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "mu_opioid_receptor_drive",
                "relation": "opioid-system genetics can influence acute opioid response",
                "oud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "dopamine_incentive_sensitization",
                "relation": "dopamine-system genetics can shape addiction vulnerability",
                "oud_change": "increased",
            },
            {
                "source": "early_life_stress_epigenetic_load",
                "target": "epigenetic_vulnerability",
                "relation": "early stress can induce durable epigenetic change in addiction-related genes",
                "oud_change": "increased",
            },
            {
                "source": "sedative_co_use_risk",
                "target": "overdose_respiratory_risk",
                "relation": "benzodiazepine co-use markedly increases respiratory-depression risk",
                "oud_change": "increased",
            },
            {
                "source": "medication_support",
                "target": "acute_withdrawal_state",
                "relation": "medication support can damp withdrawal severity",
                "oud_change": "decreased",
            },
            {
                "source": "medication_support",
                "target": "craving",
                "relation": "medication support can reduce expressed craving burden",
                "oud_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "relapse_vulnerability",
                "relation": "recovery support lowers relapse expression",
                "oud_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "frontostriatal_control_failure",
                "relation": "supportive structure can buffer behavioral discontrol",
                "oud_change": "decreased",
            },
            {
                "source": "epigenetic_vulnerability",
                "target": "hpa_axis_dysregulation",
                "relation": "epigenetic adaptation can increase stress-system liability",
                "oud_change": "increased",
            },
            {
                "source": "epigenetic_vulnerability",
                "target": "frontostriatal_control_failure",
                "relation": "durable molecular adaptation can raise vulnerability to compulsive use",
                "oud_change": "increased",
            },
            {
                "source": "mu_opioid_receptor_drive",
                "target": "vta_gaba_disinhibition",
                "relation": "opioid actions disinhibit VTA dopamine neurons through GABA mechanisms",
                "oud_change": "increased",
            },
            {
                "source": "mu_opioid_receptor_drive",
                "target": "tolerance_dependence_burden",
                "relation": "receptor-level opioid adaptation contributes to tolerance and dependence",
                "oud_change": "increased",
            },
            {
                "source": "vta_gaba_disinhibition",
                "target": "vta_proxy",
                "relation": "VTA reward-trigger burden reflects disinhibited dopamine signaling",
                "oud_change": "increased",
            },
            {
                "source": "vta_gaba_disinhibition",
                "target": "dopamine_incentive_sensitization",
                "relation": "VTA disinhibition amplifies mesolimbic incentive salience",
                "oud_change": "increased",
            },
            {
                "source": "dopamine_incentive_sensitization",
                "target": "ventral_striatum_proxy",
                "relation": "mesolimbic dopamine recruitment loads ventral striatal reward circuitry",
                "oud_change": "increased",
            },
            {
                "source": "dopamine_incentive_sensitization",
                "target": "craving",
                "relation": "dopamine salience processes intensify opioid wanting",
                "oud_change": "increased",
            },
            {
                "source": "gaba_rebound_hyperexcitability",
                "target": "withdrawal_negative_affect",
                "relation": "withdrawal hyperexcitability contributes to dysphoria and agitation",
                "oud_change": "increased",
            },
            {
                "source": "hpa_axis_dysregulation",
                "target": "extended_amygdala_stress_recruitment",
                "relation": "stress-axis dysregulation recruits extended-amygdala circuitry",
                "oud_change": "increased",
            },
            {
                "source": "extended_amygdala_stress_recruitment",
                "target": "amygdala",
                "relation": "stress recruitment burdens amygdalar affective circuitry",
                "oud_change": "increased",
            },
            {
                "source": "extended_amygdala_stress_recruitment",
                "target": "dynorphin_crf_hyperkatifeia",
                "relation": "extended-amygdala CRF/dynorphin recruitment drives hyperkatifeia",
                "oud_change": "increased",
            },
            {
                "source": "dynorphin_crf_hyperkatifeia",
                "target": "withdrawal_negative_affect",
                "relation": "hyperkatifeia produces dysphoria, anxiety, irritability, and anhedonia",
                "oud_change": "increased",
            },
            {
                "source": "dynorphin_crf_hyperkatifeia",
                "target": "compulsive_opioid_seeking",
                "relation": "negative-affect relief drives opioid use through negative reinforcement",
                "oud_change": "increased",
            },
            {
                "source": "cue_memory_reinstatement",
                "target": "hippocampus",
                "relation": "cue/context memory recruitment engages hippocampal systems",
                "oud_change": "increased",
            },
            {
                "source": "cue_memory_reinstatement",
                "target": "craving",
                "relation": "cue-memory reinstatement reactivates opioid wanting",
                "oud_change": "increased",
            },
            {
                "source": "cue_memory_reinstatement",
                "target": "relapse_vulnerability",
                "relation": "reinstatement circuitry raises the chance of relapse",
                "oud_change": "increased",
            },
            {
                "source": "ventral_striatum_proxy",
                "target": "craving",
                "relation": "ventral striatal reward recruitment correlates with craving",
                "oud_change": "increased",
            },
            {
                "source": "amygdala",
                "target": "craving",
                "relation": "amygdala cue/stress recruitment contributes to craving intensity",
                "oud_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "craving",
                "relation": "memory-related contextual processing supports subjective craving",
                "oud_change": "increased",
            },
            {
                "source": "frontostriatal_control_failure",
                "target": "pfc_control",
                "relation": "executive-control failure is reflected in frontal cortical dysfunction burden",
                "oud_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "compulsive_opioid_seeking",
                "relation": "compromised prefrontal control weakens top-down restraint over opioid seeking",
                "oud_change": "increased",
            },
            {
                "source": "craving",
                "target": "compulsive_opioid_seeking",
                "relation": "intense craving promotes persistent opioid seeking and taking",
                "oud_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "compulsive_opioid_seeking",
                "relation": "negative affect motivates opioid taking for relief",
                "oud_change": "increased",
            },
            {
                "source": "compulsive_opioid_seeking",
                "target": "relapse_vulnerability",
                "relation": "loss of control and compulsive use increase recurrence risk",
                "oud_change": "increased",
            },
            {
                "source": "tolerance_dependence_burden",
                "target": "overdose_respiratory_risk",
                "relation": "advanced physiological burden can coexist with high-risk dosing patterns",
                "oud_change": "increased",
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
            tabular = getattr(siibra.features, "tabular", None)
            if tabular is not None:
                if kind == "receptor" and hasattr(tabular, "ReceptorDensityFingerprint"):
                    cands.append(getattr(tabular, "ReceptorDensityFingerprint"))
                elif kind == "gene" and hasattr(tabular, "GeneExpressions"):
                    cands.append(getattr(tabular, "GeneExpressions"))
        except Exception:
            pass

        try:
            molecular = getattr(siibra.features, "molecular", None)
            if molecular is not None:
                if kind == "receptor" and hasattr(molecular, "ReceptorDensityFingerprint"):
                    cands.append(getattr(molecular, "ReceptorDensityFingerprint"))
                elif kind == "gene" and hasattr(molecular, "GeneExpressions"):
                    cands.append(getattr(molecular, "GeneExpressions"))
        except Exception:
            pass

        try:
            connectivity = getattr(siibra.features, "connectivity", None)
            if kind == "connectivity" and connectivity is not None and hasattr(connectivity, "StreamlineCounts"):
                cands.append(getattr(connectivity, "StreamlineCounts"))
        except Exception:
            pass

        if kind == "receptor":
            cands.extend(["receptor density fingerprint", "ReceptorDensityFingerprint"])
        elif kind == "gene":
            cands.extend(["gene expressions", "GeneExpressions"])
        elif kind == "connectivity":
            cands.extend(["StreamlineCounts", "streamline counts"])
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
            "midbrain",
            "ventral tegmental area",
            "nucleus accumbens",
            "accumbens",
            "ventral striatum",
            "striatum",
            "amygdala",
            "hippocampus",
            "prefrontal cortex",
            "frontal cortex",
            "middle frontal gyrus",
        } else 0
        gapmap_penalty = 1 if "gapmap" in name else 0
        return (left_bonus, right_penalty, generic_penalty, gapmap_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        for spec in candidates:
            try:
                return self.atlas.get_region(spec, parcellation=self.parcellation)
            except Exception:
                pass
            try:
                return self.atlas.get_region(spec, parcellation=self.parcellation_spec)
            except Exception:
                pass
            try:
                return self.parcellation.get_region(spec)
            except Exception:
                pass
            try:
                return siibra.get_region(self.parcellation_spec, spec)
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
        for space_arg in (self.space, self.space_spec):
            try:
                props = region.spatial_props(space=space_arg)
            except Exception:
                continue
            if props is None:
                continue
            if isinstance(props, dict):
                return list(props.values())
            if isinstance(props, (list, tuple)):
                return list(props)
            if hasattr(props, "components"):
                return list(getattr(props, "components", []))
            return [props]
        return []

    def _main_component(self, region: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        props = self._spatial_props_list(region)
        if not props:
            return None, None
        main = max(props, key=lambda p: getattr(p, "volume", 0.0) or 0.0)
        centroid = getattr(main, "centroid", None)
        centroid_xyz = None
        if centroid is not None:
            try:
                centroid_xyz = tuple(float(x) for x in centroid)
            except Exception:
                try:
                    centroid_xyz = tuple(float(x) for x in centroid.coordinate)
                except Exception:
                    centroid_xyz = None
        try:
            volume_mm3 = float(getattr(main, "volume", float("nan")))
        except Exception:
            volume_mm3 = None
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
                try:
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
                except Exception:
                    return df.reset_index(drop=True)
            return df.reset_index(drop=True)
        return pd.DataFrame()

    @staticmethod
    def _cohort_of(feature: Any) -> str:
        return str(getattr(feature, "cohort", "")).upper().replace(" ", "")

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        wanted = str(self.connectivity_cohort).upper().replace(" ", "")
        compound = next((f for f in feats if self._cohort_of(f) == wanted), feats[0])

        try:
            data = getattr(compound, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            first = compound[0]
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
        fuzzy = [
            x for x in labels
            if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn
        ]
        if fuzzy:
            return fuzzy[0]

        region_key = next((k for k, v in self.region_objects.items() if v == region), "")
        for candidate in self.region_candidates.get(region_key, []):
            candidate_lower = candidate.lower()
            fuzzy = [x for x in labels if candidate_lower in self._name_of(x).lower()]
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
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """Return pairwise structural connectivity among resolved circuit nodes."""
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame(columns=["source", "target", "value"])

        rows: List[Dict[str, Any]] = []
        for src_key, src_region in self.region_objects.items():
            src_label = self._match_region_label(list(matrix.index), src_region)
            axis = "index"
            if src_label is None:
                src_label = self._match_region_label(list(matrix.columns), src_region)
                axis = "columns"
            if src_label is None:
                continue

            try:
                src_series = matrix.loc[src_label] if axis == "index" else matrix[src_label]
            except Exception:
                continue

            for dst_key, dst_region in self.region_objects.items():
                if src_key == dst_key:
                    continue
                dst_label = self._match_region_label(list(src_series.index), dst_region)
                if dst_label is None:
                    continue
                try:
                    value = float(src_series.loc[dst_label])
                except Exception:
                    continue
                rows.append({"source": src_key, "target": dst_key, "value": value})

        if not rows:
            return pd.DataFrame(columns=["source", "target", "value"])
        return (
            pd.DataFrame(rows)
            .sort_values(["source", "value"], ascending=[True, False])
            .reset_index(drop=True)
        )

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_OPIOID_USE_DISORDER_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}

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
                        "description": self.region_descriptions.get(key, "Atlas-backed region or proxy node."),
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
                    "description": self.region_descriptions.get(key, "Atlas-backed region or proxy node."),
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
        circuit_conn = self.circuit_connectivity()
        return {
            "nodes": self.nodes_df,
            "edges": self.edges_df,
            "regions": self.region_objects,
            "receptors": self.receptors,
            "genes": self.genes,
            "connectivity_profiles": self.connectivity_profiles,
            "circuit_connectivity": circuit_conn,
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """Probabilistically assign an MNI coordinate to Julich regions."""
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
                        space=self.assignment_space,
                        maptype="statistical",
                    )

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str) -> Any:
        """Return a best-effort statistical regional map or mask for a resolved node."""
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        for space_arg in (self.assignment_space, self.space, self.space_spec):
            try:
                return region.get_regional_map(space_arg, "statistical")
            except Exception:
                pass
            try:
                return region.get_regional_map(space=space_arg, maptype="statistical")
            except Exception:
                pass
            try:
                return region.get_regional_mask(space_arg)
            except Exception:
                pass
        return None

    def simulate(
        self,
        opioid_exposure_load: float = 0.80,
        acute_withdrawal_state: float = 0.70,
        cue_exposure: float = 0.65,
        acute_stress_trigger: float = 0.60,
        chronic_pain_stress_load: float = 0.50,
        genetic_vulnerability: float = 0.40,
        early_life_stress_epigenetic_load: float = 0.45,
        sedative_co_use_risk: float = 0.30,
        medication_support: float = 0.35,
        recovery_support: float = 0.30,
    ) -> Dict[str, pd.Series]:
        """
        Run a simple normalized OUD simulation.

        Parameters are 0..1 normalized knobs. Higher symptom values indicate greater
        modeled burden.
        """
        inputs = pd.Series(
            {
                "opioid_exposure_load": self._clip01(opioid_exposure_load),
                "acute_withdrawal_state": self._clip01(acute_withdrawal_state),
                "cue_exposure": self._clip01(cue_exposure),
                "acute_stress_trigger": self._clip01(acute_stress_trigger),
                "chronic_pain_stress_load": self._clip01(chronic_pain_stress_load),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "early_life_stress_epigenetic_load": self._clip01(early_life_stress_epigenetic_load),
                "sedative_co_use_risk": self._clip01(sedative_co_use_risk),
                "medication_support": self._clip01(medication_support),
                "recovery_support": self._clip01(recovery_support),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["epigenetic_vulnerability"] = self._clip01(
            0.45 * inputs["early_life_stress_epigenetic_load"]
            + 0.35 * inputs["genetic_vulnerability"]
            + 0.20 * inputs["chronic_pain_stress_load"]
        )
        latents["mu_opioid_receptor_drive"] = self._clip01(
            0.70 * inputs["opioid_exposure_load"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["acute_withdrawal_state"]
            - 0.20 * inputs["medication_support"]
        )
        latents["vta_gaba_disinhibition"] = self._clip01(
            0.60 * latents["mu_opioid_receptor_drive"]
            + 0.20 * inputs["opioid_exposure_load"]
            + 0.10 * inputs["cue_exposure"]
            - 0.10 * inputs["medication_support"]
        )
        latents["dopamine_incentive_sensitization"] = self._clip01(
            0.45 * latents["vta_gaba_disinhibition"]
            + 0.20 * inputs["cue_exposure"]
            + 0.15 * inputs["genetic_vulnerability"]
            + 0.10 * latents["epigenetic_vulnerability"]
            + 0.10 * inputs["opioid_exposure_load"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["gaba_rebound_hyperexcitability"] = self._clip01(
            0.50 * inputs["acute_withdrawal_state"]
            + 0.25 * inputs["opioid_exposure_load"]
            + 0.15 * latents["mu_opioid_receptor_drive"]
            + 0.10 * inputs["sedative_co_use_risk"]
            - 0.20 * inputs["medication_support"]
        )
        latents["hpa_axis_dysregulation"] = self._clip01(
            0.30 * inputs["acute_stress_trigger"]
            + 0.30 * inputs["chronic_pain_stress_load"]
            + 0.20 * latents["epigenetic_vulnerability"]
            + 0.10 * inputs["acute_withdrawal_state"]
            + 0.10 * inputs["opioid_exposure_load"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["extended_amygdala_stress_recruitment"] = self._clip01(
            0.40 * latents["hpa_axis_dysregulation"]
            + 0.20 * inputs["acute_withdrawal_state"]
            + 0.15 * inputs["chronic_pain_stress_load"]
            + 0.15 * inputs["acute_stress_trigger"]
            + 0.10 * latents["epigenetic_vulnerability"]
            - 0.10 * inputs["recovery_support"]
        )
        latents["dynorphin_crf_hyperkatifeia"] = self._clip01(
            0.45 * latents["extended_amygdala_stress_recruitment"]
            + 0.25 * latents["gaba_rebound_hyperexcitability"]
            + 0.15 * inputs["acute_withdrawal_state"]
            + 0.10 * inputs["chronic_pain_stress_load"]
            + 0.05 * latents["hpa_axis_dysregulation"]
            - 0.15 * inputs["medication_support"]
        )
        latents["cue_memory_reinstatement"] = self._clip01(
            0.45 * inputs["cue_exposure"]
            + 0.25 * latents["dopamine_incentive_sensitization"]
            + 0.15 * inputs["acute_stress_trigger"]
            + 0.10 * latents["epigenetic_vulnerability"]
            + 0.05 * inputs["acute_withdrawal_state"]
            - 0.15 * inputs["recovery_support"]
        )
        latents["frontostriatal_control_failure"] = self._clip01(
            0.30 * latents["dopamine_incentive_sensitization"]
            + 0.20 * latents["dynorphin_crf_hyperkatifeia"]
            + 0.15 * inputs["opioid_exposure_load"]
            + 0.10 * latents["hpa_axis_dysregulation"]
            + 0.10 * latents["epigenetic_vulnerability"]
            + 0.10 * inputs["acute_withdrawal_state"]
            - 0.15 * inputs["medication_support"]
            - 0.20 * inputs["recovery_support"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["vta_proxy"] = self._clip01(
            0.60 * latents["vta_gaba_disinhibition"]
            + 0.20 * latents["mu_opioid_receptor_drive"]
            + 0.10 * inputs["acute_withdrawal_state"]
            + 0.10 * latents["hpa_axis_dysregulation"]
        )
        regional_state["ventral_striatum_proxy"] = self._clip01(
            0.55 * latents["dopamine_incentive_sensitization"]
            + 0.20 * latents["mu_opioid_receptor_drive"]
            + 0.15 * latents["cue_memory_reinstatement"]
            + 0.10 * inputs["acute_stress_trigger"]
        )
        regional_state["amygdala"] = self._clip01(
            0.50 * latents["extended_amygdala_stress_recruitment"]
            + 0.25 * latents["dynorphin_crf_hyperkatifeia"]
            + 0.15 * latents["cue_memory_reinstatement"]
            + 0.10 * inputs["acute_stress_trigger"]
        )
        regional_state["hippocampus"] = self._clip01(
            0.55 * latents["cue_memory_reinstatement"]
            + 0.20 * inputs["cue_exposure"]
            + 0.15 * latents["dynorphin_crf_hyperkatifeia"]
            + 0.10 * inputs["acute_withdrawal_state"]
        )
        regional_state["pfc_control"] = self._clip01(
            0.50 * latents["frontostriatal_control_failure"]
            + 0.20 * latents["hpa_axis_dysregulation"]
            + 0.15 * latents["dynorphin_crf_hyperkatifeia"]
            + 0.15 * inputs["opioid_exposure_load"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["tolerance_dependence_burden"] = self._clip01(
            0.55 * inputs["opioid_exposure_load"]
            + 0.25 * latents["mu_opioid_receptor_drive"]
            + 0.20 * latents["gaba_rebound_hyperexcitability"]
            - 0.15 * inputs["medication_support"]
        )
        symptoms["withdrawal_negative_affect"] = self._clip01(
            0.45 * latents["dynorphin_crf_hyperkatifeia"]
            + 0.25 * latents["gaba_rebound_hyperexcitability"]
            + 0.15 * latents["hpa_axis_dysregulation"]
            + 0.15 * regional_state["amygdala"]
            - 0.15 * inputs["medication_support"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["craving"] = self._clip01(
            0.30 * latents["dopamine_incentive_sensitization"]
            + 0.25 * latents["cue_memory_reinstatement"]
            + 0.20 * regional_state["ventral_striatum_proxy"]
            + 0.15 * regional_state["amygdala"]
            + 0.10 * regional_state["hippocampus"]
            - 0.10 * inputs["medication_support"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["compulsive_opioid_seeking"] = self._clip01(
            0.35 * symptoms["craving"]
            + 0.25 * latents["frontostriatal_control_failure"]
            + 0.20 * symptoms["withdrawal_negative_affect"]
            + 0.20 * regional_state["pfc_control"]
            - 0.15 * inputs["medication_support"]
            - 0.10 * inputs["recovery_support"]
        )
        symptoms["relapse_vulnerability"] = self._clip01(
            0.30 * symptoms["craving"]
            + 0.25 * latents["cue_memory_reinstatement"]
            + 0.15 * symptoms["withdrawal_negative_affect"]
            + 0.15 * inputs["acute_stress_trigger"]
            + 0.15 * latents["frontostriatal_control_failure"]
            - 0.15 * inputs["recovery_support"]
            - 0.10 * inputs["medication_support"]
        )
        symptoms["overdose_respiratory_risk"] = self._clip01(
            0.40 * inputs["opioid_exposure_load"]
            + 0.30 * inputs["sedative_co_use_risk"]
            + 0.15 * symptoms["tolerance_dependence_burden"]
            + 0.15 * symptoms["compulsive_opioid_seeking"]
            - 0.10 * inputs["medication_support"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["reward_driven_use_profile"] = self._clip01(
            float(
                pd.Series(
                    [
                        latents["dopamine_incentive_sensitization"],
                        regional_state["ventral_striatum_proxy"],
                        symptoms["craving"],
                    ]
                ).mean()
            )
        )
        phenotypes["withdrawal_negative_reinforcement_profile"] = self._clip01(
            float(
                pd.Series(
                    [
                        latents["dynorphin_crf_hyperkatifeia"],
                        symptoms["withdrawal_negative_affect"],
                        symptoms["compulsive_opioid_seeking"],
                    ]
                ).mean()
            )
        )
        phenotypes["cue_stress_relapse_profile"] = self._clip01(
            float(
                pd.Series(
                    [
                        latents["cue_memory_reinstatement"],
                        regional_state["amygdala"],
                        symptoms["relapse_vulnerability"],
                    ]
                ).mean()
            )
        )
        phenotypes["overdose_hazard_profile"] = self._clip01(
            float(
                pd.Series(
                    [
                        symptoms["overdose_respiratory_risk"],
                        symptoms["tolerance_dependence_burden"],
                        inputs["sedative_co_use_risk"],
                    ]
                ).mean()
            )
        )
        phenotypes["severe_oud_profile"] = self._clip01(
            float(
                pd.Series(
                    [
                        symptoms["compulsive_opioid_seeking"],
                        symptoms["relapse_vulnerability"],
                        symptoms["withdrawal_negative_affect"],
                        symptoms["overdose_respiratory_risk"],
                    ]
                ).mean()
            )
        )

        return {
            "inputs": inputs,
            "latents": latents.round(4),
            "regional_state": regional_state.round(4),
            "symptoms": symptoms.round(4),
            "phenotypes": phenotypes.round(4),
        }


if __name__ == "__main__":  # pragma: no cover - example usage
    try:
        model = OpioidUseDisorderModel()
        scaffold = model.build()

        print("\n=== Nodes ===")
        print(scaffold["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

        print("\n=== Edges (first 15) ===")
        print(scaffold["edges"].head(15).to_string(index=False))

        print("\n=== Circuit connectivity ===")
        circuit_conn = scaffold["circuit_connectivity"]
        if circuit_conn.empty:
            print("No circuit connectivity matrix available in this environment.")
        else:
            print(circuit_conn.head(15).to_string(index=False))

        for node_key in ("ventral_striatum_proxy", "amygdala", "pfc_control"):
            print(f"\n=== {node_key} receptor fingerprint ===")
            rec = scaffold["receptors"].get(node_key, pd.DataFrame())
            print(rec.head(10).to_string(index=False) if not rec.empty else "No receptor data available.")

            print(f"\n=== {node_key} gene expression summary ===")
            genes = scaffold["genes"].get(node_key, pd.DataFrame())
            print(genes.head(10).to_string(index=False) if not genes.empty else "No gene-expression data available.")

            print(f"\n=== {node_key} connectivity profile ===")
            conn = scaffold["connectivity_profiles"].get(node_key, pd.DataFrame())
            print(conn.head(10).to_string(index=False) if not conn.empty else "No connectivity profile available.")

        print("\n=== Simulation example ===")
        sim = model.simulate(
            opioid_exposure_load=0.88,
            acute_withdrawal_state=0.76,
            cue_exposure=0.72,
            acute_stress_trigger=0.68,
            chronic_pain_stress_load=0.55,
            genetic_vulnerability=0.42,
            early_life_stress_epigenetic_load=0.48,
            sedative_co_use_risk=0.35,
            medication_support=0.40,
            recovery_support=0.32,
        )
        for key, series in sim.items():
            print(f"\n[{key}]")
            print(series.to_string())

        # Example coordinate assignment:
        # print(model.assign_mni_point((-10, 10, -8)).head())
    except Exception as exc:
        print(
            "Example execution could not be completed in this environment. "
            f"Reason: {exc}"
        )
