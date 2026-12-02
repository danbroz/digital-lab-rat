# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Sedative, Hypnotic, or Anxiolytic Intoxication siibra scaffold.

This script turns a short chapter on Sedative, Hypnotic, or Anxiolytic (SHA)
Intoxication into an atlas-grounded, mechanistic research scaffold using
siibra. It is designed for exploratory modeling, not diagnosis or treatment.

Chapter logic represented here:
- acute intoxication is driven primarily by potentiation of GABA-A signaling,
  producing diffuse CNS inhibition;
- inhibition of brainstem arousal systems yields sedation, hypnosis, and at
  high severity coma risk;
- amygdala-related limbic inhibition contributes to anxiolysis;
- hippocampal disruption contributes to anterograde amnesia;
- cerebellar and basal-ganglia suppression contribute to ataxia, dysarthria,
  and motor incoordination;
- prefrontal dysfunction contributes to slowed thinking, poor concentration,
  impaired judgment, and reduced impulse control;
- chronic exposure produces neuroadaptation, tolerance/dependence liability,
  and addiction-related plasticity;
- a non-GABA serotonergic anxiolytic context is modeled conservatively as a
  contrast term rather than forced into the same intoxication pathway.

The scaffold is intentionally conservative. Chemistry such as GABA, serotonin,
and mesolimbic dopamine is primarily represented as latent biology. Broad
systems such as the ascending reticular activating system (ARAS), cerebellar
motor coordination, basal ganglia, and mesolimbic reward are represented as
clearly labeled proxy nodes when the chapter is systems-level rather than
parcel-specific.
"""

import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import siibra


DEFAULT_GENE_PANEL = [
    "GABRA1",  # major GABA-A alpha subunit
    "GABRA2",  # benzodiazepine-relevant GABA-A alpha subunit
    "GABRB2",  # GABA-A beta subunit
    "GABRG2",  # benzodiazepine-sensitive GABA-A gamma subunit
    "GAD1",    # GABA synthesis
    "SLC6A1",  # GABA transporter
    "HTR1A",   # serotonin 5-HT1A / buspirone-relevant contrast pathway
    "SLC6A4",  # serotonin transporter
    "DRD2",    # mesolimbic reinforcement / addiction vulnerability
    "SLC6A3",  # dopamine transporter
    "FOSB",    # plasticity / addiction-related transcriptional proxy
    "BDNF",    # synaptic plasticity
]


class SedativeHypnoticOrAnxiolyticIntoxicationModel:
    """
    Atlas-grounded research scaffold for Sedative, Hypnotic, or Anxiolytic Intoxication.

    Notes
    -----
    - This is a mechanistic interpretation of a chapter, not a validated disease model.
    - Some circuit nodes are explicit proxies because the chapter is diffuse or systems-level.
    - Chronic-use and dependence pathways are included because the chapter explicitly discusses
      receptor adaptation, tolerance, and addiction-related plasticity alongside intoxication.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
        connectivity_subjects_to_average: int = 8,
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
        self.connectivity_subjects_to_average = max(1, int(connectivity_subjects_to_average))

        self.input_nodes: Dict[str, str] = {
            "acute_sha_dose_load": (
                "Immediate sedative-hypnotic-anxiolytic medication burden driving the present intoxication state."
            ),
            "pharmacokinetic_pharmacodynamic_sensitivity": (
                "Individual sensitivity in absorption, metabolism, receptor responsiveness, and CNS susceptibility."
            ),
            "age_developmental_vulnerability": (
                "Age or developmental-stage vulnerability that can magnify intoxication severity."
            ),
            "medical_psychiatric_burden": (
                "Comorbid medical or psychiatric burden that can shape intoxication phenomenology and risk."
            ),
            "chronic_sha_exposure": (
                "Sustained or repeated exposure increasing neuroadaptation, tolerance, and dependence liability."
            ),
            "genetic_addiction_liability": (
                "Heritable risk for substance-related disorders, including reinforcement and dependence vulnerability."
            ),
            "impulsivity_neuroticism_trait": (
                "Trait-level impulsivity or neuroticism that can amplify addictive liability and maladaptive use."
            ),
            "non_gaba_anxiolytic_context": (
                "Extent anxiolysis is supported by non-GABAergic serotonergic mechanisms rather than sedative GABAergic intoxication."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "gaba_a_potentiation": (
                "Potentiation of GABA-A receptor signaling, the dominant acute mechanism of classic SHA intoxication."
            ),
            "diffuse_cns_inhibition": (
                "Widespread dampening of neuronal activity across arousal, memory, motor, and cortical systems."
            ),
            "aras_suppression": (
                "Suppression of ascending reticular activating system function underlying sedation and coma risk."
            ),
            "limbic_anxiolytic_inhibition": (
                "Medication-related inhibitory burden in limbic anxiety circuitry, especially amygdala-centered processing."
            ),
            "hippocampal_encoding_failure": (
                "Disruption of new-memory encoding contributing to anterograde amnesia."
            ),
            "cerebello_basal_motor_suppression": (
                "Motor-circuit suppression affecting coordination, speech, and gait."
            ),
            "prefrontal_cognitive_control_failure": (
                "Prefrontal slowing and loss of executive control affecting concentration, judgment, and impulse control."
            ),
            "mesolimbic_reinforcement_liability": (
                "Reward-circuit liability increasing sensitivity to reinforcing medication effects and compulsive use."
            ),
            "gaba_receptor_neuroadaptation": (
                "Compensatory receptor/subunit adaptation underlying tolerance and withdrawal liability."
            ),
            "addiction_related_plasticity": (
                "Longer-term plasticity changes, including transcription-factor linked sensitization and compulsive seeking."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "anxiolysis": (
                "Reduced anxiety or emotional tension during intoxication."
            ),
            "sedation_hypnosis": (
                "Sleepiness, sedation, or hypnotic suppression of wakefulness."
            ),
            "anterograde_amnesia": (
                "Impaired formation of new memories during intoxication."
            ),
            "motor_incoordination": (
                "Ataxia, dysarthria, psychomotor slowing, or broad motor incoordination."
            ),
            "cognitive_impairment": (
                "Poor concentration, slowed thinking, and reduced mental efficiency."
            ),
            "impaired_judgment_impulse_control": (
                "Reduced judgment and weakened executive control during intoxication."
            ),
            "deep_intoxication_coma_risk": (
                "Severe progression toward anesthesia or coma as arousal systems are further suppressed."
            ),
            "tolerance_dependence_liability": (
                "Transition pressure from repeated use toward tolerance, dependence, and compulsive use."
            ),
        }

        self.region_candidates: Dict[str, List[str]] = {
            "brainstem_aras_proxy": [
                "reticular",
                "brainstem",
                "mesencephalon",
                "pons",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala",
            ],
            "hippocampus": [
                "CA1 left",
                "subiculum left",
                "hippocampus left",
                "hippocampus",
            ],
            "pfc_control": [
                "Area 46 left",
                "Area 9 left",
                "Area 45 left",
                "prefrontal cortex",
                "frontal pole",
            ],
            "cerebellum_proxy": [
                "cerebellum",
                "vermis",
                "lobule VI",
            ],
            "basal_ganglia_proxy": [
                "putamen left",
                "caudate left",
                "globus pallidus",
                "basal ganglia",
            ],
            "ventral_striatum_proxy": [
                "nucleus accumbens",
                "ventral striatum",
                "accumbens",
                "striatum",
            ],
        }

        self.region_node_descriptions: Dict[str, str] = {
            "brainstem_aras_proxy": (
                "Proxy for ascending reticular activating circuitry whose inhibition produces sedation, hypnosis, and coma risk."
            ),
            "amygdala": (
                "Limbic anxiolysis node reflecting increased inhibitory tone in threat/anxiety circuitry."
            ),
            "hippocampus": (
                "Memory-encoding node capturing amnestic effects of intoxication."
            ),
            "pfc_control": (
                "Proxy for prefrontal executive circuitry governing concentration, judgment, and impulse control."
            ),
            "cerebellum_proxy": (
                "Motor-coordination proxy contributing to ataxia and dysarthria."
            ),
            "basal_ganglia_proxy": (
                "Motor sequencing and psychomotor-control proxy contributing to incoordination and slowed responding."
            ),
            "ventral_striatum_proxy": (
                "Mesolimbic reward proxy used conservatively for reinforcement and dependence vulnerability."
            ),
        }
        self.proxy_regions = {
            "brainstem_aras_proxy",
            "pfc_control",
            "cerebellum_proxy",
            "basal_ganglia_proxy",
            "ventral_striatum_proxy",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_sha_dose_load",
                "target": "gaba_a_potentiation",
                "relation": "larger acute sedative exposure increases GABA-A potentiation",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "pharmacokinetic_pharmacodynamic_sensitivity",
                "target": "gaba_a_potentiation",
                "relation": "greater sensitivity amplifies receptor-level sedative effect",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "age_developmental_vulnerability",
                "target": "diffuse_cns_inhibition",
                "relation": "developmental or age vulnerability magnifies CNS depressive burden",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "medical_psychiatric_burden",
                "target": "diffuse_cns_inhibition",
                "relation": "medical or psychiatric burden shapes and often worsens intoxication phenomenology",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "gaba_a_potentiation",
                "target": "diffuse_cns_inhibition",
                "relation": "enhanced GABAergic signaling produces widespread neuronal dampening",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "diffuse_cns_inhibition",
                "target": "aras_suppression",
                "relation": "broad CNS depression suppresses arousal systems in the brainstem",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "diffuse_cns_inhibition",
                "target": "limbic_anxiolytic_inhibition",
                "relation": "increased inhibitory tone in limbic circuitry produces anxiolysis",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "diffuse_cns_inhibition",
                "target": "hippocampal_encoding_failure",
                "relation": "hippocampal encoding is disrupted during intoxication",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "diffuse_cns_inhibition",
                "target": "cerebello_basal_motor_suppression",
                "relation": "motor coordination circuitry is suppressed by sedative burden",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "diffuse_cns_inhibition",
                "target": "prefrontal_cognitive_control_failure",
                "relation": "cortical slowing weakens concentration, judgment, and executive control",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "acute_sha_dose_load",
                "target": "aras_suppression",
                "relation": "higher doses push intoxication toward hypnotic and unconscious states",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "acute_sha_dose_load",
                "target": "hippocampal_encoding_failure",
                "relation": "greater intoxication intensity worsens amnestic burden",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "acute_sha_dose_load",
                "target": "cerebello_basal_motor_suppression",
                "relation": "dose escalation worsens ataxia, dysarthria, and coordination failure",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "acute_sha_dose_load",
                "target": "prefrontal_cognitive_control_failure",
                "relation": "greater intoxication directly worsens cortical cognitive slowing",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "genetic_addiction_liability",
                "target": "mesolimbic_reinforcement_liability",
                "relation": "heritability of addiction risk increases sensitivity to reinforcing medication effects",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "impulsivity_neuroticism_trait",
                "target": "mesolimbic_reinforcement_liability",
                "relation": "trait impulsivity or neuroticism can increase maladaptive sedative use vulnerability",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "medical_psychiatric_burden",
                "target": "mesolimbic_reinforcement_liability",
                "relation": "comorbid anxiety or depression can raise the appeal of sedative medication effects",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "chronic_sha_exposure",
                "target": "gaba_receptor_neuroadaptation",
                "relation": "prolonged agonism drives receptor downregulation or subunit change",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "gaba_receptor_neuroadaptation",
                "target": "addiction_related_plasticity",
                "relation": "receptor adaptation contributes to longer-term dependence-related plasticity",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "chronic_sha_exposure",
                "target": "addiction_related_plasticity",
                "relation": "repeated exposure promotes lasting compulsive-use related plasticity",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_reinforcement_liability",
                "target": "addiction_related_plasticity",
                "relation": "stronger reinforcement liability supports sensitization and compulsive use",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "limbic_anxiolytic_inhibition",
                "target": "amygdala",
                "relation": "limbic inhibition is expressed in amygdala-centered anxiety circuitry",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "hippocampal_encoding_failure",
                "target": "hippocampus",
                "relation": "amnestic intoxication burden is expressed in hippocampal memory systems",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "prefrontal_cognitive_control_failure",
                "target": "pfc_control",
                "relation": "cognitive slowing and loss of judgment are expressed in prefrontal control circuitry",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "cerebello_basal_motor_suppression",
                "target": "cerebellum_proxy",
                "relation": "suppressed cerebellar coordination contributes to ataxic intoxication",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "cerebello_basal_motor_suppression",
                "target": "basal_ganglia_proxy",
                "relation": "suppressed basal-ganglia motor sequencing contributes to dysarthric and slowed intoxication",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "aras_suppression",
                "target": "brainstem_aras_proxy",
                "relation": "brainstem arousal-system suppression drives sedative depth",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_reinforcement_liability",
                "target": "ventral_striatum_proxy",
                "relation": "reward-system vulnerability is represented conservatively by a ventral-striatal proxy",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "brainstem_aras_proxy",
                "target": "sedation_hypnosis",
                "relation": "suppression of arousal circuitry produces sedation and hypnosis",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "amygdala",
                "target": "anxiolysis",
                "relation": "limbic inhibition contributes to reduced anxiety",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "anterograde_amnesia",
                "relation": "hippocampal encoding failure drives amnestic intoxication",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "motor_incoordination",
                "relation": "cerebellar suppression produces ataxia and coordination loss",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "basal_ganglia_proxy",
                "target": "motor_incoordination",
                "relation": "basal-ganglia motor suppression contributes to dysarthria and psychomotor slowing",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "cognitive_impairment",
                "relation": "prefrontal dysfunction slows thinking and concentration",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "impaired_judgment_impulse_control",
                "relation": "prefrontal impairment weakens judgment and behavioral inhibition",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "sedation_hypnosis",
                "target": "deep_intoxication_coma_risk",
                "relation": "deeper sedation progresses toward anesthesia and coma",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "addiction_related_plasticity",
                "target": "tolerance_dependence_liability",
                "relation": "plasticity changes support compulsive use and dependence progression",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "gaba_receptor_neuroadaptation",
                "target": "tolerance_dependence_liability",
                "relation": "receptor adaptation underlies tolerance and withdrawal liability",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "ventral_striatum_proxy",
                "target": "tolerance_dependence_liability",
                "relation": "reinforcement vulnerability supports transition toward substance use disorder",
                "sha_intoxication_change": "increased",
            },
            {
                "source": "non_gaba_anxiolytic_context",
                "target": "gaba_a_potentiation",
                "relation": "non-GABA anxiolysis reduces reliance on classic sedative receptor potentiation",
                "sha_intoxication_change": "decreased",
            },
            {
                "source": "non_gaba_anxiolytic_context",
                "target": "sedation_hypnosis",
                "relation": "serotonergic anxiolysis can occur with less sedation than classic sedatives",
                "sha_intoxication_change": "decreased",
            },
            {
                "source": "non_gaba_anxiolytic_context",
                "target": "cognitive_impairment",
                "relation": "non-GABA anxiolytic mechanisms can lessen classic sedative cognitive slowing",
                "sha_intoxication_change": "decreased",
            },
            {
                "source": "non_gaba_anxiolytic_context",
                "target": "tolerance_dependence_liability",
                "relation": "non-benzodiazepine anxiolysis reduces classic sedative dependence pressure",
                "sha_intoxication_change": "decreased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}

        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame(self.edge_table)
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    @staticmethod
    def _normalize_label_text(text: Any) -> str:
        s = str(text).lower().strip()
        for token in [
            " left",
            " right",
            " (pacc)",
            " (sacc)",
            " (acc)",
            " (ofc)",
            " (insula)",
            " (amygdala)",
            " (hippocampus)",
            " proxy",
        ]:
            s = s.replace(token, "")
        return " ".join(s.split())

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def _modality_candidates(self, kind: str) -> List[Any]:
        candidates: List[Any] = []
        try:
            if kind == "receptor":
                candidates.append(siibra.features.molecular.ReceptorDensityFingerprint)
            elif kind == "gene":
                candidates.append(siibra.features.molecular.GeneExpressions)
            elif kind == "connectivity":
                candidates.append(siibra.features.connectivity.StreamlineCounts)
        except Exception:
            pass

        if kind == "receptor":
            candidates.append("receptor density fingerprint")
        elif kind == "gene":
            candidates.append("gene expressions")
        elif kind == "connectivity":
            candidates.append("StreamlineCounts")
        return candidates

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
        matches: List[Any] = []
        try:
            matches = list(
                self.atlas.find_regions(
                    query,
                    all_versions=False,
                    filter_children=False,
                    find_topmost=False,
                )
            )
        except Exception:
            try:
                matches = list(self.parcellation.find(query))
            except Exception:
                matches = []

        out: List[Any] = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if "julich" in str(parc_name).lower() or self._name_of(self.parcellation) == str(parc_name):
                out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {
            "amygdala",
            "hippocampus",
            "brainstem",
            "cerebellum",
            "basal ganglia",
            "prefrontal cortex",
            "striatum",
        } else 0
        proxy_penalty = 1 if "ventral striatum" in name or "reticular" in name else 0
        return (left_bonus, right_penalty, generic_penalty, proxy_penalty)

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
                if hasattr(self.parcellation, "get_region"):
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

    def _point_to_tuple(self, point: Any) -> Optional[Tuple[float, float, float]]:
        if point is None:
            return None
        for attr in ("coordinate", "coordinates", "xyz"):
            value = getattr(point, attr, None)
            if value is not None:
                try:
                    return tuple(float(x) for x in value)  # type: ignore[arg-type]
                except Exception:
                    pass
        try:
            return tuple(float(x) for x in point)  # type: ignore[arg-type]
        except Exception:
            return None

    def _main_component(self, region: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float]]:
        props = self._spatial_props_list(region)
        if not props:
            return None, None
        main = max(props, key=lambda p: getattr(p, "volume", 0.0) or 0.0)
        centroid_xyz = self._point_to_tuple(getattr(main, "centroid", None))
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
                df = feat.data.copy()
                if isinstance(df, pd.Series):
                    df = df.to_frame(name="value")
                if not isinstance(df, pd.DataFrame):
                    continue
                df = df.reset_index()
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
            if not isinstance(df, pd.DataFrame) or df.empty:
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
                    pass
            return df.reset_index(drop=True)
        return pd.DataFrame()

    @staticmethod
    def _first_dataframe(value: Any) -> Optional[pd.DataFrame]:
        if isinstance(value, pd.DataFrame):
            return value.copy()
        if isinstance(value, pd.Series):
            return value.to_frame()
        return None

    def _mean_connectivity_from_compound(self, compound: Any) -> pd.DataFrame:
        frames: List[pd.DataFrame] = []
        try:
            direct = self._first_dataframe(getattr(compound, "data", None))
            if direct is not None:
                return direct
        except Exception:
            pass

        try:
            iterable: Iterable[Any] = compound[: self.connectivity_subjects_to_average]
        except Exception:
            iterable = []
            try:
                iterable = [compound[i] for i in range(self.connectivity_subjects_to_average)]
            except Exception:
                iterable = []

        for element in iterable:
            try:
                df = self._first_dataframe(getattr(element, "data", None))
                if df is not None and not df.empty:
                    frames.append(df)
            except Exception:
                continue

        if not frames:
            return pd.DataFrame()
        if len(frames) == 1:
            return frames[0]

        try:
            total = frames[0].astype(float).copy()
            for df in frames[1:]:
                total = total.add(df.astype(float), fill_value=0.0)
            return total / float(len(frames))
        except Exception:
            return frames[0]

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next(
            (f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort),
            feats[0],
        )
        self._connectivity_matrix = self._mean_connectivity_from_compound(compound)
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = self._name_of(region)
        region_norm = self._normalize_label_text(region_name)

        for label in labels:
            if self._name_of(label) == region_name:
                return label

        exactish = []
        fuzzy = []
        for label in labels:
            label_name = self._name_of(label)
            label_norm = self._normalize_label_text(label_name)
            if label_norm == region_norm:
                exactish.append(label)
            elif region_norm in label_norm or label_norm in region_norm:
                fuzzy.append(label)

        pool = exactish if exactish else fuzzy
        if not pool:
            return None
        return sorted(pool, key=lambda x: self._region_rank(x))[0]

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        row_label = self._match_region_label(list(matrix.index), region)
        col_label = self._match_region_label(list(matrix.columns), region)
        label = row_label if row_label is not None else col_label
        axis = "index" if row_label is not None else "columns"
        if label is None:
            return pd.DataFrame()

        try:
            series = matrix.loc[label] if axis == "index" else matrix[label]
            if not isinstance(series, pd.Series):
                return pd.DataFrame()
            df = series.dropna().sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != self._name_of(region)].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        pairs: List[Tuple[str, Any]] = []
        for key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
            if label is not None:
                pairs.append((key, label))

        if not pairs:
            return pd.DataFrame()

        labels = [label for _, label in pairs]
        keys = [key for key, _ in pairs]
        try:
            sub = matrix.loc[labels, labels].copy()
            sub.index = keys
            sub.columns = keys
            return sub
        except Exception:
            return pd.DataFrame()

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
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
                    "region_role": None,
                    "atlas_region": None,
                    "region_identifier": None,
                    "centroid_mni": None,
                    "volume_mm3": None,
                    "feature_summary": None,
                }
            )

        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            description = self.region_node_descriptions.get(key, "Atlas-backed circuit node")
            region_role = "proxy" if key in self.proxy_regions else "atlas_backed"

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
                        "description": f"{description} (unresolved in this environment)",
                        "region_role": region_role,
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
                    "label": self._name_of(region),
                    "node_type": "region",
                    "description": description,
                    "region_role": region_role,
                    "atlas_region": self._name_of(region),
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
                    "region_role": None,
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
                    "region_role": None,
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
        acute_sha_dose_load: float = 0.50,
        pharmacokinetic_pharmacodynamic_sensitivity: float = 0.50,
        age_developmental_vulnerability: float = 0.50,
        medical_psychiatric_burden: float = 0.50,
        chronic_sha_exposure: float = 0.50,
        genetic_addiction_liability: float = 0.50,
        impulsivity_neuroticism_trait: float = 0.50,
        non_gaba_anxiolytic_context: float = 0.20,
    ) -> Dict[str, pd.Series]:
        """
        Transparent one-pass simulator on normalized 0..1 inputs.

        The order is:
        inputs -> latent biology -> regional state -> symptoms -> phenotypes

        These are not probabilities, diagnoses, or treatment predictions.
        They are interpretable scaffold scores reflecting chapter logic.
        """
        c = self._clip01

        inputs = pd.Series(
            {
                "acute_sha_dose_load": c(acute_sha_dose_load),
                "pharmacokinetic_pharmacodynamic_sensitivity": c(pharmacokinetic_pharmacodynamic_sensitivity),
                "age_developmental_vulnerability": c(age_developmental_vulnerability),
                "medical_psychiatric_burden": c(medical_psychiatric_burden),
                "chronic_sha_exposure": c(chronic_sha_exposure),
                "genetic_addiction_liability": c(genetic_addiction_liability),
                "impulsivity_neuroticism_trait": c(impulsivity_neuroticism_trait),
                "non_gaba_anxiolytic_context": c(non_gaba_anxiolytic_context),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["gaba_a_potentiation"] = c(
            0.44 * inputs["acute_sha_dose_load"]
            + 0.26 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.10 * inputs["age_developmental_vulnerability"]
            + 0.08 * inputs["medical_psychiatric_burden"]
            - 0.28 * inputs["non_gaba_anxiolytic_context"]
        )
        latents["diffuse_cns_inhibition"] = c(
            0.48 * latents["gaba_a_potentiation"]
            + 0.18 * inputs["acute_sha_dose_load"]
            + 0.16 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.10 * inputs["age_developmental_vulnerability"]
            + 0.08 * inputs["medical_psychiatric_burden"]
        )
        latents["aras_suppression"] = c(
            0.50 * latents["diffuse_cns_inhibition"]
            + 0.22 * inputs["acute_sha_dose_load"]
            + 0.12 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.08 * inputs["age_developmental_vulnerability"]
        )
        latents["limbic_anxiolytic_inhibition"] = c(
            0.46 * latents["gaba_a_potentiation"]
            + 0.20 * latents["diffuse_cns_inhibition"]
            + 0.16 * inputs["acute_sha_dose_load"]
            + 0.14 * inputs["non_gaba_anxiolytic_context"]
        )
        latents["hippocampal_encoding_failure"] = c(
            0.46 * latents["diffuse_cns_inhibition"]
            + 0.22 * inputs["acute_sha_dose_load"]
            + 0.14 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.10 * inputs["age_developmental_vulnerability"]
        )
        latents["cerebello_basal_motor_suppression"] = c(
            0.44 * latents["diffuse_cns_inhibition"]
            + 0.24 * inputs["acute_sha_dose_load"]
            + 0.12 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.08 * inputs["medical_psychiatric_burden"]
        )
        latents["prefrontal_cognitive_control_failure"] = c(
            0.40 * latents["diffuse_cns_inhibition"]
            + 0.18 * inputs["acute_sha_dose_load"]
            + 0.16 * inputs["medical_psychiatric_burden"]
            + 0.12 * inputs["age_developmental_vulnerability"]
            + 0.06 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            - 0.12 * inputs["non_gaba_anxiolytic_context"]
        )
        latents["mesolimbic_reinforcement_liability"] = c(
            0.34 * inputs["genetic_addiction_liability"]
            + 0.20 * inputs["chronic_sha_exposure"]
            + 0.18 * inputs["impulsivity_neuroticism_trait"]
            + 0.14 * inputs["medical_psychiatric_burden"]
            + 0.06 * inputs["acute_sha_dose_load"]
            - 0.10 * inputs["non_gaba_anxiolytic_context"]
        )
        latents["gaba_receptor_neuroadaptation"] = c(
            0.52 * inputs["chronic_sha_exposure"]
            + 0.20 * inputs["genetic_addiction_liability"]
            + 0.10 * inputs["acute_sha_dose_load"]
            + 0.08 * inputs["medical_psychiatric_burden"]
        )
        latents["addiction_related_plasticity"] = c(
            0.34 * latents["gaba_receptor_neuroadaptation"]
            + 0.28 * latents["mesolimbic_reinforcement_liability"]
            + 0.20 * inputs["chronic_sha_exposure"]
            + 0.08 * inputs["impulsivity_neuroticism_trait"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["brainstem_aras_proxy"] = c(
            0.56 * latents["aras_suppression"]
            + 0.18 * latents["diffuse_cns_inhibition"]
            + 0.12 * inputs["acute_sha_dose_load"]
        )
        regional_state["amygdala"] = c(
            0.58 * latents["limbic_anxiolytic_inhibition"]
            + 0.16 * latents["diffuse_cns_inhibition"]
            + 0.10 * inputs["non_gaba_anxiolytic_context"]
        )
        regional_state["hippocampus"] = c(
            0.60 * latents["hippocampal_encoding_failure"]
            + 0.14 * latents["diffuse_cns_inhibition"]
            + 0.10 * inputs["acute_sha_dose_load"]
        )
        regional_state["pfc_control"] = c(
            0.60 * latents["prefrontal_cognitive_control_failure"]
            + 0.14 * latents["diffuse_cns_inhibition"]
            + 0.10 * inputs["medical_psychiatric_burden"]
        )
        regional_state["cerebellum_proxy"] = c(
            0.56 * latents["cerebello_basal_motor_suppression"]
            + 0.14 * inputs["acute_sha_dose_load"]
            + 0.10 * latents["diffuse_cns_inhibition"]
        )
        regional_state["basal_ganglia_proxy"] = c(
            0.50 * latents["cerebello_basal_motor_suppression"]
            + 0.18 * inputs["acute_sha_dose_load"]
            + 0.10 * inputs["medical_psychiatric_burden"]
        )
        regional_state["ventral_striatum_proxy"] = c(
            0.52 * latents["mesolimbic_reinforcement_liability"]
            + 0.24 * latents["addiction_related_plasticity"]
            + 0.10 * inputs["chronic_sha_exposure"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["anxiolysis"] = c(
            0.52 * regional_state["amygdala"]
            + 0.14 * latents["limbic_anxiolytic_inhibition"]
            + 0.18 * inputs["non_gaba_anxiolytic_context"]
            + 0.06 * inputs["acute_sha_dose_load"]
        )
        symptoms["sedation_hypnosis"] = c(
            0.46 * regional_state["brainstem_aras_proxy"]
            + 0.24 * latents["diffuse_cns_inhibition"]
            + 0.12 * inputs["acute_sha_dose_load"]
            + 0.08 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            - 0.18 * inputs["non_gaba_anxiolytic_context"]
        )
        symptoms["anterograde_amnesia"] = c(
            0.56 * regional_state["hippocampus"]
            + 0.20 * latents["diffuse_cns_inhibition"]
            + 0.10 * inputs["acute_sha_dose_load"]
        )
        symptoms["motor_incoordination"] = c(
            0.30 * regional_state["cerebellum_proxy"]
            + 0.28 * regional_state["basal_ganglia_proxy"]
            + 0.18 * latents["diffuse_cns_inhibition"]
            + 0.08 * inputs["acute_sha_dose_load"]
        )
        symptoms["cognitive_impairment"] = c(
            0.46 * regional_state["pfc_control"]
            + 0.24 * latents["diffuse_cns_inhibition"]
            + 0.10 * inputs["medical_psychiatric_burden"]
            + 0.06 * inputs["age_developmental_vulnerability"]
            - 0.16 * inputs["non_gaba_anxiolytic_context"]
        )
        symptoms["impaired_judgment_impulse_control"] = c(
            0.42 * regional_state["pfc_control"]
            + 0.28 * symptoms["cognitive_impairment"]
            + 0.10 * inputs["acute_sha_dose_load"]
            + 0.08 * inputs["impulsivity_neuroticism_trait"]
        )
        symptoms["deep_intoxication_coma_risk"] = c(
            0.38 * symptoms["sedation_hypnosis"]
            + 0.32 * regional_state["brainstem_aras_proxy"]
            + 0.10 * inputs["acute_sha_dose_load"]
            + 0.10 * inputs["pharmacokinetic_pharmacodynamic_sensitivity"]
            + 0.06 * inputs["age_developmental_vulnerability"]
        )
        symptoms["tolerance_dependence_liability"] = c(
            0.28 * latents["gaba_receptor_neuroadaptation"]
            + 0.28 * latents["addiction_related_plasticity"]
            + 0.18 * regional_state["ventral_striatum_proxy"]
            + 0.16 * inputs["chronic_sha_exposure"]
            + 0.06 * inputs["genetic_addiction_liability"]
            - 0.12 * inputs["non_gaba_anxiolytic_context"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["classic_sha_intoxication_profile"] = c(
            self._mean(
                [
                    symptoms["sedation_hypnosis"],
                    symptoms["cognitive_impairment"],
                    symptoms["motor_incoordination"],
                ]
            )
        )
        phenotypes["amnestic_intoxication_profile"] = c(
            self._mean(
                [
                    symptoms["anterograde_amnesia"],
                    symptoms["sedation_hypnosis"],
                    symptoms["impaired_judgment_impulse_control"],
                ]
            )
        )
        phenotypes["ataxic_dysarthric_profile"] = c(
            self._mean(
                [
                    symptoms["motor_incoordination"],
                    symptoms["cognitive_impairment"],
                    regional_state["cerebellum_proxy"],
                ]
            )
        )
        phenotypes["high_dose_coma_profile"] = c(
            self._mean(
                [
                    symptoms["deep_intoxication_coma_risk"],
                    symptoms["sedation_hypnosis"],
                    regional_state["brainstem_aras_proxy"],
                ]
            )
        )
        phenotypes["dependence_transition_profile"] = c(
            self._mean(
                [
                    symptoms["tolerance_dependence_liability"],
                    latents["gaba_receptor_neuroadaptation"],
                    regional_state["ventral_striatum_proxy"],
                ]
            )
        )
        phenotypes["non_gaba_anxiolysis_contrast"] = c(
            0.42 * inputs["non_gaba_anxiolytic_context"]
            + 0.26 * symptoms["anxiolysis"]
            - 0.24 * symptoms["sedation_hypnosis"]
            - 0.10 * symptoms["cognitive_impairment"]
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

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in getattr(assignments, "columns", []):
                return assignments.sort_values(candidate, ascending=False).reset_index(drop=True)
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str) -> Optional[Any]:
        region = self.region_objects.get(node_key)
        if region is None:
            return None
        try:
            return region.get_regional_mask(self.space, maptype="labelled")
        except Exception:
            try:
                return region.get_regional_mask(self.space)
            except Exception:
                return None


if __name__ == "__main__":
    pd.set_option("display.max_columns", 12)
    pd.set_option("display.width", 170)

    model = SedativeHypnoticOrAnxiolyticIntoxicationModel()
    built = model.build()

    print("\n=== Nodes ===")
    print(
        built["nodes"][
            [
                "key",
                "node_type",
                "region_role",
                "atlas_region",
                "feature_summary",
            ]
        ].to_string(index=False)
    )

    print("\n=== Edges ===")
    print(built["edges"].to_string(index=False))

    print("\n=== Region suggestions for 'hippocampus' ===")
    print(model.suggest_regions("hippocampus").head(10).to_string(index=False))

    for key in [
        "brainstem_aras_proxy",
        "amygdala",
        "hippocampus",
        "pfc_control",
        "cerebellum_proxy",
        "basal_ganglia_proxy",
        "ventral_striatum_proxy",
    ]:
        print(f"\n=== Region evidence: {key} ===")
        if key in built["regions"]:
            region = built["regions"][key]
            print("Resolved region:", getattr(region, "name", region))
        else:
            print("Resolved region: None")
        print("Receptors:")
        rec = built["receptors"].get(key, pd.DataFrame())
        print(rec.head(10).to_string(index=False) if not rec.empty else "<no receptor table>")
        print("Genes:")
        gene = built["genes"].get(key, pd.DataFrame())
        print(gene.head(10).to_string(index=False) if not gene.empty else "<no gene table>")
        print("Connectivity profile:")
        conn = built["connectivity_profiles"].get(key, pd.DataFrame())
        print(conn.head(10).to_string(index=False) if not conn.empty else "<no connectivity profile>")

    print("\n=== Circuit connectivity among resolved nodes ===")
    cmat = built["circuit_connectivity"]
    print(cmat.to_string() if not cmat.empty else "<no circuit connectivity matrix>")

    simulation = model.simulate(
        acute_sha_dose_load=0.86,
        pharmacokinetic_pharmacodynamic_sensitivity=0.72,
        age_developmental_vulnerability=0.58,
        medical_psychiatric_burden=0.54,
        chronic_sha_exposure=0.63,
        genetic_addiction_liability=0.60,
        impulsivity_neuroticism_trait=0.52,
        non_gaba_anxiolytic_context=0.10,
    )

    print("\n=== Simulated inputs ===")
    print(simulation["inputs"].to_string())
    print("\n=== Simulated latents ===")
    print(simulation["latents"].to_string())
    print("\n=== Simulated regional state ===")
    print(simulation["regional_state"].to_string())
    print("\n=== Simulated symptoms ===")
    print(simulation["symptoms"].to_string())
    print("\n=== Simulated phenotypes ===")
    print(simulation["phenotypes"].to_string())

    # Optional coordinate assignment example:
    # assignments = model.assign_mni_point((-6.0, -18.0, -10.0))
    # print(assignments.head(10).to_string(index=False))
