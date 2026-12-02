# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Factitious Disorder siibra scaffold
==================================

Research scaffold that translates a narrative chapter on Factitious Disorder
into an atlas-grounded mechanistic model using siibra.

This script is intentionally conservative:
- it keeps the most speculative parts of the chapter as latent biology rather
  than forcing them into specific parcels,
- it uses explicit proxy nodes where the chapter is systems-level,
- it treats the chapter's reward, trauma, inflammatory, and self-representation
  claims as a mechanistic interpretation rather than a validated disease model,
- it tolerates missing receptor, gene, and connectivity features without
  crashing.

This is a research scaffold, not a diagnostic or treatment tool.
"""

import warnings
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "This scaffold requires the 'siibra' package. "
        "Install it in your environment before running the script."
    ) from exc


DEFAULT_GENE_PANEL = [
    "DRD2",
    "SLC6A3",
    "COMT",
    "BDNF",
    "SLC6A4",
    "HTR2A",
    "FKBP5",
    "NR3C1",
    "OXTR",
    "MAOA",
    "IL6",
    "TNF",
]


class FactitiousDisorderModel:
    """
    Atlas-grounded mechanistic scaffold for Factitious Disorder.

    Chapter translation choices
    ---------------------------
    Inputs
        - trauma history
        - chronic stress load
        - patient-role reward reinforcement
        - negative affectivity trait load
        - impulsivity trait load
        - rejection sensitivity trait load
        - inflammatory / immune load
        - baseline somatic malaise
        - depression / anxiety burden
        - regulation support (generic protective scaffold input)

    Latent biology
        - dopaminergic sick-role wanting
        - frontolimbic affect dysregulation
        - inflammatory sickness bias
        - trauma-memory / context bias
        - self-awareness distortion
        - executive monitoring weakness
        - maladaptive illness enactment

    Regions / proxies
        - ventral striatum reward proxy
        - prefrontal control proxy
        - amygdala
        - hippocampus
        - anterior cingulate cortex
        - insula interoception proxy
        - parietal body representation proxy

    Symptoms
        - compulsive illness feigning
        - care-seeking compulsivity
        - emotional dysregulation
        - somatic preoccupation
        - impaired insight
        - self-endangering illness behavior

    Notes
    -----
    The chapter explicitly states that biological work on Factitious Disorder is
    sparse and partly speculative. This scaffold reflects that uncertainty by
    keeping dopamine reward, inflammation, trauma-linked dysregulation, and
    self-representation disturbance as transparent latent nodes. A generic
    `regulation_support` input is included as a protective scaffold variable for
    simulation clarity; it is not meant as a claim of an established
    FD-specific biological treatment.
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

        self.region_candidates: Dict[str, List[str]] = {
            "ventral_striatum_reward_proxy": [
                "nucleus accumbens",
                "ventral striatum",
                "caudate",
                "putamen",
                "BST (Bed Nucleus) left",
            ],
            "pfc_control_proxy": [
                "Area Fp2 (FPole) left",
                "Area Fo3 (OFC) left",
                "Area Fo1 (OFC) left",
                "Area Fp1 (FPole) left",
                "prefrontal cortex",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala",
            ],
            "hippocampus": [
                "CA1 (Hippocampus) left",
                "CA3 (Hippocampus) left",
                "DG (Hippocampus) left",
                "HC-Subiculum (Hippocampus) left",
                "hippocampus",
            ],
            "acc": [
                "Area p32 (pACC) left",
                "Area s32 (sACC) left",
                "Area 33 (ACC) left",
                "Area s24 (sACC) left",
                "anterior cingulate cortex",
            ],
            "insula_interoception_proxy": [
                "Area Id1 (Insula) left",
                "Area Id2 (Insula) left",
                "Area Ia1 (Insula) left",
                "Area Id3 (Insula) left",
                "insula",
            ],
            "parietal_body_representation_proxy": [
                "Area PFt (IPL) left",
                "Area PF (IPL) left",
                "Area PGp (IPL) left",
                "Area PFm (IPL) left",
                "Area 7A (SPL) left",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "ventral_striatum_reward_proxy": (
                "Conservative proxy for the chapter's nucleus accumbens / ventral "
                "striatal reward node that may reinforce the sick role."
            ),
            "pfc_control_proxy": (
                "Conservative prefrontal-control proxy for executive monitoring, "
                "deception-related planning, and top-down regulation of affect."
            ),
            "amygdala": (
                "Atlas-backed limbic threat and affective salience node emphasized by "
                "the trauma-linked frontolimbic account."
            ),
            "hippocampus": (
                "Atlas-backed memory-context node reflecting trauma-linked memory and "
                "contextual processing contributions."
            ),
            "acc": (
                "Atlas-backed anterior cingulate node relevant to conflict monitoring, "
                "emotion regulation, and self-referential distress."
            ),
            "insula_interoception_proxy": (
                "Proxy for interoception and sickness-feeling circuitry implicated by "
                "the chapter's somatic malaise and immune-brain discussion."
            ),
            "parietal_body_representation_proxy": (
                "Proxy for body representation circuitry supporting distorted bodily "
                "self-models or symptom focus."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "trauma_history": (
                "History of trauma, a major risk factor linked in the chapter to "
                "amygdala-prefrontal disconnection and later emotional dysregulation."
            ),
            "chronic_stress_load": (
                "Persistent stress burden that can amplify inflammation, affective "
                "instability, and maladaptive coping."
            ),
            "patient_role_reward_reinforcement": (
                "Degree to which attention, care, and validation from the patient role "
                "act as strong reinforcers."
            ),
            "negative_affectivity_trait_load": (
                "Inherited or trait-like tendency toward intense negative affect and "
                "distress sensitivity."
            ),
            "impulsivity_trait_load": (
                "Trait impulsivity and behavioral dyscontrol that may increase risky or "
                "self-damaging illness enactment."
            ),
            "rejection_sensitivity_trait_load": (
                "Heightened sensitivity to interpersonal rejection or invalidation."
            ),
            "inflammatory_immune_load": (
                "Inflammatory or immune activation burden contributing to sickness "
                "behavior or generalized malaise."
            ),
            "baseline_somatic_malaise": (
                "Ongoing subjective bodily malaise that can provide a somatic substrate "
                "for symptom focus."
            ),
            "depression_anxiety_burden": (
                "Current depression / anxiety comorbidity burden associated with FD in "
                "the chapter."
            ),
            "regulation_support": (
                "Generic protective support improving regulation, containment, and "
                "non-illness-based coping."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "dopaminergic_sick_role_wanting": (
                "Reward-linked motivational wanting for the sick role, modeled after the "
                "chapter's behavioral-addiction analogy."
            ),
            "frontolimbic_affect_dysregulation": (
                "Trauma-linked disruption of prefrontal-limbic regulation producing "
                "unstable affect and poor top-down control."
            ),
            "inflammatory_sickness_bias": (
                "Immune-brain driven sickness bias contributing to malaise, fatigue-like "
                "experience, and symptom salience."
            ),
            "trauma_memory_context_bias": (
                "Trauma-linked hippocampal-limbic memory / context bias that can make "
                "distress more difficult to organize coherently."
            ),
            "self_awareness_distortion": (
                "Distorted self-awareness and bodily self-model inferred from the "
                "chapter's self-representation discussion."
            ),
            "executive_monitoring_weakness": (
                "Weak top-down monitoring, insight, and self-correction in the face of "
                "strong emotional or reward pressures."
            ),
            "maladaptive_illness_enactment": (
                "Convergence of reward reinforcement, dysregulated affect, somatic bias, "
                "and weak monitoring into illness-feigning behavior."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "compulsive_illness_feigning": (
                "Persistent or compulsive production / exaggeration of illness behavior."
            ),
            "care_seeking_compulsivity": (
                "Compulsive drive to seek care, attention, or validation through the "
                "patient role."
            ),
            "emotional_dysregulation": (
                "Affective lability, poorly regulated distress, and unstable internal "
                "states."
            ),
            "somatic_preoccupation": (
                "Marked focus on bodily symptoms, bodily threat, or feeling unwell."
            ),
            "impaired_insight": (
                "Reduced self-reflective insight into the maladaptive nature of the "
                "illness behavior."
            ),
            "self_endangering_illness_behavior": (
                "Risk of self-injurious, medically risky, or escalating factitious "
                "behavior in pursuit of the sick role."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "trauma_history",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "trauma disrupts amygdala-prefrontal regulation",
                "fd_change": "increased",
            },
            {
                "source": "trauma_history",
                "target": "trauma_memory_context_bias",
                "relation": "trauma loads hippocampal-limbic memory and context bias",
                "fd_change": "increased",
            },
            {
                "source": "chronic_stress_load",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "persistent stress worsens affective dysregulation",
                "fd_change": "increased",
            },
            {
                "source": "chronic_stress_load",
                "target": "inflammatory_sickness_bias",
                "relation": "stress can maintain a pro-inflammatory state",
                "fd_change": "increased",
            },
            {
                "source": "patient_role_reward_reinforcement",
                "target": "dopaminergic_sick_role_wanting",
                "relation": "care and validation reinforce the sick role via reward circuitry",
                "fd_change": "increased",
            },
            {
                "source": "negative_affectivity_trait_load",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "negative affectivity raises emotional instability",
                "fd_change": "increased",
            },
            {
                "source": "negative_affectivity_trait_load",
                "target": "self_awareness_distortion",
                "relation": "trait dysphoria increases unstable self-appraisal",
                "fd_change": "increased",
            },
            {
                "source": "impulsivity_trait_load",
                "target": "executive_monitoring_weakness",
                "relation": "impulsivity weakens monitoring and behavioral restraint",
                "fd_change": "increased",
            },
            {
                "source": "impulsivity_trait_load",
                "target": "maladaptive_illness_enactment",
                "relation": "impulsivity raises risk of enacted illness behavior",
                "fd_change": "increased",
            },
            {
                "source": "rejection_sensitivity_trait_load",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "rejection sensitivity amplifies interpersonal distress signals",
                "fd_change": "increased",
            },
            {
                "source": "rejection_sensitivity_trait_load",
                "target": "dopaminergic_sick_role_wanting",
                "relation": "interpersonal pain can increase motivational pull toward care-seeking reinforcement",
                "fd_change": "increased",
            },
            {
                "source": "inflammatory_immune_load",
                "target": "inflammatory_sickness_bias",
                "relation": "immune activation contributes to sickness-behavior substrate",
                "fd_change": "increased",
            },
            {
                "source": "baseline_somatic_malaise",
                "target": "inflammatory_sickness_bias",
                "relation": "persistent malaise strengthens sickness-state interpretation",
                "fd_change": "increased",
            },
            {
                "source": "baseline_somatic_malaise",
                "target": "self_awareness_distortion",
                "relation": "ongoing bodily discomfort biases self-representation toward illness",
                "fd_change": "increased",
            },
            {
                "source": "depression_anxiety_burden",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "comorbid mood and anxiety symptoms worsen affect regulation",
                "fd_change": "increased",
            },
            {
                "source": "depression_anxiety_burden",
                "target": "self_awareness_distortion",
                "relation": "mood burden can intensify unstable self-experience",
                "fd_change": "increased",
            },
            {
                "source": "regulation_support",
                "target": "frontolimbic_affect_dysregulation",
                "relation": "support improves top-down regulation and containment",
                "fd_change": "decreased",
            },
            {
                "source": "regulation_support",
                "target": "executive_monitoring_weakness",
                "relation": "support strengthens monitoring and self-correction",
                "fd_change": "decreased",
            },
            {
                "source": "regulation_support",
                "target": "maladaptive_illness_enactment",
                "relation": "support reduces reliance on illness behavior as coping",
                "fd_change": "decreased",
            },
            {
                "source": "dopaminergic_sick_role_wanting",
                "target": "ventral_striatum_reward_proxy",
                "relation": "loads reward circuitry involved in wanting the patient role",
                "fd_change": "increased",
            },
            {
                "source": "frontolimbic_affect_dysregulation",
                "target": "amygdala",
                "relation": "raises limbic threat and affective reactivity",
                "fd_change": "increased",
            },
            {
                "source": "frontolimbic_affect_dysregulation",
                "target": "pfc_control_proxy",
                "relation": "weakens prefrontal regulatory control",
                "fd_change": "increased",
            },
            {
                "source": "frontolimbic_affect_dysregulation",
                "target": "acc",
                "relation": "loads conflict-monitoring and emotion-regulation circuitry",
                "fd_change": "increased",
            },
            {
                "source": "trauma_memory_context_bias",
                "target": "hippocampus",
                "relation": "loads hippocampal memory-context circuitry",
                "fd_change": "increased",
            },
            {
                "source": "inflammatory_sickness_bias",
                "target": "insula_interoception_proxy",
                "relation": "biases interoceptive and malaise-related circuitry",
                "fd_change": "increased",
            },
            {
                "source": "self_awareness_distortion",
                "target": "parietal_body_representation_proxy",
                "relation": "loads body-representation circuitry",
                "fd_change": "increased",
            },
            {
                "source": "self_awareness_distortion",
                "target": "impaired_insight",
                "relation": "distorted self-model weakens reflective insight",
                "fd_change": "increased",
            },
            {
                "source": "executive_monitoring_weakness",
                "target": "pfc_control_proxy",
                "relation": "increases burden in executive control circuitry",
                "fd_change": "increased",
            },
            {
                "source": "executive_monitoring_weakness",
                "target": "impaired_insight",
                "relation": "poor monitoring reduces insight into illness behavior",
                "fd_change": "increased",
            },
            {
                "source": "maladaptive_illness_enactment",
                "target": "compulsive_illness_feigning",
                "relation": "translates convergent reward, distress, and self-model pressure into illness behavior",
                "fd_change": "increased",
            },
            {
                "source": "dopaminergic_sick_role_wanting",
                "target": "care_seeking_compulsivity",
                "relation": "reward-driven wanting increases repeated care-seeking",
                "fd_change": "increased",
            },
            {
                "source": "frontolimbic_affect_dysregulation",
                "target": "emotional_dysregulation",
                "relation": "affective circuit dysregulation drives lability and distress",
                "fd_change": "increased",
            },
            {
                "source": "inflammatory_sickness_bias",
                "target": "somatic_preoccupation",
                "relation": "malaise and sickness bias intensify bodily symptom focus",
                "fd_change": "increased",
            },
            {
                "source": "insula_interoception_proxy",
                "target": "somatic_preoccupation",
                "relation": "interoceptive burden magnifies bodily salience",
                "fd_change": "increased",
            },
            {
                "source": "parietal_body_representation_proxy",
                "target": "somatic_preoccupation",
                "relation": "body-schema distortion supports illness-focused interpretation",
                "fd_change": "increased",
            },
            {
                "source": "amygdala",
                "target": "emotional_dysregulation",
                "relation": "limbic hyperreactivity intensifies emotional instability",
                "fd_change": "increased",
            },
            {
                "source": "acc",
                "target": "emotional_dysregulation",
                "relation": "cingulate conflict and distress burden contributes to labile affect",
                "fd_change": "increased",
            },
            {
                "source": "ventral_striatum_reward_proxy",
                "target": "compulsive_illness_feigning",
                "relation": "reward-linked salience hardens repeated sick-role behavior",
                "fd_change": "increased",
            },
            {
                "source": "compulsive_illness_feigning",
                "target": "self_endangering_illness_behavior",
                "relation": "persistent illness enactment can escalate into self-damaging behavior",
                "fd_change": "increased",
            },
            {
                "source": "emotional_dysregulation",
                "target": "self_endangering_illness_behavior",
                "relation": "labile distress raises unsafe behavioral escalation risk",
                "fd_change": "increased",
            },
            {
                "source": "care_seeking_compulsivity",
                "target": "self_endangering_illness_behavior",
                "relation": "strong drive for care/validation can promote risky persistence",
                "fd_change": "increased",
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
    def _quiet_context():
        return getattr(siibra, "QUIET", nullcontext())

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    @staticmethod
    def _norm(text: Any) -> str:
        return (
            str(text)
            .lower()
            .replace("area ", "")
            .replace("(insula)", "")
            .replace("(amygdala)", "")
            .replace("(hippocampus)", "")
            .replace("(acc)", "")
            .replace("(pacc)", "")
            .replace("(sacc)", "")
            .replace("(ofc)", "")
            .replace("(fpole)", "")
            .replace("(ipl)", "")
            .replace("(spl)", "")
            .replace("left", "l")
            .replace("right", "r")
            .replace("  ", " ")
            .strip()
        )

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
        if concept is None:
            return []
        for modality in modalities:
            try:
                with self._quiet_context():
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
            "insula",
            "anterior cingulate cortex",
        } else 0
        proxy_penalty = 1 if "component" in name else 0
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
        volume_mm3 = float(getattr(main, "volume", float("nan")))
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
        lower_cols = {c.lower(): c for c in df.columns}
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
            )
        return df.reset_index(drop=True)

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats and self.region_objects:
            exemplar = next(iter(self.region_objects.values()))
            feats = self._safe_features_any(exemplar, self._modality_candidates("connectivity"))

        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next(
            (
                f
                for f in feats
                if self.connectivity_cohort.lower() in str(getattr(f, "cohort", "")).lower()
                or self.connectivity_cohort.lower() in str(getattr(f, "name", "")).lower()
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
            self._connectivity_matrix = compound[0].data.copy()
            if isinstance(self._connectivity_matrix, pd.DataFrame):
                return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        if region is None:
            return None

        exact = [x for x in labels if self._name_of(x) == getattr(region, "name", None)]
        if exact:
            return exact[0]

        target = self._norm(getattr(region, "name", region))
        fuzzy = [x for x in labels if target in self._norm(self._name_of(x)) or self._norm(self._name_of(x)) in target]
        if fuzzy:
            return fuzzy[0]

        name = getattr(region, "name", "").lower()
        tokens = [t for t in name.replace("(", " ").replace(")", " ").replace(",", " ").split() if len(t) > 2]
        for label in labels:
            lname = self._name_of(label).lower()
            if any(tok in lname for tok in tokens[:3]):
                return label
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
            if not isinstance(series, pd.Series):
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
        Build a small square connectivity table among resolved circuit nodes.

        Rows and columns are node keys, not region labels.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        row_labels = list(matrix.index)
        col_labels = list(matrix.columns)

        matched_rows = {
            key: self._match_region_label(row_labels, region)
            for key, region in self.region_objects.items()
        }
        matched_cols = {
            key: self._match_region_label(col_labels, region)
            for key, region in self.region_objects.items()
        }

        usable = [k for k in self.region_objects if matched_rows.get(k) is not None and matched_cols.get(k) is not None]
        if not usable:
            return pd.DataFrame()

        out = pd.DataFrame(index=usable, columns=usable, dtype=float)
        for src in usable:
            for dst in usable:
                try:
                    out.loc[src, dst] = float(matrix.loc[matched_rows[src], matched_cols[dst]])
                except Exception:
                    out.loc[src, dst] = float("nan")
        return out

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> dict:
        """
        Resolve atlas regions, collect multimodal features, and assemble node / edge tables.
        """
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self._connectivity_matrix = None

        nodes = []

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
            region_desc = self.region_descriptions.get(key, "Atlas-backed circuit node")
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
                        "description": f"{region_desc} (unresolved in this environment)",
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
                    "description": region_desc,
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
        trauma_history: float = 0.0,
        chronic_stress_load: float = 0.0,
        patient_role_reward_reinforcement: float = 0.0,
        negative_affectivity_trait_load: float = 0.0,
        impulsivity_trait_load: float = 0.0,
        rejection_sensitivity_trait_load: float = 0.0,
        inflammatory_immune_load: float = 0.0,
        baseline_somatic_malaise: float = 0.0,
        depression_anxiety_burden: float = 0.0,
        regulation_support: float = 0.0,
    ) -> Dict[str, pd.Series]:
        """
        Transparent one-pass simulator using normalized 0..1 inputs.

        Higher values in `regional_state` indicate *burden / dysregulation* on the
        corresponding region node, not healthy function.
        """
        inputs = {
            "trauma_history": self._clip01(trauma_history),
            "chronic_stress_load": self._clip01(chronic_stress_load),
            "patient_role_reward_reinforcement": self._clip01(patient_role_reward_reinforcement),
            "negative_affectivity_trait_load": self._clip01(negative_affectivity_trait_load),
            "impulsivity_trait_load": self._clip01(impulsivity_trait_load),
            "rejection_sensitivity_trait_load": self._clip01(rejection_sensitivity_trait_load),
            "inflammatory_immune_load": self._clip01(inflammatory_immune_load),
            "baseline_somatic_malaise": self._clip01(baseline_somatic_malaise),
            "depression_anxiety_burden": self._clip01(depression_anxiety_burden),
            "regulation_support": self._clip01(regulation_support),
        }

        latents = {}
        latents["dopaminergic_sick_role_wanting"] = self._clip01(
            0.45 * inputs["patient_role_reward_reinforcement"]
            + 0.15 * inputs["rejection_sensitivity_trait_load"]
            + 0.10 * inputs["negative_affectivity_trait_load"]
            + 0.10 * inputs["impulsivity_trait_load"]
            + 0.10 * inputs["depression_anxiety_burden"]
            + 0.10 * inputs["baseline_somatic_malaise"]
            - 0.15 * inputs["regulation_support"]
        )

        latents["frontolimbic_affect_dysregulation"] = self._clip01(
            0.35 * inputs["trauma_history"]
            + 0.20 * inputs["chronic_stress_load"]
            + 0.15 * inputs["negative_affectivity_trait_load"]
            + 0.10 * inputs["rejection_sensitivity_trait_load"]
            + 0.10 * inputs["depression_anxiety_burden"]
            + 0.10 * inputs["impulsivity_trait_load"]
            - 0.25 * inputs["regulation_support"]
        )

        latents["inflammatory_sickness_bias"] = self._clip01(
            0.45 * inputs["inflammatory_immune_load"]
            + 0.20 * inputs["chronic_stress_load"]
            + 0.20 * inputs["baseline_somatic_malaise"]
            + 0.10 * inputs["depression_anxiety_burden"]
            - 0.10 * inputs["regulation_support"]
        )

        latents["trauma_memory_context_bias"] = self._clip01(
            0.40 * inputs["trauma_history"]
            + 0.20 * inputs["chronic_stress_load"]
            + 0.15 * latents["frontolimbic_affect_dysregulation"]
            + 0.15 * inputs["depression_anxiety_burden"]
            + 0.05 * inputs["negative_affectivity_trait_load"]
            - 0.10 * inputs["regulation_support"]
        )

        latents["self_awareness_distortion"] = self._clip01(
            0.20 * inputs["negative_affectivity_trait_load"]
            + 0.15 * inputs["rejection_sensitivity_trait_load"]
            + 0.15 * inputs["baseline_somatic_malaise"]
            + 0.15 * inputs["depression_anxiety_burden"]
            + 0.15 * latents["inflammatory_sickness_bias"]
            + 0.15 * latents["frontolimbic_affect_dysregulation"]
            - 0.15 * inputs["regulation_support"]
        )

        latents["executive_monitoring_weakness"] = self._clip01(
            0.35 * latents["frontolimbic_affect_dysregulation"]
            + 0.20 * inputs["impulsivity_trait_load"]
            + 0.15 * inputs["depression_anxiety_burden"]
            + 0.10 * inputs["chronic_stress_load"]
            + 0.10 * latents["self_awareness_distortion"]
            + 0.05 * latents["dopaminergic_sick_role_wanting"]
            - 0.25 * inputs["regulation_support"]
        )

        latents["maladaptive_illness_enactment"] = self._clip01(
            0.30 * latents["dopaminergic_sick_role_wanting"]
            + 0.20 * latents["frontolimbic_affect_dysregulation"]
            + 0.15 * latents["inflammatory_sickness_bias"]
            + 0.15 * latents["self_awareness_distortion"]
            + 0.15 * latents["executive_monitoring_weakness"]
            + 0.10 * inputs["impulsivity_trait_load"]
            - 0.20 * inputs["regulation_support"]
        )

        regional_state = {}
        regional_state["ventral_striatum_reward_proxy"] = self._clip01(
            0.55 * latents["dopaminergic_sick_role_wanting"]
            + 0.20 * inputs["patient_role_reward_reinforcement"]
            + 0.10 * inputs["impulsivity_trait_load"]
            + 0.10 * latents["maladaptive_illness_enactment"]
            - 0.10 * inputs["regulation_support"]
        )

        regional_state["pfc_control_proxy"] = self._clip01(
            0.45 * latents["executive_monitoring_weakness"]
            + 0.20 * latents["frontolimbic_affect_dysregulation"]
            + 0.10 * inputs["chronic_stress_load"]
            + 0.10 * inputs["impulsivity_trait_load"]
            + 0.10 * latents["maladaptive_illness_enactment"]
            - 0.15 * inputs["regulation_support"]
        )

        regional_state["amygdala"] = self._clip01(
            0.50 * latents["frontolimbic_affect_dysregulation"]
            + 0.20 * inputs["trauma_history"]
            + 0.15 * inputs["rejection_sensitivity_trait_load"]
            + 0.10 * inputs["depression_anxiety_burden"]
            + 0.05 * latents["inflammatory_sickness_bias"]
            - 0.10 * inputs["regulation_support"]
        )

        regional_state["hippocampus"] = self._clip01(
            0.45 * latents["trauma_memory_context_bias"]
            + 0.20 * inputs["trauma_history"]
            + 0.15 * inputs["chronic_stress_load"]
            + 0.10 * latents["self_awareness_distortion"]
            + 0.05 * latents["inflammatory_sickness_bias"]
            - 0.05 * inputs["regulation_support"]
        )

        regional_state["acc"] = self._clip01(
            0.40 * latents["frontolimbic_affect_dysregulation"]
            + 0.20 * latents["executive_monitoring_weakness"]
            + 0.15 * inputs["depression_anxiety_burden"]
            + 0.10 * inputs["rejection_sensitivity_trait_load"]
            + 0.10 * latents["inflammatory_sickness_bias"]
            - 0.10 * inputs["regulation_support"]
        )

        regional_state["insula_interoception_proxy"] = self._clip01(
            0.45 * latents["inflammatory_sickness_bias"]
            + 0.25 * inputs["baseline_somatic_malaise"]
            + 0.15 * latents["self_awareness_distortion"]
            + 0.10 * inputs["depression_anxiety_burden"]
            - 0.05 * inputs["regulation_support"]
        )

        regional_state["parietal_body_representation_proxy"] = self._clip01(
            0.40 * latents["self_awareness_distortion"]
            + 0.25 * latents["inflammatory_sickness_bias"]
            + 0.15 * inputs["baseline_somatic_malaise"]
            + 0.10 * inputs["trauma_history"]
            + 0.05 * latents["executive_monitoring_weakness"]
        )

        symptoms = {}
        symptoms["compulsive_illness_feigning"] = self._clip01(
            0.35 * latents["maladaptive_illness_enactment"]
            + 0.20 * latents["dopaminergic_sick_role_wanting"]
            + 0.15 * latents["executive_monitoring_weakness"]
            + 0.10 * regional_state["ventral_striatum_reward_proxy"]
            + 0.10 * regional_state["pfc_control_proxy"]
            + 0.10 * latents["self_awareness_distortion"]
            - 0.15 * inputs["regulation_support"]
        )

        symptoms["care_seeking_compulsivity"] = self._clip01(
            0.35 * latents["dopaminergic_sick_role_wanting"]
            + 0.20 * inputs["rejection_sensitivity_trait_load"]
            + 0.15 * regional_state["ventral_striatum_reward_proxy"]
            + 0.10 * regional_state["amygdala"]
            + 0.10 * inputs["depression_anxiety_burden"]
            + 0.10 * latents["maladaptive_illness_enactment"]
            - 0.10 * inputs["regulation_support"]
        )

        symptoms["emotional_dysregulation"] = self._clip01(
            0.35 * latents["frontolimbic_affect_dysregulation"]
            + 0.20 * regional_state["amygdala"]
            + 0.15 * regional_state["acc"]
            + 0.15 * inputs["depression_anxiety_burden"]
            + 0.10 * inputs["rejection_sensitivity_trait_load"]
            - 0.20 * inputs["regulation_support"]
        )

        symptoms["somatic_preoccupation"] = self._clip01(
            0.30 * latents["inflammatory_sickness_bias"]
            + 0.20 * regional_state["insula_interoception_proxy"]
            + 0.20 * regional_state["parietal_body_representation_proxy"]
            + 0.15 * inputs["baseline_somatic_malaise"]
            + 0.15 * latents["self_awareness_distortion"]
        )

        symptoms["impaired_insight"] = self._clip01(
            0.30 * latents["executive_monitoring_weakness"]
            + 0.20 * latents["self_awareness_distortion"]
            + 0.15 * regional_state["pfc_control_proxy"]
            + 0.15 * regional_state["hippocampus"]
            + 0.10 * latents["maladaptive_illness_enactment"]
            + 0.05 * inputs["depression_anxiety_burden"]
            - 0.10 * inputs["regulation_support"]
        )

        symptoms["self_endangering_illness_behavior"] = self._clip01(
            0.30 * symptoms["compulsive_illness_feigning"]
            + 0.20 * inputs["impulsivity_trait_load"]
            + 0.15 * symptoms["emotional_dysregulation"]
            + 0.15 * symptoms["care_seeking_compulsivity"]
            + 0.10 * symptoms["somatic_preoccupation"]
            + 0.10 * symptoms["impaired_insight"]
            - 0.10 * inputs["regulation_support"]
        )

        phenotypes = {}
        phenotypes["reward_reinforced_factitious_profile"] = self._clip01(
            (
                symptoms["compulsive_illness_feigning"]
                + symptoms["care_seeking_compulsivity"]
                + latents["dopaminergic_sick_role_wanting"]
                + regional_state["ventral_striatum_reward_proxy"]
            )
            / 4.0
        )

        phenotypes["trauma_labile_factitious_profile"] = self._clip01(
            (
                symptoms["emotional_dysregulation"]
                + regional_state["amygdala"]
                + regional_state["acc"]
                + latents["frontolimbic_affect_dysregulation"]
                + latents["trauma_memory_context_bias"]
            )
            / 5.0
        )

        phenotypes["somatic_inflammatory_overlay_profile"] = self._clip01(
            (
                symptoms["somatic_preoccupation"]
                + latents["inflammatory_sickness_bias"]
                + regional_state["insula_interoception_proxy"]
                + regional_state["parietal_body_representation_proxy"]
            )
            / 4.0
        )

        phenotypes["severe_self_endangering_profile"] = self._clip01(
            (
                symptoms["self_endangering_illness_behavior"]
                + symptoms["compulsive_illness_feigning"]
                + symptoms["impaired_insight"]
                + symptoms["emotional_dysregulation"]
            )
            / 4.0
        )

        return {
            "inputs": pd.Series(inputs, name="input"),
            "latents": pd.Series(latents, name="latent_biology"),
            "regional_state": pd.Series(regional_state, name="regional_burden"),
            "symptoms": pd.Series(symptoms, name="symptom"),
            "phenotypes": pd.Series(phenotypes, name="phenotype"),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI152 coordinate to Julich regions.
        """
        if self._pmap is None:
            with self._quiet_context():
                self._pmap = siibra.get_map(
                    parcellation=self.parcellation_spec,
                    space=self.assignment_space,
                    maptype="statistical",
                )

        point = siibra.Point(tuple(float(x) for x in xyz), space=self.assignment_space)
        with self._quiet_context():
            assignments = self._pmap.assign(point)

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str):
        """
        Return a regional mask or map-like object for a resolved region node.
        """
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        attempts = [
            {"space": self.assignment_space, "maptype": "labelled"},
            {"space": self.assignment_space, "maptype": "statistical"},
            {"space": self.assignment_space},
        ]
        for kwargs in attempts:
            try:
                return region.get_regional_mask(**kwargs)
            except Exception:
                continue
        for args in [
            (self.assignment_space, "statistical"),
            (self.assignment_space,),
        ]:
            try:
                return region.get_regional_map(*args)
            except Exception:
                continue
        return None


if __name__ == "__main__":
    model = FactitiousDisorderModel()

    print("Building Factitious Disorder scaffold...")
    scaffold = model.build(connectivity_rows=10)

    print("\nNodes:")
    node_cols = ["key", "node_type", "atlas_region", "feature_summary"]
    print(scaffold["nodes"][node_cols].to_string(index=False))

    print("\nEdges:")
    edge_cols = ["source", "target", "relation", "fd_change"]
    print(scaffold["edges"][edge_cols].to_string(index=False))

    circuit_df = scaffold["circuit_connectivity"]
    print("\nCircuit connectivity among resolved region nodes:")
    if circuit_df.empty:
        print("No circuit connectivity matrix available in this environment.")
    else:
        print(circuit_df.round(4).to_string())

    for key in ["amygdala", "hippocampus", "acc", "insula_interoception_proxy"]:
        receptor_df = scaffold["receptors"].get(key, pd.DataFrame())
        if not receptor_df.empty:
            print(f"\nExample receptor fingerprint for {key}:")
            print(receptor_df.head(10).to_string(index=False))
            break

    for key in ["amygdala", "hippocampus", "acc", "insula_interoception_proxy"]:
        gene_df = scaffold["genes"].get(key, pd.DataFrame())
        if not gene_df.empty:
            print(f"\nExample gene summary for {key}:")
            print(gene_df.head(10).to_string(index=False))
            break

    for key in ["amygdala", "hippocampus", "acc", "insula_interoception_proxy"]:
        conn_df = scaffold["connectivity_profiles"].get(key, pd.DataFrame())
        if not conn_df.empty:
            print(f"\nExample connectivity profile for {key}:")
            print(conn_df.head(10).to_string(index=False))
            break

    simulation = model.simulate(
        trauma_history=0.70,
        chronic_stress_load=0.55,
        patient_role_reward_reinforcement=0.75,
        negative_affectivity_trait_load=0.60,
        impulsivity_trait_load=0.45,
        rejection_sensitivity_trait_load=0.65,
        inflammatory_immune_load=0.35,
        baseline_somatic_malaise=0.40,
        depression_anxiety_burden=0.55,
        regulation_support=0.25,
    )

    print("\nSimulation example:")
    for section, series in simulation.items():
        print(f"\n[{section}]")
        print(series.round(4).to_string())

    # Optional coordinate assignment examples:
    # print(model.assign_mni_point((-18, -6, -15)).head())   # amygdala / ventral striatum vicinity
    # print(model.assign_mni_point((-6, 36, 10)).head())     # cingulate / medial prefrontal vicinity
