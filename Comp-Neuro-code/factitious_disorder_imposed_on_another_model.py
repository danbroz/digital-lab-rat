# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Factitious Disorder Imposed on Another siibra scaffold.

This script translates a chapter-level biological summary of Factitious Disorder
Imposed on Another (FDIA) into a transparent, atlas-grounded mechanistic
scaffold using siibra. It is intended for research exploration, educational use,
and model refinement. It is not a validated disease model, and it must not be
used for clinical diagnosis, treatment, forensic adjudication, or risk scoring.

Design notes
------------
- The chapter is largely systems-level rather than parcel-precise, so several
  nodes are represented as clearly labeled proxies instead of forcing false
  anatomical precision. This is especially important for the
  cortico-limbic-subcortico-thalamic-pontocerebellar network.
- Higher values in ``regional_state`` reflect disorder-related circuit burden,
  dysregulation, or functional disconnection pressure, not raw activation.
- The simulator is intentionally acyclic and normalized to 0..1 so the chapter's
  directional logic stays easy to inspect: inputs -> latent biology ->
  regional state -> symptoms -> phenotype summaries.
"""

import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import siibra
except ImportError as exc:  # pragma: no cover - import guard for environments without siibra
    raise ImportError(
        "This scaffold requires siibra-python. Install it in your environment "
        "before running this script."
    ) from exc


DEFAULT_FDIA_GENE_PANEL: List[str] = [
    "CTLA4",
    "IL6",
    "TNF",
    "CRP",
    "FKBP5",
    "NR3C1",
    "CRHR1",
    "BDNF",
    "SLC6A3",
    "DRD2",
    "COMT",
    "MAOA",
    "SLC6A4",
    "OXTR",
    "CACNA1C",
]


class FactitiousDisorderImposedOnAnotherModel:
    """
    Atlas-grounded research scaffold for Factitious Disorder Imposed on Another.

    The model captures chapter-level claims linking early adversity, trauma,
    heritable emotional-instability liability, neuro-immune dysregulation,
    reward-linked reinforcement of the caregiver role, frontolimbic control
    failure, dissociative compartmentalization, and deceptive illness behavior.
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

        # Conservative atlas anchors and clearly labeled proxies.
        self.region_candidates: Dict[str, List[str]] = {
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "Amygdala left",
                "amygdala",
            ],
            "vmpfc_proxy": [
                "Area s32 left",
                "Area 14m left",
                "Area 25 left",
                "ventromedial prefrontal cortex left",
                "vmPFC",
            ],
            "pfc_control": [
                "Area MFG5 left",
                "MFG5 left",
                "Area MFG4 left",
                "MFG4 left",
                "Area SFG4 left",
                "SFG4 left",
                "Area MFG2 left",
                "MFG2 left",
                "Area SFS1 left",
                "SFS1 left",
                "Area 9/46d left",
                "Area 46 left",
                "Area 9 left",
                "dorsolateral prefrontal cortex left",
                "prefrontal cortex left",
                "PFC",
            ],
            "ventral_striatum_proxy": [
                "Medial Accumbens, ventral Striatum (Basal Ganglia) left",
                "Lateral Accumbens, ventral Striatum (Basal Ganglia) left",
                "Fundus of Caudate Nucleus, ventral Striatum (Basal Ganglia) left",
                "Fundus of Putamen, Ventral Striatum (Basal Ganglia) left",
                "VP, ventral Pallidum (Basal Ganglia) left",
                "Nucleus accumbens left",
                "Acb left",
                "ventral striatum left",
                "accumbens",
            ],
            "thalamus_proxy": [
                "Thalamus left",
                "thalamus",
            ],
            "pons_proxy": [
                "Pons",
                "pontine",
                "brainstem",
            ],
            "cerebellum_proxy": [
                "Lobule VI left",
                "Lobule Crus I left",
                "Cerebellum left",
                "cerebellum",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_trait_liability": (
                "Polygenic and temperamental liability for affective instability, impulsivity, "
                "negative affectivity, and personality or mood-spectrum vulnerability"
            ),
            "early_life_adversity": (
                "Profound developmental adversity or trauma shaping stress regulation, identity, "
                "and attachment-related neurobiology"
            ),
            "immune_dysregulation_vulnerability": (
                "Neuro-immune and autoimmune loading, including CTLA-4-related immune-regulatory vulnerability"
            ),
            "sick_role_social_reward": (
                "Attention, sympathy, validation, and purpose obtained through the proxy caregiver role"
            ),
            "external_accountability": (
                "Protective detection, monitoring, supervision, and interruption of reinforcement contingencies"
            ),
            "trauma_informed_treatment_support": (
                "Protective treatment support that strengthens regulation, reflective capacity, and integration"
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "affective_instability_impulsivity_diathesis": (
                "Heritable and trauma-shaped liability for emotional lability, impulsive action, and negative affect"
            ),
            "neuroimmune_axis_dysregulation": (
                "Immune-brain dysregulation potentially contributing to complex psychopathology"
            ),
            "trauma_sensitized_self_system": (
                "Developmentally altered self and stress system marked by mistrust, dysregulated affect, and fragility"
            ),
            "pathological_caregiver_reward_salience": (
                "The proxy sick-role becomes a powerful reward target with addiction-like motivational pull"
            ),
            "frontolimbic_control_failure": (
                "Reduced top-down regulation of emotion, impulse control, and socially constrained decision making"
            ),
            "empathy_mentalization_distortion": (
                "Distorted self-other processing and degraded empathic or reflective appraisal of the dependent's suffering"
            ),
            "emotional_expression_integration_failure": (
                "Disconnect between internal motives, emotional experience, and outward caregiver presentation"
            ),
            "dissociative_compartmentalization": (
                "Splitting or segregation of abusive behavior from the self-concept of being a caring caregiver"
            ),
            "belief_fixity_self_deception": (
                "Rigid, self-sustaining justification and delusion-like fixation around the caregiving role"
            ),
            "compulsive_proxy_sick_role_pursuit": (
                "Persistent pursuit of the proxy caregiving role despite harm and negative consequences"
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "deceptive_caregiver_facade": (
                "Convincing presentation of a loving, concerned caregiver despite harmful behavior"
            ),
            "illness_fabrication_or_induction": (
                "Fabricating, exaggerating, or inducing illness in the dependent"
            ),
            "medical_system_manipulation": (
                "Recruiting clinicians and repeated medical contact to sustain the illness narrative"
            ),
            "persistence_despite_harm": (
                "Continuation of behavior despite evident harm, contradiction, or adverse consequences"
            ),
            "compartmentalized_abuse": (
                "Abusive actions remain psychologically segregated from the caregiver identity"
            ),
            "self_deceptive_justification": (
                "Maintaining deception not only toward others but also toward oneself"
            ),
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "genetic_trait_liability",
                "target": "affective_instability_impulsivity_diathesis",
                "relation": "raises inherited liability for mood instability, impulsivity, and negative affect",
                "fdia_change": "increased",
                "weight": 0.42,
            },
            {
                "source": "early_life_adversity",
                "target": "trauma_sensitized_self_system",
                "relation": "shapes stress regulation, self-development, and long-term vulnerability",
                "fdia_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "early_life_adversity",
                "target": "dissociative_compartmentalization",
                "relation": "promotes later splitting and dissociative coping",
                "fdia_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "immune_dysregulation_vulnerability",
                "target": "neuroimmune_axis_dysregulation",
                "relation": "loads the neuro-immune axis and may increase psychopathology risk",
                "fdia_change": "increased",
                "weight": 0.48,
            },
            {
                "source": "sick_role_social_reward",
                "target": "pathological_caregiver_reward_salience",
                "relation": "makes the proxy sick role highly reinforcing",
                "fdia_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "affective_instability_impulsivity_diathesis",
                "target": "frontolimbic_control_failure",
                "relation": "weakens emotion regulation and impulse control",
                "fdia_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "neuroimmune_axis_dysregulation",
                "target": "frontolimbic_control_failure",
                "relation": "adds physiological dysregulation pressure to control systems",
                "fdia_change": "increased",
                "weight": 0.18,
            },
            {
                "source": "trauma_sensitized_self_system",
                "target": "frontolimbic_control_failure",
                "relation": "pushes bottom-up distress and destabilizes top-down regulation",
                "fdia_change": "increased",
                "weight": 0.33,
            },
            {
                "source": "amygdala",
                "target": "trauma_sensitized_self_system",
                "relation": "limbic salience and affective threat circuitry intensify trauma-shaped vulnerability",
                "fdia_change": "increased burden",
                "weight": 0.26,
            },
            {
                "source": "ventral_striatum_proxy",
                "target": "pathological_caregiver_reward_salience",
                "relation": "reward circuitry reinforces attention-seeking through the caregiving role",
                "fdia_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "vmpfc_proxy",
                "target": "belief_fixity_self_deception",
                "relation": "value and belief appraisal dysfunction stabilize rigid self-serving narratives",
                "fdia_change": "increased dysfunction",
                "weight": 0.28,
            },
            {
                "source": "pfc_control",
                "target": "frontolimbic_control_failure",
                "relation": "reduced executive and social control contributes to unchecked harmful behavior",
                "fdia_change": "increased dysfunction",
                "weight": 0.30,
            },
            {
                "source": "thalamus_proxy",
                "target": "emotional_expression_integration_failure",
                "relation": "relay and integration dysfunction contributes to state-expression disconnect",
                "fdia_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "pons_proxy",
                "target": "emotional_expression_integration_failure",
                "relation": "pontine emotional-expression circuitry contributes to incongruent outward presentation",
                "fdia_change": "increased",
                "weight": 0.22,
            },
            {
                "source": "cerebellum_proxy",
                "target": "emotional_expression_integration_failure",
                "relation": "pontocerebellar dyscoordination degrades integrated emotional output",
                "fdia_change": "increased",
                "weight": 0.18,
            },
            {
                "source": "frontolimbic_control_failure",
                "target": "empathy_mentalization_distortion",
                "relation": "poor regulation and reflective control degrade empathic appraisal",
                "fdia_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "trauma_sensitized_self_system",
                "target": "empathy_mentalization_distortion",
                "relation": "self-protective distortions bias perception of self and other",
                "fdia_change": "increased",
                "weight": 0.22,
            },
            {
                "source": "pathological_caregiver_reward_salience",
                "target": "belief_fixity_self_deception",
                "relation": "reward-linked motivation hardens the caregiving narrative into fixed self-justification",
                "fdia_change": "increased",
                "weight": 0.26,
            },
            {
                "source": "emotional_expression_integration_failure",
                "target": "dissociative_compartmentalization",
                "relation": "state-expression disconnection facilitates segregation of motives and actions",
                "fdia_change": "increased",
                "weight": 0.29,
            },
            {
                "source": "empathy_mentalization_distortion",
                "target": "dissociative_compartmentalization",
                "relation": "distorted self-other appraisal permits contradictory behavior to coexist",
                "fdia_change": "increased",
                "weight": 0.24,
            },
            {
                "source": "dissociative_compartmentalization",
                "target": "belief_fixity_self_deception",
                "relation": "splitting protects the person from intolerable dissonance and preserves the false narrative",
                "fdia_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "belief_fixity_self_deception",
                "target": "compulsive_proxy_sick_role_pursuit",
                "relation": "delusion-like need sustains compulsive pursuit of the caregiver role",
                "fdia_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "pathological_caregiver_reward_salience",
                "target": "compulsive_proxy_sick_role_pursuit",
                "relation": "reward pressure makes the behavior addiction-like and persistent",
                "fdia_change": "increased",
                "weight": 0.36,
            },
            {
                "source": "compulsive_proxy_sick_role_pursuit",
                "target": "illness_fabrication_or_induction",
                "relation": "the caregiving role is maintained through fabrication, exaggeration, or induction of illness",
                "fdia_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "dissociative_compartmentalization",
                "target": "deceptive_caregiver_facade",
                "relation": "splitting allows the caring facade and abusive acts to coexist",
                "fdia_change": "increased",
                "weight": 0.38,
            },
            {
                "source": "emotional_expression_integration_failure",
                "target": "deceptive_caregiver_facade",
                "relation": "outward expression becomes disconnected from true motive state",
                "fdia_change": "increased",
                "weight": 0.22,
            },
            {
                "source": "deceptive_caregiver_facade",
                "target": "medical_system_manipulation",
                "relation": "credible presentation recruits clinicians into the illness narrative",
                "fdia_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "illness_fabrication_or_induction",
                "target": "medical_system_manipulation",
                "relation": "constructed illness narratives drive repeated medical engagement",
                "fdia_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "compulsive_proxy_sick_role_pursuit",
                "target": "persistence_despite_harm",
                "relation": "compulsion sustains the behavior despite consequences",
                "fdia_change": "increased",
                "weight": 0.33,
            },
            {
                "source": "belief_fixity_self_deception",
                "target": "self_deceptive_justification",
                "relation": "rigid belief and self-protective narrative sustain self-deception",
                "fdia_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "dissociative_compartmentalization",
                "target": "compartmentalized_abuse",
                "relation": "segregates abuse from conscious caregiver identity",
                "fdia_change": "increased",
                "weight": 0.42,
            },
            {
                "source": "external_accountability",
                "target": "pathological_caregiver_reward_salience",
                "relation": "interrupts reinforcement contingencies around the sick role",
                "fdia_change": "decreased",
                "weight": -0.26,
            },
            {
                "source": "external_accountability",
                "target": "belief_fixity_self_deception",
                "relation": "reality testing and oversight challenge fixed deceptive narratives",
                "fdia_change": "decreased",
                "weight": -0.24,
            },
            {
                "source": "external_accountability",
                "target": "medical_system_manipulation",
                "relation": "reduces opportunity to sustain the proxy illness narrative",
                "fdia_change": "decreased",
                "weight": -0.24,
            },
            {
                "source": "trauma_informed_treatment_support",
                "target": "frontolimbic_control_failure",
                "relation": "supports regulation and reflective control",
                "fdia_change": "decreased",
                "weight": -0.28,
            },
            {
                "source": "trauma_informed_treatment_support",
                "target": "dissociative_compartmentalization",
                "relation": "supports integration of conflicting states and actions",
                "fdia_change": "decreased",
                "weight": -0.24,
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
    def _coerce_xyz(point_like: Any) -> Optional[Tuple[float, float, float]]:
        if point_like is None:
            return None
        if hasattr(point_like, "coordinate"):
            coords = getattr(point_like, "coordinate")
        elif isinstance(point_like, (list, tuple)):
            coords = point_like
        else:
            try:
                coords = tuple(point_like)
            except Exception:
                return None
        try:
            xyz = tuple(float(v) for v in coords[:3])
        except Exception:
            return None
        return xyz if len(xyz) == 3 else None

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
        proxy_penalty = 1 if "proxy" in name else 0
        generic_penalty = 1 if name in {
            "amygdala",
            "thalamus",
            "cerebellum",
            "prefrontal cortex",
            "pons",
        } else 0
        specificity_penalty = 1 if len(name) < 10 else 0
        return (left_bonus, proxy_penalty, generic_penalty, specificity_penalty)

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
            row_key = (
                self._name_of(region),
                getattr(region, "identifier", None),
                getattr(getattr(region, "parcellation", None), "name", ""),
            )
            if row_key in seen:
                continue
            seen.add(row_key)
            rows.append(
                {
                    "name": row_key[0],
                    "identifier": row_key[1],
                    "parcellation": row_key[2],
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
        centroid_xyz = self._coerce_xyz(getattr(main, "centroid", None))
        volume_mm3: Optional[float]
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
                grouped = (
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
                return grouped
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

        for attr in ("data", "matrix"):
            try:
                candidate = getattr(compound, attr, None)
                if isinstance(candidate, pd.DataFrame):
                    self._connectivity_matrix = candidate.copy()
                    return self._connectivity_matrix
            except Exception:
                pass

        for idx in (0,):
            try:
                element = compound[idx]
                candidate = getattr(element, "data", None)
                if isinstance(candidate, pd.DataFrame):
                    self._connectivity_matrix = candidate.copy()
                    return self._connectivity_matrix
            except Exception:
                continue

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    @staticmethod
    def _normalize_label(text: Any) -> str:
        value = str(text).lower()
        for ch in "()[],;:-_/":
            value = value.replace(ch, " ")
        return " ".join(value.split())

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = region.name
        region_name_l = region_name.lower()
        region_id = str(getattr(region, "identifier", "")).lower()
        normalized_region = self._normalize_label(region_name)
        region_tokens = {
            tok
            for tok in normalized_region.split()
            if tok not in {"left", "right", "area", "region", "part", "of", "the"}
        }

        def as_name(label: Any) -> str:
            return self._name_of(label)

        def as_name_l(label: Any) -> str:
            return as_name(label).lower()

        def normalized(label: Any) -> str:
            return self._normalize_label(as_name(label))

        for label in labels:
            if as_name_l(label) == region_name_l:
                return label

        for label in labels:
            lname = as_name_l(label)
            if region_id and (region_id == lname or region_id in lname):
                return label

        for label in labels:
            nlabel = normalized(label)
            if nlabel == normalized_region:
                return label

        for label in labels:
            lname = as_name_l(label)
            if region_name_l in lname or lname in region_name_l:
                return label

        scored: List[Tuple[int, int, Any]] = []
        for label in labels:
            nlabel = normalized(label)
            label_tokens = {
                tok
                for tok in nlabel.split()
                if tok not in {"left", "right", "area", "region", "part", "of", "the"}
            }
            overlap = len(region_tokens & label_tokens)
            hemi_match = int(("left" in normalized_region and "left" in nlabel) or ("right" in normalized_region and "right" in nlabel))
            if overlap >= 2:
                scored.append((overlap, hemi_match, label))

        if scored:
            scored.sort(key=lambda x: (-x[0], -x[1], self._name_of(x[2])))
            return scored[0][2]
        return None

    @staticmethod
    def _to_numeric_mean(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            if np.isscalar(value):
                scalar = float(value)
                return scalar if np.isfinite(scalar) else None
        except Exception:
            pass

        try:
            if isinstance(value, pd.DataFrame):
                stacked = value.stack(dropna=True)
                numeric = pd.to_numeric(stacked, errors="coerce").dropna()
            elif isinstance(value, pd.Series):
                numeric = pd.to_numeric(value, errors="coerce").dropna()
            else:
                arr = np.asarray(value)
                numeric = pd.to_numeric(pd.Series(arr.ravel()), errors="coerce").dropna()
            if len(numeric) == 0:
                return None
            out = float(numeric.mean())
            return out if np.isfinite(out) else None
        except Exception:
            return None

    def _matrix_series_from_row(self, matrix: pd.DataFrame, row_label: Any) -> pd.Series:
        obj = matrix.loc[row_label]
        if isinstance(obj, pd.DataFrame):
            obj = obj.apply(pd.to_numeric, errors="coerce").mean(axis=0)
        elif not isinstance(obj, pd.Series):
            obj = pd.Series(obj)
        return pd.to_numeric(obj, errors="coerce").dropna()

    def _matrix_series_from_col(self, matrix: pd.DataFrame, col_label: Any) -> pd.Series:
        obj = matrix[col_label]
        if isinstance(obj, pd.DataFrame):
            obj = obj.apply(pd.to_numeric, errors="coerce").mean(axis=1)
        elif not isinstance(obj, pd.Series):
            obj = pd.Series(obj)
        return pd.to_numeric(obj, errors="coerce").dropna()

    def _lookup_connectivity_value(self, matrix: pd.DataFrame, row_label: Any, col_label: Any) -> Optional[float]:
        try:
            return self._to_numeric_mean(matrix.loc[row_label, col_label])
        except Exception:
            pass
        try:
            row_series = self._matrix_series_from_row(matrix, row_label)
            if col_label in row_series.index:
                return self._to_numeric_mean(row_series.loc[col_label])
        except Exception:
            pass
        try:
            col_series = self._matrix_series_from_col(matrix, col_label)
            if row_label in col_series.index:
                return self._to_numeric_mean(col_series.loc[row_label])
        except Exception:
            pass
        return None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        columns = ["connected_region", "value"]
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame(columns=columns)

        row_label = self._match_region_label(list(matrix.index), region)
        if row_label is not None:
            try:
                series = self._matrix_series_from_row(matrix, row_label)
                df = series.sort_values(ascending=False).reset_index()
                df.columns = columns
                df["connected_region"] = df["connected_region"].map(self._name_of)
                df = df[df["connected_region"] != region.name].head(max_rows)
                return df.reset_index(drop=True)
            except Exception:
                pass

        col_label = self._match_region_label(list(matrix.columns), region)
        if col_label is not None:
            try:
                series = self._matrix_series_from_col(matrix, col_label)
                df = series.sort_values(ascending=False).reset_index()
                df.columns = columns
                df["connected_region"] = df["connected_region"].map(self._name_of)
                df = df[df["connected_region"] != region.name].head(max_rows)
                return df.reset_index(drop=True)
            except Exception:
                pass

        return pd.DataFrame(columns=columns)

    def circuit_connectivity(self) -> pd.DataFrame:
        columns = [
            "source_key",
            "source_region",
            "target_key",
            "target_region",
            "mean_streamline_count",
            "n_observations",
        ]
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame(columns=columns)

        resolved = {k: r for k, r in self.region_objects.items() if r is not None}
        if len(resolved) < 2:
            return pd.DataFrame(columns=columns)

        row_labels = list(matrix.index)
        col_labels = list(matrix.columns)
        matched_rows = {k: self._match_region_label(row_labels, r) for k, r in resolved.items()}
        matched_cols = {k: self._match_region_label(col_labels, r) for k, r in resolved.items()}

        rows: List[Dict[str, Any]] = []
        keys = list(resolved.keys())
        for i, src_key in enumerate(keys):
            for tgt_key in keys[i + 1 :]:
                vals: List[float] = []
                src_row = matched_rows.get(src_key)
                tgt_row = matched_rows.get(tgt_key)
                src_col = matched_cols.get(src_key)
                tgt_col = matched_cols.get(tgt_key)

                candidate_pairs = [
                    (src_row, tgt_col),
                    (tgt_row, src_col),
                    (src_row, tgt_row),
                    (src_col, tgt_col),
                ]
                for row_label, col_label in candidate_pairs:
                    if row_label is None or col_label is None:
                        continue
                    value = self._lookup_connectivity_value(matrix, row_label, col_label)
                    if value is not None:
                        vals.append(value)

                finite_vals = [v for v in vals if np.isfinite(v)]
                if not finite_vals:
                    continue
                rows.append(
                    {
                        "source_key": src_key,
                        "source_region": resolved[src_key].name,
                        "target_key": tgt_key,
                        "target_region": resolved[tgt_key].name,
                        "mean_streamline_count": round(float(np.nanmean(finite_vals)), 6),
                        "n_observations": len(finite_vals),
                    }
                )

        if not rows:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(rows, columns=columns).sort_values(
            "mean_streamline_count", ascending=False
        ).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_FDIA_GENE_PANEL,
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
                warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy" if key.endswith("_proxy") else "region",
                        "description": "Atlas-backed circuit node or proxy (unresolved in this environment)",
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
                    "node_type": "region_proxy" if key.endswith("_proxy") else "region",
                    "description": "Atlas-backed circuit node" if not key.endswith("_proxy") else "Atlas-matched proxy node",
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

    def region_mask(self, node_key: str, maptype: str = "labelled") -> Any:
        region = self.region_objects.get(node_key)
        if region is None:
            raise KeyError(f"No resolved region is available for node '{node_key}'.")
        try:
            return region.get_regional_mask(space=self.assignment_space, maptype=maptype)
        except Exception:
            return region.get_regional_mask(space=self.space, maptype=maptype)

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        if self._pmap is None:
            with siibra.QUIET:
                try:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )
                except Exception:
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
        return assignments.reset_index(drop=True)

    def simulate(
        self,
        genetic_trait_liability: float = 0.50,
        early_life_adversity: float = 0.55,
        immune_dysregulation_vulnerability: float = 0.20,
        sick_role_social_reward: float = 0.60,
        external_accountability: float = 0.30,
        trauma_informed_treatment_support: float = 0.25,
    ) -> Dict[str, pd.Series]:
        """
        Run a simple normalized one-pass simulation.

        Inputs are clipped to [0, 1]. Larger values indicate greater load except
        for the two explicitly protective supports.
        """

        inputs = pd.Series(
            {
                "genetic_trait_liability": self._clip01(genetic_trait_liability),
                "early_life_adversity": self._clip01(early_life_adversity),
                "immune_dysregulation_vulnerability": self._clip01(immune_dysregulation_vulnerability),
                "sick_role_social_reward": self._clip01(sick_role_social_reward),
                "external_accountability": self._clip01(external_accountability),
                "trauma_informed_treatment_support": self._clip01(trauma_informed_treatment_support),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["affective_instability_impulsivity_diathesis"] = self._clip01(
            0.56 * inputs["genetic_trait_liability"]
            + 0.22 * inputs["early_life_adversity"]
            + 0.08 * inputs["immune_dysregulation_vulnerability"]
        )
        latents["neuroimmune_axis_dysregulation"] = self._clip01(
            0.68 * inputs["immune_dysregulation_vulnerability"]
            + 0.16 * inputs["early_life_adversity"]
            + 0.08 * inputs["genetic_trait_liability"]
            - 0.12 * inputs["trauma_informed_treatment_support"]
        )
        latents["trauma_sensitized_self_system"] = self._clip01(
            0.48 * inputs["early_life_adversity"]
            + 0.20 * latents["affective_instability_impulsivity_diathesis"]
            + 0.14 * latents["neuroimmune_axis_dysregulation"]
            - 0.16 * inputs["trauma_informed_treatment_support"]
        )
        latents["pathological_caregiver_reward_salience"] = self._clip01(
            0.48 * inputs["sick_role_social_reward"]
            + 0.18 * latents["affective_instability_impulsivity_diathesis"]
            + 0.14 * latents["trauma_sensitized_self_system"]
            - 0.22 * inputs["external_accountability"]
        )
        latents["frontolimbic_control_failure"] = self._clip01(
            0.30 * latents["affective_instability_impulsivity_diathesis"]
            + 0.26 * latents["trauma_sensitized_self_system"]
            + 0.18 * latents["neuroimmune_axis_dysregulation"]
            + 0.08 * inputs["sick_role_social_reward"]
            - 0.28 * inputs["trauma_informed_treatment_support"]
            - 0.08 * inputs["external_accountability"]
        )
        latents["empathy_mentalization_distortion"] = self._clip01(
            0.34 * latents["frontolimbic_control_failure"]
            + 0.22 * latents["trauma_sensitized_self_system"]
            + 0.12 * latents["pathological_caregiver_reward_salience"]
            - 0.18 * inputs["trauma_informed_treatment_support"]
        )
        latents["emotional_expression_integration_failure"] = self._clip01(
            0.30 * latents["frontolimbic_control_failure"]
            + 0.22 * latents["trauma_sensitized_self_system"]
            + 0.18 * latents["neuroimmune_axis_dysregulation"]
            + 0.08 * latents["pathological_caregiver_reward_salience"]
            - 0.18 * inputs["trauma_informed_treatment_support"]
        )
        latents["dissociative_compartmentalization"] = self._clip01(
            0.24 * inputs["early_life_adversity"]
            + 0.28 * latents["emotional_expression_integration_failure"]
            + 0.22 * latents["empathy_mentalization_distortion"]
            + 0.16 * latents["trauma_sensitized_self_system"]
            - 0.24 * inputs["trauma_informed_treatment_support"]
            - 0.08 * inputs["external_accountability"]
        )
        latents["belief_fixity_self_deception"] = self._clip01(
            0.32 * latents["pathological_caregiver_reward_salience"]
            + 0.30 * latents["dissociative_compartmentalization"]
            + 0.18 * latents["empathy_mentalization_distortion"]
            - 0.24 * inputs["external_accountability"]
            - 0.08 * inputs["trauma_informed_treatment_support"]
        )
        latents["compulsive_proxy_sick_role_pursuit"] = self._clip01(
            0.34 * latents["pathological_caregiver_reward_salience"]
            + 0.30 * latents["belief_fixity_self_deception"]
            + 0.18 * latents["frontolimbic_control_failure"]
            + 0.08 * inputs["sick_role_social_reward"]
            - 0.24 * inputs["external_accountability"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["amygdala"] = self._clip01(
            0.48 * latents["trauma_sensitized_self_system"]
            + 0.22 * latents["frontolimbic_control_failure"]
            + 0.10 * latents["empathy_mentalization_distortion"]
        )
        regional_state["ventral_striatum_proxy"] = self._clip01(
            0.56 * latents["pathological_caregiver_reward_salience"]
            + 0.16 * latents["belief_fixity_self_deception"]
            + 0.10 * inputs["sick_role_social_reward"]
            - 0.12 * inputs["external_accountability"]
        )
        regional_state["vmpfc_proxy"] = self._clip01(
            0.38 * latents["belief_fixity_self_deception"]
            + 0.28 * latents["empathy_mentalization_distortion"]
            + 0.12 * latents["dissociative_compartmentalization"]
            - 0.10 * inputs["trauma_informed_treatment_support"]
        )
        regional_state["pfc_control"] = self._clip01(
            0.46 * latents["frontolimbic_control_failure"]
            + 0.20 * latents["compulsive_proxy_sick_role_pursuit"]
            + 0.10 * latents["belief_fixity_self_deception"]
            - 0.20 * inputs["trauma_informed_treatment_support"]
        )
        regional_state["thalamus_proxy"] = self._clip01(
            0.42 * latents["emotional_expression_integration_failure"]
            + 0.18 * latents["dissociative_compartmentalization"]
            + 0.10 * latents["neuroimmune_axis_dysregulation"]
        )
        regional_state["pons_proxy"] = self._clip01(
            0.42 * latents["emotional_expression_integration_failure"]
            + 0.18 * latents["neuroimmune_axis_dysregulation"]
            + 0.10 * latents["frontolimbic_control_failure"]
        )
        regional_state["cerebellum_proxy"] = self._clip01(
            0.36 * latents["emotional_expression_integration_failure"]
            + 0.20 * latents["compulsive_proxy_sick_role_pursuit"]
            + 0.10 * latents["dissociative_compartmentalization"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["deceptive_caregiver_facade"] = self._clip01(
            0.36 * latents["dissociative_compartmentalization"]
            + 0.24 * latents["emotional_expression_integration_failure"]
            + 0.16 * latents["belief_fixity_self_deception"]
            - 0.18 * inputs["external_accountability"]
        )
        symptoms["illness_fabrication_or_induction"] = self._clip01(
            0.42 * latents["compulsive_proxy_sick_role_pursuit"]
            + 0.22 * latents["pathological_caregiver_reward_salience"]
            + 0.14 * latents["empathy_mentalization_distortion"]
            - 0.16 * inputs["external_accountability"]
        )
        symptoms["medical_system_manipulation"] = self._clip01(
            0.30 * symptoms["deceptive_caregiver_facade"]
            + 0.30 * symptoms["illness_fabrication_or_induction"]
            + 0.14 * latents["belief_fixity_self_deception"]
            + 0.08 * latents["pathological_caregiver_reward_salience"]
            - 0.24 * inputs["external_accountability"]
        )
        symptoms["persistence_despite_harm"] = self._clip01(
            0.34 * latents["compulsive_proxy_sick_role_pursuit"]
            + 0.24 * latents["belief_fixity_self_deception"]
            + 0.18 * symptoms["illness_fabrication_or_induction"]
            - 0.20 * inputs["external_accountability"]
        )
        symptoms["compartmentalized_abuse"] = self._clip01(
            0.42 * latents["dissociative_compartmentalization"]
            + 0.20 * latents["empathy_mentalization_distortion"]
            + 0.10 * latents["frontolimbic_control_failure"]
            - 0.16 * inputs["trauma_informed_treatment_support"]
        )
        symptoms["self_deceptive_justification"] = self._clip01(
            0.40 * latents["belief_fixity_self_deception"]
            + 0.20 * symptoms["deceptive_caregiver_facade"]
            + 0.18 * latents["dissociative_compartmentalization"]
            - 0.18 * inputs["external_accountability"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["proxy_sick_role_reinforcement_profile"] = self._clip01(
            0.38 * symptoms["illness_fabrication_or_induction"]
            + 0.30 * symptoms["medical_system_manipulation"]
            + 0.20 * symptoms["persistence_despite_harm"]
        )
        phenotypes["dissociative_deceptive_caregiving_profile"] = self._clip01(
            0.34 * symptoms["deceptive_caregiver_facade"]
            + 0.32 * symptoms["compartmentalized_abuse"]
            + 0.22 * symptoms["self_deceptive_justification"]
        )
        phenotypes["neuroimmune_trauma_loaded_profile"] = self._clip01(
            0.34 * latents["neuroimmune_axis_dysregulation"]
            + 0.34 * latents["trauma_sensitized_self_system"]
            + 0.20 * latents["frontolimbic_control_failure"]
        )
        phenotypes["child_risk_escalation_profile"] = self._clip01(
            0.34 * symptoms["illness_fabrication_or_induction"]
            + 0.30 * symptoms["persistence_despite_harm"]
            + 0.18 * symptoms["medical_system_manipulation"]
            + 0.08 * (1.0 - inputs["external_accountability"])
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }


if __name__ == "__main__":
    model = FactitiousDisorderImposedOnAnotherModel()
    bundle = model.build()

    print("\n=== Nodes (first 20) ===")
    print(bundle["nodes"].head(20).to_string(index=False))

    print("\n=== Edges (first 20) ===")
    print(bundle["edges"].head(20).to_string(index=False))

    if bundle["circuit_connectivity"].empty:
        print("\n=== Circuit connectivity ===")
        print("No circuit connectivity matrix was available in this environment.")
    else:
        print("\n=== Circuit connectivity (top rows) ===")
        print(bundle["circuit_connectivity"].head(10).to_string(index=False))

    example_region = "amygdala"
    print(f"\n=== Receptor table: {example_region} ===")
    receptor_df = bundle["receptors"].get(example_region, pd.DataFrame())
    print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor data returned.")

    print(f"\n=== Gene table: {example_region} ===")
    gene_df = bundle["genes"].get(example_region, pd.DataFrame())
    print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene-expression data returned.")

    print(f"\n=== Connectivity profile: {example_region} ===")
    conn_df = bundle["connectivity_profiles"].get(example_region, pd.DataFrame())
    print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile returned.")

    sim = model.simulate(
        genetic_trait_liability=0.65,
        early_life_adversity=0.75,
        immune_dysregulation_vulnerability=0.40,
        sick_role_social_reward=0.80,
        external_accountability=0.20,
        trauma_informed_treatment_support=0.15,
    )

    print("\n=== Simulation: inputs ===")
    print(sim["inputs"].to_string())

    print("\n=== Simulation: latents ===")
    print(sim["latents"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: regional state ===")
    print(sim["regional_state"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: symptoms ===")
    print(sim["symptoms"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: phenotypes ===")
    print(sim["phenotypes"].sort_values(ascending=False).to_string())

    # Useful interactive checks in a live siibra environment:
    # print(model.suggest_regions("ventral striatum").head(20).to_string(index=False))
    # print(model.suggest_regions("pons").head(20).to_string(index=False))
    # print(model.assign_mni_point((0, -20, 10)).head(10).to_string(index=False))
