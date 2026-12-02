# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Obsessive-Compulsive Personality Disorder siibra scaffold.

This script translates a chapter-level biological summary of Obsessive-
Compulsive Personality Disorder (OCPD) into a transparent, atlas-grounded
mechanistic scaffold using siibra. It is intended for research exploration,
education, and further model refinement. It is not a validated disease model,
and it must not be used for clinical diagnosis, treatment selection, or risk
prediction.

Design notes
------------
- The chapter is partly systems-level rather than parcel-precise, so some
  nodes are represented as clearly labeled proxies instead of forcing false
  anatomical precision. This is especially important for fronto-striatal loops
  and the right parieto-occipital contribution to spatial ordering.
- Higher values in ``regional_state`` reflect disorder-relevant burden,
  dysregulation, or inflexibility pressure rather than raw neural activation.
- The simulator is intentionally acyclic and normalized to 0..1 so the chapter's
  logic remains easy to inspect: inputs -> latent biology -> regional state ->
  symptoms -> phenotype summaries.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import siibra
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "This scaffold requires siibra-python. Install it before running this script."
    ) from exc


DEFAULT_OCPD_GENE_PANEL: List[str] = [
    "NR3C1",
    "FKBP5",
    "CRHR1",
    "BDNF",
    "SLC6A4",
    "COMT",
    "DRD2",
    "DRD1",
    "SLC6A3",
    "MAOA",
    "HTR2A",
    "GAD1",
]


class ObsessiveCompulsivePersonalityDisorderModel:
    """
    Atlas-grounded research scaffold for Obsessive-Compulsive Personality Disorder.

    The model captures chapter-level claims linking constitutional rigidity,
    controlling or traumatic developmental environments, chronic stress and
    hypercortisolemic burden, prefrontal and orbitofrontal dysfunction,
    fronto-striatal habit pressure, impaired emotional integration, and
    parieto-occipital ordering bias to the perfectionistic and overcontrolled
    phenotype described in OCPD.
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
            "ofc": [
                "Area Fo4 (OFC) left",
                "Area Fo3 (OFC) left",
                "Fo4 left",
                "Fo3 left",
                "orbitofrontal cortex left",
                "orbitofrontal",
                "frontal orbital",
            ],
            "polar_prefrontal": [
                "Area Fp1 left",
                "Area Fp2 left",
                "Fp1 left",
                "Fp2 left",
                "frontal pole left",
                "polar prefrontal cortex left",
                "frontal pole",
                "polar prefrontal",
            ],
            "dlpfc": [
                "Area 9/46d left",
                "Area 9/46v left",
                "Area 46 left",
                "Area 9 left",
                "Area MFG1 left",
                "Area MFG2 left",
                "Area MFG4 left",
                "Area MFG5 left",
                "middle frontal gyrus left",
                "dorsolateral prefrontal cortex left",
                "prefrontal cortex left",
                "middle frontal gyrus",
            ],
            "hippocampus": [
                "CA1 left",
                "CA3 left",
                "DG left",
                "hippocampus left",
                "hippocampus",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "Amygdala left",
                "amygdala",
            ],
            "dorsal_striatum_proxy": [
                "Body of Caudate Nucleus, caudate Nucleus (Basal Ganglia) left",
                "Associative Striatum, Putamen (Basal Ganglia) left",
                "Putamen left",
                "Caudate Nucleus left",
                "caudate nucleus left",
                "putamen left",
                "dorsal striatum left",
                "caudate",
                "putamen",
                "striatum",
            ],
            "right_parieto_occipital_proxy": [
                "Area hIP3 right",
                "Area hIP2 right",
                "Area 7A (SPL) right",
                "Area 7P (SPL) right",
                "superior parietal lobule right",
                "parieto-occipital right",
                "right parietal",
                "spatial cognition right",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_constitutional_liability": (
                "Constitutional or heritable liability for perfectionism, anxiety, control seeking, "
                "and rigid personality organization"
            ),
            "controlling_or_traumatic_upbringing": (
                "Highly controlling parenting, trauma, or early adversity capable of shaping stress, "
                "anxiety, and cognitive-control circuitry"
            ),
            "chronic_stress_load": (
                "Sustained stress burden associated with chronic hypercortisolemic pressure"
            ),
            "acute_adversity_trigger": (
                "Current adversity or triggering demand that can bring latent rigidity into fuller expression"
            ),
            "favorable_environment_buffer": (
                "Protective favorable circumstances that keep a constitutional diathesis milder or less impairing"
            ),
            "flexibility_support": (
                "Protective support for reflective functioning, flexibility, and adaptation to changing demands"
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "constitutional_rigidity_diathesis": (
                "Deeply ingrained perfectionistic and controlling style grounded in temperament and genetic liability"
            ),
            "epigenetic_stress_sensitization": (
                "Developmentally set stress and control circuitry shaped by early environment and gene regulation"
            ),
            "hpa_axis_hypercortisolemic_strain": (
                "Stress-axis burden affecting prefrontal and hippocampal function"
            ),
            "stress_induced_cognitive_inflexibility": (
                "Stress-related narrowing of judgment, set shifting, and adaptive response updating"
            ),
            "orbitofrontal_order_overvaluation": (
                "Overvaluation of order, control, lists, and exactness with reduced flexible updating of goals"
            ),
            "prefrontal_set_shifting_impairment": (
                "Executive inflexibility and impaired capacity to switch strategies or relax rigid plans"
            ),
            "frontostriatal_rigidity": (
                "Habit-like loop pressure and rigid repetition supported by fronto-striatal dysregulation"
            ),
            "pfc_limbic_disconnection": (
                "Poor integration of executive control systems with emotional information from limbic circuits"
            ),
            "emotion_underweighting_in_decision_making": (
                "Preference for rigid rules and control over affective or interpersonal cues"
            ),
            "spatial_order_symmetry_bias": (
                "Amplified tendency to privilege spatial order, exact arrangement, and symmetry-like structuring"
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "orderliness_preoccupation": (
                "Persistent preoccupation with order, details, and proper arrangement"
            ),
            "perfectionism_repetition": (
                "Excessive checking, repetition, and detail-focused performance that impairs efficiency"
            ),
            "cognitive_rigidity": (
                "Inflexibility, difficulty adapting, and overreliance on predetermined rules"
            ),
            "delegation_difficulty": (
                "Reluctance to delegate unless others submit exactly to the person's preferred method"
            ),
            "work_productivity_overdevotion": (
                "Excessive devotion to work, productivity, and controlled performance at the expense of flexibility"
            ),
            "interpersonal_control_antagonism": (
                "Controlling or antagonistic response when others do not conform to rigid expectations"
            ),
            "rule_over_affect_decision_style": (
                "Decision making driven more by rules and exactness than by emotion or interpersonal context"
            ),
            "symmetry_order_preoccupation": (
                "Heightened concern with ordering, arrangement, and symmetry-like structure"
            ),
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "genetic_constitutional_liability",
                "target": "constitutional_rigidity_diathesis",
                "relation": "raises a constitutional perfectionistic and controlling trait load",
                "ocpd_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "controlling_or_traumatic_upbringing",
                "target": "epigenetic_stress_sensitization",
                "relation": "sets long-term stress and control circuitry through gene-environment interaction",
                "ocpd_change": "increased",
                "weight": 0.42,
            },
            {
                "source": "controlling_or_traumatic_upbringing",
                "target": "constitutional_rigidity_diathesis",
                "relation": "reinforces a rigid, controlling personality organization",
                "ocpd_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "chronic_stress_load",
                "target": "hpa_axis_hypercortisolemic_strain",
                "relation": "increases chronic cortisol-related burden on executive and memory systems",
                "ocpd_change": "increased",
                "weight": 0.46,
            },
            {
                "source": "acute_adversity_trigger",
                "target": "hpa_axis_hypercortisolemic_strain",
                "relation": "pushes latent vulnerability into active stress expression",
                "ocpd_change": "increased",
                "weight": 0.25,
            },
            {
                "source": "favorable_environment_buffer",
                "target": "constitutional_rigidity_diathesis",
                "relation": "keeps a latent diathesis milder under favorable circumstances",
                "ocpd_change": "decreased",
                "weight": -0.18,
            },
            {
                "source": "flexibility_support",
                "target": "stress_induced_cognitive_inflexibility",
                "relation": "supports adaptive updating and reduces rigid overcontrol",
                "ocpd_change": "decreased",
                "weight": -0.22,
            },
            {
                "source": "epigenetic_stress_sensitization",
                "target": "hpa_axis_hypercortisolemic_strain",
                "relation": "sensitizes the stress-response system",
                "ocpd_change": "increased",
                "weight": 0.24,
            },
            {
                "source": "hpa_axis_hypercortisolemic_strain",
                "target": "stress_induced_cognitive_inflexibility",
                "relation": "impairs judgment, flexibility, and executive adaptation under stress",
                "ocpd_change": "increased",
                "weight": 0.39,
            },
            {
                "source": "stress_induced_cognitive_inflexibility",
                "target": "prefrontal_set_shifting_impairment",
                "relation": "narrows adaptive strategy switching and planning",
                "ocpd_change": "increased",
                "weight": 0.38,
            },
            {
                "source": "constitutional_rigidity_diathesis",
                "target": "orbitofrontal_order_overvaluation",
                "relation": "loads valuation systems toward order, control, and exactness",
                "ocpd_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "orbitofrontal_order_overvaluation",
                "target": "frontostriatal_rigidity",
                "relation": "biases habitual loops toward rule-bound persistence",
                "ocpd_change": "increased",
                "weight": 0.33,
            },
            {
                "source": "prefrontal_set_shifting_impairment",
                "target": "frontostriatal_rigidity",
                "relation": "reduces flexible overriding of established task rules and habits",
                "ocpd_change": "increased",
                "weight": 0.26,
            },
            {
                "source": "hpa_axis_hypercortisolemic_strain",
                "target": "pfc_limbic_disconnection",
                "relation": "weakens integration of emotional information into executive control",
                "ocpd_change": "increased",
                "weight": 0.29,
            },
            {
                "source": "pfc_limbic_disconnection",
                "target": "emotion_underweighting_in_decision_making",
                "relation": "favours rigid rules over affective cues",
                "ocpd_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "frontostriatal_rigidity",
                "target": "spatial_order_symmetry_bias",
                "relation": "reinforces structured ordering and arrangement biases",
                "ocpd_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "orbitofrontal_order_overvaluation",
                "target": "ofc",
                "relation": "maps disorder burden onto orbitofrontal valuation circuitry",
                "ocpd_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "prefrontal_set_shifting_impairment",
                "target": "polar_prefrontal",
                "relation": "burdens polar-prefrontal goal updating and higher-order control",
                "ocpd_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "prefrontal_set_shifting_impairment",
                "target": "dlpfc",
                "relation": "burdens executive flexibility and planning circuitry",
                "ocpd_change": "increased",
                "weight": 0.42,
            },
            {
                "source": "hpa_axis_hypercortisolemic_strain",
                "target": "hippocampus",
                "relation": "loads stress-sensitive memory and contextual regulation systems",
                "ocpd_change": "increased",
                "weight": 0.37,
            },
            {
                "source": "pfc_limbic_disconnection",
                "target": "amygdala",
                "relation": "reduces balanced integration of affective signals",
                "ocpd_change": "increased",
                "weight": 0.22,
            },
            {
                "source": "frontostriatal_rigidity",
                "target": "dorsal_striatum_proxy",
                "relation": "maps rigid habit pressure onto fronto-striatal loops",
                "ocpd_change": "increased",
                "weight": 0.45,
            },
            {
                "source": "spatial_order_symmetry_bias",
                "target": "right_parieto_occipital_proxy",
                "relation": "maps ordering and spatial arrangement bias onto parieto-occipital circuitry",
                "ocpd_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "ofc",
                "target": "orderliness_preoccupation",
                "relation": "supports overvaluation of order and control",
                "ocpd_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "dorsal_striatum_proxy",
                "target": "perfectionism_repetition",
                "relation": "supports repetitive, overlearned, efficiency-reducing task style",
                "ocpd_change": "increased",
                "weight": 0.31,
            },
            {
                "source": "dlpfc",
                "target": "cognitive_rigidity",
                "relation": "burdened executive control increases inflexibility",
                "ocpd_change": "increased",
                "weight": 0.29,
            },
            {
                "source": "emotion_underweighting_in_decision_making",
                "target": "rule_over_affect_decision_style",
                "relation": "drives decisions toward exact rules rather than emotional context",
                "ocpd_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "amygdala",
                "target": "interpersonal_control_antagonism",
                "relation": "threat-reactive emotional signals can surface as controlling antagonism",
                "ocpd_change": "increased",
                "weight": 0.18,
            },
            {
                "source": "spatial_order_symmetry_bias",
                "target": "symmetry_order_preoccupation",
                "relation": "reinforces arrangement and symmetry concerns",
                "ocpd_change": "increased",
                "weight": 0.34,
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

    @staticmethod
    def _preferred_hemi(query: str) -> Optional[str]:
        lower = str(query).lower()
        if " right" in lower or lower.endswith("right") or "(right)" in lower:
            return "right"
        if " left" in lower or lower.endswith("left") or "(left)" in lower:
            return "left"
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

        out: List[Any] = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if "julich" in str(parc_name).lower():
                out.append(region)
        return out

    def _region_rank(self, region: Any, preferred_hemi: Optional[str] = None) -> Tuple[int, int, int]:
        name = self._name_of(region).lower()
        if preferred_hemi == "right":
            hemi_bonus = 0 if "right" in name else 1
            opposite_penalty = 1 if "left" in name else 0
        else:
            hemi_bonus = 0 if "left" in name else 1
            opposite_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {"amygdala", "hippocampus", "prefrontal cortex"} else 0
        return (hemi_bonus, opposite_penalty, generic_penalty)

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
                preferred_hemi = self._preferred_hemi(spec)
                matches = sorted(matches, key=lambda r: self._region_rank(r, preferred_hemi))
                return matches[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        seen = set()
        preferred_hemi = self._preferred_hemi(keyword)
        matches = self._julich_matches(keyword)
        for region in sorted(matches, key=lambda r: self._region_rank(r, preferred_hemi)):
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
        centroid_xyz = self._coerce_xyz(getattr(main, "centroid", None))
        volume_mm3: Optional[float]
        try:
            vol = float(getattr(main, "volume", float("nan")))
            volume_mm3 = vol if np.isfinite(vol) else None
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
            hemi_match = int(
                ("left" in normalized_region and "left" in nlabel)
                or ("right" in normalized_region and "right" in nlabel)
            )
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
        gene_panel: Sequence[str] = DEFAULT_OCPD_GENE_PANEL,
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
                self.region_objects[key] = None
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
                    "description": "Atlas-backed circuit node",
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
        genetic_constitutional_liability: float = 0.55,
        controlling_or_traumatic_upbringing: float = 0.55,
        chronic_stress_load: float = 0.60,
        acute_adversity_trigger: float = 0.45,
        favorable_environment_buffer: float = 0.30,
        flexibility_support: float = 0.25,
    ) -> Dict[str, pd.Series]:
        """
        Run a simple normalized one-pass simulation.

        Parameters are normalized to 0..1:
        - higher genetic_constitutional_liability means stronger constitutional perfectionism/control risk
        - higher controlling_or_traumatic_upbringing means stronger early environmental loading
        - higher chronic_stress_load means higher persistent hypercortisolemic pressure
        - higher acute_adversity_trigger means greater current stress expression
        - higher favorable_environment_buffer means more protective favorable circumstances
        - higher flexibility_support means more adaptive support for reflection and flexibility
        """
        g = self._clip01(genetic_constitutional_liability)
        e = self._clip01(controlling_or_traumatic_upbringing)
        s = self._clip01(chronic_stress_load)
        a = self._clip01(acute_adversity_trigger)
        f = self._clip01(favorable_environment_buffer)
        r = self._clip01(flexibility_support)

        inputs = pd.Series(
            {
                "genetic_constitutional_liability": g,
                "controlling_or_traumatic_upbringing": e,
                "chronic_stress_load": s,
                "acute_adversity_trigger": a,
                "favorable_environment_buffer": f,
                "flexibility_support": r,
            },
            name="inputs",
        )

        constitutional_rigidity_diathesis = self._clip01(
            0.48 * g + 0.25 * e + 0.12 * a - 0.20 * f - 0.08 * r
        )
        epigenetic_stress_sensitization = self._clip01(
            0.46 * e + 0.18 * g + 0.12 * s - 0.18 * f
        )
        hpa_axis_hypercortisolemic_strain = self._clip01(
            0.50 * s + 0.18 * a + 0.18 * epigenetic_stress_sensitization - 0.18 * f - 0.12 * r
        )
        stress_induced_cognitive_inflexibility = self._clip01(
            0.34 * hpa_axis_hypercortisolemic_strain
            + 0.24 * constitutional_rigidity_diathesis
            + 0.16 * a
            + 0.12 * e
            - 0.20 * r
        )
        orbitofrontal_order_overvaluation = self._clip01(
            0.34 * constitutional_rigidity_diathesis
            + 0.26 * stress_induced_cognitive_inflexibility
            + 0.16 * e
            - 0.16 * r
        )
        prefrontal_set_shifting_impairment = self._clip01(
            0.34 * hpa_axis_hypercortisolemic_strain
            + 0.28 * stress_induced_cognitive_inflexibility
            + 0.14 * e
            - 0.18 * r
        )
        frontostriatal_rigidity = self._clip01(
            0.34 * constitutional_rigidity_diathesis
            + 0.28 * orbitofrontal_order_overvaluation
            + 0.22 * prefrontal_set_shifting_impairment
            + 0.08 * s
            - 0.14 * r
        )
        pfc_limbic_disconnection = self._clip01(
            0.30 * hpa_axis_hypercortisolemic_strain
            + 0.26 * prefrontal_set_shifting_impairment
            + 0.18 * stress_induced_cognitive_inflexibility
            + 0.10 * e
            - 0.14 * r
        )
        emotion_underweighting_in_decision_making = self._clip01(
            0.42 * pfc_limbic_disconnection
            + 0.24 * orbitofrontal_order_overvaluation
            + 0.14 * constitutional_rigidity_diathesis
            - 0.10 * r
        )
        spatial_order_symmetry_bias = self._clip01(
            0.34 * frontostriatal_rigidity
            + 0.24 * orbitofrontal_order_overvaluation
            + 0.18 * prefrontal_set_shifting_impairment
            - 0.10 * r
        )

        latents = pd.Series(
            {
                "constitutional_rigidity_diathesis": constitutional_rigidity_diathesis,
                "epigenetic_stress_sensitization": epigenetic_stress_sensitization,
                "hpa_axis_hypercortisolemic_strain": hpa_axis_hypercortisolemic_strain,
                "stress_induced_cognitive_inflexibility": stress_induced_cognitive_inflexibility,
                "orbitofrontal_order_overvaluation": orbitofrontal_order_overvaluation,
                "prefrontal_set_shifting_impairment": prefrontal_set_shifting_impairment,
                "frontostriatal_rigidity": frontostriatal_rigidity,
                "pfc_limbic_disconnection": pfc_limbic_disconnection,
                "emotion_underweighting_in_decision_making": emotion_underweighting_in_decision_making,
                "spatial_order_symmetry_bias": spatial_order_symmetry_bias,
            },
            name="latents",
        )

        ofc = self._clip01(
            0.46 * orbitofrontal_order_overvaluation
            + 0.22 * frontostriatal_rigidity
            + 0.12 * hpa_axis_hypercortisolemic_strain
        )
        polar_prefrontal = self._clip01(
            0.38 * prefrontal_set_shifting_impairment
            + 0.22 * orbitofrontal_order_overvaluation
            + 0.12 * hpa_axis_hypercortisolemic_strain
        )
        dlpfc = self._clip01(
            0.44 * prefrontal_set_shifting_impairment
            + 0.28 * stress_induced_cognitive_inflexibility
            + 0.14 * hpa_axis_hypercortisolemic_strain
        )
        hippocampus = self._clip01(
            0.42 * hpa_axis_hypercortisolemic_strain
            + 0.24 * epigenetic_stress_sensitization
            + 0.12 * stress_induced_cognitive_inflexibility
        )
        amygdala = self._clip01(
            0.30 * hpa_axis_hypercortisolemic_strain
            + 0.24 * pfc_limbic_disconnection
            + 0.16 * a
            + 0.10 * e
        )
        dorsal_striatum_proxy = self._clip01(
            0.48 * frontostriatal_rigidity
            + 0.18 * orbitofrontal_order_overvaluation
            + 0.14 * stress_induced_cognitive_inflexibility
        )
        right_parieto_occipital_proxy = self._clip01(
            0.40 * spatial_order_symmetry_bias
            + 0.18 * frontostriatal_rigidity
            + 0.12 * stress_induced_cognitive_inflexibility
        )

        regional_state = pd.Series(
            {
                "ofc": ofc,
                "polar_prefrontal": polar_prefrontal,
                "dlpfc": dlpfc,
                "hippocampus": hippocampus,
                "amygdala": amygdala,
                "dorsal_striatum_proxy": dorsal_striatum_proxy,
                "right_parieto_occipital_proxy": right_parieto_occipital_proxy,
            },
            name="regional_state",
        )

        orderliness_preoccupation = self._clip01(
            0.40 * orbitofrontal_order_overvaluation
            + 0.22 * frontostriatal_rigidity
            + 0.14 * right_parieto_occipital_proxy
        )
        perfectionism_repetition = self._clip01(
            0.34 * stress_induced_cognitive_inflexibility
            + 0.28 * ofc
            + 0.20 * dorsal_striatum_proxy
            + 0.08 * dlpfc
        )
        cognitive_rigidity = self._clip01(
            0.38 * prefrontal_set_shifting_impairment
            + 0.30 * frontostriatal_rigidity
            + 0.18 * hpa_axis_hypercortisolemic_strain
        )
        delegation_difficulty = self._clip01(
            0.32 * orbitofrontal_order_overvaluation
            + 0.26 * cognitive_rigidity
            + 0.16 * emotion_underweighting_in_decision_making
        )
        work_productivity_overdevotion = self._clip01(
            0.34 * constitutional_rigidity_diathesis
            + 0.24 * orderliness_preoccupation
            + 0.20 * cognitive_rigidity
        )
        interpersonal_control_antagonism = self._clip01(
            0.34 * emotion_underweighting_in_decision_making
            + 0.22 * orderliness_preoccupation
            + 0.20 * amygdala
            + 0.10 * hpa_axis_hypercortisolemic_strain
        )
        rule_over_affect_decision_style = self._clip01(
            0.44 * emotion_underweighting_in_decision_making
            + 0.28 * pfc_limbic_disconnection
            + 0.12 * dlpfc
        )
        symmetry_order_preoccupation = self._clip01(
            0.36 * spatial_order_symmetry_bias
            + 0.24 * orderliness_preoccupation
            + 0.16 * right_parieto_occipital_proxy
        )

        symptoms = pd.Series(
            {
                "orderliness_preoccupation": orderliness_preoccupation,
                "perfectionism_repetition": perfectionism_repetition,
                "cognitive_rigidity": cognitive_rigidity,
                "delegation_difficulty": delegation_difficulty,
                "work_productivity_overdevotion": work_productivity_overdevotion,
                "interpersonal_control_antagonism": interpersonal_control_antagonism,
                "rule_over_affect_decision_style": rule_over_affect_decision_style,
                "symmetry_order_preoccupation": symmetry_order_preoccupation,
            },
            name="symptoms",
        )

        phenotypes = pd.Series(
            {
                "perfectionistic_control_profile": self._clip01(
                    np.mean(
                        [
                            orderliness_preoccupation,
                            perfectionism_repetition,
                            delegation_difficulty,
                            work_productivity_overdevotion,
                        ]
                    )
                ),
                "stress_amplified_rigidity_profile": self._clip01(
                    np.mean(
                        [
                            hpa_axis_hypercortisolemic_strain,
                            cognitive_rigidity,
                            interpersonal_control_antagonism,
                        ]
                    )
                ),
                "rule_bound_executive_profile": self._clip01(
                    np.mean(
                        [
                            prefrontal_set_shifting_impairment,
                            frontostriatal_rigidity,
                            rule_over_affect_decision_style,
                        ]
                    )
                ),
                "symmetry_ordering_profile": self._clip01(
                    np.mean(
                        [
                            spatial_order_symmetry_bias,
                            symmetry_order_preoccupation,
                            right_parieto_occipital_proxy,
                        ]
                    )
                ),
            },
            name="phenotypes",
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }


def _print_section(title: str, obj: Any, max_rows: int = 12) -> None:
    print(f"\n=== {title} ===")
    if isinstance(obj, pd.DataFrame):
        if obj.empty:
            print("(empty)")
        else:
            print(obj.head(max_rows).to_string(index=False))
    elif isinstance(obj, pd.Series):
        print(obj.round(4).to_string())
    else:
        print(obj)


if __name__ == "__main__":
    model = ObsessiveCompulsivePersonalityDisorderModel()

    bundle = model.build()

    _print_section("Nodes", bundle["nodes"], max_rows=40)
    _print_section("Edges", bundle["edges"], max_rows=40)

    resolved_rows = []
    for key, region in bundle["regions"].items():
        resolved_rows.append(
            {
                "node_key": key,
                "resolved": region is not None,
                "region_name": getattr(region, "name", None),
                "identifier": getattr(region, "identifier", None),
            }
        )
    _print_section("Resolved regions", pd.DataFrame(resolved_rows), max_rows=20)

    for probe_key in ("ofc", "dlpfc", "hippocampus", "amygdala", "dorsal_striatum_proxy"):
        _print_section(f"Receptors: {probe_key}", bundle["receptors"].get(probe_key, pd.DataFrame()), max_rows=10)
        _print_section(f"Genes: {probe_key}", bundle["genes"].get(probe_key, pd.DataFrame()), max_rows=10)
        _print_section(
            f"Connectivity profile: {probe_key}",
            bundle["connectivity_profiles"].get(probe_key, pd.DataFrame()),
            max_rows=10,
        )

    _print_section("Circuit connectivity", bundle["circuit_connectivity"], max_rows=30)

    sim = model.simulate(
        genetic_constitutional_liability=0.62,
        controlling_or_traumatic_upbringing=0.58,
        chronic_stress_load=0.68,
        acute_adversity_trigger=0.50,
        favorable_environment_buffer=0.22,
        flexibility_support=0.20,
    )
    _print_section("Simulation inputs", sim["inputs"])
    _print_section("Latent biology", sim["latents"])
    _print_section("Regional state", sim["regional_state"])
    _print_section("Symptoms", sim["symptoms"])
    _print_section("Phenotypes", sim["phenotypes"])

    # Example coordinate assignment for later local testing:
    # print(model.assign_mni_point((-6, 34, -12)).head(10).to_string(index=False))
