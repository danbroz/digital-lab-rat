# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Selective Mutism atlas-grounded siibra scaffold.

This script translates a chapter-level biological discussion of Selective Mutism
into a transparent, atlas-grounded mechanistic scaffold using siibra. The
chapter explicitly notes that direct disorder-specific neuroimaging and
molecular-genetic evidence is limited, so this model is intentionally
inferential, conservative, and designed for research exploration rather than
clinical decision-making.

Design principles
-----------------
- Use atlas-backed anchors only where the chapter is reasonably specific.
- Keep chemistry as latent biology unless the text clearly localizes it.
- Represent systems-level claims with explicit proxies instead of inventing
  false parcel precision.
- Keep the simulator acyclic and normalized to 0..1 for interpretability.

Important
---------
This scaffold is a research and teaching aid. It is not a validated disease
model and must not be used for diagnosis or treatment decisions.
"""

import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import siibra
except Exception as exc:  # pragma: no cover - environment dependent
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - environment dependent
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_SELECTIVE_MUTISM_GENE_PANEL: List[str] = [
    "SLC6A4",   # serotonin transporter / anxiety liability
    "HTR1A",    # serotonin receptor 1A
    "HTR2A",    # serotonin receptor 2A
    "GAD1",     # GABA synthesis
    "GAD2",     # GABA synthesis
    "GABRA2",   # GABA-A receptor subunit
    "GABRB3",   # GABA-A receptor subunit
    "BDNF",     # developmental plasticity and stress adaptation
    "FKBP5",    # stress-sensitivity regulation
    "NR3C1",    # glucocorticoid receptor
    "CRHR1",    # stress-response signaling
    "OXTR",     # social behavior / affiliative modulation
    "FOXP2",    # speech and language development relevance
    "CNTNAP2",  # language / developmental communication relevance
]


class SelectiveMutismModel:
    """
    Atlas-grounded research scaffold for Selective Mutism.

    The chapter frames Selective Mutism as a circuit-level disorder involving:
    - serotonergic anxiety vulnerability,
    - reduced GABAergic inhibitory tone in fear/anxiety circuits,
    - heritable behavioral inhibition and social-anxiety liability,
    - amygdala over-reactivity to social threat,
    - insufficient prefrontal regulation,
    - disruption of the broader social-brain and speech-initiation network.

    Several nodes therefore remain explicit proxies because the chapter is more
    systems-level than parcel-precise.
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
                "siibra is required to use this scaffold. Install siibra in your "
                "Python environment before running the model."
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

        # Conservative atlas anchors and explicit proxies.
        # The chapter names amygdala, ACC, medial PFC, TPJ, STS, and speech-
        # related motor circuitry. Several are represented as proxies because
        # Julich labels vary across environments and the text is systems-level.
        self.region_candidates: Dict[str, List[str]] = {
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "Amygdala left",
                "amygdala",
            ],
            "acc": [
                "Area p24ab left",
                "Area p24pr left",
                "Area a24pr left",
                "anterior cingulate cortex left",
                "ACC",
            ],
            "mpfc_proxy": [
                "Area 32 left",
                "Area s32 left",
                "Area 14m left",
                "medial prefrontal cortex left",
                "mPFC",
            ],
            "tpj_proxy": [
                "Area PGp left",
                "Area PGa left",
                "Area PFm left",
                "temporo parietal junction left",
                "TPJ",
            ],
            "sts_proxy": [
                "superior temporal sulcus left",
                "superior temporal sulcus",
                "superior temporal",
                "STS",
            ],
            "speech_motor_proxy": [
                "Area 44 left",
                "Area 45 left",
                "inferior frontal gyrus left",
                "pars opercularis left",
                "Broca",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "amygdala": (
                "Threat-salience node central to the chapter's model of excessive "
                "fear response to social stimuli."
            ),
            "acc": (
                "Anterior cingulate node representing monitoring, regulation, and "
                "social-cognitive control under threat."
            ),
            "mpfc_proxy": (
                "Proxy for medial prefrontal control within the social-brain network "
                "and top-down regulation of amygdala-driven fear."
            ),
            "tpj_proxy": (
                "Proxy for temporoparietal-junction social-cognition circuitry that "
                "supports interpretation of others' intentions and social context."
            ),
            "sts_proxy": (
                "Proxy for superior-temporal social-perceptual circuitry involved in "
                "processing social cues relevant to communication."
            ),
            "speech_motor_proxy": (
                "Proxy for left frontal speech-initiation / speech-motor circuitry "
                "that may be suppressed during socially triggered mutism."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_behavioral_inhibition": (
                "Inherited liability for behavioral inhibition, social anxiety, and "
                "fearful withdrawal in novel social settings"
            ),
            "developmental_language_vulnerability": (
                "Developmental vulnerability affecting expressive language or speech "
                "initiation efficiency"
            ),
            "early_social_stress": (
                "Adverse developmental or family-context stress shaping later social "
                "threat sensitivity"
            ),
            "social_evaluative_threat_load": (
                "Current performance pressure, scrutiny, criticism, or interpersonal "
                "social-evaluative demand"
            ),
            "secure_context_support": (
                "Protective secure-base context that reduces threat and permits speech"
            ),
            "anxiety_reduction_support": (
                "Protective anxiety-lowering support such as therapy, exposure work, "
                "or medication that reduces fear burden"
            ),
            "social_communication_support": (
                "Protective communication coaching and graded social-skill support "
                "that improves expressive participation"
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "behavioral_inhibition_trait": (
                "Heritable fearful-withdrawn temperament that primes social freezing"
            ),
            "serotonergic_anxiety_vulnerability": (
                "Serotonergic dysregulation contributing to social anxiety and threat bias"
            ),
            "gabaergic_inhibitory_deficit": (
                "Reduced inhibitory tone within fear and anxiety circuits"
            ),
            "amygdala_threat_bias": (
                "Exaggerated fear response to social or evaluative stimuli"
            ),
            "frontolimbic_regulatory_failure": (
                "Insufficient prefrontal regulation of limbic threat and arousal"
            ),
            "social_brain_processing_disruption": (
                "Disruption of medial-PFC/TPJ/STS/ACC social-cognitive processing"
            ),
            "speech_motor_freeze": (
                "Fear-linked suppression of speech-initiation and speech-motor output"
            ),
            "language_expression_bottleneck": (
                "Interaction between communication vulnerability and anxiety-driven "
                "speech shutdown"
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "situational_mutism": (
                "Failure to speak in specific social settings despite capacity for speech elsewhere"
            ),
            "speech_initiation_failure": (
                "Marked difficulty initiating spoken responses when socially threatened"
            ),
            "social_avoidance": (
                "Avoidance or withdrawal from socially demanding speaking situations"
            ),
            "heightened_self_consciousness": (
                "Painful self-monitoring and fear of negative evaluation during interaction"
            ),
            "peer_interaction_impairment": (
                "Reduced reciprocal social communication and peer participation"
            ),
            "academic_participation_impairment": (
                "Difficulty participating verbally in classroom or structured settings"
            ),
            "negative_feedback_cycle": (
                "Mutism, awkwardness, and negative social feedback reinforcing future silence"
            ),
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "genetic_behavioral_inhibition",
                "target": "behavioral_inhibition_trait",
                "relation": "raises fearful withdrawal and early inhibition temperament",
                "selective_mutism_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "genetic_behavioral_inhibition",
                "target": "serotonergic_anxiety_vulnerability",
                "relation": "increases inherited social-anxiety liability",
                "selective_mutism_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "genetic_behavioral_inhibition",
                "target": "gabaergic_inhibitory_deficit",
                "relation": "raises vulnerability to weaker inhibitory damping of fear circuitry",
                "selective_mutism_change": "increased",
                "weight": 0.26,
            },
            {
                "source": "developmental_language_vulnerability",
                "target": "language_expression_bottleneck",
                "relation": "adds communication friction that can worsen socially triggered silence",
                "selective_mutism_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "early_social_stress",
                "target": "serotonergic_anxiety_vulnerability",
                "relation": "sensitizes anxiety-related systems through development",
                "selective_mutism_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "early_social_stress",
                "target": "gabaergic_inhibitory_deficit",
                "relation": "reduces effective inhibitory buffering of fear circuits",
                "selective_mutism_change": "increased",
                "weight": 0.26,
            },
            {
                "source": "social_evaluative_threat_load",
                "target": "amygdala_threat_bias",
                "relation": "acutely heightens fear response to scrutiny and social demand",
                "selective_mutism_change": "increased",
                "weight": 0.33,
            },
            {
                "source": "behavioral_inhibition_trait",
                "target": "amygdala_threat_bias",
                "relation": "primes the child for fearful withdrawal in novel social settings",
                "selective_mutism_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "serotonergic_anxiety_vulnerability",
                "target": "amygdala_threat_bias",
                "relation": "raises anxiety-linked threat responsivity",
                "selective_mutism_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "gabaergic_inhibitory_deficit",
                "target": "amygdala_threat_bias",
                "relation": "permits chronic over-activation of fear-processing circuitry",
                "selective_mutism_change": "increased",
                "weight": 0.30,
            },
            {
                "source": "amygdala",
                "target": "amygdala_threat_bias",
                "relation": "implements the chapter's overactive threat-response node",
                "selective_mutism_change": "hyper-reactive",
                "weight": 0.32,
            },
            {
                "source": "mpfc_proxy",
                "target": "frontolimbic_regulatory_failure",
                "relation": "reduced medial-prefrontal control weakens amygdala regulation",
                "selective_mutism_change": "increased dysfunction",
                "weight": 0.26,
            },
            {
                "source": "acc",
                "target": "frontolimbic_regulatory_failure",
                "relation": "weaker monitoring and regulation increase top-down control failure",
                "selective_mutism_change": "increased dysfunction",
                "weight": 0.24,
            },
            {
                "source": "amygdala_threat_bias",
                "target": "frontolimbic_regulatory_failure",
                "relation": "fear pressure overwhelms prefrontal regulation",
                "selective_mutism_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "amygdala_threat_bias",
                "target": "speech_motor_freeze",
                "relation": "fear response inhibits motor circuits needed for speech production",
                "selective_mutism_change": "increased",
                "weight": 0.40,
            },
            {
                "source": "frontolimbic_regulatory_failure",
                "target": "social_brain_processing_disruption",
                "relation": "weak regulation disrupts accurate social-cognitive processing",
                "selective_mutism_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "social_evaluative_threat_load",
                "target": "social_brain_processing_disruption",
                "relation": "anxiety interferes with interpretation of social information",
                "selective_mutism_change": "increased",
                "weight": 0.22,
            },
            {
                "source": "tpj_proxy",
                "target": "social_brain_processing_disruption",
                "relation": "social-intention inference circuit burden worsens communication strain",
                "selective_mutism_change": "increased dysfunction",
                "weight": 0.18,
            },
            {
                "source": "sts_proxy",
                "target": "social_brain_processing_disruption",
                "relation": "social-cue processing burden contributes to communicative overload",
                "selective_mutism_change": "increased dysfunction",
                "weight": 0.18,
            },
            {
                "source": "speech_motor_proxy",
                "target": "speech_motor_freeze",
                "relation": "speech-initiation circuitry becomes suppressed under threat",
                "selective_mutism_change": "increased dysfunction",
                "weight": 0.22,
            },
            {
                "source": "social_brain_processing_disruption",
                "target": "language_expression_bottleneck",
                "relation": "social-cognitive disruption makes expressive participation harder",
                "selective_mutism_change": "increased",
                "weight": 0.24,
            },
            {
                "source": "speech_motor_freeze",
                "target": "situational_mutism",
                "relation": "directly drives the setting-specific inability to speak",
                "selective_mutism_change": "increased",
                "weight": 0.42,
            },
            {
                "source": "language_expression_bottleneck",
                "target": "situational_mutism",
                "relation": "communication bottlenecks amplify silence in demanding settings",
                "selective_mutism_change": "increased",
                "weight": 0.24,
            },
            {
                "source": "speech_motor_freeze",
                "target": "speech_initiation_failure",
                "relation": "freezing blocks spoken response initiation",
                "selective_mutism_change": "increased",
                "weight": 0.44,
            },
            {
                "source": "amygdala_threat_bias",
                "target": "social_avoidance",
                "relation": "fear bias promotes withdrawal from speaking situations",
                "selective_mutism_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "social_brain_processing_disruption",
                "target": "heightened_self_consciousness",
                "relation": "misreading social demands intensifies self-monitoring and discomfort",
                "selective_mutism_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "situational_mutism",
                "target": "peer_interaction_impairment",
                "relation": "lack of speech impairs reciprocal peer interaction",
                "selective_mutism_change": "increased",
                "weight": 0.32,
            },
            {
                "source": "heightened_self_consciousness",
                "target": "peer_interaction_impairment",
                "relation": "self-conscious distress disrupts social participation",
                "selective_mutism_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "situational_mutism",
                "target": "academic_participation_impairment",
                "relation": "silence interferes with classroom participation and performance",
                "selective_mutism_change": "increased",
                "weight": 0.34,
            },
            {
                "source": "peer_interaction_impairment",
                "target": "negative_feedback_cycle",
                "relation": "awkward or withdrawn interactions elicit reinforcing negative feedback",
                "selective_mutism_change": "increased",
                "weight": 0.28,
            },
            {
                "source": "negative_feedback_cycle",
                "target": "social_evaluative_threat_load",
                "relation": "negative experiences make future speaking contexts feel more threatening",
                "selective_mutism_change": "increased",
                "weight": 0.20,
            },
            {
                "source": "secure_context_support",
                "target": "amygdala_threat_bias",
                "relation": "felt safety dampens excessive fear response",
                "selective_mutism_change": "decreased",
                "weight": -0.22,
            },
            {
                "source": "secure_context_support",
                "target": "social_avoidance",
                "relation": "secure-base conditions reduce withdrawal from communication",
                "selective_mutism_change": "decreased",
                "weight": -0.18,
            },
            {
                "source": "anxiety_reduction_support",
                "target": "serotonergic_anxiety_vulnerability",
                "relation": "anxiety-lowering intervention reduces fear burden",
                "selective_mutism_change": "decreased",
                "weight": -0.24,
            },
            {
                "source": "anxiety_reduction_support",
                "target": "speech_motor_freeze",
                "relation": "lower anxiety can release speech in previously mute situations",
                "selective_mutism_change": "decreased",
                "weight": -0.22,
            },
            {
                "source": "social_communication_support",
                "target": "social_brain_processing_disruption",
                "relation": "graded skill-building strengthens social-cognitive participation",
                "selective_mutism_change": "decreased",
                "weight": -0.20,
            },
            {
                "source": "social_communication_support",
                "target": "language_expression_bottleneck",
                "relation": "communication support improves expressive access in demanding settings",
                "selective_mutism_change": "decreased",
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
        if isinstance(obj, (list, tuple, set, frozenset, pd.Index, np.ndarray)):
            parts: List[str] = []
            for item in obj:
                name = getattr(item, "name", str(item))
                if name not in parts:
                    parts.append(name)
            if not parts:
                return str(obj)
            if len(parts) <= 4:
                return " + ".join(parts)
            return " + ".join(parts[:4]) + " + ..."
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
    def _tokenize(text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-z0-9]+", str(text).lower()) if len(tok) >= 3}

    @staticmethod
    def _numeric_scalar(value: Any) -> Optional[float]:
        if isinstance(value, pd.DataFrame):
            try:
                numeric = value.apply(pd.to_numeric, errors="coerce").stack().dropna()
            except Exception:
                return None
            return float(numeric.mean()) if not numeric.empty else None

        if isinstance(value, pd.Series):
            try:
                numeric = pd.to_numeric(value, errors="coerce").dropna()
            except Exception:
                return None
            return float(numeric.mean()) if not numeric.empty else None

        try:
            return float(value)
        except Exception:
            return None

    def _selection_to_series(self, selection: Any, axis: str) -> pd.Series:
        if isinstance(selection, pd.Series):
            try:
                raw = pd.Series(selection.to_numpy(), index=selection.index, dtype=object)
                series = pd.to_numeric(raw, errors="coerce").dropna()
            except Exception:
                try:
                    series = pd.Series(
                        [self._numeric_scalar(v) for v in selection.tolist()],
                        index=selection.index,
                        dtype=float,
                    ).dropna()
                except Exception:
                    return pd.Series(dtype=float)
            return series.sort_values(ascending=False)

        if isinstance(selection, pd.DataFrame):
            try:
                numeric = selection.apply(pd.to_numeric, errors="coerce")
            except Exception:
                numeric = selection.applymap(self._numeric_scalar)
            if numeric.empty:
                return pd.Series(dtype=float)
            if axis == "index":
                series = numeric.mean(axis=0, skipna=True)
            else:
                series = numeric.mean(axis=1, skipna=True)
            return series.dropna().sort_values(ascending=False)

        scalar = self._numeric_scalar(selection)
        if scalar is None:
            return pd.Series(dtype=float)
        return pd.Series([scalar])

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
            "anterior cingulate cortex",
            "prefrontal cortex",
            "superior temporal sulcus",
            "temporo parietal junction",
            "inferior frontal gyrus",
        } else 0
        short_name_penalty = 1 if len(name) < 9 else 0
        return (left_bonus, proxy_penalty, generic_penalty, short_name_penalty)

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

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = str(region.name).lower()
        region_id = str(getattr(region, "identifier", "")).lower()
        region_tokens = self._tokenize(region_name)

        def label_name(label: Any) -> str:
            return self._name_of(label).lower()

        # Exact name or identifier match.
        for label in labels:
            lname = label_name(label)
            lid = str(getattr(label, "identifier", "")).lower()
            if lname == region_name:
                return label
            if region_id and (region_id == lname or region_id == lid):
                return label

        # Direct containment match.
        for label in labels:
            lname = label_name(label)
            if region_name in lname or lname in region_name:
                return label

        # Token-overlap fallback.
        best_label: Optional[Any] = None
        best_score = 0
        best_is_composite = True
        for label in labels:
            lname = label_name(label)
            ltokens = self._tokenize(lname)
            if not ltokens or not region_tokens:
                continue
            score = len(region_tokens & ltokens)
            is_composite = isinstance(label, (list, tuple, set, frozenset, pd.Index, np.ndarray))
            if score > best_score or (score == best_score and best_label is not None and best_is_composite and not is_composite):
                best_score = score
                best_label = label
                best_is_composite = is_composite
        return best_label if best_score > 0 else None

    @staticmethod
    def _labels_equal(left: Any, right: Any) -> bool:
        if left is right:
            return True
        try:
            eq = left == right
        except Exception:
            return False
        if isinstance(eq, (bool, np.bool_)):
            return bool(eq)
        return False

    def _label_position(self, labels: Sequence[Any], target: Any) -> Optional[int]:
        if target is None:
            return None
        for idx, label in enumerate(labels):
            if label is target:
                return idx
        for idx, label in enumerate(labels):
            if self._labels_equal(label, target):
                return idx
        return None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame(columns=["connected_region", "value"])

        row_labels = list(matrix.index)
        row_label = self._match_region_label(row_labels, region)
        row_pos = self._label_position(row_labels, row_label)
        if row_pos is not None:
            try:
                selection = matrix.iloc[row_pos, :]
                series = self._selection_to_series(selection, axis="index")
                if not series.empty:
                    df = series.reset_index()
                    df.columns = ["connected_region", "value"]
                    df["connected_region"] = df["connected_region"].map(self._name_of)
                    df = (
                        df.groupby("connected_region", as_index=False)["value"]
                        .mean()
                        .sort_values("value", ascending=False)
                    )
                    df = df[df["connected_region"] != region.name].head(max_rows)
                    return df.reset_index(drop=True)
            except Exception:
                pass

        col_labels = list(matrix.columns)
        col_label = self._match_region_label(col_labels, region)
        col_pos = self._label_position(col_labels, col_label)
        if col_pos is not None:
            try:
                selection = matrix.iloc[:, col_pos]
                series = self._selection_to_series(selection, axis="columns")
                if not series.empty:
                    df = series.reset_index()
                    df.columns = ["connected_region", "value"]
                    df["connected_region"] = df["connected_region"].map(self._name_of)
                    df = (
                        df.groupby("connected_region", as_index=False)["value"]
                        .mean()
                        .sort_values("value", ascending=False)
                    )
                    df = df[df["connected_region"] != region.name].head(max_rows)
                    return df.reset_index(drop=True)
            except Exception:
                pass

        return pd.DataFrame(columns=["connected_region", "value"])

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return pairwise connectivity among resolved circuit nodes.

        Duplicate matrix labels are tolerated by averaging non-scalar lookups.
        Unresolved or unmatched regions are skipped.
        """
        empty = pd.DataFrame(
            columns=[
                "source_key",
                "source_region",
                "target_key",
                "target_region",
                "mean_streamline_count",
            ]
        )

        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return empty

        resolved = {k: r for k, r in self.region_objects.items() if r is not None}
        if len(resolved) < 2:
            return empty

        row_labels = list(matrix.index)
        col_labels = list(matrix.columns)
        matched_rows = {k: self._match_region_label(row_labels, r) for k, r in resolved.items()}
        matched_cols = {k: self._match_region_label(col_labels, r) for k, r in resolved.items()}
        matched_row_pos = {k: self._label_position(row_labels, lbl) for k, lbl in matched_rows.items()}
        matched_col_pos = {k: self._label_position(col_labels, lbl) for k, lbl in matched_cols.items()}

        rows: List[Dict[str, Any]] = []
        keys = list(resolved.keys())
        for i, src_key in enumerate(keys):
            for tgt_key in keys[i + 1 :]:
                vals: List[float] = []
                src_row = matched_row_pos.get(src_key)
                tgt_row = matched_row_pos.get(tgt_key)
                src_col = matched_col_pos.get(src_key)
                tgt_col = matched_col_pos.get(tgt_key)

                if src_row is not None and tgt_col is not None:
                    scalar = self._numeric_scalar(matrix.iloc[src_row, tgt_col])
                    if scalar is not None:
                        vals.append(scalar)
                if tgt_row is not None and src_col is not None:
                    scalar = self._numeric_scalar(matrix.iloc[tgt_row, src_col])
                    if scalar is not None:
                        vals.append(scalar)

                if not vals:
                    continue

                rows.append(
                    {
                        "source_key": src_key,
                        "source_region": resolved[src_key].name,
                        "target_key": tgt_key,
                        "target_region": resolved[tgt_key].name,
                        "mean_streamline_count": round(float(np.nanmean(vals)), 6),
                    }
                )

        if not rows:
            return empty
        return pd.DataFrame(rows).sort_values("mean_streamline_count", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_SELECTIVE_MUTISM_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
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
                warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame(columns=["connected_region", "value"])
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
                    "node_type": "region_proxy" if key.endswith("_proxy") else "region",
                    "description": desc if not key.endswith("_proxy") else f"Atlas-matched proxy node: {desc}",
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
            return None
        try:
            return region.get_regional_mask(space=self.assignment_space, maptype=maptype)
        except Exception:
            try:
                return region.get_regional_mask(space=self.space, maptype=maptype)
            except Exception:
                return None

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

        if "region" in assignments.columns:
            assignments = assignments.copy()
            assignments["region"] = assignments["region"].map(self._name_of)
        return assignments.reset_index(drop=True)

    def simulate(
        self,
        genetic_behavioral_inhibition: float = 0.55,
        developmental_language_vulnerability: float = 0.40,
        early_social_stress: float = 0.45,
        social_evaluative_threat_load: float = 0.60,
        secure_context_support: float = 0.30,
        anxiety_reduction_support: float = 0.30,
        social_communication_support: float = 0.30,
    ) -> Dict[str, pd.Series]:
        """
        Run a transparent normalized one-pass simulation.

        Inputs are clipped to [0, 1]. Larger values indicate greater load except
        for the explicitly protective support variables.
        """
        inputs = pd.Series(
            {
                "genetic_behavioral_inhibition": self._clip01(genetic_behavioral_inhibition),
                "developmental_language_vulnerability": self._clip01(developmental_language_vulnerability),
                "early_social_stress": self._clip01(early_social_stress),
                "social_evaluative_threat_load": self._clip01(social_evaluative_threat_load),
                "secure_context_support": self._clip01(secure_context_support),
                "anxiety_reduction_support": self._clip01(anxiety_reduction_support),
                "social_communication_support": self._clip01(social_communication_support),
            },
            name="inputs",
        )

        latents = pd.Series(dtype=float, name="latents")
        latents["behavioral_inhibition_trait"] = self._clip01(
            0.56 * inputs["genetic_behavioral_inhibition"]
            + 0.18 * inputs["early_social_stress"]
            + 0.10 * inputs["social_evaluative_threat_load"]
            - 0.10 * inputs["secure_context_support"]
        )
        latents["serotonergic_anxiety_vulnerability"] = self._clip01(
            0.42 * inputs["genetic_behavioral_inhibition"]
            + 0.25 * inputs["early_social_stress"]
            + 0.12 * latents["behavioral_inhibition_trait"]
            - 0.22 * inputs["anxiety_reduction_support"]
        )
        latents["gabaergic_inhibitory_deficit"] = self._clip01(
            0.34 * inputs["genetic_behavioral_inhibition"]
            + 0.24 * inputs["early_social_stress"]
            + 0.10 * inputs["social_evaluative_threat_load"]
            - 0.20 * inputs["anxiety_reduction_support"]
            - 0.12 * inputs["secure_context_support"]
        )
        latents["amygdala_threat_bias"] = self._clip01(
            0.34 * latents["behavioral_inhibition_trait"]
            + 0.28 * latents["serotonergic_anxiety_vulnerability"]
            + 0.20 * inputs["social_evaluative_threat_load"]
            + 0.10 * latents["gabaergic_inhibitory_deficit"]
            - 0.20 * inputs["secure_context_support"]
            - 0.10 * inputs["anxiety_reduction_support"]
        )
        latents["frontolimbic_regulatory_failure"] = self._clip01(
            0.34 * latents["amygdala_threat_bias"]
            + 0.22 * latents["serotonergic_anxiety_vulnerability"]
            + 0.16 * latents["gabaergic_inhibitory_deficit"]
            + 0.08 * inputs["early_social_stress"]
            - 0.24 * inputs["secure_context_support"]
            - 0.18 * inputs["anxiety_reduction_support"]
        )
        latents["social_brain_processing_disruption"] = self._clip01(
            0.30 * latents["amygdala_threat_bias"]
            + 0.24 * latents["frontolimbic_regulatory_failure"]
            + 0.18 * inputs["social_evaluative_threat_load"]
            + 0.14 * inputs["developmental_language_vulnerability"]
            - 0.20 * inputs["social_communication_support"]
            - 0.10 * inputs["secure_context_support"]
        )
        latents["speech_motor_freeze"] = self._clip01(
            0.34 * latents["amygdala_threat_bias"]
            + 0.22 * latents["gabaergic_inhibitory_deficit"]
            + 0.20 * latents["frontolimbic_regulatory_failure"]
            + 0.12 * inputs["social_evaluative_threat_load"]
            + 0.10 * inputs["developmental_language_vulnerability"]
            - 0.18 * inputs["anxiety_reduction_support"]
            - 0.12 * inputs["social_communication_support"]
        )
        latents["language_expression_bottleneck"] = self._clip01(
            0.42 * inputs["developmental_language_vulnerability"]
            + 0.24 * latents["social_brain_processing_disruption"]
            + 0.14 * latents["speech_motor_freeze"]
            - 0.24 * inputs["social_communication_support"]
        )

        regional_state = pd.Series(dtype=float, name="regional_state")
        regional_state["amygdala"] = self._clip01(
            0.82 * latents["amygdala_threat_bias"] + 0.10 * inputs["social_evaluative_threat_load"]
        )
        regional_state["acc"] = self._clip01(
            0.46 * latents["frontolimbic_regulatory_failure"]
            + 0.22 * latents["amygdala_threat_bias"]
            + 0.14 * latents["social_brain_processing_disruption"]
        )
        regional_state["mpfc_proxy"] = self._clip01(
            0.44 * latents["frontolimbic_regulatory_failure"]
            + 0.20 * latents["social_brain_processing_disruption"]
            + 0.10 * latents["serotonergic_anxiety_vulnerability"]
            - 0.12 * inputs["secure_context_support"]
        )
        regional_state["tpj_proxy"] = self._clip01(
            0.48 * latents["social_brain_processing_disruption"]
            + 0.18 * latents["language_expression_bottleneck"]
            + 0.10 * inputs["social_evaluative_threat_load"]
            - 0.10 * inputs["social_communication_support"]
        )
        regional_state["sts_proxy"] = self._clip01(
            0.42 * latents["social_brain_processing_disruption"]
            + 0.26 * latents["language_expression_bottleneck"]
            + 0.10 * inputs["social_evaluative_threat_load"]
            - 0.12 * inputs["social_communication_support"]
        )
        regional_state["speech_motor_proxy"] = self._clip01(
            0.46 * latents["speech_motor_freeze"]
            + 0.24 * latents["language_expression_bottleneck"]
            + 0.10 * latents["amygdala_threat_bias"]
            - 0.16 * inputs["social_communication_support"]
        )

        symptoms = pd.Series(dtype=float, name="symptoms")
        symptoms["situational_mutism"] = self._clip01(
            0.38 * latents["speech_motor_freeze"]
            + 0.22 * latents["amygdala_threat_bias"]
            + 0.20 * latents["language_expression_bottleneck"]
            + 0.10 * latents["social_brain_processing_disruption"]
            + 0.08 * inputs["social_evaluative_threat_load"]
            - 0.16 * inputs["secure_context_support"]
            - 0.12 * inputs["anxiety_reduction_support"]
        )
        symptoms["speech_initiation_failure"] = self._clip01(
            0.44 * latents["speech_motor_freeze"]
            + 0.26 * latents["language_expression_bottleneck"]
            + 0.10 * latents["amygdala_threat_bias"]
            - 0.16 * inputs["social_communication_support"]
        )
        symptoms["social_avoidance"] = self._clip01(
            0.34 * latents["amygdala_threat_bias"]
            + 0.24 * latents["behavioral_inhibition_trait"]
            + 0.18 * symptoms["situational_mutism"]
            + 0.10 * latents["social_brain_processing_disruption"]
            - 0.16 * inputs["secure_context_support"]
        )
        symptoms["heightened_self_consciousness"] = self._clip01(
            0.30 * latents["social_brain_processing_disruption"]
            + 0.24 * latents["amygdala_threat_bias"]
            + 0.18 * latents["frontolimbic_regulatory_failure"]
            + 0.12 * inputs["social_evaluative_threat_load"]
            - 0.12 * inputs["secure_context_support"]
        )
        symptoms["peer_interaction_impairment"] = self._clip01(
            0.30 * symptoms["situational_mutism"]
            + 0.26 * latents["social_brain_processing_disruption"]
            + 0.18 * symptoms["heightened_self_consciousness"]
            + 0.10 * symptoms["social_avoidance"]
            - 0.12 * inputs["social_communication_support"]
        )
        symptoms["academic_participation_impairment"] = self._clip01(
            0.34 * symptoms["situational_mutism"]
            + 0.24 * symptoms["speech_initiation_failure"]
            + 0.18 * symptoms["peer_interaction_impairment"]
            + 0.08 * symptoms["social_avoidance"]
            - 0.10 * inputs["social_communication_support"]
        )
        symptoms["negative_feedback_cycle"] = self._clip01(
            0.30 * symptoms["situational_mutism"]
            + 0.24 * symptoms["social_avoidance"]
            + 0.22 * symptoms["peer_interaction_impairment"]
            + 0.10 * symptoms["heightened_self_consciousness"]
            - 0.10 * inputs["secure_context_support"]
            - 0.10 * inputs["social_communication_support"]
        )

        phenotypes = pd.Series(dtype=float, name="phenotypes")
        phenotypes["selective_mutism_core_profile"] = self._clip01(
            float(
                np.mean(
                    [
                        symptoms["situational_mutism"],
                        symptoms["speech_initiation_failure"],
                        symptoms["academic_participation_impairment"],
                    ]
                )
            )
        )
        phenotypes["social_threat_shutdown_profile"] = self._clip01(
            float(
                np.mean(
                    [
                        latents["amygdala_threat_bias"],
                        latents["speech_motor_freeze"],
                        symptoms["social_avoidance"],
                    ]
                )
            )
        )
        phenotypes["language_social_interference_profile"] = self._clip01(
            float(
                np.mean(
                    [
                        latents["language_expression_bottleneck"],
                        latents["social_brain_processing_disruption"],
                        symptoms["peer_interaction_impairment"],
                    ]
                )
            )
        )
        phenotypes["intervention_responsiveness_profile"] = self._clip01(
            0.34 * inputs["anxiety_reduction_support"]
            + 0.34 * inputs["social_communication_support"]
            + 0.22 * inputs["secure_context_support"]
            + 0.10 * (1.0 - symptoms["situational_mutism"])
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }


if __name__ == "__main__":
    if siibra is None:
        print(
            "siibra is not installed in this environment. Install siibra, then rerun "
            "this script to build the atlas-grounded Selective Mutism scaffold."
        )
        raise SystemExit(0)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    model = SelectiveMutismModel()
    bundle = model.build(connectivity_rows=10)

    print("\n=== NODES ===")
    print(
        bundle["nodes"][["key", "node_type", "label", "atlas_region", "feature_summary"]]
        .to_string(index=False)
    )

    print("\n=== EDGES ===")
    print(
        bundle["edges"][["source", "target", "relation", "selective_mutism_change", "weight"]]
        .to_string(index=False)
    )

    if not bundle["circuit_connectivity"].empty:
        print("\n=== CIRCUIT CONNECTIVITY ===")
        print(bundle["circuit_connectivity"].head(15).to_string(index=False))

    for region_key in ("amygdala", "acc", "mpfc_proxy", "speech_motor_proxy"):
        receptor_df = bundle["receptors"].get(region_key, pd.DataFrame())
        gene_df = bundle["genes"].get(region_key, pd.DataFrame())
        conn_df = bundle["connectivity_profiles"].get(region_key, pd.DataFrame())

        if not receptor_df.empty:
            print(f"\n=== Receptor fingerprint preview: {region_key} ===")
            print(receptor_df.head(10).to_string(index=False))

        if not gene_df.empty:
            print(f"\n=== Gene expression preview: {region_key} ===")
            print(gene_df.head(10).to_string(index=False))

        if not conn_df.empty:
            print(f"\n=== Connectivity profile preview: {region_key} ===")
            print(conn_df.head(10).to_string(index=False))

    sim = model.simulate(
        genetic_behavioral_inhibition=0.72,
        developmental_language_vulnerability=0.46,
        early_social_stress=0.58,
        social_evaluative_threat_load=0.78,
        secure_context_support=0.26,
        anxiety_reduction_support=0.22,
        social_communication_support=0.28,
    )

    print("\n=== SIMULATION OUTPUTS ===")
    for section_name, series in sim.items():
        print(f"\n[{section_name}]")
        print(series.sort_values(ascending=False).to_string())

    # Optional exploration examples:
    # print(model.suggest_regions("amygdala"))
    # print(model.suggest_regions("superior temporal"))
    # print(model.assign_mni_point((-8, -4, -18)).head())
    # speech_mask = model.region_mask("speech_motor_proxy")
    # print(speech_mask)
