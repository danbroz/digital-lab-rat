# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Other Hallucinogen Intoxication.

This script turns a chapter-level biological summary of other hallucinogen
intoxication into a transparent, research-facing mechanistic scaffold. It is
intended for atlas-grounded exploration and iterative refinement, not as a
validated disease model, diagnostic instrument, or treatment tool.

Design choices:
- The chapter emphasizes heterogeneous medication classes, so transmitter effects are
  kept mostly as latent biology rather than over-forced into single parcels.
- Dopamine-related psychotomimetic pressure, serotonergic perceptual
  perturbation, default-mode decoupling, and chronic sensitization are modeled
  as explicit latent nodes.
- Mesolimbic reward / salience circuitry, thalamic relay burden, and long-term
  frontal/temporal consequences are represented with conservative atlas-backed
  proxies because exact label availability varies across siibra environments.
- The simulator is explicit and one-pass:
  inputs -> latent biology -> regional dysregulation -> symptoms -> phenotypes.

Higher values in ``regional_state`` reflect greater inferred dysfunction,
dysregulation, or burden, not healthy activation.
"""

import warnings
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:  # pragma: no cover - environment dependent
    import siibra  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    siibra = None  # type: ignore


DEFAULT_GENE_PANEL = [
    "DRD2",
    "DRD4",
    "SLC6A3",   # DAT1
    "COMT",
    "TH",
    "HTR2A",
    "HTR1A",
    "SLC6A4",
    "BDNF",
]


class OtherHallucinogenIntoxicationModel:
    """
    Research scaffold for chapter-driven neurobiology of other hallucinogen
    intoxication.

    The build() method resolves conservative atlas regions or explicit proxies,
    retrieves receptor / gene / connectivity summaries where possible, and
    returns stable node and edge tables.

    The simulate() method models how acute hallucinogen exposure, stimulant
    overlap, genetic psychosis liability, chronic use burden, adolescent
    vulnerability, and stress interact to produce dopaminergic psychotomimetic
    pressure, serotonergic perceptual distortion, executive discontrol, default
    mode network decoupling, emotional lability, and longer-term sequelae such
    as flashback vulnerability and persistent psychosis risk.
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
        self._quiet = nullcontext()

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
                self._quiet = getattr(siibra, "QUIET", nullcontext())
            except Exception as exc:
                warnings.warn(
                    f"siibra atlas initialization failed ({exc!r}). "
                    "Atlas-backed retrieval will be unavailable, but simulate() remains usable."
                )
                self.siibra_available = False
        else:
            warnings.warn(
                "siibra is not installed in this environment. "
                "build() will return empty atlas-backed feature tables, but simulate() still works."
            )

        # The chapter explicitly names PFC, amygdala, ACC, hippocampus, and
        # thalamus, while mesolimbic reward circuitry plus frontal / temporal
        # structural consequences are better treated as proxies.
        self.region_candidates: Dict[str, List[str]] = {
            "pfc_control": [
                "Area 46 left",
                "Area 9/46d left",
                "Area 9/46v left",
                "prefrontal cortex",
                "frontal pole",
            ],
            "ventral_striatum_proxy": [
                "nucleus accumbens left",
                "ventral striatum left",
                "accumbens left",
                "ventral striatum",
                "nucleus accumbens",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala left",
                "amygdala",
            ],
            "acc": [
                "Area p24pr left",
                "Area p24ab left",
                "Area a24pr left",
                "anterior cingulate cortex",
                "cingulate cortex",
            ],
            "hippocampus": [
                "CA1 left",
                "Subiculum left",
                "hippocampus left",
                "hippocampus",
            ],
            "thalamus_proxy": [
                "thalamus left",
                "thalamus",
            ],
            "frontal_cortex_proxy": [
                "Area 46 left",
                "Area 45 left",
                "Area 44 left",
                "frontal cortex",
                "frontal lobe",
            ],
            "temporal_cortex_proxy": [
                "Area TE 3 left",
                "Area TE 1.0 left",
                "Area TE 2.1 left",
                "temporal cortex",
                "temporal lobe",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "acute_hallucinogen_exposure": (
                "Overall acute intoxication intensity from hallucinogenic substance exposure."
            ),
            "serotonergic_medication_effect": (
                "Degree of serotonergic hallucinogenic action contributing to perceptual and self-related changes."
            ),
            "stimulant_overlap": (
                "Mixed stimulant-like dopaminergic push seen in some hallucinogens such as MDMA-like exposures."
            ),
            "chronic_use_burden": (
                "Cumulative or repeated hallucinogen exposure burden supporting sensitization and long-term sequelae."
            ),
            "adolescent_brain_vulnerability": (
                "Developmental susceptibility of the adolescent brain to substance-related circuit disruption."
            ),
            "genetic_psychosis_vulnerability": (
                "Shared familial or heritable vulnerability to psychosis-related outcomes."
            ),
            "acute_stress_load": (
                "Environmental stress burden that can amplify dyscontrol and unmask latent psychosis risk."
            ),
            "treatment_containment": (
                "Protective acute support or symptom-directed treatment that reduces escalation of intoxication effects."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "serotonergic_perceptual_disruption": (
                "Serotonergic hallucinogenic perturbation contributing to altered perception and self-experience."
            ),
            "mesolimbic_d2_dysregulation": (
                "Dopaminergic mesolimbic D2-linked salience and psychosis pressure."
            ),
            "psychotomimetic_liability": (
                "Integrated liability for hallucinations, paranoia, and delusion-like intoxication states."
            ),
            "dopamine_receptor_supersensitivity": (
                "Chronic sensitization state supporting flashbacks and stress-triggered psychotic recurrence."
            ),
            "prefrontal_executive_discontrol": (
                "Higher-order executive disruption producing disorganized thought, poor judgment, and loss of insight."
            ),
            "default_mode_network_decoupling": (
                "Functional decoupling of self-referential network integrity associated with ego dissolution."
            ),
            "limbic_affective_overdrive": (
                "Amplified limbic responsivity driving emotional lability and intense affective shifts."
            ),
            "hippocampal_memory_disruption": (
                "Memory-encoding disruption affecting hippocampal and medial temporal function."
            ),
            "white_matter_microstructural_strain": (
                "Chronic or developmental connectivity strain consistent with substance-related white-matter vulnerability."
            ),
            "persistent_psychosis_vulnerability": (
                "Longer-term risk state for persistent medication-induced psychosis after hallucinogen exposure."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "perceptual_distortions": (
                "Altered sensory experience and distorted perception during intoxication."
            ),
            "hallucinations": (
                "Hallucinatory experience during intoxication."
            ),
            "paranoia_delusions": (
                "Paranoid or delusion-like psychotic features."
            ),
            "disorganized_thought": (
                "Disorganized cognition and associative disruption."
            ),
            "poor_judgment_loss_of_insight": (
                "Executive impairment with poor judgment and reduced insight."
            ),
            "emotional_lability": (
                "Rapid shifts in affect ranging from euphoria or ecstasy toward fear or terror."
            ),
            "ego_dissolution": (
                "Disturbed sense of self with loosening of normal self-boundaries."
            ),
            "memory_impairment": (
                "Acute or residual memory disturbance."
            ),
            "flashback_vulnerability": (
                "Liability for spontaneous flashback-like recurrence after prior exposure."
            ),
            "persistent_psychosis_risk": (
                "Risk that psychosis-like symptoms persist or recur beyond acute intoxication."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_hallucinogen_exposure",
                "target": "serotonergic_perceptual_disruption",
                "relation": "acute exposure drives perceptual and experiential perturbation",
                "ohi_change": "increased",
            },
            {
                "source": "serotonergic_medication_effect",
                "target": "serotonergic_perceptual_disruption",
                "relation": "serotonergic medication action contributes to hallucinogenic perceptual distortion",
                "ohi_change": "increased",
            },
            {
                "source": "acute_hallucinogen_exposure",
                "target": "mesolimbic_d2_dysregulation",
                "relation": "acute exposure can disrupt dopaminergic salience and psychosis pathways",
                "ohi_change": "increased",
            },
            {
                "source": "stimulant_overlap",
                "target": "mesolimbic_d2_dysregulation",
                "relation": "mixed stimulant overlap amplifies mesolimbic dopamine pressure",
                "ohi_change": "increased",
            },
            {
                "source": "mesolimbic_d2_dysregulation",
                "target": "psychotomimetic_liability",
                "relation": "dopamine dysregulation supports psychosis-like intoxication states",
                "ohi_change": "increased",
            },
            {
                "source": "serotonergic_perceptual_disruption",
                "target": "psychotomimetic_liability",
                "relation": "severe perceptual perturbation can blend into psychotomimetic experience",
                "ohi_change": "increased",
            },
            {
                "source": "chronic_use_burden",
                "target": "dopamine_receptor_supersensitivity",
                "relation": "repeated exposure supports sensitization and receptor supersensitivity",
                "ohi_change": "increased",
            },
            {
                "source": "genetic_psychosis_vulnerability",
                "target": "persistent_psychosis_vulnerability",
                "relation": "shared psychosis liability raises risk of persistent medication-induced psychosis",
                "ohi_change": "increased",
            },
            {
                "source": "acute_stress_load",
                "target": "persistent_psychosis_vulnerability",
                "relation": "stress can unmask a genetically vulnerable psychosis phenotype",
                "ohi_change": "increased",
            },
            {
                "source": "adolescent_brain_vulnerability",
                "target": "white_matter_microstructural_strain",
                "relation": "developmental vulnerability increases susceptibility to connectivity disruption",
                "ohi_change": "increased",
            },
            {
                "source": "chronic_use_burden",
                "target": "white_matter_microstructural_strain",
                "relation": "repeated use may contribute to microstructural connectivity strain",
                "ohi_change": "increased",
            },
            {
                "source": "acute_hallucinogen_exposure",
                "target": "prefrontal_executive_discontrol",
                "relation": "intoxication impairs prefrontal executive control",
                "ohi_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "prefrontal_executive_discontrol",
                "relation": "psychosis-like pressure worsens executive disorganization",
                "ohi_change": "increased",
            },
            {
                "source": "serotonergic_perceptual_disruption",
                "target": "default_mode_network_decoupling",
                "relation": "serotonergic hallucinogenic effects can decouple self-referential networks",
                "ohi_change": "increased",
            },
            {
                "source": "acute_hallucinogen_exposure",
                "target": "default_mode_network_decoupling",
                "relation": "intoxication disrupts coherent default-mode integration",
                "ohi_change": "increased",
            },
            {
                "source": "acute_stress_load",
                "target": "limbic_affective_overdrive",
                "relation": "stress amplifies emotional reactivity during intoxication",
                "ohi_change": "increased",
            },
            {
                "source": "serotonergic_perceptual_disruption",
                "target": "limbic_affective_overdrive",
                "relation": "hallucinogenic perturbation amplifies intense affective experience",
                "ohi_change": "increased",
            },
            {
                "source": "acute_hallucinogen_exposure",
                "target": "hippocampal_memory_disruption",
                "relation": "intoxication perturbs memory circuits",
                "ohi_change": "increased",
            },
            {
                "source": "prefrontal_executive_discontrol",
                "target": "pfc_control",
                "relation": "executive discontrol manifests in prefrontal dysfunction",
                "ohi_change": "increased",
            },
            {
                "source": "mesolimbic_d2_dysregulation",
                "target": "ventral_striatum_proxy",
                "relation": "dopamine salience dysregulation engages mesolimbic reward circuitry",
                "ohi_change": "increased",
            },
            {
                "source": "limbic_affective_overdrive",
                "target": "amygdala",
                "relation": "affective overdrive heightens amygdala dysregulation",
                "ohi_change": "increased",
            },
            {
                "source": "limbic_affective_overdrive",
                "target": "acc",
                "relation": "emotional salience pressure perturbs anterior cingulate function",
                "ohi_change": "increased",
            },
            {
                "source": "hippocampal_memory_disruption",
                "target": "hippocampus",
                "relation": "memory disturbance implicates hippocampal dysfunction",
                "ohi_change": "increased",
            },
            {
                "source": "persistent_psychosis_vulnerability",
                "target": "thalamus_proxy",
                "relation": "longer-term psychosis burden can involve thalamic circuit abnormality",
                "ohi_change": "increased",
            },
            {
                "source": "white_matter_microstructural_strain",
                "target": "frontal_cortex_proxy",
                "relation": "chronic connectivity strain burdens frontal systems",
                "ohi_change": "increased",
            },
            {
                "source": "white_matter_microstructural_strain",
                "target": "temporal_cortex_proxy",
                "relation": "chronic connectivity strain burdens temporal systems",
                "ohi_change": "increased",
            },
            {
                "source": "serotonergic_perceptual_disruption",
                "target": "perceptual_distortions",
                "relation": "serotonergic hallucinogenic perturbation produces distorted perception",
                "ohi_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "hallucinations",
                "relation": "psychotomimetic pressure supports hallucinations",
                "ohi_change": "increased",
            },
            {
                "source": "psychotomimetic_liability",
                "target": "paranoia_delusions",
                "relation": "dopamine-linked psychosis pressure supports paranoid and delusional features",
                "ohi_change": "increased",
            },
            {
                "source": "prefrontal_executive_discontrol",
                "target": "disorganized_thought",
                "relation": "prefrontal impairment yields disorganized thought",
                "ohi_change": "increased",
            },
            {
                "source": "prefrontal_executive_discontrol",
                "target": "poor_judgment_loss_of_insight",
                "relation": "executive dysfunction impairs judgment and insight",
                "ohi_change": "increased",
            },
            {
                "source": "limbic_affective_overdrive",
                "target": "emotional_lability",
                "relation": "limbic hyperreactivity drives rapid emotional shifts",
                "ohi_change": "increased",
            },
            {
                "source": "default_mode_network_decoupling",
                "target": "ego_dissolution",
                "relation": "self-network decoupling promotes ego dissolution",
                "ohi_change": "increased",
            },
            {
                "source": "hippocampal_memory_disruption",
                "target": "memory_impairment",
                "relation": "memory-circuit disruption impairs encoding and recall",
                "ohi_change": "increased",
            },
            {
                "source": "dopamine_receptor_supersensitivity",
                "target": "flashback_vulnerability",
                "relation": "sensitization increases spontaneous flashback vulnerability",
                "ohi_change": "increased",
            },
            {
                "source": "persistent_psychosis_vulnerability",
                "target": "persistent_psychosis_risk",
                "relation": "shared genetic and chronic burden elevate persistent psychosis risk",
                "ohi_change": "increased",
            },
            {
                "source": "treatment_containment",
                "target": "mesolimbic_d2_dysregulation",
                "relation": "acute containment or D2-blocking treatment can reduce psychosis escalation",
                "ohi_change": "decreased",
            },
            {
                "source": "treatment_containment",
                "target": "prefrontal_executive_discontrol",
                "relation": "supportive containment reduces escalation of intoxication-related executive disruption",
                "ohi_change": "decreased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}

        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()
        self._pmap: Any = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    def _modality_candidates(self, kind: str) -> List[Any]:
        cands: List[Any] = []
        if siibra is not None:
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

    def _safe_features(self, concept: Any, modality: Any, **kwargs: Any) -> List[Any]:
        if not self.siibra_available or concept is None:
            return []
        try:
            with self._quiet:
                feats = siibra.features.get(concept, modality, **kwargs)
            return list(feats) if feats else []
        except Exception:
            return []

    def _safe_features_any(self, concept: Any, modalities: Sequence[Any], **kwargs: Any) -> List[Any]:
        for modality in modalities:
            feats = self._safe_features(concept, modality, **kwargs)
            if feats:
                return feats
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
        proxy_penalty = 1 if "proxy" in name else 0
        generic_penalty = 1 if name in {
            "prefrontal cortex",
            "amygdala",
            "anterior cingulate cortex",
            "hippocampus",
            "thalamus",
            "frontal cortex",
            "temporal cortex",
            "ventral striatum",
        } else 0
        return (left_bonus, right_penalty, proxy_penalty, generic_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if not self.siibra_available:
            return None
        for spec in candidates:
            try:
                if self.atlas is not None:
                    return self.atlas.get_region(spec, parcellation=self.parcellation)
            except Exception:
                pass
            try:
                if self.parcellation is not None:
                    return self.parcellation.get_region(spec)
            except Exception:
                pass
            matches = self._julich_matches(spec)
            if matches:
                matches = sorted(matches, key=self._region_rank)
                return matches[0]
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
        if region is None or not self.siibra_available:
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
        volume_mm3 = getattr(main, "volume", None)
        return centroid_xyz, (float(volume_mm3) if volume_mm3 is not None else None)

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()
        for feat in feats:
            try:
                data = getattr(feat, "data", None)
                if isinstance(data, pd.DataFrame):
                    df = data.copy().reset_index()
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
                data = getattr(feat, "data", None)
                if not isinstance(data, pd.DataFrame):
                    continue
                df = data.copy()
                lower_cols = {str(c).lower(): c for c in df.columns}
                required = {"gene", "level", "zscore"}
                if required.issubset(lower_cols):
                    gene_col = lower_cols["gene"]
                    level_col = lower_cols["level"]
                    zscore_col = lower_cols["zscore"]
                    out = (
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
                    return out
                return df.reset_index(drop=True)
            except Exception:
                continue
        return pd.DataFrame()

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
            sub = compound[0]
            data = getattr(sub, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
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

        rn = getattr(region, "name", "").lower()
        fuzzy = [
            x for x in labels
            if rn and (
                rn in self._name_of(x).lower()
                or self._name_of(x).lower() in rn
            )
        ]
        return fuzzy[0] if fuzzy else None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty or region is None:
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
                series = pd.Series(series)
            df = series.sort_values(ascending=False).reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            region_name = getattr(region, "name", "")
            df = df[df["connected_region"] != region_name].head(max_rows)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def _feature_summary(self, receptor_df: pd.DataFrame, gene_df: pd.DataFrame, conn_df: pd.DataFrame) -> str:
        return (
            f"receptors={'yes' if not receptor_df.empty else 'no'}; "
            f"genes={'yes' if not gene_df.empty else 'no'}; "
            f"connectivity={'yes' if not conn_df.empty else 'no'}"
        )

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return a within-circuit connectivity submatrix for resolved scaffold nodes.

        Rows and columns are renamed to scaffold node keys so the output remains
        stable even when exact siibra labels differ.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        matched_labels: Dict[str, Any] = {}
        for node_key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            axis = "index"
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
                axis = "columns"
            if label is None or axis != "index":
                continue
            matched_labels[node_key] = label

        if len(matched_labels) < 2:
            return pd.DataFrame()

        labels = list(matched_labels.values())
        try:
            sub = matrix.loc[labels, labels].copy()
            rename_map = {label: key for key, label in matched_labels.items()}
            sub = sub.rename(index=rename_map, columns=rename_map)
            return sub
        except Exception:
            return pd.DataFrame()

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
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
            region_is_proxy = key.endswith("_proxy")

            if region is None:
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy" if region_is_proxy else "region",
                        "description": (
                            "Explicit proxy node unresolved in this environment"
                            if region_is_proxy else
                            "Atlas-backed node unresolved in this environment"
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
                    "label": getattr(region, "name", key),
                    "node_type": "region_proxy" if region_is_proxy else "region",
                    "description": (
                        "Atlas-backed proxy node for a chapter-level system"
                        if region_is_proxy else
                        "Atlas-backed circuit node"
                    ),
                    "atlas_region": getattr(region, "name", None),
                    "region_identifier": getattr(region, "identifier", None),
                    "centroid_mni": centroid_mni,
                    "volume_mm3": volume_mm3,
                    "feature_summary": self._feature_summary(receptor_df, gene_df, conn_df),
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
        acute_hallucinogen_exposure: float = 0.80,
        serotonergic_medication_effect: float = 0.72,
        stimulant_overlap: float = 0.30,
        chronic_use_burden: float = 0.35,
        adolescent_brain_vulnerability: float = 0.25,
        genetic_psychosis_vulnerability: float = 0.35,
        acute_stress_load: float = 0.40,
        treatment_containment: float = 0.20,
    ) -> Dict[str, pd.Series]:
        """
        Run a simple normalized simulation.

        Parameters are normalized 0..1 loads or protective supports. Higher
        treatment_containment is protective and subtracts from several latent
        and symptom expressions.
        """
        inputs = {
            "acute_hallucinogen_exposure": self._clip01(acute_hallucinogen_exposure),
            "serotonergic_medication_effect": self._clip01(serotonergic_medication_effect),
            "stimulant_overlap": self._clip01(stimulant_overlap),
            "chronic_use_burden": self._clip01(chronic_use_burden),
            "adolescent_brain_vulnerability": self._clip01(adolescent_brain_vulnerability),
            "genetic_psychosis_vulnerability": self._clip01(genetic_psychosis_vulnerability),
            "acute_stress_load": self._clip01(acute_stress_load),
            "treatment_containment": self._clip01(treatment_containment),
        }

        # Inputs -> latent biology
        serotonergic_perceptual_disruption = self._clip01(
            0.40 * inputs["acute_hallucinogen_exposure"]
            + 0.36 * inputs["serotonergic_medication_effect"]
            + 0.10 * inputs["stimulant_overlap"]
            - 0.14 * inputs["treatment_containment"]
        )
        mesolimbic_d2_dysregulation = self._clip01(
            0.30 * inputs["acute_hallucinogen_exposure"]
            + 0.30 * inputs["stimulant_overlap"]
            + 0.20 * inputs["genetic_psychosis_vulnerability"]
            + 0.10 * inputs["acute_stress_load"]
            - 0.18 * inputs["treatment_containment"]
        )
        psychotomimetic_liability = self._clip01(
            0.34 * mesolimbic_d2_dysregulation
            + 0.18 * serotonergic_perceptual_disruption
            + 0.18 * inputs["genetic_psychosis_vulnerability"]
            + 0.10 * inputs["acute_stress_load"]
            + 0.08 * inputs["chronic_use_burden"]
            - 0.10 * inputs["treatment_containment"]
        )
        dopamine_receptor_supersensitivity = self._clip01(
            0.42 * inputs["chronic_use_burden"]
            + 0.20 * inputs["stimulant_overlap"]
            + 0.12 * inputs["acute_stress_load"]
            + 0.10 * inputs["genetic_psychosis_vulnerability"]
        )
        prefrontal_executive_discontrol = self._clip01(
            0.28 * inputs["acute_hallucinogen_exposure"]
            + 0.24 * psychotomimetic_liability
            + 0.14 * inputs["acute_stress_load"]
            + 0.12 * inputs["adolescent_brain_vulnerability"]
            + 0.10 * inputs["chronic_use_burden"]
            - 0.18 * inputs["treatment_containment"]
        )
        default_mode_network_decoupling = self._clip01(
            0.38 * serotonergic_perceptual_disruption
            + 0.26 * inputs["acute_hallucinogen_exposure"]
            + 0.10 * inputs["acute_stress_load"]
        )
        limbic_affective_overdrive = self._clip01(
            0.28 * psychotomimetic_liability
            + 0.26 * inputs["acute_stress_load"]
            + 0.18 * serotonergic_perceptual_disruption
            + 0.08 * inputs["stimulant_overlap"]
            - 0.10 * inputs["treatment_containment"]
        )
        hippocampal_memory_disruption = self._clip01(
            0.30 * inputs["acute_hallucinogen_exposure"]
            + 0.22 * serotonergic_perceptual_disruption
            + 0.16 * prefrontal_executive_discontrol
            + 0.16 * inputs["chronic_use_burden"]
        )
        white_matter_microstructural_strain = self._clip01(
            0.36 * inputs["chronic_use_burden"]
            + 0.26 * inputs["adolescent_brain_vulnerability"]
            + 0.10 * inputs["stimulant_overlap"]
            + 0.10 * inputs["genetic_psychosis_vulnerability"]
            + 0.06 * inputs["acute_stress_load"]
        )
        persistent_psychosis_vulnerability = self._clip01(
            0.30 * inputs["genetic_psychosis_vulnerability"]
            + 0.24 * dopamine_receptor_supersensitivity
            + 0.16 * white_matter_microstructural_strain
            + 0.12 * inputs["acute_stress_load"]
            + 0.10 * psychotomimetic_liability
            - 0.10 * inputs["treatment_containment"]
        )

        latents = {
            "serotonergic_perceptual_disruption": serotonergic_perceptual_disruption,
            "mesolimbic_d2_dysregulation": mesolimbic_d2_dysregulation,
            "psychotomimetic_liability": psychotomimetic_liability,
            "dopamine_receptor_supersensitivity": dopamine_receptor_supersensitivity,
            "prefrontal_executive_discontrol": prefrontal_executive_discontrol,
            "default_mode_network_decoupling": default_mode_network_decoupling,
            "limbic_affective_overdrive": limbic_affective_overdrive,
            "hippocampal_memory_disruption": hippocampal_memory_disruption,
            "white_matter_microstructural_strain": white_matter_microstructural_strain,
            "persistent_psychosis_vulnerability": persistent_psychosis_vulnerability,
        }

        # Latent biology -> regional dysregulation
        pfc_control = self._clip01(
            0.40 * prefrontal_executive_discontrol
            + 0.16 * inputs["acute_hallucinogen_exposure"]
            + 0.14 * white_matter_microstructural_strain
            + 0.10 * persistent_psychosis_vulnerability
        )
        ventral_striatum_proxy = self._clip01(
            0.42 * mesolimbic_d2_dysregulation
            + 0.16 * inputs["stimulant_overlap"]
            + 0.12 * inputs["acute_hallucinogen_exposure"]
            + 0.10 * dopamine_receptor_supersensitivity
        )
        amygdala = self._clip01(
            0.44 * limbic_affective_overdrive
            + 0.18 * inputs["acute_stress_load"]
            + 0.10 * psychotomimetic_liability
        )
        acc = self._clip01(
            0.30 * limbic_affective_overdrive
            + 0.24 * prefrontal_executive_discontrol
            + 0.12 * psychotomimetic_liability
        )
        hippocampus = self._clip01(
            0.42 * hippocampal_memory_disruption
            + 0.14 * inputs["chronic_use_burden"]
            + 0.12 * white_matter_microstructural_strain
        )
        thalamus_proxy = self._clip01(
            0.24 * psychotomimetic_liability
            + 0.24 * persistent_psychosis_vulnerability
            + 0.10 * white_matter_microstructural_strain
        )
        frontal_cortex_proxy = self._clip01(
            0.26 * white_matter_microstructural_strain
            + 0.24 * prefrontal_executive_discontrol
            + 0.14 * inputs["chronic_use_burden"]
            + 0.08 * persistent_psychosis_vulnerability
        )
        temporal_cortex_proxy = self._clip01(
            0.24 * white_matter_microstructural_strain
            + 0.22 * hippocampal_memory_disruption
            + 0.16 * persistent_psychosis_vulnerability
            + 0.10 * inputs["chronic_use_burden"]
        )

        regional_state = {
            "pfc_control": pfc_control,
            "ventral_striatum_proxy": ventral_striatum_proxy,
            "amygdala": amygdala,
            "acc": acc,
            "hippocampus": hippocampus,
            "thalamus_proxy": thalamus_proxy,
            "frontal_cortex_proxy": frontal_cortex_proxy,
            "temporal_cortex_proxy": temporal_cortex_proxy,
        }

        # Regional dysregulation -> symptoms
        perceptual_distortions = self._clip01(
            0.42 * serotonergic_perceptual_disruption
            + 0.18 * inputs["acute_hallucinogen_exposure"]
            + 0.12 * default_mode_network_decoupling
            + 0.08 * thalamus_proxy
        )
        hallucinations = self._clip01(
            0.32 * psychotomimetic_liability
            + 0.24 * serotonergic_perceptual_disruption
            + 0.10 * thalamus_proxy
            + 0.10 * pfc_control
        )
        paranoia_delusions = self._clip01(
            0.34 * psychotomimetic_liability
            + 0.20 * mesolimbic_d2_dysregulation
            + 0.12 * inputs["acute_stress_load"]
            + 0.10 * ventral_striatum_proxy
            + 0.10 * persistent_psychosis_vulnerability
        )
        disorganized_thought = self._clip01(
            0.38 * prefrontal_executive_discontrol
            + 0.16 * psychotomimetic_liability
            + 0.12 * pfc_control
            + 0.08 * frontal_cortex_proxy
        )
        poor_judgment_loss_of_insight = self._clip01(
            0.40 * prefrontal_executive_discontrol
            + 0.12 * psychotomimetic_liability
            + 0.12 * pfc_control
            - 0.10 * inputs["treatment_containment"]
        )
        emotional_lability = self._clip01(
            0.34 * limbic_affective_overdrive
            + 0.18 * amygdala
            + 0.16 * acc
            + 0.08 * serotonergic_perceptual_disruption
        )
        ego_dissolution = self._clip01(
            0.46 * default_mode_network_decoupling
            + 0.18 * serotonergic_perceptual_disruption
            + 0.10 * inputs["acute_hallucinogen_exposure"]
        )
        memory_impairment = self._clip01(
            0.38 * hippocampal_memory_disruption
            + 0.20 * hippocampus
            + 0.10 * temporal_cortex_proxy
        )
        flashback_vulnerability = self._clip01(
            0.36 * dopamine_receptor_supersensitivity
            + 0.18 * inputs["chronic_use_burden"]
            + 0.14 * inputs["acute_stress_load"]
            + 0.12 * persistent_psychosis_vulnerability
        )
        persistent_psychosis_risk = self._clip01(
            0.34 * persistent_psychosis_vulnerability
            + 0.18 * inputs["genetic_psychosis_vulnerability"]
            + 0.14 * inputs["chronic_use_burden"]
            + 0.10 * thalamus_proxy
            + 0.08 * frontal_cortex_proxy
            - 0.10 * inputs["treatment_containment"]
        )

        symptoms = {
            "perceptual_distortions": perceptual_distortions,
            "hallucinations": hallucinations,
            "paranoia_delusions": paranoia_delusions,
            "disorganized_thought": disorganized_thought,
            "poor_judgment_loss_of_insight": poor_judgment_loss_of_insight,
            "emotional_lability": emotional_lability,
            "ego_dissolution": ego_dissolution,
            "memory_impairment": memory_impairment,
            "flashback_vulnerability": flashback_vulnerability,
            "persistent_psychosis_risk": persistent_psychosis_risk,
        }

        # Symptoms -> phenotype summaries
        phenotypes = {
            "perceptual_intoxication_profile": self._clip01(
                0.30 * perceptual_distortions
                + 0.26 * hallucinations
                + 0.18 * ego_dissolution
                + 0.12 * inputs["acute_hallucinogen_exposure"]
            ),
            "psychosis_vulnerable_intoxication": self._clip01(
                0.26 * hallucinations
                + 0.24 * paranoia_delusions
                + 0.16 * disorganized_thought
                + 0.12 * poor_judgment_loss_of_insight
                + 0.10 * inputs["genetic_psychosis_vulnerability"]
                + 0.06 * inputs["acute_stress_load"]
            ),
            "emotionally_volatile_intoxication": self._clip01(
                0.34 * emotional_lability
                + 0.18 * ego_dissolution
                + 0.12 * amygdala
                + 0.10 * acc
                + 0.08 * inputs["acute_stress_load"]
            ),
            "chronic_sequelae_profile": self._clip01(
                0.28 * flashback_vulnerability
                + 0.26 * persistent_psychosis_risk
                + 0.16 * memory_impairment
                + 0.12 * white_matter_microstructural_strain
                + 0.08 * inputs["chronic_use_burden"]
            ),
            "adolescent_high_risk_profile": self._clip01(
                0.28 * white_matter_microstructural_strain
                + 0.22 * persistent_psychosis_risk
                + 0.18 * inputs["adolescent_brain_vulnerability"]
                + 0.14 * inputs["chronic_use_burden"]
                + 0.08 * memory_impairment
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
        Assign an MNI152 point to the statistical map of the selected parcellation.

        Returns an empty DataFrame-like message when siibra is unavailable or
        assignment fails.
        """
        if not self.siibra_available or siibra is None:
            return pd.DataFrame(
                [{"message": "siibra unavailable; coordinate assignment not possible in this environment."}]
            )

        if self._pmap is None:
            try:
                with self._quiet:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )
            except Exception as exc:
                return pd.DataFrame([{"message": f"Could not load statistical map: {exc!r}"}])

        try:
            point = siibra.Point(tuple(xyz), space=self.assignment_space)
            with self._quiet:
                assignments = self._pmap.assign(point)
            if assignments is None:
                return pd.DataFrame()

            sort_candidates = [
                "map value",
                "correlation",
                "intersection over union",
                "score",
                "probability",
            ]
            for col in sort_candidates:
                if col in assignments.columns:
                    assignments = assignments.sort_values(col, ascending=False)
                    break
            return assignments.reset_index(drop=True)
        except Exception as exc:
            return pd.DataFrame([{"message": f"Point assignment failed: {exc!r}"}])

    def region_mask(self, node_key: str) -> Any:
        """
        Return a regional map / mask-like object when possible.

        Because siibra APIs vary across versions, this helper attempts a few
        compatible access patterns and otherwise returns None.
        """
        region = self.region_objects.get(node_key)
        if region is None or not self.siibra_available:
            return None

        if hasattr(region, "fetch_regional_map"):
            for kwargs in (
                {"space": self.space, "maptype": "labelled"},
                {"space": self.space, "maptype": "statistical"},
                {"space": self.space},
            ):
                try:
                    return region.fetch_regional_map(**kwargs)
                except Exception:
                    continue

        if self._pmap is None:
            try:
                with self._quiet:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.space_spec,
                        maptype="statistical",
                    )
            except Exception:
                self._pmap = None

        if self._pmap is not None:
            try:
                if hasattr(self._pmap, "fetch"):
                    return self._pmap.fetch(region)
            except Exception:
                pass

        return None


if __name__ == "__main__":
    model = OtherHallucinogenIntoxicationModel()
    built = model.build(connectivity_rows=10)

    print("\n=== NODE TABLE ===")
    print(
        built["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False)
    )

    print("\n=== EDGE TABLE (first 20 rows) ===")
    print(built["edges"].head(20).to_string(index=False))

    print("\n=== CIRCUIT CONNECTIVITY ===")
    circuit_df = built["circuit_connectivity"]
    if circuit_df.empty:
        print("No circuit connectivity matrix available in this environment.")
    else:
        print(circuit_df)

    for node_key in ("pfc_control", "amygdala", "hippocampus"):
        print(f"\n=== FEATURES: {node_key} ===")
        receptors = built["receptors"].get(node_key, pd.DataFrame())
        genes = built["genes"].get(node_key, pd.DataFrame())
        connectivity = built["connectivity_profiles"].get(node_key, pd.DataFrame())

        print("Receptors:")
        print(receptors.head(10).to_string(index=False) if not receptors.empty else "No receptor data available.")
        print("Genes:")
        print(genes.head(10).to_string(index=False) if not genes.empty else "No gene-expression data available.")
        print("Connectivity:")
        print(connectivity.head(10).to_string(index=False) if not connectivity.empty else "No connectivity profile available.")

    print("\n=== SIMULATION EXAMPLE ===")
    sim = model.simulate(
        acute_hallucinogen_exposure=0.82,
        serotonergic_medication_effect=0.74,
        stimulant_overlap=0.35,
        chronic_use_burden=0.42,
        adolescent_brain_vulnerability=0.28,
        genetic_psychosis_vulnerability=0.38,
        acute_stress_load=0.46,
        treatment_containment=0.22,
    )
    for name, series in sim.items():
        print(f"\n{name.upper()}")
        print(series.sort_values(ascending=False).to_string())

    # Example coordinate usage in a siibra-enabled environment:
    # print(model.assign_mni_point((0, 32, 20)).head())
