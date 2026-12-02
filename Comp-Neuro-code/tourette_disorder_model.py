# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Tourette's Disorder.

This script translates a chapter-level biological summary of Tourette's
Disorder into a transparent, research-facing mechanistic scaffold. It is meant
for atlas-grounded exploration and iterative refinement, not as a validated
clinical model, diagnostic system, or treatment tool.

Design choices:
- The chapter frames Tourette's Disorder as a polygenic neurodevelopmental
  condition with fluctuating symptom severity, so genetic liability,
  neurodevelopmental pruning / homeostasis vulnerability, and state-dependent
  emotional triggers are explicit upstream inputs.
- Dopaminergic hypersensitivity in motor circuits is modeled as a major latent
  driver, but serotonin, norepinephrine, GABA, and glutamate are preserved as
  additional latent systems because the chapter emphasizes multi-transmitter
  interaction rather than a single-cause excess-dopamine account.
- Atlas anchors are conservative: striatum, thalamus, motor cortex, and
  salience-network representatives are included, while broader default-mode /
  motor-network interaction remains a latent large-scale mechanism.
- The simulator stays explicit and one-pass:
  inputs -> latent biology -> regional dysregulation -> symptoms -> phenotypes.

Higher values in ``regional_state`` reflect greater inferred dysfunction,
disinhibition, or dysregulation, not healthy activation.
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
    # Neurodevelopment / synaptic organization
    "SLITRK1",
    "CNTNAP2",
    "NRXN1",
    # Dopamine signaling / transport
    "DRD2",
    "DRD4",
    "SLC6A3",
    # Serotonergic / noradrenergic modulation
    "SLC6A4",
    "ADRA2A",
    # Inhibitory / excitatory balance
    "GAD1",
    "GABRA2",
    "GRIN2B",
    "SLC1A2",
]


class TouretteDisorderModel:
    """
    Research scaffold for chapter-driven neurobiology of Tourette's Disorder.

    The build() method resolves conservative atlas regions or explicit proxies,
    retrieves receptor / gene / connectivity summaries where possible, and
    returns stable node and edge tables.

    The simulate() method models how polygenic neurodevelopmental liability,
    altered synaptic pruning / neurotransmitter homeostasis, acute
    anxiety-excitement triggers, and puberty-linked biological fluctuation can
    interact to produce dopaminergic motor-circuit hypersensitivity,
    GABA-related motor disinhibition, glutamatergic excitation bias,
    CSTC-gating failure, large-scale motor/default-mode/salience
    miscoordination, and downstream tic burden.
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

        # Region choices follow the chapter's CSTC emphasis plus motor/salience
        # connectivity claims. Default-mode interaction is kept latent because
        # the chapter names the network but not a precise cytoarchitectonic
        # parcel. Proxies are explicit when exact label availability may vary.
        self.region_candidates: Dict[str, List[str]] = {
            "putamen": [
                "putamen left",
                "putamen",
            ],
            "caudate": [
                "caudate nucleus left",
                "caudate left",
                "caudate nucleus",
                "caudate",
            ],
            "thalamus_proxy": [
                "thalamus left",
                "thalamus",
            ],
            "motor_cortex_proxy": [
                "Area 4a left",
                "Area 4p left",
                "Area 6 left",
                "precentral gyrus",
                "primary motor cortex",
                "motor cortex",
            ],
            "acc_proxy": [
                "Area p24pr left",
                "Area p24 left",
                "Area a24pr left",
                "anterior cingulate cortex",
                "ACC",
            ],
            "insula_proxy": [
                "Area Id1 left",
                "Area Id2 left",
                "Area Ig2 left",
                "insula left",
                "insula",
            ],
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_vulnerability": (
                "Polygenic heritable liability for Tourette-related neurodevelopment, neurotransmission, and network function."
            ),
            "developmental_pruning_vulnerability": (
                "Subtle neurodevelopmental vulnerability involving neuronal development, synaptic pruning, and transmitter homeostasis."
            ),
            "anxiety_excitement_trigger": (
                "Acute emotional-state amplification, reflecting the chapter's observation that symptoms worsen during anxiety or excitement."
            ),
            "environmental_stress_load": (
                "Environmental burden that increases symptom expression in a developmentally vulnerable brain."
            ),
            "pubertal_hormonal_milieu_load": (
                "Internal hormonal fluctuation load, including puberty-related modulation of symptom severity."
            ),
            "dopamine_blockade_support": (
                "Protective D2-blocking pharmacologic support that can reduce tic severity and motor-circuit hyperactivity."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "polygenic_cstc_liability": (
                "Integrated inherited liability that biases cortico-striato-thalamo-cortical development and function."
            ),
            "synaptic_pruning_homeostasis_shift": (
                "Developmental alteration in neuronal maturation, synaptic pruning, and neurotransmitter homeostasis."
            ),
            "dopaminergic_motor_habit_hyperdrive": (
                "Relative dopaminergic hyperactivity or hypersensitivity within motor and habit-learning circuits."
            ),
            "monoamine_modulatory_instability": (
                "Serotonergic and noradrenergic instability that weakens emotional-state regulation of motor output."
            ),
            "glutamatergic_excitation_bias": (
                "Relative excitatory pressure contributing to unstable motor-program selection."
            ),
            "gabaergic_motor_disinhibition": (
                "Reduced inhibitory tone causing failure of motor suppression."
            ),
            "cstc_gating_failure": (
                "Failure of CSTC circuits to suppress unwanted motor programs in favor of goal-directed behavior."
            ),
            "large_scale_network_miscoordination": (
                "Altered communication within motor networks and between motor, salience, and default-mode systems."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "tic_suppression_failure": (
                "Reduced capacity to suppress unwanted motor programs."
            ),
            "motor_tic_expression": (
                "Burden of overt motor tic expression."
            ),
            "vocal_tic_expression": (
                "Burden of overt vocal tic expression."
            ),
            "symptom_fluctuation": (
                "Waxing and waning symptom severity over time and across emotional states."
            ),
            "goal_directed_interference": (
                "Interference with selecting and sustaining goal-directed behavior."
            ),
            "quality_of_life_burden": (
                "Functional and lived-burden impact from chronic fluctuating tic expression."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "genetic_vulnerability",
                "target": "polygenic_cstc_liability",
                "relation": "polygenic heritable risk increases CSTC developmental vulnerability",
                "tourette_change": "increased",
            },
            {
                "source": "developmental_pruning_vulnerability",
                "target": "synaptic_pruning_homeostasis_shift",
                "relation": "neurodevelopmental vulnerability disrupts pruning and transmitter homeostasis",
                "tourette_change": "increased",
            },
            {
                "source": "polygenic_cstc_liability",
                "target": "synaptic_pruning_homeostasis_shift",
                "relation": "inherited liability shapes pruning and homeostatic instability",
                "tourette_change": "increased",
            },
            {
                "source": "environmental_stress_load",
                "target": "synaptic_pruning_homeostasis_shift",
                "relation": "environmental burden increases expression of developmental circuit vulnerability",
                "tourette_change": "increased",
            },
            {
                "source": "pubertal_hormonal_milieu_load",
                "target": "synaptic_pruning_homeostasis_shift",
                "relation": "internal hormonal fluctuation can modulate developmental circuit instability",
                "tourette_change": "increased",
            },
            {
                "source": "synaptic_pruning_homeostasis_shift",
                "target": "dopaminergic_motor_habit_hyperdrive",
                "relation": "developmental homeostatic shifts bias motor-circuit dopamine regulation",
                "tourette_change": "increased",
            },
            {
                "source": "anxiety_excitement_trigger",
                "target": "dopaminergic_motor_habit_hyperdrive",
                "relation": "acute emotional arousal amplifies dopaminergic motor-circuit pressure",
                "tourette_change": "increased",
            },
            {
                "source": "synaptic_pruning_homeostasis_shift",
                "target": "monoamine_modulatory_instability",
                "relation": "homeostatic vulnerability destabilizes serotonin and norepinephrine modulation",
                "tourette_change": "increased",
            },
            {
                "source": "environmental_stress_load",
                "target": "monoamine_modulatory_instability",
                "relation": "stress increases modulatory instability",
                "tourette_change": "increased",
            },
            {
                "source": "anxiety_excitement_trigger",
                "target": "monoamine_modulatory_instability",
                "relation": "anxiety and excitement amplify state-dependent monoamine instability",
                "tourette_change": "increased",
            },
            {
                "source": "synaptic_pruning_homeostasis_shift",
                "target": "glutamatergic_excitation_bias",
                "relation": "developmental homeostatic disruption shifts excitatory signaling upward",
                "tourette_change": "increased",
            },
            {
                "source": "dopaminergic_motor_habit_hyperdrive",
                "target": "glutamatergic_excitation_bias",
                "relation": "dopamine dysregulation can destabilize excitatory motor-program selection",
                "tourette_change": "increased",
            },
            {
                "source": "synaptic_pruning_homeostasis_shift",
                "target": "gabaergic_motor_disinhibition",
                "relation": "developmental vulnerability weakens inhibitory motor control",
                "tourette_change": "increased",
            },
            {
                "source": "monoamine_modulatory_instability",
                "target": "gabaergic_motor_disinhibition",
                "relation": "serotonin and norepinephrine instability reduce effective suppression of motor urges",
                "tourette_change": "increased",
            },
            {
                "source": "glutamatergic_excitation_bias",
                "target": "gabaergic_motor_disinhibition",
                "relation": "higher excitatory pressure worsens failure of inhibition",
                "tourette_change": "increased",
            },
            {
                "source": "dopaminergic_motor_habit_hyperdrive",
                "target": "cstc_gating_failure",
                "relation": "dopamine hypersensitivity disinhibits CSTC motor gating",
                "tourette_change": "increased",
            },
            {
                "source": "gabaergic_motor_disinhibition",
                "target": "cstc_gating_failure",
                "relation": "loss of inhibitory tone contributes to motor-program release",
                "tourette_change": "increased",
            },
            {
                "source": "glutamatergic_excitation_bias",
                "target": "cstc_gating_failure",
                "relation": "excitatory bias destabilizes the balance of motor-program gating",
                "tourette_change": "increased",
            },
            {
                "source": "monoamine_modulatory_instability",
                "target": "large_scale_network_miscoordination",
                "relation": "state-regulatory monoamine instability worsens network-level coordination",
                "tourette_change": "increased",
            },
            {
                "source": "cstc_gating_failure",
                "target": "large_scale_network_miscoordination",
                "relation": "CSTC dysfunction propagates into broader motor, salience, and default-mode communication problems",
                "tourette_change": "increased",
            },
            {
                "source": "cstc_gating_failure",
                "target": "putamen",
                "relation": "striatal motor gating burden is expressed strongly in putaminal circuitry",
                "tourette_change": "increased",
            },
            {
                "source": "dopaminergic_motor_habit_hyperdrive",
                "target": "putamen",
                "relation": "dopaminergic hypersensitivity burdens putaminal motor-habit processing",
                "tourette_change": "increased",
            },
            {
                "source": "cstc_gating_failure",
                "target": "caudate",
                "relation": "striatal gating dysfunction also burdens caudate-mediated selection processes",
                "tourette_change": "increased",
            },
            {
                "source": "large_scale_network_miscoordination",
                "target": "thalamus_proxy",
                "relation": "network coordination failure burdens thalamic relay and gating functions",
                "tourette_change": "increased",
            },
            {
                "source": "cstc_gating_failure",
                "target": "thalamus_proxy",
                "relation": "CSTC disinhibition perturbs thalamic relay within tic-generating loops",
                "tourette_change": "increased",
            },
            {
                "source": "large_scale_network_miscoordination",
                "target": "motor_cortex_proxy",
                "relation": "altered motor-network connectivity increases cortical motor-output instability",
                "tourette_change": "increased",
            },
            {
                "source": "large_scale_network_miscoordination",
                "target": "acc_proxy",
                "relation": "salience-network communication abnormalities burden anterior cingulate control",
                "tourette_change": "increased",
            },
            {
                "source": "large_scale_network_miscoordination",
                "target": "insula_proxy",
                "relation": "salience-network communication abnormalities burden insular integration",
                "tourette_change": "increased",
            },
            {
                "source": "cstc_gating_failure",
                "target": "tic_suppression_failure",
                "relation": "CSTC disinhibition weakens suppression of unwanted motor programs",
                "tourette_change": "increased",
            },
            {
                "source": "tic_suppression_failure",
                "target": "motor_tic_expression",
                "relation": "failed suppression releases overt motor tics",
                "tourette_change": "increased",
            },
            {
                "source": "tic_suppression_failure",
                "target": "vocal_tic_expression",
                "relation": "failed suppression releases overt vocal tics",
                "tourette_change": "increased",
            },
            {
                "source": "anxiety_excitement_trigger",
                "target": "symptom_fluctuation",
                "relation": "acute emotional states exacerbate severity",
                "tourette_change": "increased",
            },
            {
                "source": "pubertal_hormonal_milieu_load",
                "target": "symptom_fluctuation",
                "relation": "internal hormonal fluctuation contributes to waxing and waning expression",
                "tourette_change": "increased",
            },
            {
                "source": "large_scale_network_miscoordination",
                "target": "goal_directed_interference",
                "relation": "network-level coordination failure impairs suppression in favor of goal-directed behavior",
                "tourette_change": "increased",
            },
            {
                "source": "goal_directed_interference",
                "target": "quality_of_life_burden",
                "relation": "goal-directed disruption contributes to chronic burden",
                "tourette_change": "increased",
            },
            {
                "source": "motor_tic_expression",
                "target": "quality_of_life_burden",
                "relation": "motor tic burden lowers quality of life",
                "tourette_change": "increased",
            },
            {
                "source": "vocal_tic_expression",
                "target": "quality_of_life_burden",
                "relation": "vocal tic burden lowers quality of life",
                "tourette_change": "increased",
            },
            {
                "source": "dopamine_blockade_support",
                "target": "dopaminergic_motor_habit_hyperdrive",
                "relation": "D2-blocking treatment reduces dopaminergic hypersensitivity",
                "tourette_change": "decreased",
            },
            {
                "source": "dopamine_blockade_support",
                "target": "cstc_gating_failure",
                "relation": "dopamine-blocking support reduces motor-circuit disinhibition",
                "tourette_change": "decreased",
            },
            {
                "source": "dopamine_blockade_support",
                "target": "motor_tic_expression",
                "relation": "dopamine-blocking treatment can reduce tic severity",
                "tourette_change": "decreased",
            },
            {
                "source": "dopamine_blockade_support",
                "target": "vocal_tic_expression",
                "relation": "dopamine-blocking treatment can reduce tic severity",
                "tourette_change": "decreased",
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
            "putamen",
            "caudate",
            "thalamus",
            "motor cortex",
            "primary motor cortex",
            "anterior cingulate cortex",
            "insula",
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
            if rn and (rn in self._name_of(x).lower() or self._name_of(x).lower() in rn)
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
        genetic_vulnerability: float = 0.62,
        developmental_pruning_vulnerability: float = 0.56,
        anxiety_excitement_trigger: float = 0.52,
        environmental_stress_load: float = 0.34,
        pubertal_hormonal_milieu_load: float = 0.28,
        dopamine_blockade_support: float = 0.22,
    ) -> Dict[str, pd.Series]:
        """
        Run a simple normalized simulation.

        Parameters are normalized 0..1 loads or supports. Higher
        dopamine_blockade_support is protective and subtracts from several
        latent and symptom expressions.
        """
        inputs = {
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "developmental_pruning_vulnerability": self._clip01(developmental_pruning_vulnerability),
            "anxiety_excitement_trigger": self._clip01(anxiety_excitement_trigger),
            "environmental_stress_load": self._clip01(environmental_stress_load),
            "pubertal_hormonal_milieu_load": self._clip01(pubertal_hormonal_milieu_load),
            "dopamine_blockade_support": self._clip01(dopamine_blockade_support),
        }

        polygenic_cstc_liability = self._clip01(
            0.56 * inputs["genetic_vulnerability"]
            + 0.24 * inputs["developmental_pruning_vulnerability"]
            + 0.08 * inputs["pubertal_hormonal_milieu_load"]
        )
        synaptic_pruning_homeostasis_shift = self._clip01(
            0.38 * polygenic_cstc_liability
            + 0.30 * inputs["developmental_pruning_vulnerability"]
            + 0.14 * inputs["environmental_stress_load"]
            + 0.10 * inputs["pubertal_hormonal_milieu_load"]
        )
        dopaminergic_motor_habit_hyperdrive = self._clip01(
            0.42 * synaptic_pruning_homeostasis_shift
            + 0.28 * inputs["anxiety_excitement_trigger"]
            + 0.10 * inputs["environmental_stress_load"]
            + 0.08 * inputs["pubertal_hormonal_milieu_load"]
            - 0.34 * inputs["dopamine_blockade_support"]
        )
        monoamine_modulatory_instability = self._clip01(
            0.34 * synaptic_pruning_homeostasis_shift
            + 0.24 * inputs["environmental_stress_load"]
            + 0.20 * inputs["anxiety_excitement_trigger"]
            + 0.10 * inputs["pubertal_hormonal_milieu_load"]
        )
        glutamatergic_excitation_bias = self._clip01(
            0.34 * synaptic_pruning_homeostasis_shift
            + 0.26 * dopaminergic_motor_habit_hyperdrive
            + 0.16 * inputs["environmental_stress_load"]
            + 0.08 * inputs["anxiety_excitement_trigger"]
        )
        gabaergic_motor_disinhibition = self._clip01(
            0.36 * synaptic_pruning_homeostasis_shift
            + 0.22 * monoamine_modulatory_instability
            + 0.20 * glutamatergic_excitation_bias
            + 0.12 * inputs["anxiety_excitement_trigger"]
        )
        cstc_gating_failure = self._clip01(
            0.34 * dopaminergic_motor_habit_hyperdrive
            + 0.28 * gabaergic_motor_disinhibition
            + 0.18 * glutamatergic_excitation_bias
            + 0.10 * monoamine_modulatory_instability
            - 0.22 * inputs["dopamine_blockade_support"]
        )
        large_scale_network_miscoordination = self._clip01(
            0.40 * cstc_gating_failure
            + 0.22 * monoamine_modulatory_instability
            + 0.14 * inputs["anxiety_excitement_trigger"]
            + 0.10 * inputs["environmental_stress_load"]
            + 0.06 * inputs["pubertal_hormonal_milieu_load"]
        )

        latents = {
            "polygenic_cstc_liability": polygenic_cstc_liability,
            "synaptic_pruning_homeostasis_shift": synaptic_pruning_homeostasis_shift,
            "dopaminergic_motor_habit_hyperdrive": dopaminergic_motor_habit_hyperdrive,
            "monoamine_modulatory_instability": monoamine_modulatory_instability,
            "glutamatergic_excitation_bias": glutamatergic_excitation_bias,
            "gabaergic_motor_disinhibition": gabaergic_motor_disinhibition,
            "cstc_gating_failure": cstc_gating_failure,
            "large_scale_network_miscoordination": large_scale_network_miscoordination,
        }

        putamen = self._clip01(
            0.40 * cstc_gating_failure
            + 0.28 * dopaminergic_motor_habit_hyperdrive
            + 0.12 * large_scale_network_miscoordination
            - 0.26 * inputs["dopamine_blockade_support"]
        )
        caudate = self._clip01(
            0.34 * cstc_gating_failure
            + 0.28 * dopaminergic_motor_habit_hyperdrive
            + 0.18 * large_scale_network_miscoordination
            - 0.22 * inputs["dopamine_blockade_support"]
        )
        thalamus_proxy = self._clip01(
            0.40 * cstc_gating_failure
            + 0.24 * large_scale_network_miscoordination
            + 0.12 * glutamatergic_excitation_bias
        )
        motor_cortex_proxy = self._clip01(
            0.34 * large_scale_network_miscoordination
            + 0.24 * cstc_gating_failure
            + 0.12 * inputs["anxiety_excitement_trigger"]
        )
        acc_proxy = self._clip01(
            0.34 * large_scale_network_miscoordination
            + 0.24 * monoamine_modulatory_instability
            + 0.14 * inputs["anxiety_excitement_trigger"]
        )
        insula_proxy = self._clip01(
            0.34 * large_scale_network_miscoordination
            + 0.22 * monoamine_modulatory_instability
            + 0.16 * inputs["anxiety_excitement_trigger"]
        )

        regional_state = {
            "putamen": putamen,
            "caudate": caudate,
            "thalamus_proxy": thalamus_proxy,
            "motor_cortex_proxy": motor_cortex_proxy,
            "acc_proxy": acc_proxy,
            "insula_proxy": insula_proxy,
        }

        tic_suppression_failure = self._clip01(
            0.36 * cstc_gating_failure
            + 0.22 * putamen
            + 0.16 * motor_cortex_proxy
            + 0.10 * thalamus_proxy
            + 0.08 * monoamine_modulatory_instability
            - 0.18 * inputs["dopamine_blockade_support"]
        )
        motor_tic_expression = self._clip01(
            0.32 * tic_suppression_failure
            + 0.24 * putamen
            + 0.16 * thalamus_proxy
            + 0.14 * motor_cortex_proxy
            + 0.08 * inputs["anxiety_excitement_trigger"]
            - 0.18 * inputs["dopamine_blockade_support"]
        )
        vocal_tic_expression = self._clip01(
            0.30 * tic_suppression_failure
            + 0.20 * caudate
            + 0.18 * thalamus_proxy
            + 0.12 * acc_proxy
            + 0.08 * insula_proxy
            + 0.06 * inputs["anxiety_excitement_trigger"]
            - 0.16 * inputs["dopamine_blockade_support"]
        )
        symptom_fluctuation = self._clip01(
            0.28 * inputs["anxiety_excitement_trigger"]
            + 0.24 * monoamine_modulatory_instability
            + 0.18 * inputs["pubertal_hormonal_milieu_load"]
            + 0.14 * large_scale_network_miscoordination
            + 0.08 * inputs["environmental_stress_load"]
        )
        goal_directed_interference = self._clip01(
            0.30 * tic_suppression_failure
            + 0.22 * large_scale_network_miscoordination
            + 0.18 * motor_tic_expression
            + 0.16 * vocal_tic_expression
            + 0.08 * acc_proxy
        )
        quality_of_life_burden = self._clip01(
            0.24 * motor_tic_expression
            + 0.20 * vocal_tic_expression
            + 0.20 * symptom_fluctuation
            + 0.18 * goal_directed_interference
            + 0.10 * tic_suppression_failure
        )

        symptoms = {
            "tic_suppression_failure": tic_suppression_failure,
            "motor_tic_expression": motor_tic_expression,
            "vocal_tic_expression": vocal_tic_expression,
            "symptom_fluctuation": symptom_fluctuation,
            "goal_directed_interference": goal_directed_interference,
            "quality_of_life_burden": quality_of_life_burden,
        }

        phenotypes = {
            "dopamine_disinhibition_profile": self._clip01(
                0.34 * dopaminergic_motor_habit_hyperdrive
                + 0.28 * cstc_gating_failure
                + 0.18 * putamen
                + 0.12 * caudate
            ),
            "cstc_tic_burden": self._clip01(
                0.24 * tic_suppression_failure
                + 0.22 * motor_tic_expression
                + 0.18 * vocal_tic_expression
                + 0.18 * cstc_gating_failure
                + 0.10 * thalamus_proxy
            ),
            "stress_triggered_exacerbation": self._clip01(
                0.30 * symptom_fluctuation
                + 0.20 * inputs["anxiety_excitement_trigger"]
                + 0.20 * monoamine_modulatory_instability
                + 0.14 * inputs["environmental_stress_load"]
                + 0.08 * inputs["pubertal_hormonal_milieu_load"]
            ),
            "large_scale_network_disruption": self._clip01(
                0.28 * large_scale_network_miscoordination
                + 0.18 * motor_cortex_proxy
                + 0.18 * acc_proxy
                + 0.16 * insula_proxy
                + 0.12 * goal_directed_interference
            ),
            "functional_burden_profile": self._clip01(
                0.30 * quality_of_life_burden
                + 0.22 * goal_directed_interference
                + 0.18 * symptom_fluctuation
                + 0.16 * motor_tic_expression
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

        Returns an explanatory DataFrame when siibra is unavailable or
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
    model = TouretteDisorderModel()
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

    for node_key in ("putamen", "caudate", "motor_cortex_proxy"):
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
        genetic_vulnerability=0.66,
        developmental_pruning_vulnerability=0.58,
        anxiety_excitement_trigger=0.62,
        environmental_stress_load=0.38,
        pubertal_hormonal_milieu_load=0.30,
        dopamine_blockade_support=0.24,
    )
    for name, series in sim.items():
        print(f"\n{name.upper()}")
        print(series.sort_values(ascending=False).to_string())
