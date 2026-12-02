# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Stereotypic Movement Disorder atlas-grounded siibra scaffold.

This script translates a chapter-level biological discussion of Stereotypic
Movement Disorder (SMD) into an explicit, research-oriented mechanistic graph.
The chapter is partly inferential and draws heavily on related conditions such
as Tourette syndrome, obsessive-compulsive disorder, autism spectrum disorder,
and syndromic neurodevelopmental disorders. The scaffold therefore emphasizes:

- dopamine-linked motor pattern release and repetitive behavior bias,
- loss of inhibitory serotonergic / GABAergic regulation,
- glutamatergic excitatory pressure and developmental excitotoxic burden,
- heritable neurodevelopmental vulnerability and syndromic mutation load,
- cortico-basal-ganglia-thalamo-cortical (CBGTC) circuit dysregulation,
- frontal and cerebellar contributions to motor control and behavioral gating.

Important:
- This is a research scaffold, not a diagnostic or treatment tool.
- It is a mechanistic interpretation of chapter claims, not a validated disease model.
- Higher simulated values indicate greater dysregulation burden or symptom pressure
  unless explicitly noted otherwise.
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


DEFAULT_STEREOTYPIC_MOVEMENT_DISORDER_GENE_PANEL = [
    "SLC6A3",  # dopamine transporter
    "DRD1",    # dopamine receptor D1
    "DRD2",    # dopamine receptor D2
    "DRD4",    # dopamine receptor D4 / repetitive behavior risk literature
    "COMT",    # catecholamine degradation / frontal control
    "MAOA",    # monoamine degradation / disinhibited behavior literature
    "SLC6A4",  # serotonin transporter
    "HTR1A",   # serotonin receptor 1A
    "HTR2A",   # serotonin receptor 2A
    "GAD1",    # GABA synthesis
    "GAD2",    # GABA synthesis
    "SLC1A2",  # glutamate transporter EAAT2
    "GRIN2B",  # NMDA receptor subunit
    "BDNF",    # synaptic plasticity / development
    "MECP2",   # Rett syndrome
    "FMR1",    # fragile X syndrome
    "HPRT1",   # Lesch-Nyhan syndrome
    "DHCR7",   # Smith-Lemli-Opitz syndrome
]


class StereotypicMovementDisorderModel:
    """
    Atlas-grounded research scaffold for Stereotypic Movement Disorder.

    The motivating chapter frames SMD as an under-characterized disorder whose
    likely biology converges on dopaminergic motor-pattern release,
    serotonergic/GABAergic disinhibition, glutamatergic hyperexcitability,
    neurodevelopmental genetic liability, and CBGTC circuit dysfunction with
    frontal and cerebellar involvement. To reflect the chapter faithfully while
    remaining portable across siibra environments, this scaffold combines
    resolved atlas regions with clearly labeled proxy nodes.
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

        # Conservative atlas anchors. The chapter names frontal cortex broadly,
        # but specifically references orbitofrontal cortex, anterior cingulate,
        # striatum, thalamus, and cerebellum in related-disorder evidence.
        self.region_candidates: Dict[str, List[str]] = {
            "ofc": [
                "Area Fo4 (OFC) left",
                "Area Fo3 (OFC) left",
                "Area Fo2 (OFC) left",
                "Area Fo1 (OFC) left",
                "orbitofrontal cortex",
                "orbitofrontal",
                "Fo4",
                "Fo3",
            ],
            "acc": [
                "Area p24pr left",
                "Area a24pr left",
                "Area 24dv left",
                "Area 24dd left",
                "anterior cingulate cortex",
                "anterior cingulate",
                "cingulate",
            ],
            "basal_ganglia_proxy": [
                "caudate left",
                "putamen left",
                "pallidum left",
                "striatum",
                "basal ganglia",
            ],
            "thalamus_proxy": [
                "thalamus left",
                "thalamus",
            ],
            "cerebellum_proxy": [
                "cerebellum left",
                "cerebellum",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "ofc": (
                "Orbitofrontal control node reflecting frontal-lobe involvement in behavioral gating, valuation, "
                "and repetitive action suppression."
            ),
            "acc": (
                "Anterior cingulate node reflecting conflict monitoring, response selection, and frontal-subcortical "
                "control burdens implicated by related repetitive-behavior disorders."
            ),
            "basal_ganglia_proxy": (
                "Proxy for caudate-putamen-pallidal circuitry central to motor pattern release, habit-like repetition, "
                "and dopamine-sensitive stereotyped behavior."
            ),
            "thalamus_proxy": (
                "Proxy for thalamic relay and gating within cortico-basal-ganglia-thalamo-cortical loops."
            ),
            "cerebellum_proxy": (
                "Proxy for cerebellar modulation of movement timing, coordination, and repetitive motor pattern shaping."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "genetic_neurodevelopmental_liability": (
                "Heritable vulnerability shared with related neurodevelopmental and repetitive-behavior phenotypes."
            ),
            "syndromic_mutation_load": (
                "Monogenic neurodevelopmental burden representing Rett-, fragile X-, Lesch-Nyhan-, or "
                "Smith-Lemli-Opitz-like molecular vulnerability to stereotypic behavior."
            ),
            "developmental_excitotoxic_injury_load": (
                "Developmental or acquired neuronal insult burden that can increase glutamatergic pressure and downstream "
                "movement-circuit dysfunction."
            ),
            "structural_circuit_anomaly_load": (
                "Frontal-striatal-thalamic-cerebellar structural alteration burden inferred from related imaging findings."
            ),
            "regulation_support": (
                "Protective external structure or regulatory support that can dampen stereotypy release and improve inhibition."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "dopaminergic_motor_drive_bias": (
                "Dopamine-linked bias toward motor pattern release, reinforcement, and repetitive behavior expression."
            ),
            "serotonergic_gaba_inhibitory_loss": (
                "Reduced serotonergic and GABAergic inhibitory control over motor circuits and behavioral gating."
            ),
            "glutamatergic_excitatory_pressure": (
                "Excess glutamatergic drive or excitotoxic burden increasing circuit instability."
            ),
            "neuronal_hyperexcitability": (
                "Net hyperexcitable motor-circuit state produced by weak inhibition plus excessive excitation."
            ),
            "frontostriatal_disinhibition": (
                "Failure of frontal-subcortical control systems to suppress repetitive or disinhibited movements."
            ),
            "cbgtc_loop_dysregulation": (
                "Dysregulation of cortico-basal-ganglia-thalamo-cortical loops underlying stereotyped motor output."
            ),
            "cerebellar_modulation_failure": (
                "Reduced cerebellar contribution to timing, coordination, and smoothing of repetitive motor programs."
            ),
            "repetitive_motor_pattern_release": (
                "Final common pathway in which dysregulated motor circuits release stereotyped, repetitive movement patterns."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "repetitive_motor_stereotypies": (
                "Core repetitive, patterned, and apparently nonfunctional motor behaviors."
            ),
            "stereotypy_persistence": (
                "Persistence or recurrence of stereotyped movement patterns once they are released."
            ),
            "motor_disinhibition": (
                "Failure to suppress repetitive motor output despite contextual inappropriateness or impairment."
            ),
            "self_injury_risk": (
                "Risk that repetitive movements acquire self-injurious qualities or co-occur with self-directed harm."
            ),
            "functional_impairment_risk": (
                "Overall burden on functioning from repetitive movements, persistence, and associated dyscontrol."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "genetic_neurodevelopmental_liability",
                "target": "dopaminergic_motor_drive_bias",
                "relation": "raises inherited vulnerability in dopamine-sensitive motor and reward circuitry",
                "smd_change": "increased",
            },
            {
                "source": "genetic_neurodevelopmental_liability",
                "target": "serotonergic_gaba_inhibitory_loss",
                "relation": "raises inherited vulnerability in inhibitory monoamine and GABA regulation",
                "smd_change": "increased",
            },
            {
                "source": "syndromic_mutation_load",
                "target": "serotonergic_gaba_inhibitory_loss",
                "relation": "captures neurodevelopmental gene disruptions that can weaken inhibitory control",
                "smd_change": "increased",
            },
            {
                "source": "syndromic_mutation_load",
                "target": "cerebellar_modulation_failure",
                "relation": "reflects broad neurodevelopmental effects of syndromic mutations on distributed motor networks",
                "smd_change": "increased",
            },
            {
                "source": "syndromic_mutation_load",
                "target": "frontostriatal_disinhibition",
                "relation": "can impair developmental maturation of frontal-subcortical control circuits",
                "smd_change": "increased",
            },
            {
                "source": "developmental_excitotoxic_injury_load",
                "target": "glutamatergic_excitatory_pressure",
                "relation": "raises excitatory burden through developmental or acquired neuronal insult",
                "smd_change": "increased",
            },
            {
                "source": "developmental_excitotoxic_injury_load",
                "target": "neuronal_hyperexcitability",
                "relation": "promotes movement-circuit instability via subtle injury-related hyperexcitability",
                "smd_change": "increased",
            },
            {
                "source": "developmental_excitotoxic_injury_load",
                "target": "cerebellar_modulation_failure",
                "relation": "can degrade distributed motor coordination systems including cerebellar contributions",
                "smd_change": "increased",
            },
            {
                "source": "structural_circuit_anomaly_load",
                "target": "frontostriatal_disinhibition",
                "relation": "raises dysregulation burden in frontal-subcortical control anatomy",
                "smd_change": "increased",
            },
            {
                "source": "structural_circuit_anomaly_load",
                "target": "cbgtc_loop_dysregulation",
                "relation": "raises dysfunction across cortico-basal-ganglia-thalamo-cortical loops",
                "smd_change": "increased",
            },
            {
                "source": "structural_circuit_anomaly_load",
                "target": "cerebellar_modulation_failure",
                "relation": "captures cerebellar and frontal-lobe structural burden described in related conditions",
                "smd_change": "increased",
            },
            {
                "source": "regulation_support",
                "target": "frontostriatal_disinhibition",
                "relation": "buffers dyscontrol by strengthening external regulation and behavioral containment",
                "smd_change": "decreased",
            },
            {
                "source": "regulation_support",
                "target": "neuronal_hyperexcitability",
                "relation": "reduces expression pressure by improving regulation and environmental structure",
                "smd_change": "decreased",
            },
            {
                "source": "regulation_support",
                "target": "repetitive_motor_pattern_release",
                "relation": "reduces overt release of stereotyped movement patterns",
                "smd_change": "decreased",
            },
            {
                "source": "serotonergic_gaba_inhibitory_loss",
                "target": "neuronal_hyperexcitability",
                "relation": "weakens inhibitory braking on motor circuits",
                "smd_change": "increased",
            },
            {
                "source": "glutamatergic_excitatory_pressure",
                "target": "neuronal_hyperexcitability",
                "relation": "raises excitatory drive and circuit instability",
                "smd_change": "increased",
            },
            {
                "source": "dopaminergic_motor_drive_bias",
                "target": "cbgtc_loop_dysregulation",
                "relation": "biases basal-ganglia motor gating toward stereotyped pattern release",
                "smd_change": "increased",
            },
            {
                "source": "frontostriatal_disinhibition",
                "target": "cbgtc_loop_dysregulation",
                "relation": "reduces top-down frontal stabilization of CBGTC loops",
                "smd_change": "increased",
            },
            {
                "source": "glutamatergic_excitatory_pressure",
                "target": "cerebellar_modulation_failure",
                "relation": "can impair modulatory motor timing through excitotoxic burden",
                "smd_change": "increased",
            },
            {
                "source": "neuronal_hyperexcitability",
                "target": "repetitive_motor_pattern_release",
                "relation": "facilitates abrupt release of repetitive motor programs",
                "smd_change": "increased",
            },
            {
                "source": "cbgtc_loop_dysregulation",
                "target": "repetitive_motor_pattern_release",
                "relation": "disorganizes action gating and promotes recurring movement loops",
                "smd_change": "increased",
            },
            {
                "source": "cerebellar_modulation_failure",
                "target": "repetitive_motor_pattern_release",
                "relation": "reduces smoothing and adaptive modulation of motor sequences",
                "smd_change": "increased",
            },
            {
                "source": "frontostriatal_disinhibition",
                "target": "ofc",
                "relation": "raises dysfunction burden in orbitofrontal inhibitory and valuation circuitry",
                "smd_change": "increased",
            },
            {
                "source": "frontostriatal_disinhibition",
                "target": "acc",
                "relation": "raises dysfunction burden in anterior cingulate monitoring and control circuitry",
                "smd_change": "increased",
            },
            {
                "source": "cbgtc_loop_dysregulation",
                "target": "basal_ganglia_proxy",
                "relation": "raises dysregulation burden in dopamine-sensitive basal-ganglia motor circuitry",
                "smd_change": "increased",
            },
            {
                "source": "cbgtc_loop_dysregulation",
                "target": "thalamus_proxy",
                "relation": "raises thalamic relay and loop-gating dysfunction",
                "smd_change": "increased",
            },
            {
                "source": "cerebellar_modulation_failure",
                "target": "cerebellum_proxy",
                "relation": "raises cerebellar burden linked to poorly modulated repetitive movement output",
                "smd_change": "increased",
            },
            {
                "source": "dopaminergic_motor_drive_bias",
                "target": "basal_ganglia_proxy",
                "relation": "increases motor-pattern salience and repetition pressure in the basal ganglia",
                "smd_change": "increased",
            },
            {
                "source": "neuronal_hyperexcitability",
                "target": "thalamus_proxy",
                "relation": "increases relay instability and burst-like motor output propagation",
                "smd_change": "increased",
            },
            {
                "source": "repetitive_motor_pattern_release",
                "target": "repetitive_motor_stereotypies",
                "relation": "produces the overt stereotyped repetitive movements of the disorder",
                "smd_change": "increased",
            },
            {
                "source": "basal_ganglia_proxy",
                "target": "repetitive_motor_stereotypies",
                "relation": "supports repetitive movement selection and release",
                "smd_change": "increased",
            },
            {
                "source": "thalamus_proxy",
                "target": "repetitive_motor_stereotypies",
                "relation": "amplifies looped motor output once dysregulated patterns are engaged",
                "smd_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "stereotypy_persistence",
                "relation": "contributes to repetitive temporal patterning and persistence of movements",
                "smd_change": "increased",
            },
            {
                "source": "acc",
                "target": "stereotypy_persistence",
                "relation": "reduced control monitoring allows repetitive patterns to persist",
                "smd_change": "increased",
            },
            {
                "source": "ofc",
                "target": "motor_disinhibition",
                "relation": "orbitofrontal dysfunction weakens suppression of context-inappropriate motor output",
                "smd_change": "increased",
            },
            {
                "source": "acc",
                "target": "motor_disinhibition",
                "relation": "cingulate dysfunction reduces conflict monitoring and behavioral stopping",
                "smd_change": "increased",
            },
            {
                "source": "repetitive_motor_stereotypies",
                "target": "self_injury_risk",
                "relation": "more severe stereotypies can acquire self-injurious qualities or overlap with SIB",
                "smd_change": "increased",
            },
            {
                "source": "motor_disinhibition",
                "target": "self_injury_risk",
                "relation": "reduced inhibitory control increases the chance of harmful repetitive output",
                "smd_change": "increased",
            },
            {
                "source": "syndromic_mutation_load",
                "target": "self_injury_risk",
                "relation": "reflects the observed overlap of stereotypy syndromes with self-injurious behavior",
                "smd_change": "increased",
            },
            {
                "source": "repetitive_motor_stereotypies",
                "target": "functional_impairment_risk",
                "relation": "raises functional burden through recurrent nonfunctional movements",
                "smd_change": "increased",
            },
            {
                "source": "stereotypy_persistence",
                "target": "functional_impairment_risk",
                "relation": "raises burden by prolonging repetitive movement episodes",
                "smd_change": "increased",
            },
            {
                "source": "motor_disinhibition",
                "target": "functional_impairment_risk",
                "relation": "increases contextual inappropriateness and impairment",
                "smd_change": "increased",
            },
            {
                "source": "self_injury_risk",
                "target": "functional_impairment_risk",
                "relation": "adds harm burden and care needs when stereotypies become injurious",
                "smd_change": "increased",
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
            "orbitofrontal cortex",
            "anterior cingulate cortex",
            "basal ganglia",
            "thalamus",
            "cerebellum",
            "frontal cortex",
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
        centroid = getattr(main, "centroid", None)
        centroid_xyz = tuple(float(v) for v in centroid) if centroid is not None else None
        volume = getattr(main, "volume", None)
        volume_mm3 = float(volume) if volume is not None else None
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

    def _coerce_connectivity_scalar(self, value: Any) -> Optional[float]:
        """
        Coerce a connectivity lookup result to a single numeric value.

        Most siibra connectivity matrices are numeric DataFrames. However, duplicate
        row or column labels can make pandas ``.loc`` return a Series or DataFrame
        instead of a scalar. In those cases we collapse the selection by taking the
        mean of all numeric entries.
        """
        if value is None:
            return None
        if isinstance(value, pd.DataFrame):
            flat = pd.to_numeric(pd.Series(value.to_numpy().ravel()), errors="coerce").dropna()
            return float(flat.mean()) if not flat.empty else None
        if isinstance(value, pd.Series):
            flat = pd.to_numeric(value, errors="coerce").dropna()
            return float(flat.mean()) if not flat.empty else None
        try:
            return float(value)
        except Exception:
            return None

    def _normalize_connectivity_matrix(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize a connectivity matrix for safer downstream lookup.

        - convert row/column labels to stable string names,
        - collapse duplicate labels by averaging,
        - keep only numeric values where possible.
        """
        if not isinstance(matrix, pd.DataFrame) or matrix.empty:
            return pd.DataFrame()

        out = matrix.copy()
        out.index = [self._name_of(x) for x in out.index]
        out.columns = [self._name_of(x) for x in out.columns]

        try:
            out = out.apply(pd.to_numeric, errors="coerce")
        except Exception:
            pass

        if out.index.has_duplicates:
            out = out.groupby(level=0).mean(numeric_only=True)
        if out.columns.has_duplicates:
            out = out.T.groupby(level=0).mean(numeric_only=True).T

        return out

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next((f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort), feats[0])

        try:
            data = getattr(compound, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = self._normalize_connectivity_matrix(data)
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            self._connectivity_matrix = self._normalize_connectivity_matrix(compound[0].data.copy())
        except Exception:
            self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == region.name]
        if exact:
            return exact[0]
        rn = region.name.lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        return fuzzy[0] if fuzzy else None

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
            raw = matrix.loc[label] if axis == "index" else matrix[label]
            if isinstance(raw, pd.DataFrame):
                series = raw.mean(axis=0) if axis == "index" else raw.mean(axis=1)
            else:
                series = raw

            series = pd.to_numeric(series, errors="coerce").dropna().sort_values(ascending=False)
            df = series.reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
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
            return pd.DataFrame()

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
                try:
                    raw_value = matrix.loc[row_label, col_label]
                except Exception:
                    continue
                value = self._coerce_connectivity_scalar(raw_value)
                if value is None:
                    continue
                rows.append(
                    {
                        "source_key": src,
                        "source_region": self.region_objects[src].name,
                        "target_key": dst,
                        "target_region": self.region_objects[dst].name,
                        "value": value,
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_STEREOTYPIC_MOVEMENT_DISORDER_GENE_PANEL,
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
                warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region",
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
        genetic_neurodevelopmental_liability: float = 0.60,
        syndromic_mutation_load: float = 0.30,
        developmental_excitotoxic_injury_load: float = 0.30,
        structural_circuit_anomaly_load: float = 0.50,
        regulation_support: float = 0.35,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator for the scaffold.

        Inputs are clipped to 0..1. Protective variables subtract from
        dysregulation. The calculation is acyclic:
            inputs -> latent biology -> regional burden -> symptoms -> phenotypes
        """
        inputs = {
            "genetic_neurodevelopmental_liability": self._clip01(genetic_neurodevelopmental_liability),
            "syndromic_mutation_load": self._clip01(syndromic_mutation_load),
            "developmental_excitotoxic_injury_load": self._clip01(developmental_excitotoxic_injury_load),
            "structural_circuit_anomaly_load": self._clip01(structural_circuit_anomaly_load),
            "regulation_support": self._clip01(regulation_support),
        }

        latents = {
            "dopaminergic_motor_drive_bias": self._clip01(
                0.30 * inputs["genetic_neurodevelopmental_liability"]
                + 0.28 * inputs["syndromic_mutation_load"]
                + 0.18 * inputs["structural_circuit_anomaly_load"]
                + 0.10 * inputs["developmental_excitotoxic_injury_load"]
                - 0.12 * inputs["regulation_support"]
            ),
            "serotonergic_gaba_inhibitory_loss": self._clip01(
                0.26 * inputs["genetic_neurodevelopmental_liability"]
                + 0.30 * inputs["syndromic_mutation_load"]
                + 0.22 * inputs["developmental_excitotoxic_injury_load"]
                + 0.14 * inputs["structural_circuit_anomaly_load"]
                - 0.18 * inputs["regulation_support"]
            ),
            "glutamatergic_excitatory_pressure": self._clip01(
                0.40 * inputs["developmental_excitotoxic_injury_load"]
                + 0.24 * inputs["structural_circuit_anomaly_load"]
                + 0.12 * inputs["syndromic_mutation_load"]
                - 0.10 * inputs["regulation_support"]
            ),
        }

        latents["neuronal_hyperexcitability"] = self._clip01(
            0.34 * latents["serotonergic_gaba_inhibitory_loss"]
            + 0.32 * latents["glutamatergic_excitatory_pressure"]
            + 0.18 * latents["dopaminergic_motor_drive_bias"]
            + 0.10 * inputs["developmental_excitotoxic_injury_load"]
            - 0.12 * inputs["regulation_support"]
        )
        latents["frontostriatal_disinhibition"] = self._clip01(
            0.30 * inputs["structural_circuit_anomaly_load"]
            + 0.22 * latents["serotonergic_gaba_inhibitory_loss"]
            + 0.18 * inputs["genetic_neurodevelopmental_liability"]
            + 0.12 * latents["dopaminergic_motor_drive_bias"]
            + 0.08 * inputs["syndromic_mutation_load"]
            - 0.24 * inputs["regulation_support"]
        )
        latents["cbgtc_loop_dysregulation"] = self._clip01(
            0.34 * latents["frontostriatal_disinhibition"]
            + 0.26 * latents["dopaminergic_motor_drive_bias"]
            + 0.18 * inputs["structural_circuit_anomaly_load"]
            + 0.10 * latents["glutamatergic_excitatory_pressure"]
            - 0.12 * inputs["regulation_support"]
        )
        latents["cerebellar_modulation_failure"] = self._clip01(
            0.34 * inputs["structural_circuit_anomaly_load"]
            + 0.28 * inputs["developmental_excitotoxic_injury_load"]
            + 0.18 * inputs["syndromic_mutation_load"]
            + 0.10 * latents["glutamatergic_excitatory_pressure"]
            - 0.10 * inputs["regulation_support"]
        )
        latents["repetitive_motor_pattern_release"] = self._clip01(
            0.28 * latents["neuronal_hyperexcitability"]
            + 0.28 * latents["cbgtc_loop_dysregulation"]
            + 0.18 * latents["cerebellar_modulation_failure"]
            + 0.16 * latents["frontostriatal_disinhibition"]
            - 0.14 * inputs["regulation_support"]
        )

        regional_state = {
            "ofc": self._clip01(
                0.46 * latents["frontostriatal_disinhibition"]
                + 0.20 * latents["cbgtc_loop_dysregulation"]
                + 0.12 * inputs["structural_circuit_anomaly_load"]
                - 0.22 * inputs["regulation_support"]
            ),
            "acc": self._clip01(
                0.42 * latents["frontostriatal_disinhibition"]
                + 0.22 * latents["neuronal_hyperexcitability"]
                + 0.16 * latents["cbgtc_loop_dysregulation"]
                - 0.18 * inputs["regulation_support"]
            ),
            "basal_ganglia_proxy": self._clip01(
                0.54 * latents["cbgtc_loop_dysregulation"]
                + 0.22 * latents["dopaminergic_motor_drive_bias"]
                + 0.12 * inputs["structural_circuit_anomaly_load"]
            ),
            "thalamus_proxy": self._clip01(
                0.48 * latents["cbgtc_loop_dysregulation"]
                + 0.20 * latents["neuronal_hyperexcitability"]
                + 0.14 * inputs["structural_circuit_anomaly_load"]
            ),
            "cerebellum_proxy": self._clip01(
                0.56 * latents["cerebellar_modulation_failure"]
                + 0.18 * inputs["structural_circuit_anomaly_load"]
                + 0.10 * inputs["developmental_excitotoxic_injury_load"]
            ),
        }

        symptoms = {
            "repetitive_motor_stereotypies": self._clip01(
                0.30 * latents["repetitive_motor_pattern_release"]
                + 0.26 * regional_state["basal_ganglia_proxy"]
                + 0.14 * regional_state["thalamus_proxy"]
                + 0.10 * regional_state["cerebellum_proxy"]
                + 0.10 * latents["neuronal_hyperexcitability"]
                + 0.06 * inputs["structural_circuit_anomaly_load"]
            ),
            "stereotypy_persistence": self._clip01(
                0.28 * latents["repetitive_motor_pattern_release"]
                + 0.22 * regional_state["cerebellum_proxy"]
                + 0.18 * latents["cbgtc_loop_dysregulation"]
                + 0.12 * regional_state["acc"]
                + 0.10 * regional_state["basal_ganglia_proxy"]
                + 0.06 * inputs["developmental_excitotoxic_injury_load"]
            ),
        }

        symptoms["motor_disinhibition"] = self._clip01(
            0.30 * latents["frontostriatal_disinhibition"]
            + 0.22 * latents["cbgtc_loop_dysregulation"]
            + 0.16 * regional_state["ofc"]
            + 0.12 * regional_state["acc"]
            + 0.10 * latents["dopaminergic_motor_drive_bias"]
            - 0.10 * inputs["regulation_support"]
        )
        symptoms["self_injury_risk"] = self._clip01(
            0.26 * symptoms["repetitive_motor_stereotypies"]
            + 0.22 * symptoms["motor_disinhibition"]
            + 0.18 * latents["neuronal_hyperexcitability"]
            + 0.12 * inputs["syndromic_mutation_load"]
            + 0.10 * symptoms["stereotypy_persistence"]
            - 0.08 * inputs["regulation_support"]
        )
        symptoms["functional_impairment_risk"] = self._clip01(
            0.30 * symptoms["repetitive_motor_stereotypies"]
            + 0.24 * symptoms["stereotypy_persistence"]
            + 0.18 * symptoms["motor_disinhibition"]
            + 0.16 * symptoms["self_injury_risk"]
            + 0.06 * inputs["structural_circuit_anomaly_load"]
        )

        phenotypes = {
            "core_stereotypic_movement_profile": self._clip01(
                (
                    symptoms["repetitive_motor_stereotypies"]
                    + symptoms["stereotypy_persistence"]
                    + symptoms["motor_disinhibition"]
                    + latents["repetitive_motor_pattern_release"]
                ) / 4.0
            ),
            "excitatory_inhibitory_imbalance_profile": self._clip01(
                (
                    latents["serotonergic_gaba_inhibitory_loss"]
                    + latents["glutamatergic_excitatory_pressure"]
                    + latents["neuronal_hyperexcitability"]
                    + latents["repetitive_motor_pattern_release"]
                ) / 4.0
            ),
            "cbgtc_dysregulation_profile": self._clip01(
                (
                    latents["frontostriatal_disinhibition"]
                    + latents["cbgtc_loop_dysregulation"]
                    + regional_state["basal_ganglia_proxy"]
                    + regional_state["thalamus_proxy"]
                ) / 4.0
            ),
            "syndromic_neurodevelopmental_profile": self._clip01(
                (
                    inputs["genetic_neurodevelopmental_liability"]
                    + inputs["syndromic_mutation_load"]
                    + latents["cerebellar_modulation_failure"]
                    + inputs["structural_circuit_anomaly_load"]
                ) / 4.0
            ),
            "self_injurious_stereotypy_profile": self._clip01(
                (
                    symptoms["self_injury_risk"]
                    + symptoms["repetitive_motor_stereotypies"]
                    + symptoms["motor_disinhibition"]
                    + latents["neuronal_hyperexcitability"]
                ) / 4.0
            ),
        }

        return {
            "inputs": pd.Series(inputs, name="inputs"),
            "latents": pd.Series(latents, name="latents"),
            "regional_state": pd.Series(regional_state, name="regional_state"),
            "symptoms": pd.Series(symptoms, name="symptoms"),
            "phenotypes": pd.Series(phenotypes, name="phenotypes"),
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
            "this script to build the atlas-grounded Stereotypic Movement Disorder scaffold."
        )
        raise SystemExit(0)

    model = StereotypicMovementDisorderModel()
    built = model.build(connectivity_rows=10)

    print("\n=== NODES ===")
    print(built["nodes"][["key", "node_type", "label", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== EDGES ===")
    print(built["edges"][["source", "target", "relation", "smd_change"]].to_string(index=False))

    print("\n=== REGION RESOLUTION ===")
    if model.region_objects:
        for key, region in model.region_objects.items():
            print(f"{key}: {region.name}")
    else:
        print("No regions resolved in this environment.")

    for node_key in ["ofc", "acc", "basal_ganglia_proxy", "thalamus_proxy", "cerebellum_proxy"]:
        receptor_df = built["receptors"].get(node_key, pd.DataFrame())
        gene_df = built["genes"].get(node_key, pd.DataFrame())
        conn_df = built["connectivity_profiles"].get(node_key, pd.DataFrame())

        print(f"\n=== {node_key.upper()} RECEPTOR PREVIEW ===")
        print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor data returned.")

        print(f"\n=== {node_key.upper()} GENE PREVIEW ===")
        print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene data returned.")

        print(f"\n=== {node_key.upper()} CONNECTIVITY PREVIEW ===")
        print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile returned.")

    circuit_df = built["circuit_connectivity"]
    print("\n=== CIRCUIT CONNECTIVITY ===")
    print(circuit_df.head(20).to_string(index=False) if not circuit_df.empty else "No circuit connectivity matrix returned.")

    sim = model.simulate(
        genetic_neurodevelopmental_liability=0.65,
        syndromic_mutation_load=0.35,
        developmental_excitotoxic_injury_load=0.30,
        structural_circuit_anomaly_load=0.55,
        regulation_support=0.40,
    )

    print("\n=== SIMULATION INPUTS ===")
    print(sim["inputs"].to_string())

    print("\n=== SIMULATION LATENTS ===")
    print(sim["latents"].sort_values(ascending=False).to_string())

    print("\n=== SIMULATION REGIONAL STATE ===")
    print(sim["regional_state"].sort_values(ascending=False).to_string())

    print("\n=== SIMULATION SYMPTOMS ===")
    print(sim["symptoms"].sort_values(ascending=False).to_string())

    print("\n=== SIMULATION PHENOTYPES ===")
    print(sim["phenotypes"].sort_values(ascending=False).to_string())

    # Example coordinate assignment:
    # print(model.assign_mni_point((-12, 8, 2)).head())
