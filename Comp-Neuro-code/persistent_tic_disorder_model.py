# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Persistent (Chronic) Motor or Vocal Tic Disorder.

This script turns a chapter-level biological summary into a transparent mechanistic
research scaffold. It is intended for hypothesis generation, teaching, and iterative
refinement against atlas-backed evidence. It is not a diagnostic or treatment tool.

Important chapter-derived modeling note:
The source chapter explicitly states that direct experimental or clinical evidence on
this disorder's specific neurobiology is limited, and instead develops a *comparative*
framework using analogies to recurrent, paroxysmal, and hyperexcitable neurological
conditions. The scaffold therefore encodes conservative hypotheses rather than claims
of validated disease circuitry.

Main mechanistic themes extracted from the chapter:
- excitation / inhibition imbalance and localized motor-circuit disinhibition,
- neuronal hyperexcitability and transient failure of inhibitory control,
- dysregulated sensorimotor looping from urge-like sensory input to motor output,
- multifactorial genetic vulnerability affecting synaptic development and transmitter
  homeostasis,
- altered connectivity across sensorimotor, limbic, and cognitive-control networks,
- insula-linked urge processing and voluntary motor inhibition burden.

Compatibility goals:
- tolerate missing siibra installation,
- tolerate unresolved Julich regions or conservative proxies,
- tolerate empty receptor, gene-expression, or connectivity returns,
- tolerate connectivity matrices where duplicated labels make pandas return
  Series or DataFrame objects rather than scalars.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:  # pragma: no cover - optional dependency in authoring environments
    import siibra  # type: ignore
except Exception:  # pragma: no cover
    siibra = None


DEFAULT_GENE_PANEL = [
    "SLITRK1",   # developmental / synaptic guidance candidate often discussed in tic-spectrum work
    "CNTNAP2",   # neuronal connectivity and developmental vulnerability
    "SNAP25",    # synaptic vesicle release / neurotransmission
    "BDNF",      # neuroplasticity
    "DRD2",      # dopamine signaling relevant to salience and motor gating
    "SLC6A3",    # dopamine transporter
    "COMT",      # catecholamine metabolism
    "GAD1",      # GABA synthesis
    "GABRA2",    # inhibitory signaling
    "GRIN2A",    # glutamatergic signaling / excitability
    "SLC1A1",    # glutamate transport and synaptic homeostasis
    "CACNA1C",   # ion channel / excitability vulnerability
]


class PersistentTicDisorderModel:
    """
    Mechanistic siibra scaffold for Persistent (Chronic) Motor or Vocal Tic Disorder.

    Main chapter-derived logic:
    1) developmental and genetic liabilities create vulnerability in CSTC-like motor-control circuits,
    2) excitation/inhibition imbalance and hyperexcitability destabilize motor gating,
    3) urge-linked sensory/interoceptive signals become abnormally coupled to motor plans,
    4) altered large-scale connectivity weakens voluntary suppression and amplifies tics,
    5) symptoms emerge through a one-pass cascade:
       inputs -> latent biology -> regional dysfunction burden -> symptoms -> phenotypes.

    Regional-state values represent *dysregulation burden* rather than raw neural firing.
    Higher values indicate greater dysfunction relevant to tic expression.

    This is a research scaffold, not a validated disease model.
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
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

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
            except Exception as exc:
                warnings.warn(
                    f"siibra is installed but atlas initialization failed: {exc}. "
                    "Atlas-backed methods will return empty results."
                )
        else:
            warnings.warn(
                "siibra is not installed in this environment. "
                "Atlas-backed methods will return empty results, but simulate() still works."
            )

        # The chapter directly names the insula and broad circuit classes such as
        # basal ganglia, cortical motor areas, and voluntary inhibition systems.
        # Conservative proxies are used whenever the chapter is systems-level or
        # Julich label availability may differ across environments.
        self.region_candidates: Dict[str, List[str]] = {
            "motor_cortex_proxy": [
                "Area 4a left",
                "Area 4p left",
                "precentral gyrus left",
                "motor cortex left",
                "primary motor cortex left",
            ],
            "supplementary_motor_area_proxy": [
                "Area 6mp (SMA, mesial SFG) left",
                "Area 6ma (preSMA, mesial SFG) left",
                "supplementary motor area left",
                "preSMA left",
                "SMA left",
            ],
            "insula": [
                "Area Id2 (Insula) left",
                "Area Id3 (Insula) left",
                "Area Id4 (Insula) left",
                "insula left",
                "insula",
            ],
            "cingulate_control_proxy": [
                "Area 33 (ACC) left",
                "Area p32 (pACC) left",
                "Area s32 (sACC) left",
                "Area 24 left",
                "cingulate cortex left",
            ],
            "pfc_inhibitory_control_proxy": [
                "Area 44 (IFG) left",
                "Area 45 (IFG) left",
                "Area 9/46d left",
                "Area 9/46v left",
                "inferior frontal gyrus left",
                "prefrontal cortex left",
            ],
            "basal_ganglia_proxy": [
                "putamen left",
                "caudate nucleus left",
                "striatum left",
                "basal ganglia left",
                "basal ganglia",
            ],
            "thalamus_proxy": [
                "thalamus left",
                "thalamus",
                "ventrolateral thalamus left",
                "motor thalamus left",
            ],
        }

        self.region_node_descriptions: Dict[str, str] = {
            "motor_cortex_proxy": (
                "Primary motor-cortex proxy for the final cortical motor output stage of tic expression."
            ),
            "supplementary_motor_area_proxy": (
                "Supplementary / pre-supplementary motor proxy for motor planning, sequencing, and urge-to-action transition."
            ),
            "insula": (
                "Insular anchor for interoception and urge perception; used as the chapter's explicit candidate correlate of premonitory urge."
            ),
            "cingulate_control_proxy": (
                "Cingulate proxy for performance monitoring, motivational-affective integration, and conflict around suppression."
            ),
            "pfc_inhibitory_control_proxy": (
                "Prefrontal inhibitory-control proxy for voluntary suppression and top-down motor inhibition."
            ),
            "basal_ganglia_proxy": (
                "Basal-ganglia proxy for disinhibited motor gating within CSTC-like circuitry."
            ),
            "thalamus_proxy": (
                "Thalamic proxy for CSTC relay dynamics between subcortical motor gating and cortex."
            ),
        }
        self.proxy_region_keys = {
            "motor_cortex_proxy",
            "supplementary_motor_area_proxy",
            "cingulate_control_proxy",
            "pfc_inhibitory_control_proxy",
            "basal_ganglia_proxy",
            "thalamus_proxy",
        }

        self.input_nodes: Dict[str, str] = {
            "familial_genetic_liability": (
                "Familial and polygenic liability contributing to tic-spectrum vulnerability."
            ),
            "developmental_circuit_vulnerability": (
                "Synaptic pruning, neuronal migration, or developmental wiring burden affecting motor-control circuits."
            ),
            "neuronal_hyperexcitability_load": (
                "General burden of hyperexcitable neural dynamics analogous to seizure-like disinhibition."
            ),
            "sensory_trigger_load": (
                "External or internal sensory triggers that can precipitate disinhibited motor output."
            ),
            "premonitory_urge_load": (
                "Interoceptive urge pressure that precedes or drives tic expression."
            ),
            "environmental_modifier_load": (
                "Environmental factors interacting with biological vulnerability to shape phenotype severity."
            ),
            "affective_attention_load": (
                "Emotional and attentional modulation that amplifies tic expression or distress."
            ),
            "inflammatory_sensitization": (
                "Optional systems-level inflammatory burden, included conservatively as a hypothesis from the chapter's comparative framing."
            ),
            "cognitive_control_support": (
                "Protective voluntary inhibitory capacity that can reduce tic expression."
            ),
            "behavioral_support": (
                "Protective behavioral structure, psychoeducation, and supportive context that reduce tic burden."
            ),
            "network_stabilization_support": (
                "Protective stabilization of vulnerable networks, reducing hyperexcitability and dysregulation."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "cstc_circuit_vulnerability": (
                "Underlying cortico-striato-thalamo-cortical circuit susceptibility."
            ),
            "excitation_inhibition_imbalance": (
                "Relative failure of inhibitory control versus excitatory motor drive."
            ),
            "sensorimotor_loop_dysregulation": (
                "Abnormal coupling from sensory inputs to motor output within a disinhibited loop."
            ),
            "motor_circuit_disinhibition": (
                "Localized failure of inhibitory motor gating producing brief, involuntary actions."
            ),
            "premonitory_urge_coupling": (
                "Aberrant coupling between urge perception and motor planning/execution."
            ),
            "altered_network_connectivity": (
                "Dysregulated communication among sensorimotor, limbic, and cognitive-control networks."
            ),
            "impaired_voluntary_inhibition": (
                "Reduced ability to suppress or gate tics through effortful control."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "motor_tic_expression": "Sudden, brief motor tic expression.",
            "vocal_tic_expression": "Sudden, brief vocal tic expression.",
            "premonitory_urge_distress": "Distressing awareness of urge pressure preceding tics.",
            "suppression_burden": "Burden associated with effortful but incomplete tic suppression.",
            "functional_distress_and_impairment": "Distress or impairment related to chronic tic expression.",
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "familial_genetic_liability",
                "target": "cstc_circuit_vulnerability",
                "relation": "familial clustering suggests heritable circuit vulnerability",
                "ptd_change": "increased",
            },
            {
                "source": "developmental_circuit_vulnerability",
                "target": "cstc_circuit_vulnerability",
                "relation": "developmental synaptic or migrational burden weakens motor-control circuitry",
                "ptd_change": "increased",
            },
            {
                "source": "neuronal_hyperexcitability_load",
                "target": "excitation_inhibition_imbalance",
                "relation": "hyperexcitable dynamics shift networks toward disinhibition",
                "ptd_change": "increased",
            },
            {
                "source": "inflammatory_sensitization",
                "target": "excitation_inhibition_imbalance",
                "relation": "systemic inflammatory burden is included as a cautious sensitizing hypothesis",
                "ptd_change": "increased",
            },
            {
                "source": "sensory_trigger_load",
                "target": "sensorimotor_loop_dysregulation",
                "relation": "sensory inputs can trigger abnormal disinhibited motor output",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_load",
                "target": "premonitory_urge_coupling",
                "relation": "urge pressure increases the likelihood of urge-to-tic transition",
                "ptd_change": "increased",
            },
            {
                "source": "cstc_circuit_vulnerability",
                "target": "motor_circuit_disinhibition",
                "relation": "vulnerable CSTC circuitry weakens motor gating",
                "ptd_change": "increased",
            },
            {
                "source": "excitation_inhibition_imbalance",
                "target": "motor_circuit_disinhibition",
                "relation": "failure of inhibition promotes brief involuntary motor events",
                "ptd_change": "increased",
            },
            {
                "source": "sensorimotor_loop_dysregulation",
                "target": "motor_circuit_disinhibition",
                "relation": "dysregulated sensorimotor loops amplify abnormal output",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_coupling",
                "target": "sensorimotor_loop_dysregulation",
                "relation": "urge signals become abnormally coupled to motor plans",
                "ptd_change": "increased",
            },
            {
                "source": "environmental_modifier_load",
                "target": "altered_network_connectivity",
                "relation": "environment interacts with vulnerability to influence network communication",
                "ptd_change": "increased",
            },
            {
                "source": "affective_attention_load",
                "target": "altered_network_connectivity",
                "relation": "attentional and emotional factors modulate tic-related network dynamics",
                "ptd_change": "increased",
            },
            {
                "source": "motor_circuit_disinhibition",
                "target": "altered_network_connectivity",
                "relation": "recurrent disinhibited output destabilizes broader network coordination",
                "ptd_change": "increased",
            },
            {
                "source": "altered_network_connectivity",
                "target": "impaired_voluntary_inhibition",
                "relation": "dysregulated communication weakens effortful tic suppression",
                "ptd_change": "increased",
            },
            {
                "source": "cognitive_control_support",
                "target": "impaired_voluntary_inhibition",
                "relation": "better control capacity improves suppression",
                "ptd_change": "decreased",
            },
            {
                "source": "behavioral_support",
                "target": "impaired_voluntary_inhibition",
                "relation": "supportive regulation reduces inhibitory burden",
                "ptd_change": "decreased",
            },
            {
                "source": "network_stabilization_support",
                "target": "excitation_inhibition_imbalance",
                "relation": "network stabilization dampens hyperexcitable dynamics",
                "ptd_change": "decreased",
            },
            {
                "source": "motor_circuit_disinhibition",
                "target": "basal_ganglia_proxy",
                "relation": "disinhibition burdens subcortical motor gating nodes",
                "ptd_change": "increased",
            },
            {
                "source": "cstc_circuit_vulnerability",
                "target": "thalamus_proxy",
                "relation": "CSTC vulnerability involves relay-stage burden",
                "ptd_change": "increased",
            },
            {
                "source": "motor_circuit_disinhibition",
                "target": "motor_cortex_proxy",
                "relation": "disinhibited output propagates into cortical execution systems",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_coupling",
                "target": "insula",
                "relation": "premonitory urge burden is represented in insular interoceptive circuitry",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_coupling",
                "target": "supplementary_motor_area_proxy",
                "relation": "urge states recruit motor planning systems",
                "ptd_change": "increased",
            },
            {
                "source": "altered_network_connectivity",
                "target": "cingulate_control_proxy",
                "relation": "monitoring and conflict systems reflect network dysregulation",
                "ptd_change": "increased",
            },
            {
                "source": "impaired_voluntary_inhibition",
                "target": "pfc_inhibitory_control_proxy",
                "relation": "reduced top-down inhibition burdens control circuitry",
                "ptd_change": "increased",
            },
            {
                "source": "motor_circuit_disinhibition",
                "target": "motor_tic_expression",
                "relation": "disinhibited motor gating produces motor tics",
                "ptd_change": "increased",
            },
            {
                "source": "motor_circuit_disinhibition",
                "target": "vocal_tic_expression",
                "relation": "the same disinhibitory process can produce vocal tics",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_coupling",
                "target": "premonitory_urge_distress",
                "relation": "strong urge coupling increases urge-related distress",
                "ptd_change": "increased",
            },
            {
                "source": "impaired_voluntary_inhibition",
                "target": "suppression_burden",
                "relation": "weaker voluntary control makes suppression more effortful and incomplete",
                "ptd_change": "increased",
            },
            {
                "source": "motor_tic_expression",
                "target": "functional_distress_and_impairment",
                "relation": "chronic motor tic expression can impair function",
                "ptd_change": "increased",
            },
            {
                "source": "vocal_tic_expression",
                "target": "functional_distress_and_impairment",
                "relation": "chronic vocal tic expression can impair function",
                "ptd_change": "increased",
            },
            {
                "source": "premonitory_urge_distress",
                "target": "functional_distress_and_impairment",
                "relation": "urge-related distress contributes to overall burden",
                "ptd_change": "increased",
            },
            {
                "source": "suppression_burden",
                "target": "functional_distress_and_impairment",
                "relation": "effortful suppression contributes to chronic impairment",
                "ptd_change": "increased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}
        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    def _modality_candidates(self, kind: str) -> List[Any]:
        if not self.siibra_available:
            return []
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
        if not self.siibra_available or concept is None:
            return []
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

        out = []
        for region in matches:
            parc_name = getattr(getattr(region, "parcellation", None), "name", "")
            if "julich" in str(parc_name).lower():
                out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._name_of(region).lower()
        left_bonus = 0 if "left" in name else 1
        right_bonus = 0 if "right" in name else 1
        generic_penalty = 1 if name in {
            "insula",
            "thalamus",
            "precentral gyrus",
            "basal ganglia",
            "striatum",
            "prefrontal cortex",
        } else 0
        cyto_bonus = 0 if "area " in name or "(" in name else 1
        return (left_bonus, right_bonus, generic_penalty, cyto_bonus)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if not self.siibra_available or self.atlas is None or self.parcellation is None:
            return None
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
        if region is None or self.space is None:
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
        volume_mm3 = float(getattr(main, "volume", float("nan")))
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
        try:
            df = feats[0].data.copy()
        except Exception:
            return pd.DataFrame()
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
            self._connectivity_matrix = compound[0].data.copy()
        except Exception:
            self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == getattr(region, "name", None)]
        if exact:
            return exact[0]
        rn = getattr(region, "name", "").lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        return fuzzy[0] if fuzzy else None

    @staticmethod
    def _connectivity_series(selection: Any, axis: str) -> pd.Series:
        """
        Normalize a connectivity slice to a 1D numeric series.

        Some siibra connectivity matrices expose duplicate labels or multi-level axes,
        so selecting a single label can return a DataFrame instead of a Series.
        When that happens, average across the duplicated axis to obtain one profile.
        """
        if isinstance(selection, pd.Series):
            return pd.to_numeric(selection, errors="coerce").dropna()
        if isinstance(selection, pd.DataFrame):
            numeric = selection.apply(pd.to_numeric, errors="coerce")
            reduced = numeric.mean(axis=0 if axis == "index" else 1, skipna=True)
            return pd.to_numeric(reduced, errors="coerce").dropna()
        return pd.Series(dtype=float)

    @staticmethod
    def _connectivity_scalar(selection: Any) -> Optional[float]:
        """
        Normalize a connectivity cell lookup to one numeric scalar.

        Duplicate row/column labels can make a pandas lookup return a Series or
        DataFrame. We reduce those cases by averaging the numeric values.
        """
        if selection is None:
            return None
        if isinstance(selection, pd.DataFrame):
            flat = pd.Series(selection.to_numpy().ravel())
            numeric = pd.to_numeric(flat, errors="coerce").dropna()
            return float(numeric.mean()) if not numeric.empty else None
        if isinstance(selection, pd.Series):
            numeric = pd.to_numeric(selection, errors="coerce").dropna()
            return float(numeric.mean()) if not numeric.empty else None
        try:
            return float(selection)
        except Exception:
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
            series = self._connectivity_series(selection, axis=axis)
            if not series.empty:
                df = series.sort_values(ascending=False).reset_index()
                df.columns = ["connected_region", "value"]
                df["connected_region"] = df["connected_region"].map(self._name_of)
                df = (
                    df.groupby("connected_region", as_index=False, dropna=False)["value"]
                    .mean()
                    .sort_values("value", ascending=False)
                )
                df = df[df["connected_region"] != getattr(region, "name", None)].head(max_rows)
                return df.reset_index(drop=True)
        except Exception:
            pass

        feats = self._safe_features_any(region, self._modality_candidates("connectivity"))
        if not feats:
            return pd.DataFrame()
        for feat in feats:
            try:
                data = getattr(feat, "data", None)
                if isinstance(data, pd.DataFrame):
                    out = data.copy().reset_index(drop=False)
                    out.columns = [str(c) for c in out.columns]
                    return out.head(max_rows)
            except Exception:
                continue
        return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return a pairwise connectivity table among resolved regional circuit nodes.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame(columns=["source", "target", "value"])

        labels: Dict[str, Any] = {}
        for key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
            if label is not None:
                labels[key] = label

        rows: List[Dict[str, Any]] = []
        keys = list(labels.keys())
        for i, source in enumerate(keys):
            for target in keys[i + 1 :]:
                s_label = labels[source]
                t_label = labels[target]
                value = None
                try:
                    value = matrix.loc[s_label, t_label]
                except Exception:
                    try:
                        value = matrix.loc[t_label, s_label]
                    except Exception:
                        try:
                            value = matrix[s_label][t_label]
                        except Exception:
                            value = None
                scalar = self._connectivity_scalar(value)
                if scalar is not None:
                    rows.append({"source": source, "target": target, "value": scalar})

        if not rows:
            return pd.DataFrame(columns=["source", "target", "value"])
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
        """
        Resolve atlas regions when possible and gather receptor / gene / connectivity summaries.
        """
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self._connectivity_matrix = None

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
            desc = self.region_node_descriptions.get(key, "Atlas-backed circuit node.")
            if region is None:
                if self.siibra_available:
                    warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy" if key in self.proxy_region_keys else "region",
                        "description": f"{desc} Unresolved in the current environment.",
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
                    "label": getattr(region, "name", key.replace("_", " ").title()),
                    "node_type": "region_proxy" if key in self.proxy_region_keys else "region",
                    "description": desc,
                    "atlas_region": getattr(region, "name", None),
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

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI152 point to Julich regions using a statistical map.
        """
        if not self.siibra_available:
            return pd.DataFrame()

        if self._pmap is None:
            try:
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )
            except Exception:
                return pd.DataFrame()

        try:
            point = siibra.Point(tuple(float(v) for v in xyz[:3]), space=self.assignment_space)
            with siibra.QUIET:
                assignments = self._pmap.assign(point)
        except Exception:
            return pd.DataFrame()

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str):
        """
        Return a region mask or map representation when available.
        """
        if not self.siibra_available:
            return None
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        try:
            if hasattr(region, "get_regional_mask"):
                mask = region.get_regional_mask(space=self.assignment_space, maptype="labelled")
                try:
                    return mask.fetch()
                except Exception:
                    return mask
        except Exception:
            pass

        try:
            if hasattr(region, "get_regional_map"):
                regional_map = region.get_regional_map(self.assignment_space, "statistical")
                try:
                    return regional_map.fetch()
                except Exception:
                    return regional_map
        except Exception:
            pass

        try:
            pmap = siibra.get_map(
                parcellation=self.parcellation_spec,
                space=self.assignment_space,
                maptype="statistical",
            )
            try:
                return pmap.fetch(region=region)
            except Exception:
                return pmap
        except Exception:
            return None

    def simulate(
        self,
        familial_genetic_liability: float = 0.35,
        developmental_circuit_vulnerability: float = 0.30,
        neuronal_hyperexcitability_load: float = 0.40,
        sensory_trigger_load: float = 0.35,
        premonitory_urge_load: float = 0.45,
        environmental_modifier_load: float = 0.25,
        affective_attention_load: float = 0.30,
        inflammatory_sensitization: float = 0.10,
        cognitive_control_support: float = 0.35,
        behavioral_support: float = 0.30,
        network_stabilization_support: float = 0.30,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator.

        Inputs are clipped to [0, 1]. Protective variables subtract from pathological
        latent states and downstream symptoms.
        """
        inputs = {
            "familial_genetic_liability": self._clip01(familial_genetic_liability),
            "developmental_circuit_vulnerability": self._clip01(developmental_circuit_vulnerability),
            "neuronal_hyperexcitability_load": self._clip01(neuronal_hyperexcitability_load),
            "sensory_trigger_load": self._clip01(sensory_trigger_load),
            "premonitory_urge_load": self._clip01(premonitory_urge_load),
            "environmental_modifier_load": self._clip01(environmental_modifier_load),
            "affective_attention_load": self._clip01(affective_attention_load),
            "inflammatory_sensitization": self._clip01(inflammatory_sensitization),
            "cognitive_control_support": self._clip01(cognitive_control_support),
            "behavioral_support": self._clip01(behavioral_support),
            "network_stabilization_support": self._clip01(network_stabilization_support),
        }

        support_mean = self._clip01(
            (
                inputs["cognitive_control_support"]
                + inputs["behavioral_support"]
                + inputs["network_stabilization_support"]
            )
            / 3.0
        )

        latents: Dict[str, float] = {}
        latents["cstc_circuit_vulnerability"] = self._clip01(
            0.40 * inputs["familial_genetic_liability"]
            + 0.35 * inputs["developmental_circuit_vulnerability"]
            + 0.15 * inputs["environmental_modifier_load"]
            + 0.10 * inputs["affective_attention_load"]
            - 0.10 * inputs["behavioral_support"]
        )
        latents["excitation_inhibition_imbalance"] = self._clip01(
            0.45 * inputs["neuronal_hyperexcitability_load"]
            + 0.20 * latents["cstc_circuit_vulnerability"]
            + 0.10 * inputs["inflammatory_sensitization"]
            + 0.10 * inputs["affective_attention_load"]
            - 0.25 * inputs["network_stabilization_support"]
        )
        # Keep the simulator acyclic: urge coupling is computed before network-connectivity terms.
        latents["premonitory_urge_coupling"] = self._clip01(
            0.50 * inputs["premonitory_urge_load"]
            + 0.20 * inputs["sensory_trigger_load"]
            + 0.15 * inputs["affective_attention_load"]
            + 0.10 * latents["cstc_circuit_vulnerability"]
            - 0.10 * inputs["behavioral_support"]
        )
        latents["sensorimotor_loop_dysregulation"] = self._clip01(
            0.35 * inputs["sensory_trigger_load"]
            + 0.30 * latents["premonitory_urge_coupling"]
            + 0.20 * latents["excitation_inhibition_imbalance"]
            + 0.10 * inputs["environmental_modifier_load"]
            - 0.10 * inputs["behavioral_support"]
        )
        latents["motor_circuit_disinhibition"] = self._clip01(
            0.35 * latents["excitation_inhibition_imbalance"]
            + 0.25 * latents["sensorimotor_loop_dysregulation"]
            + 0.20 * latents["cstc_circuit_vulnerability"]
            + 0.10 * latents["premonitory_urge_coupling"]
            - 0.15 * inputs["network_stabilization_support"]
        )
        latents["altered_network_connectivity"] = self._clip01(
            0.30 * latents["motor_circuit_disinhibition"]
            + 0.25 * latents["cstc_circuit_vulnerability"]
            + 0.20 * inputs["affective_attention_load"]
            + 0.15 * inputs["environmental_modifier_load"]
            + 0.10 * latents["premonitory_urge_coupling"]
            - 0.15 * inputs["behavioral_support"]
        )
        latents["impaired_voluntary_inhibition"] = self._clip01(
            0.35 * latents["altered_network_connectivity"]
            + 0.25 * latents["motor_circuit_disinhibition"]
            + 0.15 * inputs["affective_attention_load"]
            + 0.10 * latents["premonitory_urge_coupling"]
            - 0.25 * inputs["cognitive_control_support"]
            - 0.10 * inputs["behavioral_support"]
        )

        regional_state = {
            "basal_ganglia_proxy": self._clip01(
                0.45 * latents["motor_circuit_disinhibition"]
                + 0.25 * latents["cstc_circuit_vulnerability"]
                + 0.15 * latents["excitation_inhibition_imbalance"]
                - 0.15 * inputs["network_stabilization_support"]
            ),
            "thalamus_proxy": self._clip01(
                0.35 * latents["cstc_circuit_vulnerability"]
                + 0.25 * latents["altered_network_connectivity"]
                + 0.20 * latents["motor_circuit_disinhibition"]
                - 0.10 * inputs["network_stabilization_support"]
            ),
            "motor_cortex_proxy": self._clip01(
                0.40 * latents["motor_circuit_disinhibition"]
                + 0.25 * latents["sensorimotor_loop_dysregulation"]
                + 0.15 * latents["altered_network_connectivity"]
                + 0.10 * inputs["sensory_trigger_load"]
                - 0.10 * inputs["cognitive_control_support"]
            ),
            "supplementary_motor_area_proxy": self._clip01(
                0.35 * latents["premonitory_urge_coupling"]
                + 0.30 * latents["sensorimotor_loop_dysregulation"]
                + 0.20 * latents["impaired_voluntary_inhibition"]
                + 0.10 * inputs["premonitory_urge_load"]
                - 0.10 * inputs["cognitive_control_support"]
            ),
            "insula": self._clip01(
                0.45 * latents["premonitory_urge_coupling"]
                + 0.20 * inputs["premonitory_urge_load"]
                + 0.15 * inputs["affective_attention_load"]
                + 0.10 * latents["altered_network_connectivity"]
                - 0.10 * inputs["behavioral_support"]
            ),
            "cingulate_control_proxy": self._clip01(
                0.30 * latents["altered_network_connectivity"]
                + 0.25 * latents["impaired_voluntary_inhibition"]
                + 0.20 * inputs["affective_attention_load"]
                + 0.10 * latents["premonitory_urge_coupling"]
                - 0.10 * inputs["cognitive_control_support"]
            ),
            "pfc_inhibitory_control_proxy": self._clip01(
                0.40 * latents["impaired_voluntary_inhibition"]
                + 0.20 * latents["altered_network_connectivity"]
                + 0.15 * inputs["affective_attention_load"]
                + 0.10 * latents["motor_circuit_disinhibition"]
                - 0.15 * inputs["cognitive_control_support"]
            ),
        }

        symptoms: Dict[str, float] = {}
        symptoms["motor_tic_expression"] = self._clip01(
            0.35 * latents["motor_circuit_disinhibition"]
            + 0.20 * regional_state["motor_cortex_proxy"]
            + 0.15 * regional_state["supplementary_motor_area_proxy"]
            + 0.15 * regional_state["basal_ganglia_proxy"]
            + 0.10 * latents["sensorimotor_loop_dysregulation"]
            - 0.15 * support_mean
        )
        symptoms["vocal_tic_expression"] = self._clip01(
            0.30 * latents["motor_circuit_disinhibition"]
            + 0.20 * regional_state["supplementary_motor_area_proxy"]
            + 0.15 * regional_state["insula"]
            + 0.15 * regional_state["thalamus_proxy"]
            + 0.10 * latents["altered_network_connectivity"]
            - 0.15 * support_mean
        )
        symptoms["premonitory_urge_distress"] = self._clip01(
            0.40 * latents["premonitory_urge_coupling"]
            + 0.25 * regional_state["insula"]
            + 0.15 * inputs["affective_attention_load"]
            + 0.10 * symptoms["motor_tic_expression"]
            - 0.15 * inputs["behavioral_support"]
        )
        symptoms["suppression_burden"] = self._clip01(
            0.35 * latents["impaired_voluntary_inhibition"]
            + 0.20 * regional_state["pfc_inhibitory_control_proxy"]
            + 0.15 * regional_state["cingulate_control_proxy"]
            + 0.15 * symptoms["motor_tic_expression"]
            + 0.10 * symptoms["vocal_tic_expression"]
            - 0.15 * inputs["cognitive_control_support"]
        )
        symptoms["functional_distress_and_impairment"] = self._clip01(
            0.25 * symptoms["motor_tic_expression"]
            + 0.20 * symptoms["vocal_tic_expression"]
            + 0.20 * symptoms["premonitory_urge_distress"]
            + 0.20 * symptoms["suppression_burden"]
            + 0.10 * inputs["affective_attention_load"]
            - 0.15 * inputs["behavioral_support"]
        )

        phenotypes = {
            "motor_predominant_tic_profile": self._clip01(
                0.45 * symptoms["motor_tic_expression"]
                + 0.25 * regional_state["motor_cortex_proxy"]
                + 0.15 * regional_state["basal_ganglia_proxy"]
                + 0.15 * latents["motor_circuit_disinhibition"]
            ),
            "vocal_predominant_tic_profile": self._clip01(
                0.45 * symptoms["vocal_tic_expression"]
                + 0.20 * regional_state["supplementary_motor_area_proxy"]
                + 0.15 * regional_state["insula"]
                + 0.20 * latents["altered_network_connectivity"]
            ),
            "urge_coupled_tic_profile": self._clip01(
                0.35 * symptoms["premonitory_urge_distress"]
                + 0.25 * regional_state["insula"]
                + 0.20 * latents["premonitory_urge_coupling"]
                + 0.20 * symptoms["motor_tic_expression"]
            ),
            "inhibitory_control_failure_profile": self._clip01(
                0.30 * symptoms["suppression_burden"]
                + 0.25 * regional_state["pfc_inhibitory_control_proxy"]
                + 0.20 * regional_state["cingulate_control_proxy"]
                + 0.25 * latents["impaired_voluntary_inhibition"]
            ),
            "global_persistent_tic_profile": self._clip01(
                (
                    symptoms["motor_tic_expression"]
                    + symptoms["vocal_tic_expression"]
                    + symptoms["premonitory_urge_distress"]
                    + symptoms["suppression_burden"]
                    + symptoms["functional_distress_and_impairment"]
                )
                / 5.0
            ),
        }

        return {
            "inputs": pd.Series(inputs, name="value"),
            "latents": pd.Series(latents, name="value"),
            "regional_state": pd.Series(regional_state, name="value"),
            "symptoms": pd.Series(symptoms, name="value"),
            "phenotypes": pd.Series(phenotypes, name="value"),
        }


if __name__ == "__main__":
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)

    model = PersistentTicDisorderModel()
    scaffold = model.build()

    print("\n=== Nodes ===")
    print(scaffold["nodes"].head(30).to_string(index=False))

    print("\n=== Edges ===")
    print(scaffold["edges"].head(25).to_string(index=False))

    print("\n=== Resolved regions ===")
    resolved = sorted(scaffold["regions"].keys())
    print(resolved if resolved else "No regions resolved in this environment.")

    for key in ["insula", "supplementary_motor_area_proxy", "pfc_inhibitory_control_proxy"]:
        receptor_df = scaffold["receptors"].get(key, pd.DataFrame())
        gene_df = scaffold["genes"].get(key, pd.DataFrame())
        conn_df = scaffold["connectivity_profiles"].get(key, pd.DataFrame())

        print(f"\n=== {key}: receptor summary ===")
        print(receptor_df.head(10).to_string(index=False) if not receptor_df.empty else "No receptor fingerprint available.")

        print(f"\n=== {key}: gene summary ===")
        print(gene_df.head(10).to_string(index=False) if not gene_df.empty else "No gene-expression summary available.")

        print(f"\n=== {key}: connectivity profile ===")
        print(conn_df.head(10).to_string(index=False) if not conn_df.empty else "No connectivity profile available.")

    print("\n=== Pairwise circuit connectivity ===")
    pairwise = scaffold["circuit_connectivity"]
    print(pairwise.head(20).to_string(index=False) if not pairwise.empty else "No circuit connectivity available.")

    sim = model.simulate(
        familial_genetic_liability=0.45,
        developmental_circuit_vulnerability=0.40,
        neuronal_hyperexcitability_load=0.55,
        sensory_trigger_load=0.40,
        premonitory_urge_load=0.65,
        environmental_modifier_load=0.30,
        affective_attention_load=0.35,
        inflammatory_sensitization=0.15,
        cognitive_control_support=0.35,
        behavioral_support=0.30,
        network_stabilization_support=0.25,
    )

    print("\n=== Simulation: inputs ===")
    print(sim["inputs"].to_string())

    print("\n=== Simulation: latents ===")
    print(sim["latents"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: regional dysfunction burden ===")
    print(sim["regional_state"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: symptoms ===")
    print(sim["symptoms"].sort_values(ascending=False).to_string())

    print("\n=== Simulation: phenotypes ===")
    print(sim["phenotypes"].sort_values(ascending=False).to_string())

    # Optional coordinate examples for later exploration:
    # print(model.suggest_regions("insula").head(20))
    # print(model.assign_mni_point((36, -2, 8)).head(10))
    # mask_img = model.region_mask("insula")
