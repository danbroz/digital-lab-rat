# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Atlas-grounded siibra scaffold for Provisional Tic Disorder.

This script converts a chapter-level biological summary into a transparent,
mechanistic research scaffold. It is intended for hypothesis generation,
teaching, and iterative refinement against atlas-backed evidence. It is not a
clinical diagnostic or treatment tool.

Chapter-matched biological themes encoded here:
- Provisional Tic Disorder (PTD) is modeled as a neurodevelopmental condition
  emerging during vulnerable periods of brain maturation.
- The core circuit hypothesis centers on cortico-striato-thalamo-cortical
  (CSTC) dysregulation and failure of inhibitory gating.
- Dopamine is treated as the principal modulatory emphasis, while glutamate and
  GABA are modeled as co-determinants of circuit balance.
- The direct/indirect basal-ganglia pathway imbalance is kept as latent biology
  rather than forced into falsely precise parcels.
- Premonitory urge is modeled as a sensorimotor tension signal that is relieved
  by tic execution.
- Transient suppressibility is modeled as effortful top-down prefrontal control.
- The usually transient course of PTD is captured by neuroplastic compensation
  and maturational recovery terms.

Important modeling note:
The chapter is systems-level and does not localize every mechanism to a single
cytoarchitectonic parcel. Therefore, the script uses conservative atlas anchors
for prefrontal control, supplementary motor area, striatum, and thalamus, while
keeping chemistry, direct/indirect pathway balance, and white-matter integrity
as latent biological processes.

The scaffold is compatibility-first and degrades gracefully when:
- siibra is not installed,
- a requested Julich region cannot be resolved,
- receptor, gene-expression, or connectivity features are unavailable.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:  # pragma: no cover - optional dependency in authoring environments
    import siibra  # type: ignore
except Exception:  # pragma: no cover
    siibra = None


DEFAULT_GENE_PANEL = [
    "DRD1",      # direct-pathway dopamine signaling
    "DRD2",      # indirect-pathway dopamine signaling
    "SLC6A3",    # dopamine transporter
    "COMT",      # catecholamine metabolism
    "SLC6A4",    # serotonin transporter
    "HTR2A",     # serotonergic modulation of CSTC circuits
    "GRIN2A",    # glutamatergic signaling / excitatory balance
    "SLC1A2",    # glutamate transport
    "GAD1",      # GABA synthesis
    "GABRA2",    # inhibitory signaling
    "SNAP25",    # synaptic release machinery
    "NRXN1",     # synaptic organization / connectivity
    "CNTNAP2",   # neurodevelopmental connectivity risk
    "SLITRK1",   # tic-disorder candidate gene / synapse development
    "HDC",       # histaminergic risk gene sometimes linked to tic phenotypes
    "BDNF",      # plasticity / compensatory maturation
]


class ProvisionalTicDisorderModel:
    """
    Mechanistic siibra scaffold for Provisional Tic Disorder.

    Main chapter-derived logic:
    1) developmental and familial vulnerability can breach otherwise canalized
       motor-control development,
    2) CSTC inhibitory failure is amplified by dopamine bias and GABA/glutamate
       imbalance,
    3) direct-pathway facilitation plus indirect-pathway weakness lowers the
       threshold for tic release,
    4) premonitory urge reflects a build-up of sensorimotor tension within these
       dysregulated loops,
    5) transient suppressibility depends on effortful prefrontal control,
    6) neuroplastic compensation and maturation can shift the disorder toward a
       provisional rather than persistent course.

    Regional-state values represent disease-relevant dysfunction burden rather
    than raw firing rate. Higher values mean greater circuit dysregulation.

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

        # Conservative anchors only for structures named or strongly implied by the chapter.
        self.region_candidates: Dict[str, List[str]] = {
            "pfc_control": [
                "Area 46 left",
                "Area 9/46d left",
                "Area 9 left",
                "Area 8dl left",
                "middle frontal gyrus left",
                "dorsolateral prefrontal cortex left",
                "prefrontal cortex left",
            ],
            "sma": [
                "Area 6mp left",
                "Area 6m left",
                "supplementary motor area left",
                "medial premotor cortex left",
                "SMA left",
            ],
            "striatum_proxy": [
                "caudate nucleus left",
                "putamen left",
                "nucleus accumbens left",
                "striatum left",
                "basal ganglia left",
            ],
            "thalamus_proxy": [
                "thalamus left",
                "mediodorsal thalamus left",
                "anterior thalamic nucleus left",
                "thalamus",
            ],
        }

        self.region_node_descriptions: Dict[str, str] = {
            "pfc_control": (
                "Left prefrontal control anchor representing effortful top-down suppression "
                "of unwanted motor programs."
            ),
            "sma": (
                "Supplementary motor area anchor for internally generated action tendencies "
                "and sensorimotor release pressure."
            ),
            "striatum_proxy": (
                "Basal-ganglia / striatal proxy for direct-indirect pathway imbalance and "
                "motor gating failure within CSTC loops."
            ),
            "thalamus_proxy": (
                "Thalamic relay proxy for CSTC recirculation and lowered motor release thresholds."
            ),
        }
        self.proxy_region_keys = {"striatum_proxy", "thalamus_proxy"}

        self.input_nodes: Dict[str, str] = {
            "developmental_vulnerability": (
                "Neurodevelopmental vulnerability during periods of active brain maturation."
            ),
            "familial_genetic_load": (
                "Polygenic or familial liability affecting CSTC development and neurotransmitter regulation."
            ),
            "familial_anticipation_signal": (
                "Exploratory family-history signal capturing reports of earlier or more severe "
                "presentations across generations; included conservatively because the chapter "
                "describes this mechanism as unconfirmed."
            ),
            "environmental_trigger_load": (
                "Environmental or physiological perturbation load that can amplify latent tic vulnerability."
            ),
            "synaptic_connectivity_risk": (
                "Risk related to synaptic organization, neurotransmitter release, receptor function, "
                "and CSTC connectivity integrity."
            ),
            "delayed_frontal_maturation": (
                "Delayed maturation of frontal inhibitory systems that normally suppress unwanted actions."
            ),
            "neuroplastic_compensation": (
                "Compensatory plasticity and maturational recovery processes buffering symptom persistence."
            ),
            "suppression_capacity": (
                "Effortful top-down capacity for temporary tic suppression."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "developmental_canalization_breach": (
                "Failure of robust developmental canalization, allowing tic-prone circuitry to emerge."
            ),
            "synaptic_instability": (
                "Instability in synaptic organization and CSTC signal transmission."
            ),
            "dopaminergic_drive_bias": (
                "Dopamine-weighted bias toward motor release within basal-ganglia loops."
            ),
            "gaba_glutamate_imbalance": (
                "Disrupted balance between excitatory cortical input and inhibitory striatal output."
            ),
            "direct_pathway_bias": (
                "Excessive phasic facilitation of movement through the direct pathway."
            ),
            "indirect_pathway_weakness": (
                "Insufficient tonic inhibitory control through the indirect pathway."
            ),
            "white_matter_cstc_disconnection": (
                "Reduced integrity of white-matter tracts connecting cortical and subcortical nodes."
            ),
            "cstc_disinhibition": (
                "Net CSTC failure of inhibitory gating, lowering thresholds for tic release."
            ),
            "sensorimotor_urge_buildup": (
                "Build-up of premonitory sensorimotor tension preceding tic execution."
            ),
            "frontostriatal_control_failure": (
                "Failure of frontal top-down control over dysregulated subcortical motor programs."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "premonitory_urge": (
                "Subjective sensorimotor tension or urge building prior to tic execution."
            ),
            "tic_expression": (
                "Involuntary release of tic behaviors due to reduced motor gating."
            ),
            "compulsive_motor_intrusion": (
                "Compulsive-like intrusion of unwanted actions once motor threshold is crossed."
            ),
            "habit_disinhibition": (
                "Reduced inhibitory control over habitual or repetitive motor output."
            ),
            "transient_suppressibility": (
                "Temporary, effortful capacity to suppress tics via prefrontal control."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "familial_genetic_load",
                "target": "developmental_canalization_breach",
                "relation": "familial liability can overcome typical canalized development",
                "ptd_change": "increased",
            },
            {
                "source": "familial_anticipation_signal",
                "target": "developmental_canalization_breach",
                "relation": "exploratory anticipation-like family pattern may intensify developmental vulnerability",
                "ptd_change": "increased",
            },
            {
                "source": "developmental_vulnerability",
                "target": "developmental_canalization_breach",
                "relation": "vulnerable maturation periods can expose tic-prone trajectories",
                "ptd_change": "increased",
            },
            {
                "source": "developmental_canalization_breach",
                "target": "synaptic_instability",
                "relation": "breached developmental buffering can destabilize CSTC synaptic organization",
                "ptd_change": "increased",
            },
            {
                "source": "synaptic_connectivity_risk",
                "target": "synaptic_instability",
                "relation": "synaptic and connectivity risk increases circuit instability",
                "ptd_change": "increased",
            },
            {
                "source": "delayed_frontal_maturation",
                "target": "frontostriatal_control_failure",
                "relation": "immature frontal systems weaken top-down suppression",
                "ptd_change": "increased",
            },
            {
                "source": "synaptic_instability",
                "target": "gaba_glutamate_imbalance",
                "relation": "synaptic dysregulation perturbs excitatory-inhibitory balance",
                "ptd_change": "increased",
            },
            {
                "source": "dopaminergic_drive_bias",
                "target": "direct_pathway_bias",
                "relation": "dopamine-weighted facilitation favors motor release via the direct pathway",
                "ptd_change": "increased",
            },
            {
                "source": "gaba_glutamate_imbalance",
                "target": "indirect_pathway_weakness",
                "relation": "excitatory-inhibitory imbalance weakens tonic inhibitory gating",
                "ptd_change": "increased",
            },
            {
                "source": "direct_pathway_bias",
                "target": "cstc_disinhibition",
                "relation": "excess direct-pathway drive lowers motor release thresholds",
                "ptd_change": "increased",
            },
            {
                "source": "indirect_pathway_weakness",
                "target": "cstc_disinhibition",
                "relation": "reduced indirect-pathway inhibition permits tic release",
                "ptd_change": "increased",
            },
            {
                "source": "white_matter_cstc_disconnection",
                "target": "cstc_disinhibition",
                "relation": "disrupted CSTC tract integrity degrades inhibitory coordination",
                "ptd_change": "increased",
            },
            {
                "source": "cstc_disinhibition",
                "target": "striatum_proxy",
                "relation": "CSTC disinhibition is expressed through basal-ganglia gating dysfunction",
                "ptd_change": "increased",
            },
            {
                "source": "cstc_disinhibition",
                "target": "thalamus_proxy",
                "relation": "CSTC disinhibition alters thalamic relay of motor programs",
                "ptd_change": "increased",
            },
            {
                "source": "frontostriatal_control_failure",
                "target": "pfc_control",
                "relation": "top-down control failure manifests as dysfunctional prefrontal suppression",
                "ptd_change": "increased",
            },
            {
                "source": "sensorimotor_urge_buildup",
                "target": "sma",
                "relation": "urge tension is linked to internally generated motor release pressure",
                "ptd_change": "increased",
            },
            {
                "source": "sensorimotor_urge_buildup",
                "target": "premonitory_urge",
                "relation": "urge build-up gives rise to the premonitory sensory phenomenon",
                "ptd_change": "increased",
            },
            {
                "source": "striatum_proxy",
                "target": "tic_expression",
                "relation": "basal-ganglia gating failure permits tic execution",
                "ptd_change": "increased",
            },
            {
                "source": "thalamus_proxy",
                "target": "tic_expression",
                "relation": "thalamic relay contributes to released motor output",
                "ptd_change": "increased",
            },
            {
                "source": "sma",
                "target": "tic_expression",
                "relation": "supplementary motor release pressure contributes to tic execution",
                "ptd_change": "increased",
            },
            {
                "source": "tic_expression",
                "target": "compulsive_motor_intrusion",
                "relation": "released tics are experienced as unwanted compulsive-like motor intrusions",
                "ptd_change": "increased",
            },
            {
                "source": "cstc_disinhibition",
                "target": "habit_disinhibition",
                "relation": "CSTC gating failure disinhibits repetitive motor habits",
                "ptd_change": "increased",
            },
            {
                "source": "suppression_capacity",
                "target": "transient_suppressibility",
                "relation": "effortful top-down recruitment enables temporary suppression",
                "ptd_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "transient_suppressibility",
                "relation": "prefrontal control quality shapes suppressibility",
                "ptd_change": "decreased",
            },
            {
                "source": "neuroplastic_compensation",
                "target": "developmental_canalization_breach",
                "relation": "plastic compensation buffers developmental derailment",
                "ptd_change": "decreased",
            },
            {
                "source": "neuroplastic_compensation",
                "target": "tic_expression",
                "relation": "compensatory maturation can reduce tic persistence and intensity",
                "ptd_change": "decreased",
            },
            {
                "source": "suppression_capacity",
                "target": "tic_expression",
                "relation": "effortful control can transiently reduce tic output",
                "ptd_change": "decreased",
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

    @staticmethod
    def _preferred_hemisphere(spec: str) -> Optional[str]:
        low = str(spec).lower()
        if "right" in low:
            return "right"
        if "left" in low:
            return "left"
        return None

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

    def _region_rank(self, region: Any, prefer_hemisphere: Optional[str] = None) -> Tuple[int, int, int, int]:
        name = self._name_of(region).lower()
        if prefer_hemisphere == "right":
            hemi_penalty = 0 if "right" in name else 1
        elif prefer_hemisphere == "left":
            hemi_penalty = 0 if "left" in name else 1
        else:
            hemi_penalty = 0 if "left" in name else 1

        generic_penalty = 1 if name in {
            "prefrontal cortex",
            "supplementary motor area",
            "striatum",
            "thalamus",
            "basal ganglia",
        } else 0
        cyto_penalty = 0 if "area " in name or "(" in name else 1
        length_penalty = len(name)
        return (hemi_penalty, generic_penalty, cyto_penalty, length_penalty)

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
                prefer = self._preferred_hemisphere(spec)
                return sorted(matches, key=lambda r: self._region_rank(r, prefer))[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows = []
        seen = set()
        matches = self._julich_matches(keyword)
        for region in sorted(matches, key=lambda r: self._region_rank(r, None)):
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
        centroid_xyz = None
        if centroid is not None:
            try:
                coord = getattr(centroid, "coordinate", centroid)
                centroid_xyz = tuple(float(x) for x in coord[:3])
            except Exception:
                try:
                    centroid_xyz = tuple(float(x) for x in centroid)[:3]
                except Exception:
                    centroid_xyz = None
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

        compound = next((f for f in feats if getattr(f, "cohort", None) == self.connectivity_cohort), feats[0])

        try:
            data = getattr(compound, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        try:
            self._connectivity_matrix = compound[0].data.copy()
            return self._connectivity_matrix
        except Exception:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        exact = [x for x in labels if self._name_of(x) == getattr(region, "name", None)]
        if exact:
            return exact[0]

        rn = str(getattr(region, "name", "")).lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        return fuzzy[0] if fuzzy else None

    def _flatten_numeric_values(self, value: Any) -> List[float]:
        """
        Recursively extract numeric values from siibra connectivity lookups.

        Depending on the siibra version and the exact label matching outcome,
        a single pairwise lookup can return a scalar, Series, or DataFrame
        (for example when duplicate row/column labels are present after
        averaging compound features). This helper makes the downstream code
        tolerant to all of these cases.
        """
        if value is None:
            return []
        if isinstance(value, pd.DataFrame):
            try:
                stacked = value.stack(future_stack=True)
            except TypeError:
                stacked = value.stack(dropna=True)
            return self._flatten_numeric_values(stacked)
        if isinstance(value, pd.Series):
            numeric = pd.to_numeric(value, errors="coerce").dropna()
            return [float(x) for x in numeric.tolist()]
        if isinstance(value, dict):
            out: List[float] = []
            for item in value.values():
                out.extend(self._flatten_numeric_values(item))
            return out
        if isinstance(value, (list, tuple, set)):
            out: List[float] = []
            for item in value:
                out.extend(self._flatten_numeric_values(item))
            return out
        try:
            return [float(value)]
        except Exception:
            return []

    def _scalarize_connectivity_value(self, value: Any, reducer: str = "mean") -> Optional[float]:
        nums = self._flatten_numeric_values(value)
        if not nums:
            return None
        if reducer == "max":
            return float(max(nums))
        return float(sum(nums) / len(nums))

    def _selection_to_profile_series(self, selection: Any, axis: str) -> Optional[pd.Series]:
        """
        Convert a row/column selection from a connectivity matrix into a single
        numeric profile Series. Duplicate labels can yield DataFrames instead of
        Series; those are averaged across the duplicate dimension.
        """
        if isinstance(selection, pd.Series):
            out = pd.to_numeric(selection, errors="coerce")
            return out.dropna() if hasattr(out, "dropna") else out
        if isinstance(selection, pd.DataFrame):
            numeric = selection.apply(pd.to_numeric, errors="coerce")
            if axis == "index":
                out = numeric.mean(axis=0, skipna=True)
            else:
                out = numeric.mean(axis=1, skipna=True)
            return out.dropna() if hasattr(out, "dropna") else out
        return None

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if not matrix.empty:
            label = self._match_region_label(list(matrix.index), region)
            axis = "index"
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
                axis = "columns"
            if label is not None:
                try:
                    selection = matrix.loc[label] if axis == "index" else matrix[label]
                    series = self._selection_to_profile_series(selection, axis=axis)
                    if series is not None and not series.empty:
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

        Some siibra connectivity matrices expose duplicate row or column labels,
        so a pairwise lookup may yield a scalar, Series, or DataFrame instead of
        a single numeric value. In that case we conservatively average the
        numeric entries to obtain one summary edge weight for the coarse circuit
        table used by this scaffold.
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
                scalar = self._scalarize_connectivity_value(value, reducer="mean")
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
        developmental_vulnerability: float = 0.55,
        familial_genetic_load: float = 0.40,
        familial_anticipation_signal: float = 0.10,
        environmental_trigger_load: float = 0.35,
        synaptic_connectivity_risk: float = 0.45,
        delayed_frontal_maturation: float = 0.50,
        neuroplastic_compensation: float = 0.55,
        suppression_capacity: float = 0.45,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator.

        Inputs are clipped to [0, 1]. Protective variables buffer symptom expression
        and persistence risk more than the more upstream liability terms, reflecting
        the chapter's emphasis on provisional course, neuroplasticity, and compensation.
        """
        inputs = {
            "developmental_vulnerability": self._clip01(developmental_vulnerability),
            "familial_genetic_load": self._clip01(familial_genetic_load),
            "familial_anticipation_signal": self._clip01(familial_anticipation_signal),
            "environmental_trigger_load": self._clip01(environmental_trigger_load),
            "synaptic_connectivity_risk": self._clip01(synaptic_connectivity_risk),
            "delayed_frontal_maturation": self._clip01(delayed_frontal_maturation),
            "neuroplastic_compensation": self._clip01(neuroplastic_compensation),
            "suppression_capacity": self._clip01(suppression_capacity),
        }

        latents: Dict[str, float] = {}
        latents["developmental_canalization_breach"] = self._clip01(
            0.30 * inputs["developmental_vulnerability"]
            + 0.25 * inputs["familial_genetic_load"]
            + 0.10 * inputs["familial_anticipation_signal"]
            + 0.20 * inputs["delayed_frontal_maturation"]
            + 0.15 * inputs["synaptic_connectivity_risk"]
            - 0.25 * inputs["neuroplastic_compensation"]
        )
        latents["synaptic_instability"] = self._clip01(
            0.35 * latents["developmental_canalization_breach"]
            + 0.35 * inputs["synaptic_connectivity_risk"]
            + 0.20 * inputs["familial_genetic_load"]
            + 0.10 * inputs["environmental_trigger_load"]
            - 0.15 * inputs["neuroplastic_compensation"]
        )
        latents["dopaminergic_drive_bias"] = self._clip01(
            0.30 * inputs["developmental_vulnerability"]
            + 0.25 * inputs["familial_genetic_load"]
            + 0.10 * inputs["familial_anticipation_signal"]
            + 0.20 * latents["synaptic_instability"]
            + 0.15 * inputs["environmental_trigger_load"]
            - 0.10 * inputs["neuroplastic_compensation"]
        )
        latents["gaba_glutamate_imbalance"] = self._clip01(
            0.30 * latents["synaptic_instability"]
            + 0.25 * inputs["delayed_frontal_maturation"]
            + 0.20 * inputs["environmental_trigger_load"]
            + 0.15 * inputs["developmental_vulnerability"]
            + 0.10 * latents["dopaminergic_drive_bias"]
            - 0.10 * inputs["neuroplastic_compensation"]
        )
        latents["direct_pathway_bias"] = self._clip01(
            0.45 * latents["dopaminergic_drive_bias"]
            + 0.30 * latents["gaba_glutamate_imbalance"]
            + 0.15 * latents["synaptic_instability"]
            - 0.10 * inputs["neuroplastic_compensation"]
        )
        latents["indirect_pathway_weakness"] = self._clip01(
            0.35 * latents["gaba_glutamate_imbalance"]
            + 0.25 * inputs["delayed_frontal_maturation"]
            + 0.20 * latents["synaptic_instability"]
            + 0.10 * latents["dopaminergic_drive_bias"]
            - 0.10 * inputs["suppression_capacity"]
        )
        latents["white_matter_cstc_disconnection"] = self._clip01(
            0.35 * inputs["delayed_frontal_maturation"]
            + 0.30 * latents["synaptic_instability"]
            + 0.20 * latents["developmental_canalization_breach"]
            + 0.15 * inputs["environmental_trigger_load"]
            - 0.20 * inputs["neuroplastic_compensation"]
        )
        latents["cstc_disinhibition"] = self._clip01(
            0.30 * latents["direct_pathway_bias"]
            + 0.25 * latents["indirect_pathway_weakness"]
            + 0.20 * latents["gaba_glutamate_imbalance"]
            + 0.15 * latents["white_matter_cstc_disconnection"]
            + 0.10 * inputs["delayed_frontal_maturation"]
            - 0.10 * inputs["neuroplastic_compensation"]
        )
        latents["sensorimotor_urge_buildup"] = self._clip01(
            0.35 * latents["cstc_disinhibition"]
            + 0.25 * latents["direct_pathway_bias"]
            + 0.20 * inputs["environmental_trigger_load"]
            + 0.10 * latents["synaptic_instability"]
            + 0.10 * inputs["developmental_vulnerability"]
            - 0.10 * inputs["suppression_capacity"]
        )
        latents["frontostriatal_control_failure"] = self._clip01(
            0.35 * inputs["delayed_frontal_maturation"]
            + 0.25 * latents["cstc_disinhibition"]
            + 0.15 * latents["white_matter_cstc_disconnection"]
            + 0.15 * latents["developmental_canalization_breach"]
            - 0.20 * inputs["suppression_capacity"]
            - 0.20 * inputs["neuroplastic_compensation"]
        )

        regional_state: Dict[str, float] = {}
        regional_state["pfc_control"] = self._clip01(
            0.55 * latents["frontostriatal_control_failure"]
            + 0.20 * inputs["delayed_frontal_maturation"]
            + 0.15 * latents["white_matter_cstc_disconnection"]
            + 0.10 * latents["cstc_disinhibition"]
            - 0.20 * inputs["suppression_capacity"]
        )
        regional_state["sma"] = self._clip01(
            0.40 * latents["sensorimotor_urge_buildup"]
            + 0.30 * latents["cstc_disinhibition"]
            + 0.20 * inputs["delayed_frontal_maturation"]
            + 0.10 * latents["direct_pathway_bias"]
        )
        regional_state["striatum_proxy"] = self._clip01(
            0.35 * latents["direct_pathway_bias"]
            + 0.30 * latents["indirect_pathway_weakness"]
            + 0.20 * latents["dopaminergic_drive_bias"]
            + 0.15 * latents["gaba_glutamate_imbalance"]
        )
        regional_state["thalamus_proxy"] = self._clip01(
            0.35 * latents["cstc_disinhibition"]
            + 0.25 * latents["direct_pathway_bias"]
            + 0.20 * latents["indirect_pathway_weakness"]
            + 0.20 * latents["white_matter_cstc_disconnection"]
        )

        pfc_control_integrity = self._clip01(1.0 - regional_state["pfc_control"])

        symptoms: Dict[str, float] = {}
        symptoms["premonitory_urge"] = self._clip01(
            0.50 * latents["sensorimotor_urge_buildup"]
            + 0.20 * regional_state["sma"]
            + 0.15 * regional_state["striatum_proxy"]
            + 0.15 * latents["cstc_disinhibition"]
        )
        symptoms["tic_expression"] = self._clip01(
            0.30 * latents["cstc_disinhibition"]
            + 0.20 * regional_state["striatum_proxy"]
            + 0.15 * regional_state["thalamus_proxy"]
            + 0.15 * regional_state["sma"]
            + 0.10 * symptoms["premonitory_urge"]
            - 0.15 * inputs["suppression_capacity"]
            - 0.10 * inputs["neuroplastic_compensation"]
        )
        symptoms["compulsive_motor_intrusion"] = self._clip01(
            0.40 * symptoms["tic_expression"]
            + 0.25 * symptoms["premonitory_urge"]
            + 0.20 * latents["direct_pathway_bias"]
            + 0.15 * regional_state["striatum_proxy"]
        )
        symptoms["habit_disinhibition"] = self._clip01(
            0.35 * latents["cstc_disinhibition"]
            + 0.25 * regional_state["striatum_proxy"]
            + 0.20 * latents["direct_pathway_bias"]
            + 0.10 * latents["gaba_glutamate_imbalance"]
            - 0.10 * inputs["suppression_capacity"]
        )
        symptoms["transient_suppressibility"] = self._clip01(
            0.45 * inputs["suppression_capacity"]
            + 0.25 * pfc_control_integrity
            + 0.20 * inputs["neuroplastic_compensation"]
            + 0.10 * (1.0 - symptoms["tic_expression"])
        )

        phenotypes: Dict[str, float] = {}
        phenotypes["acute_tic_pressure_profile"] = self._clip01(
            0.40 * symptoms["premonitory_urge"]
            + 0.35 * symptoms["tic_expression"]
            + 0.25 * symptoms["habit_disinhibition"]
        )
        phenotypes["suppressible_tic_profile"] = self._clip01(
            0.35 * symptoms["tic_expression"]
            + 0.30 * symptoms["premonitory_urge"]
            + 0.35 * symptoms["transient_suppressibility"]
        )
        phenotypes["persistence_risk_profile"] = self._clip01(
            0.25 * latents["developmental_canalization_breach"]
            + 0.20 * latents["synaptic_instability"]
            + 0.20 * latents["cstc_disinhibition"]
            + 0.15 * latents["white_matter_cstc_disconnection"]
            + 0.10 * symptoms["tic_expression"]
            - 0.15 * inputs["neuroplastic_compensation"]
            - 0.10 * inputs["suppression_capacity"]
        )
        phenotypes["neurodevelopmental_disinhibition_profile"] = self._clip01(
            0.30 * latents["developmental_canalization_breach"]
            + 0.25 * latents["frontostriatal_control_failure"]
            + 0.25 * latents["cstc_disinhibition"]
            + 0.20 * symptoms["habit_disinhibition"]
        )
        phenotypes["recovery_buffer_profile"] = self._clip01(
            0.45 * inputs["neuroplastic_compensation"]
            + 0.35 * symptoms["transient_suppressibility"]
            + 0.20 * pfc_control_integrity
        )

        return {
            "inputs": pd.Series(inputs, name="value"),
            "latents": pd.Series(latents, name="value"),
            "regional_state": pd.Series(regional_state, name="value"),
            "symptoms": pd.Series(symptoms, name="value"),
            "phenotypes": pd.Series(phenotypes, name="value"),
        }


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    model = ProvisionalTicDisorderModel()
    bundle = model.build()

    print("\n=== Nodes (head) ===")
    print(bundle["nodes"].head(12).to_string(index=False))

    print("\n=== Edges (head) ===")
    print(bundle["edges"].head(12).to_string(index=False))

    print("\n=== Circuit connectivity ===")
    if bundle["circuit_connectivity"].empty:
        print("No atlas-backed circuit connectivity available in this environment.")
    else:
        print(bundle["circuit_connectivity"].head(10).to_string(index=False))

    for key in ["pfc_control", "sma", "striatum_proxy"]:
        print(f"\n=== Region summary: {key} ===")
        region = bundle["regions"].get(key)
        print(f"Resolved region: {getattr(region, 'name', None)}")

        receptor_df = bundle["receptors"].get(key, pd.DataFrame())
        if receptor_df.empty:
            print("Receptors: unavailable")
        else:
            print("Receptors:")
            print(receptor_df.head(8).to_string(index=False))

        gene_df = bundle["genes"].get(key, pd.DataFrame())
        if gene_df.empty:
            print("Genes: unavailable")
        else:
            print("Genes:")
            print(gene_df.head(8).to_string(index=False))

        conn_df = bundle["connectivity_profiles"].get(key, pd.DataFrame())
        if conn_df.empty:
            print("Connectivity profile: unavailable")
        else:
            print("Connectivity profile:")
            print(conn_df.head(8).to_string(index=False))

    sim = model.simulate(
        developmental_vulnerability=0.62,
        familial_genetic_load=0.48,
        familial_anticipation_signal=0.18,
        environmental_trigger_load=0.42,
        synaptic_connectivity_risk=0.50,
        delayed_frontal_maturation=0.58,
        neuroplastic_compensation=0.56,
        suppression_capacity=0.52,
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

    # Optional examples when siibra is available:
    # print(model.suggest_regions("supplementary motor"))
    # print(model.assign_mni_point((-5, -2, 56)).head())
    # mask_img = model.region_mask("pfc_control")
