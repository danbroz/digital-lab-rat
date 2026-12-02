# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""
AlcoholIntoxicationModel
========================

Atlas-grounded siibra research scaffold for the chapter on alcohol intoxication.

This script translates the chapter into a transparent mechanistic graph with:
- upstream input nodes,
- latent biology nodes,
- atlas-backed region nodes or explicitly labeled proxies,
- symptom nodes,
- multimodal siibra helpers for receptor, gene, and connectivity evidence,
- a normalized 0..1 simulator.

This is a research scaffold for inspection and refinement. It is not a diagnostic,
prognostic, or treatment tool.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra
except Exception as exc:  # pragma: no cover - import guard keeps the file importable without siibra
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - depends on runtime environment
    _SIIBRA_IMPORT_ERROR = None


ALCOHOL_INTOXICATION_GENE_PANEL = [
    "GABRA2",   # GABA-A signaling
    "GRIN2B",   # NMDA / glutamatergic signaling
    "DRD2",     # dopaminergic reward signaling
    "SLC6A4",   # serotonergic modulation
    "OPRM1",    # endogenous opioid reward modulation
    "KCNJ6",    # GIRK channel biology
    "CACNA1C",  # L-type calcium channel biology
    "PRKCA",    # PKC signaling
    "PRKACA",   # PKA signaling
    "BDNF",     # neuroplasticity / adaptation
]
DEFAULT_GENE_PANEL = list(ALCOHOL_INTOXICATION_GENE_PANEL)


class AlcoholIntoxicationModel:
    """
    Mechanistic siibra scaffold for alcohol intoxication and alcohol-related
    neurocognitive burden.

    Chapter-constrained interpretation:
    - acute ethanol modulates GABAergic and glutamatergic tone,
    - indirect mesolimbic dopamine disinhibition contributes to rewarding / disinhibited effects,
    - chronic exposure promotes an allostatic reward deficit and withdrawal negative affect,
    - frontal systems carry executive-control burden,
    - hippocampal systems carry memory-encoding burden,
    - cerebellar systems carry coordination burden,
    - parietal-frontocerebellar systems contribute to visuospatial / psychomotor deficits.

    Proxies are used conservatively where the chapter is systems-level rather than parcel-specific.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        connectivity_cohort: str = "HCP",
    ) -> None:
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort

        if siibra is None:  # pragma: no cover - depends on runtime environment
            warnings.warn(
                "siibra is not installed in this environment. Atlas-backed region resolution, "
                "feature queries, masks, and coordinate assignment will degrade gracefully to empty outputs, "
                "but the mechanistic graph and simulator still work."
            )
            self.atlas = None
            self.parcellation = None
            self.space = None
        else:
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

        # Atlas-backed regions or intentionally conservative proxies.
        self.region_candidates: Dict[str, List[str]] = {
            "pfc_control": [
                "Area 46 left",
                "Area 9 left",
                "Area 45 (IFG) left",
                "Area 44 (IFG) left",
                "prefrontal cortex",
            ],
            "hippocampus": [
                "CA1 (Hippocampus) left",
                "CA2 (Hippocampus) left",
                "CA3 (Hippocampus) left",
                "DG (Hippocampus) left",
                "hippocampus",
            ],
            "cerebellum_proxy": [
                "superior vermis",
                "vermis",
                "cerebellum",
            ],
            "parietal_visuospatial_proxy": [
                "Area 7A (SPL) left",
                "Area 7P (SPL) left",
                "superior parietal lobule",
                "parietal cortex",
            ],
        }

        self.region_descriptions: Dict[str, str] = {
            "pfc_control": "Frontal-lobe executive-control proxy, biased toward left prefrontal / inferior frontal Julich parcels.",
            "hippocampus": "Hippocampal memory-encoding anchor, resolving to left hippocampal subfields when available.",
            "cerebellum_proxy": "Cerebellar / vermal coordination proxy reflecting the chapter's superior-vermis emphasis.",
            "parietal_visuospatial_proxy": "Parietal visuospatial proxy for navigation, construction, and frontoparietal burden.",
        }

        self.input_nodes: Dict[str, str] = {
            "acute_ethanol_load": "Current intoxicating ethanol burden driving acute neuropharmacologic effects.",
            "chronic_alcohol_exposure": "Cumulative exposure and neuroadaptation burden from repeated alcohol use.",
            "genetic_vulnerability": "Heritable liability shaping sensitivity, reinforcement, and dependence risk.",
            "neurodevelopmental_vulnerability": "Heightened susceptibility during critical neurodevelopmental periods.",
            "psychosocial_stress": "Environmental or affective stress that can amplify negative reinforcement pressure.",
            "recovery_support": "Protective treatment structure, abstinence support, and recovery buffering.",
        }

        self.latent_nodes: Dict[str, str] = {
            "gaba_glutamate_imbalance": "Acute ethanol-driven shift in inhibitory-excitatory balance, centered on GABA-A and NMDA effects.",
            "channel_signaling_disruption": "Broader membrane-protein and intracellular signaling perturbation including calcium, GIRK, PKA, and PKC mechanisms.",
            "mesolimbic_dopamine_disinhibition": "Indirect VTA-mesolimbic dopamine increase mediated through GABA, glutamate, and endogenous opioids.",
            "allostatic_reward_deficit": "Chronic-use transition toward withdrawal-associated hypodopaminergia, dysphoria, and negative reinforcement.",
            "hippocampal_encoding_impairment": "Failure of new memory encoding underlying fragmentary or complete blackouts.",
            "frontal_executive_control_failure": "Loss of planning, inhibition, flexibility, and social-cognitive control linked to frontal burden.",
            "frontocerebellar_dyscoordination": "Distributed motor and timing dysregulation involving cerebellar and frontal systems.",
        }

        self.symptom_nodes: Dict[str, str] = {
            "disinhibition_impulsivity": "Reduced behavioral inhibition, risky decision-making, and socially inappropriate responding.",
            "blackout_amnesia": "Acute or persistent impairment in forming or retaining episodic memories.",
            "executive_dysfunction": "Deficits in planning, abstract reasoning, set shifting, and response inhibition.",
            "ataxia_incoordination": "Gait, balance, and fine-motor coordination impairment.",
            "psychomotor_slowing": "Slowed, poorly coordinated action and response execution.",
            "visuospatial_impairment": "Difficulty with navigation, assembly, and visuospatial processing.",
            "withdrawal_negative_affect": "Dysphoria, anhedonia, and emotionally aversive withdrawal pressure.",
            "relapse_vulnerability": "Greater risk of resumed drinking via negative reinforcement and impaired control.",
        }

        self.edge_table: List[Dict[str, Any]] = [
            {
                "source": "acute_ethanol_load",
                "target": "gaba_glutamate_imbalance",
                "relation": "acute ethanol increases inhibitory drive and suppresses excitatory glutamatergic signaling",
                "weight": 0.45,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "acute_ethanol_load",
                "target": "channel_signaling_disruption",
                "relation": "ethanol perturbs ligand-gated ion channels, GPCR-linked conductances, and intracellular signaling",
                "weight": 0.40,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "acute_ethanol_load",
                "target": "mesolimbic_dopamine_disinhibition",
                "relation": "acute intoxication indirectly disinhibits VTA dopamine neurons",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "chronic_alcohol_exposure",
                "target": "allostatic_reward_deficit",
                "relation": "repeated exposure drives neuroadaptation, hypodopaminergia, and negative reinforcement",
                "weight": 0.40,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "allostatic_reward_deficit",
                "relation": "heritable risk shapes sensitivity and later dependence liability",
                "weight": 0.15,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "neurodevelopmental_vulnerability",
                "target": "frontocerebellar_dyscoordination",
                "relation": "critical developmental windows amplify vulnerability to alcohol-related circuit disruption",
                "weight": 0.10,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "psychosocial_stress",
                "target": "allostatic_reward_deficit",
                "relation": "stress amplifies negative affect and negative reinforcement pressure",
                "weight": 0.20,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "recovery_support",
                "target": "frontal_executive_control_failure",
                "relation": "supportive treatment structure can buffer dysregulation and improve control",
                "weight": -0.25,
                "alcohol_intoxication_change": "decreased",
            },
            {
                "source": "gaba_glutamate_imbalance",
                "target": "hippocampal_encoding_impairment",
                "relation": "excitation-inhibition imbalance disrupts new memory formation",
                "weight": 0.25,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "channel_signaling_disruption",
                "target": "hippocampal_encoding_impairment",
                "relation": "channel and signaling perturbation destabilizes hippocampal encoding",
                "weight": 0.20,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "chronic_alcohol_exposure",
                "target": "frontal_executive_control_failure",
                "relation": "frontal lobes carry disproportionate structural burden with chronic exposure",
                "weight": 0.25,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "chronic_alcohol_exposure",
                "target": "frontocerebellar_dyscoordination",
                "relation": "cerebellar systems, especially vermal territory, are vulnerable to degeneration",
                "weight": 0.25,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "allostatic_reward_deficit",
                "target": "frontal_executive_control_failure",
                "relation": "allostatic stress and reward deficit worsen control and planning",
                "weight": 0.20,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "frontal_executive_control_failure",
                "target": "pfc_control",
                "relation": "frontal burden is represented in an executive-control prefrontal proxy",
                "weight": 0.60,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "hippocampal_encoding_impairment",
                "target": "hippocampus",
                "relation": "memory-encoding burden is anchored to hippocampal circuitry",
                "weight": 0.70,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "frontocerebellar_dyscoordination",
                "target": "cerebellum_proxy",
                "relation": "coordination burden is anchored to cerebellar / vermal circuitry",
                "weight": 0.70,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "frontal_executive_control_failure",
                "target": "parietal_visuospatial_proxy",
                "relation": "frontoparietal control strain contributes to visuospatial impairment",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_disinhibition",
                "target": "disinhibition_impulsivity",
                "relation": "reward-driven salience and wanting bias behavior toward disinhibition",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "disinhibition_impulsivity",
                "relation": "executive-control burden reduces inhibition of impulses and risky decisions",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "blackout_amnesia",
                "relation": "hippocampal dysfunction yields blackouts and episodic memory failure",
                "weight": 0.50,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "pfc_control",
                "target": "executive_dysfunction",
                "relation": "frontal burden yields planning, inhibition, and flexibility deficits",
                "weight": 0.60,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "ataxia_incoordination",
                "relation": "cerebellar burden drives gait and coordination problems",
                "weight": 0.65,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "psychomotor_slowing",
                "relation": "cerebellar and motor pathway burden slows coordinated action",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "parietal_visuospatial_proxy",
                "target": "visuospatial_impairment",
                "relation": "parietal-frontocerebellar burden impairs navigation and construction",
                "weight": 0.50,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "allostatic_reward_deficit",
                "target": "withdrawal_negative_affect",
                "relation": "withdrawal-associated reward deficit produces dysphoria and anhedonia",
                "weight": 0.60,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "withdrawal_negative_affect",
                "target": "relapse_vulnerability",
                "relation": "negative reinforcement increases pressure to resume drinking",
                "weight": 0.35,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "executive_dysfunction",
                "target": "relapse_vulnerability",
                "relation": "poor planning and inhibition undermine treatment adherence and relapse control",
                "weight": 0.25,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "mesolimbic_dopamine_disinhibition",
                "target": "relapse_vulnerability",
                "relation": "cue-driven salience sustains renewed drinking pressure",
                "weight": 0.15,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "recovery_support",
                "target": "withdrawal_negative_affect",
                "relation": "support can buffer aversive withdrawal pressure",
                "weight": -0.20,
                "alcohol_intoxication_change": "decreased",
            },
            {
                "source": "recovery_support",
                "target": "relapse_vulnerability",
                "relation": "supportive structure lowers relapse risk",
                "weight": -0.20,
                "alcohol_intoxication_change": "decreased",
            },
            {
                "source": "acute_ethanol_load",
                "target": "ataxia_incoordination",
                "relation": "acute intoxication immediately disrupts cerebellar coordination",
                "weight": 0.20,
                "alcohol_intoxication_change": "increased",
            },
            {
                "source": "acute_ethanol_load",
                "target": "blackout_amnesia",
                "relation": "high acute load can directly produce fragmentary or complete blackouts",
                "weight": 0.25,
                "alcohol_intoxication_change": "increased",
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
    def _normalize_label(text: Any) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(text).lower())).strip()

    @staticmethod
    def _strip_hemisphere(text: str) -> str:
        cleaned = re.sub(r"\b(left|right|hemisphere)\b", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip()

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
        if siibra is None:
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

    def _candidate_region_getters(self, spec: str) -> Iterable[Any]:
        if siibra is None or self.atlas is None or self.parcellation is None:
            return []
        if hasattr(self.atlas, "get_region"):
            yield lambda: self.atlas.get_region(spec, parcellation=self.parcellation)
            yield lambda: self.atlas.get_region(spec, parcellation=self.parcellation_spec)
        if hasattr(self.parcellation, "get_region"):
            yield lambda: self.parcellation.get_region(spec)
        yield lambda: siibra.get_region(self.parcellation_spec, spec)

    def _julich_matches(self, query: str) -> List[Any]:
        if siibra is None or self.atlas is None or self.parcellation is None:
            return []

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
        except TypeError:
            try:
                matches = list(self.atlas.find_regions(query))
            except Exception:
                matches = []
        except Exception:
            matches = []

        if not matches and hasattr(self.parcellation, "find"):
            try:
                matches = list(self.parcellation.find(query))
            except Exception:
                matches = []

        out: List[Any] = []
        seen: set[str] = set()
        for region in matches:
            region_name = self._name_of(region)
            parcellation_name = getattr(getattr(region, "parcellation", None), "name", "")
            if parcellation_name and "julich" not in str(parcellation_name).lower():
                continue
            if region_name in seen:
                continue
            seen.add(region_name)
            out.append(region)
        return out

    def _region_rank(self, region: Any) -> Tuple[int, int, int, int]:
        name = self._normalize_label(self._name_of(region))
        left_penalty = 0 if " left" in f" {name}" else 1
        right_penalty = 1 if " right" in f" {name}" else 0
        specificity_penalty = 0 if any(tok in name for tok in ("area ", "ca1", "ca2", "ca3", " dg ", "dg ")) else 1
        generic_penalty = 1 if name in {"amygdala", "hippocampus", "prefrontal cortex", "cerebellum", "parietal cortex"} else 0
        return (left_penalty, right_penalty, specificity_penalty, generic_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        for spec in candidates:
            for getter in self._candidate_region_getters(spec):
                try:
                    region = getter()
                    if region is not None:
                        return region
                except Exception:
                    continue
            matches = self._julich_matches(spec)
            if matches:
                return sorted(matches, key=self._region_rank)[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        seen: set[Tuple[str, Any, str]] = set()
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
            rows.append({
                "name": row[0],
                "identifier": row[1],
                "parcellation": row[2],
            })
            if len(rows) >= limit:
                break
        return pd.DataFrame(rows)

    def _spatial_props_list(self, region: Any) -> List[Any]:
        if self.space is None:
            return []
        try:
            props = region.spatial_props(space=self.space)
        except Exception:
            try:
                props = region.spatial_props(space=self.space, maptype="labelled")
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
        coords = getattr(centroid, "coordinates", centroid)
        centroid_xyz = None
        if coords is not None:
            try:
                centroid_xyz = tuple(float(x) for x in coords)
            except Exception:
                centroid_xyz = None
        volume_mm3 = getattr(main, "volume", None)
        try:
            volume_value = float(volume_mm3) if volume_mm3 is not None else None
        except Exception:
            volume_value = None
        return centroid_xyz, volume_value

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()
        try:
            raw = getattr(feats[0], "data", None)
            df = raw.copy() if hasattr(raw, "copy") else pd.DataFrame(raw)
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            if df.index.name is not None or not isinstance(df.index, pd.RangeIndex):
                df = df.reset_index()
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
            raw = getattr(feats[0], "data", None)
            df = raw.copy() if hasattr(raw, "copy") else pd.DataFrame(raw)
        except Exception:
            return pd.DataFrame()

        if not isinstance(df, pd.DataFrame) or df.empty:
            return pd.DataFrame()

        lower_cols = {str(c).lower(): c for c in df.columns}
        required = {"gene", "level", "zscore"}
        if required.issubset(lower_cols):
            gene_col = lower_cols["gene"]
            level_col = lower_cols["level"]
            z_col = lower_cols["zscore"]
            try:
                summary = (
                    df.groupby(gene_col, dropna=False)
                    .agg(
                        level_mean=(level_col, "mean"),
                        level_std=(level_col, "std"),
                        probe_count=(level_col, "count"),
                        zscore_mean=(z_col, "mean"),
                        zscore_std=(z_col, "std"),
                    )
                    .reset_index()
                    .rename(columns={gene_col: "gene"})
                    .sort_values("gene")
                    .reset_index(drop=True)
                )
                return summary
            except Exception:
                pass
        return df.reset_index(drop=True)

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        if siibra is None or self.parcellation is None:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        cohort_lower = self.connectivity_cohort.lower()
        compound = next(
            (f for f in feats if str(getattr(f, "cohort", "")).lower() == cohort_lower),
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
            first = next(iter(compound))
            data = getattr(first, "data", None)
            if isinstance(data, pd.DataFrame):
                self._connectivity_matrix = data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        if not labels:
            return None

        region_name = self._normalize_label(region.name)
        region_base = self._normalize_label(self._strip_hemisphere(region_name))
        region_tokens = {tok for tok in region_base.split() if len(tok) > 2}

        scored: List[Tuple[int, Any]] = []
        for label in labels:
            label_name = self._normalize_label(self._name_of(label))
            label_base = self._normalize_label(self._strip_hemisphere(label_name))

            if label_name == region_name:
                scored.append((0, label))
                continue
            if label_base == region_base:
                scored.append((1, label))
                continue
            if region_name in label_name or label_name in region_name:
                scored.append((2, label))
                continue
            if region_base in label_base or label_base in region_base:
                scored.append((3, label))
                continue

            overlap = len(region_tokens.intersection(set(label_base.split())))
            if overlap >= max(1, min(2, len(region_tokens))):
                scored.append((4, label))

        if not scored:
            return None
        return sorted(scored, key=lambda x: x[0])[0][1]

    def _connectivity_profile(self, region: Any, max_rows: int = 15) -> pd.DataFrame:
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        row_label = self._match_region_label(list(matrix.index), region)
        col_label = self._match_region_label(list(matrix.columns), region)

        try:
            if row_label is not None:
                series = matrix.loc[row_label]
            elif col_label is not None:
                series = matrix[col_label]
            else:
                return pd.DataFrame()
        except Exception:
            return pd.DataFrame()

        try:
            df = series.sort_values(ascending=False).reset_index()
        except Exception:
            return pd.DataFrame()

        df.columns = ["connected_region", "value"]
        df["connected_region"] = df["connected_region"].map(self._name_of)
        df = df[df["connected_region"] != region.name]
        return df.head(max_rows).reset_index(drop=True)

    def circuit_connectivity(self, max_edges: int = 20) -> pd.DataFrame:
        """
        Return a simple long-form connectivity table among the resolved region nodes.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or len(self.region_objects) < 2:
            return pd.DataFrame()

        row_labels = list(matrix.index)
        col_labels = list(matrix.columns)
        lookup: Dict[str, Tuple[Any, Any]] = {}
        for key, region in self.region_objects.items():
            row_label = self._match_region_label(row_labels, region)
            col_label = self._match_region_label(col_labels, region)
            if row_label is not None and col_label is not None:
                lookup[key] = (row_label, col_label)

        if len(lookup) < 2:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        seen_pairs: set[Tuple[str, str]] = set()
        keys = list(lookup.keys())
        for i, source_key in enumerate(keys):
            for target_key in keys[i + 1 :]:
                pair = tuple(sorted((source_key, target_key)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                try:
                    value = float(matrix.loc[lookup[source_key][0], lookup[target_key][1]])
                except Exception:
                    continue
                rows.append(
                    {
                        "source_key": source_key,
                        "source_region": self.region_objects[source_key].name,
                        "target_key": target_key,
                        "target_region": self.region_objects[target_key].name,
                        "value": value,
                        "cohort": self.connectivity_cohort,
                        "modality": "StreamlineCounts",
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).head(max_edges).reset_index(drop=True)

    def build(self, gene_panel: Sequence[str] = DEFAULT_GENE_PANEL, connectivity_rows: int = 15) -> Dict[str, Any]:
        nodes: List[Dict[str, Any]] = []
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}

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

        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            if region is None:
                if siibra is not None:
                    warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region",
                        "description": f"{self.region_descriptions.get(key, 'Atlas-backed circuit node')} Unresolved in the current siibra environment.",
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
                    "description": self.region_descriptions.get(key, "Atlas-backed circuit node"),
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
            "circuit_connectivity": self.circuit_connectivity(max_edges=connectivity_rows),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI coordinate to Julich regions.
        """
        if siibra is None or self.parcellation is None:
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
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation.name,
                        space=self.assignment_space,
                        maptype="statistical",
                    )

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        if not isinstance(assignments, pd.DataFrame):
            try:
                assignments = pd.DataFrame(assignments)
            except Exception:
                return pd.DataFrame()

        for candidate in ("map value", "correlation", "intersection over union"):
            if candidate in assignments.columns:
                assignments = assignments.sort_values(candidate, ascending=False)
                break
        return assignments.reset_index(drop=True)

    def region_mask(self, node_key: str) -> Any:
        """
        Return a regional mask / volume object for a resolved node, or None.
        """
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        attempts = [
            {"space": self.assignment_space, "maptype": "labelled"},
            {"space": self.space, "maptype": "labelled"},
            {"space": self.assignment_space, "maptype": "statistical"},
        ]
        for kwargs in attempts:
            try:
                return region.get_regional_mask(**kwargs)
            except Exception:
                pass
            try:
                return region.fetch_regional_map(**kwargs)
            except Exception:
                pass
        return None

    def simulate(
        self,
        acute_ethanol_load: float = 0.85,
        chronic_alcohol_exposure: float = 0.35,
        genetic_vulnerability: float = 0.30,
        neurodevelopmental_vulnerability: float = 0.20,
        psychosocial_stress: float = 0.30,
        recovery_support: float = 0.40,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator.

        All inputs are clipped to [0, 1]. Higher region values represent greater
        alcohol-related burden / dysregulation rather than healthy function.
        """
        inputs = pd.Series(
            {
                "acute_ethanol_load": self._clip01(acute_ethanol_load),
                "chronic_alcohol_exposure": self._clip01(chronic_alcohol_exposure),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "neurodevelopmental_vulnerability": self._clip01(neurodevelopmental_vulnerability),
                "psychosocial_stress": self._clip01(psychosocial_stress),
                "recovery_support": self._clip01(recovery_support),
            },
            name="inputs",
        )

        acute = inputs["acute_ethanol_load"]
        chronic = inputs["chronic_alcohol_exposure"]
        genetic = inputs["genetic_vulnerability"]
        development = inputs["neurodevelopmental_vulnerability"]
        stress = inputs["psychosocial_stress"]
        recovery = inputs["recovery_support"]

        # Inputs -> latent biology
        gaba_glutamate_imbalance = self._clip01(
            0.50 * acute + 0.20 * chronic + 0.10 * genetic + 0.10 * development - 0.15 * recovery
        )
        channel_signaling_disruption = self._clip01(
            0.45 * acute + 0.25 * chronic + 0.10 * genetic - 0.10 * recovery
        )
        mesolimbic_dopamine_disinhibition = self._clip01(
            0.35 * acute + 0.20 * gaba_glutamate_imbalance + 0.10 * stress - 0.05 * recovery
        )
        allostatic_reward_deficit = self._clip01(
            0.40 * chronic + 0.20 * stress + 0.15 * genetic + 0.10 * development + 0.10 * channel_signaling_disruption - 0.20 * recovery
        )
        hippocampal_encoding_impairment = self._clip01(
            0.35 * acute + 0.15 * chronic + 0.25 * gaba_glutamate_imbalance + 0.20 * channel_signaling_disruption - 0.10 * recovery
        )
        frontal_executive_control_failure = self._clip01(
            0.20 * acute + 0.25 * chronic + 0.20 * allostatic_reward_deficit + 0.15 * stress + 0.15 * channel_signaling_disruption - 0.25 * recovery
        )
        frontocerebellar_dyscoordination = self._clip01(
            0.35 * acute + 0.25 * chronic + 0.20 * gaba_glutamate_imbalance + 0.10 * development - 0.10 * recovery
        )

        latents = pd.Series(
            {
                "gaba_glutamate_imbalance": gaba_glutamate_imbalance,
                "channel_signaling_disruption": channel_signaling_disruption,
                "mesolimbic_dopamine_disinhibition": mesolimbic_dopamine_disinhibition,
                "allostatic_reward_deficit": allostatic_reward_deficit,
                "hippocampal_encoding_impairment": hippocampal_encoding_impairment,
                "frontal_executive_control_failure": frontal_executive_control_failure,
                "frontocerebellar_dyscoordination": frontocerebellar_dyscoordination,
            },
            name="latents",
        )

        # Latents -> region burden (higher = more dysregulation/burden)
        pfc_control = self._clip01(
            0.60 * frontal_executive_control_failure + 0.15 * allostatic_reward_deficit + 0.10 * mesolimbic_dopamine_disinhibition - 0.20 * recovery
        )
        hippocampus = self._clip01(
            0.70 * hippocampal_encoding_impairment + 0.10 * allostatic_reward_deficit + 0.10 * chronic - 0.10 * recovery
        )
        cerebellum_proxy = self._clip01(
            0.70 * frontocerebellar_dyscoordination + 0.15 * channel_signaling_disruption + 0.05 * acute - 0.10 * recovery
        )
        parietal_visuospatial_proxy = self._clip01(
            0.35 * frontal_executive_control_failure + 0.25 * frontocerebellar_dyscoordination + 0.20 * chronic - 0.10 * recovery
        )

        regional_state = pd.Series(
            {
                "pfc_control": pfc_control,
                "hippocampus": hippocampus,
                "cerebellum_proxy": cerebellum_proxy,
                "parietal_visuospatial_proxy": parietal_visuospatial_proxy,
            },
            name="regional_state",
        )

        # Regions / latents -> symptoms
        disinhibition_impulsivity = self._clip01(
            0.35 * mesolimbic_dopamine_disinhibition + 0.35 * pfc_control + 0.20 * acute - 0.15 * recovery
        )
        blackout_amnesia = self._clip01(
            0.50 * hippocampus + 0.25 * acute + 0.15 * channel_signaling_disruption + 0.05 * chronic
        )
        executive_dysfunction = self._clip01(
            0.60 * pfc_control + 0.20 * allostatic_reward_deficit + 0.10 * chronic - 0.15 * recovery
        )
        ataxia_incoordination = self._clip01(
            0.65 * cerebellum_proxy + 0.20 * acute + 0.05 * channel_signaling_disruption
        )
        psychomotor_slowing = self._clip01(
            0.35 * cerebellum_proxy + 0.25 * pfc_control + 0.15 * allostatic_reward_deficit + 0.10 * acute
        )
        visuospatial_impairment = self._clip01(
            0.50 * parietal_visuospatial_proxy + 0.25 * pfc_control + 0.10 * cerebellum_proxy
        )
        withdrawal_negative_affect = self._clip01(
            0.60 * allostatic_reward_deficit + 0.15 * stress + 0.10 * chronic - 0.20 * recovery
        )
        relapse_vulnerability = self._clip01(
            0.35 * withdrawal_negative_affect + 0.25 * executive_dysfunction + 0.15 * mesolimbic_dopamine_disinhibition + 0.10 * genetic - 0.20 * recovery
        )

        symptoms = pd.Series(
            {
                "disinhibition_impulsivity": disinhibition_impulsivity,
                "blackout_amnesia": blackout_amnesia,
                "executive_dysfunction": executive_dysfunction,
                "ataxia_incoordination": ataxia_incoordination,
                "psychomotor_slowing": psychomotor_slowing,
                "visuospatial_impairment": visuospatial_impairment,
                "withdrawal_negative_affect": withdrawal_negative_affect,
                "relapse_vulnerability": relapse_vulnerability,
            },
            name="symptoms",
        )

        phenotypes = pd.Series(
            {
                "acute_intoxication_profile": self._clip01(
                    0.30 * disinhibition_impulsivity + 0.30 * blackout_amnesia + 0.25 * ataxia_incoordination + 0.15 * psychomotor_slowing
                ),
                "chronic_neurocognitive_profile": self._clip01(
                    0.35 * executive_dysfunction + 0.30 * blackout_amnesia + 0.20 * visuospatial_impairment + 0.15 * psychomotor_slowing
                ),
                "withdrawal_relapse_profile": self._clip01(
                    0.55 * withdrawal_negative_affect + 0.45 * relapse_vulnerability
                ),
                "motor_incoordination_profile": self._clip01(
                    0.65 * ataxia_incoordination + 0.35 * psychomotor_slowing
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


if __name__ == "__main__":
    if siibra is None:  # pragma: no cover - environment dependent
        print(
            "siibra is not installed here, so atlas-backed region resolution and multimodal feature queries "
            "will appear as empty / unresolved. The mechanistic graph and simulator still run."
        )

    model = AlcoholIntoxicationModel()
    bundle = model.build(connectivity_rows=8)

    print("\n=== Nodes ===")
    print(bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\n=== Edges ===")
    print(bundle["edges"][["source", "target", "relation", "weight", "alcohol_intoxication_change"]].to_string(index=False))

    print("\n=== Example region suggestions for 'vermis' ===")
    print(model.suggest_regions("vermis").head(10).to_string(index=False))

    for node_key in ("hippocampus", "pfc_control", "cerebellum_proxy"):
        print(f"\n=== {node_key}: receptor fingerprint preview ===")
        receptor_df = bundle["receptors"].get(node_key, pd.DataFrame())
        print(receptor_df.head().to_string(index=False) if not receptor_df.empty else "No receptor data returned.")

        print(f"\n=== {node_key}: gene-expression preview ===")
        gene_df = bundle["genes"].get(node_key, pd.DataFrame())
        print(gene_df.head().to_string(index=False) if not gene_df.empty else "No gene-expression data returned.")

        print(f"\n=== {node_key}: connectivity profile preview ===")
        conn_df = bundle["connectivity_profiles"].get(node_key, pd.DataFrame())
        print(conn_df.head().to_string(index=False) if not conn_df.empty else "No connectivity data returned.")

    print("\n=== Circuit connectivity among resolved nodes ===")
    cc = bundle["circuit_connectivity"]
    print(cc.to_string(index=False) if not cc.empty else "No pairwise circuit connectivity table returned.")

    simulation = model.simulate(
        acute_ethanol_load=0.85,
        chronic_alcohol_exposure=0.55,
        genetic_vulnerability=0.40,
        neurodevelopmental_vulnerability=0.35,
        psychosocial_stress=0.45,
        recovery_support=0.20,
    )

    print("\n=== Simulation: inputs ===")
    print(simulation["inputs"].to_string())

    print("\n=== Simulation: latents ===")
    print(simulation["latents"].to_string())

    print("\n=== Simulation: regional state ===")
    print(simulation["regional_state"].to_string())

    print("\n=== Simulation: symptoms ===")
    print(simulation["symptoms"].to_string())

    print("\n=== Simulation: phenotypes ===")
    print(simulation["phenotypes"].sort_values(ascending=False).to_string())

    # Example coordinate assignment (uncomment in an environment with siibra installed):
    # print(model.assign_mni_point((-24, -14, -18)).head())
    # mask = model.region_mask("hippocampus")
    # if mask is not None:
    #     print(mask)
