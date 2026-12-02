# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

"""
Inhalant Use Disorder siibra scaffold.

This script turns a chapter-level mechanistic summary of Inhalant Use Disorder (IUD)
into an atlas-grounded research scaffold built around siibra idioms. It is designed
for hypothesis generation, teaching, and reproducible exploration of atlas-backed
regional features. It is not a diagnostic or treatment tool.

Conceptual choices:
- The source chapter explicitly emphasizes GABA-A potentiation, NMDA/glutamatergic
  suppression, toxic metabolites, hypoxia, diffuse brain atrophy, white-matter
  disconnection, and disrupted prefrontal-limbic-motor communication.
- The chapter only names broad structures in several places (e.g., "prefrontal
  cortex", "limbic areas", "motor regions", "brain stem", "basal ganglia"), so
  this scaffold uses conservative proxy nodes and ranked candidate region lists
  instead of overclaiming parcel-level precision.
- The chapter notes that direct genetic evidence for IUD is scarce, so the gene
  panel below is a biologically motivated panel tied to the chapter's transmitter
  systems and addiction-control circuitry, not an IUD-validated risk panel.

The scaffold degrades gracefully when siibra or specific multimodal features are
not available: atlas-backed nodes remain present in the graph, but unresolved
feature tables are returned empty rather than causing a crash.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra  # type: ignore
except Exception:  # pragma: no cover - optional dependency in some environments
    siibra = None


DEFAULT_GENE_PANEL = [
    # GABAergic / inhibitory signaling
    "GABRA1",
    "GABRA2",
    "GABRB2",
    "GAD1",
    # Glutamatergic / NMDA signaling
    "GRIN1",
    "GRIN2A",
    "GRIN2B",
    "SLC1A2",
    # Serotonin / noradrenaline / mood regulation
    "HTR1A",
    "HTR2A",
    "SLC6A4",
    "SLC6A2",
    "MAOA",
    # Addiction-control / plasticity
    "DRD2",
    "COMT",
    "BDNF",
]


class InhalantUseDisorderModel:
    """
    Atlas-grounded research scaffold for Inhalant Use Disorder.

    The model keeps a transparent one-pass causal flow:
        inputs -> latent biology -> regional burden -> symptoms -> phenotypes

    It intentionally avoids overprecision. Several region nodes are explicit
    proxies because the chapter is systems-level rather than parcel-specific.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        assignment_space: str = "mni152",
        connectivity_cohort: str = "HCP",
    ) -> None:
        self.siibra = siibra
        self.atlas_spec = atlas_spec
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = assignment_space
        self.connectivity_cohort = connectivity_cohort

        self.atlas = None
        self.parcellation = None
        self.space = None
        self._pmap = None
        self._connectivity_matrix: Optional[pd.DataFrame] = None

        if self.siibra is None:
            warnings.warn(
                "siibra is not installed in this environment. Atlas-backed build "
                "steps will degrade gracefully, returning unresolved region nodes "
                "and empty feature tables until siibra is available."
            )
        else:
            try:
                self.atlas = self.siibra.atlases.get(atlas_spec)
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
            except Exception as exc:  # pragma: no cover - depends on local siibra data
                warnings.warn(
                    f"Could not initialize atlas/parcellation resources: {exc!r}. "
                    "Atlas-backed methods may return empty outputs."
                )

        self.region_candidates: Dict[str, List[str]] = {
            "prefrontal_cortex_proxy": [
                "Area 46 left",
                "Area 9 left",
                "Area 45 (IFG) left",
                "Area Fo3 (OFC) left",
                "prefrontal cortex",
            ],
            "limbic_proxy": [
                "SF (Amygdala) left",
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "amygdala",
                "limbic",
            ],
            "motor_cortex_proxy": [
                "Area 4a left",
                "Area 4p left",
                "primary motor cortex",
                "precentral gyrus",
            ],
            "cerebellum_proxy": [
                "cerebellum",
                "lobule VI",
                "cerebellar hemisphere",
            ],
            "brainstem_proxy": [
                "brainstem",
                "brain stem",
                "pons",
                "medulla",
            ],
            "basal_ganglia_proxy": [
                "putamen left",
                "caudate nucleus left",
                "striatum",
                "basal ganglia",
            ],
        }

        self.proxy_region_nodes = set(self.region_candidates)

        self.region_descriptions: Dict[str, str] = {
            "prefrontal_cortex_proxy": (
                "Conservative proxy for prefrontal judgment and control circuitry "
                "described as disrupted by chronic inhalant exposure."
            ),
            "limbic_proxy": (
                "Conservative proxy for broadly referenced limbic reward/emotion "
                "territory; amygdala-based candidates are used only as fallbacks."
            ),
            "motor_cortex_proxy": (
                "Proxy for motor circuitry implicated in impaired coordination and "
                "the disconnection between control and action."
            ),
            "cerebellum_proxy": (
                "Proxy for cerebellar atrophy and coordination burden highlighted "
                "in chronic inhalant abuse."
            ),
            "brainstem_proxy": (
                "Proxy for brainstem burden related to chronic atrophy, hypoxic "
                "stress, and autonomic compromise."
            ),
            "basal_ganglia_proxy": (
                "Proxy for toxic-metabolite vulnerability, especially the chapter's "
                "discussion of methanol-related basal ganglia injury."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "inhalant_exposure": (
                "Current exposure intensity to volatile solvents, gases, or related inhalants."
            ),
            "chronicity": (
                "Repeated or prolonged exposure driving dependence, atrophy, and white-matter burden."
            ),
            "genetic_vulnerability": (
                "Broad addiction liability inferred from shared substance-use vulnerability."
            ),
            "hypoxic_burden": (
                "Exposure-related hypoxia or asphyxial stress increasing tissue injury."
            ),
            "toxic_metabolite_burden": (
                "Reactive or highly toxic metabolites produced during solvent metabolism."
            ),
            "vasodilator_burden": (
                "Nitrite-like vasodilatory burden associated with hypotension or hypoperfusion."
            ),
            "depression_load": (
                "Comorbid depressive or negative-affect burden amplifying dysregulation."
            ),
            "treatment_support": (
                "Protective abstinence support, supervision, and treatment structure."
            ),
            "antidepressant_support": (
                "Protective serotonergic/noradrenergic support where mood symptoms are treated."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "gabaergic_depressant_tone": (
                "Alcohol-like inhibitory loading from inhalants through enhanced GABA-A signaling."
            ),
            "glutamatergic_nmda_suppression": (
                "Reduced excitatory/NMDA signaling contributing to CNS depression and cognition problems."
            ),
            "serotonergic_noradrenergic_dysregulation": (
                "Affective and perceptual dysregulation linked to serotonergic/noradrenergic disturbance."
            ),
            "compulsive_reuse_drive": (
                "Addiction-process pressure to repeat use and prolong intoxication."
            ),
            "hypoxic_tissue_stress": (
                "Neural stress from oxygen deprivation, hypotension, or impaired ventilation."
            ),
            "toxic_metabolite_injury": (
                "Cellular injury from solvent metabolites damaging DNA, proteins, lipids, and tissue."
            ),
            "white_matter_disconnection": (
                "Diffuse connectivity disruption and loss of efficient communication across regions."
            ),
            "diffuse_neurodegeneration": (
                "Broad structural injury and atrophy affecting cerebrum, cerebellum, and brainstem."
            ),
            "frontolimbic_control_failure": (
                "Breakdown of judgment, emotional regulation, and control over behavior."
            ),
            "cerebellar_brainstem_burden": (
                "Posterior and lower-brain burden tied to ataxia, arousal suppression, and autonomic risk."
            ),
            "basal_ganglia_toxicity": (
                "Subcortical toxic-injury burden, especially relevant to methanol-like exposure."
            ),
            "visual_toxicity": (
                "Visual-system injury pressure reflecting optic pathway vulnerability mentioned in the chapter."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "intoxication_disinhibition": (
                "Drowsiness, behavioral disinhibition, and intoxication-like loss of restraint."
            ),
            "cognitive_impairment": (
                "Attention, memory, or executive deficits from CNS depression and disconnection."
            ),
            "motor_incoordination": (
                "Impaired balance, coordination, and motor control."
            ),
            "emotional_lability": (
                "Instability of affect and poor emotional regulation."
            ),
            "impulsive_judgment_failure": (
                "Poor judgment and impulsive actions despite harm."
            ),
            "compulsive_use": (
                "Repeated use aimed at maintaining or prolonging intoxication."
            ),
            "visual_disturbance": (
                "Visual toxicity or disturbance associated with toxic-metabolite exposure."
            ),
            "hypotension_syncope_risk": (
                "Collapse or near-syncope risk under potent vasodilator exposure."
            ),
            "relapse_vulnerability": (
                "Ongoing vulnerability to re-use due to addiction pressure and impaired control."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "inhalant_exposure",
                "target": "gabaergic_depressant_tone",
                "relation": "enhances alcohol-like inhibitory loading consistent with GABA-A potentiation",
                "iud_change": "increased",
            },
            {
                "source": "inhalant_exposure",
                "target": "glutamatergic_nmda_suppression",
                "relation": "suppresses excitatory/NMDA signaling and deepens CNS depression",
                "iud_change": "increased",
            },
            {
                "source": "inhalant_exposure",
                "target": "compulsive_reuse_drive",
                "relation": "repeated intoxication strengthens compulsive re-use",
                "iud_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "compulsive_reuse_drive",
                "relation": "shared addiction liability raises vulnerability to dependence",
                "iud_change": "increased",
            },
            {
                "source": "depression_load",
                "target": "serotonergic_noradrenergic_dysregulation",
                "relation": "affective burden can amplify serotonergic/noradrenergic disturbance",
                "iud_change": "increased",
            },
            {
                "source": "antidepressant_support",
                "target": "serotonergic_noradrenergic_dysregulation",
                "relation": "protective treatment can partially reduce mood-linked dysregulation",
                "iud_change": "decreased",
            },
            {
                "source": "hypoxic_burden",
                "target": "hypoxic_tissue_stress",
                "relation": "oxygen deprivation increases acute and chronic neural stress",
                "iud_change": "increased",
            },
            {
                "source": "vasodilator_burden",
                "target": "hypoxic_tissue_stress",
                "relation": "vasodilation and hypotension can worsen perfusion stress",
                "iud_change": "increased",
            },
            {
                "source": "toxic_metabolite_burden",
                "target": "toxic_metabolite_injury",
                "relation": "reactive metabolites damage cellular components",
                "iud_change": "increased",
            },
            {
                "source": "hypoxic_tissue_stress",
                "target": "white_matter_disconnection",
                "relation": "hypoxia contributes to disconnection and tissue damage",
                "iud_change": "increased",
            },
            {
                "source": "toxic_metabolite_injury",
                "target": "white_matter_disconnection",
                "relation": "toxic injury disrupts structural communication pathways",
                "iud_change": "increased",
            },
            {
                "source": "chronicity",
                "target": "white_matter_disconnection",
                "relation": "chronic abuse magnifies connectivity breakdown",
                "iud_change": "increased",
            },
            {
                "source": "chronicity",
                "target": "diffuse_neurodegeneration",
                "relation": "prolonged abuse is linked to broad atrophy and degeneration",
                "iud_change": "increased",
            },
            {
                "source": "toxic_metabolite_injury",
                "target": "diffuse_neurodegeneration",
                "relation": "molecular injury drives widespread neuronal loss",
                "iud_change": "increased",
            },
            {
                "source": "white_matter_disconnection",
                "target": "frontolimbic_control_failure",
                "relation": "disconnection weakens judgment, emotion regulation, and control",
                "iud_change": "increased",
            },
            {
                "source": "compulsive_reuse_drive",
                "target": "limbic_proxy",
                "relation": "reward-emotion circuitry is increasingly dominated by compulsive drive",
                "iud_change": "increased",
            },
            {
                "source": "frontolimbic_control_failure",
                "target": "prefrontal_cortex_proxy",
                "relation": "control circuitry becomes functionally burdened",
                "iud_change": "increased",
            },
            {
                "source": "white_matter_disconnection",
                "target": "prefrontal_cortex_proxy",
                "relation": "poor connectivity weakens prefrontal integration",
                "iud_change": "increased",
            },
            {
                "source": "diffuse_neurodegeneration",
                "target": "cerebellum_proxy",
                "relation": "chronic injury contributes to cerebellar atrophy burden",
                "iud_change": "increased",
            },
            {
                "source": "cerebellar_brainstem_burden",
                "target": "brainstem_proxy",
                "relation": "posterior and lower-brain injury loads the brainstem",
                "iud_change": "increased",
            },
            {
                "source": "basal_ganglia_toxicity",
                "target": "basal_ganglia_proxy",
                "relation": "toxic-metabolite injury burdens basal ganglia circuitry",
                "iud_change": "increased",
            },
            {
                "source": "gabaergic_depressant_tone",
                "target": "intoxication_disinhibition",
                "relation": "inhibitory loading produces drowsiness and disinhibition",
                "iud_change": "increased",
            },
            {
                "source": "glutamatergic_nmda_suppression",
                "target": "cognitive_impairment",
                "relation": "NMDA suppression contributes to cognitive dysfunction",
                "iud_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "motor_incoordination",
                "relation": "cerebellar burden undermines balance and coordination",
                "iud_change": "increased",
            },
            {
                "source": "limbic_proxy",
                "target": "emotional_lability",
                "relation": "limbic dysregulation destabilizes affect",
                "iud_change": "increased",
            },
            {
                "source": "prefrontal_cortex_proxy",
                "target": "impulsive_judgment_failure",
                "relation": "prefrontal burden reduces restraint and judgment",
                "iud_change": "increased",
            },
            {
                "source": "compulsive_reuse_drive",
                "target": "compulsive_use",
                "relation": "dependence pressure pushes repeated use",
                "iud_change": "increased",
            },
            {
                "source": "toxic_metabolite_injury",
                "target": "visual_disturbance",
                "relation": "toxic metabolites can injure visual pathways",
                "iud_change": "increased",
            },
            {
                "source": "vasodilator_burden",
                "target": "hypotension_syncope_risk",
                "relation": "potent vasodilation elevates collapse risk",
                "iud_change": "increased",
            },
            {
                "source": "frontolimbic_control_failure",
                "target": "relapse_vulnerability",
                "relation": "impaired control sustains risk of renewed use",
                "iud_change": "increased",
            },
            {
                "source": "treatment_support",
                "target": "compulsive_reuse_drive",
                "relation": "supportive structure can reduce repetitive exposure and reinforcement",
                "iud_change": "decreased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}
        self.region_resolution: Dict[str, Dict[str, Any]] = {}
        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()

    @staticmethod
    def _clip01(x: float) -> float:
        return max(0.0, min(1.0, round(float(x), 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return getattr(obj, "name", str(obj))

    def _modality_candidates(self, kind: str) -> List[Any]:
        if self.siibra is None:
            return []
        cands: List[Any] = []
        try:
            if kind == "receptor":
                cands.append(self.siibra.features.molecular.ReceptorDensityFingerprint)
            elif kind == "gene":
                cands.append(self.siibra.features.molecular.GeneExpressions)
            elif kind == "connectivity":
                cands.append(self.siibra.features.connectivity.StreamlineCounts)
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
        if self.siibra is None:
            return []
        for modality in modalities:
            try:
                with self.siibra.QUIET:
                    feats = self.siibra.features.get(concept, modality, **kwargs)
                if feats:
                    return list(feats)
            except Exception:
                continue
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        if self.atlas is None:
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
        right_penalty = 1 if "right" in name else 0
        generic_penalty = 1 if name in {"amygdala", "hippocampus", "prefrontal cortex", "cerebellum"} else 0
        proxy_penalty = 1 if "proxy" in name else 0
        return (left_bonus, right_penalty, generic_penalty, proxy_penalty)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if self.atlas is None or self.parcellation is None:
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
                centroid_xyz = tuple(float(x) for x in centroid)
            except Exception:
                centroid_xyz = None
        volume = getattr(main, "volume", None)
        try:
            volume_mm3 = float(volume) if volume is not None else None
        except Exception:
            volume_mm3 = None
        return centroid_xyz, volume_mm3

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        feats = self._safe_features_any(region, self._modality_candidates("receptor"))
        if not feats:
            return pd.DataFrame()
        for feat in feats:
            data = getattr(feat, "data", None)
            if isinstance(data, pd.DataFrame):
                df = data.copy().reset_index()
                if "index" in df.columns and "receptor" not in df.columns:
                    df = df.rename(columns={"index": "receptor"})
                return df
            try:
                df = pd.DataFrame(data).reset_index()
                if not df.empty:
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
            if not isinstance(df, pd.DataFrame) or df.empty:
                continue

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
                    )
                except Exception:
                    return df.reset_index(drop=True)

            return df.reset_index(drop=True)
        return pd.DataFrame()

    def _extract_connectivity_data(self, feature: Any) -> pd.DataFrame:
        data = getattr(feature, "data", None)
        if isinstance(data, pd.DataFrame):
            return data.copy()
        try:
            return pd.DataFrame(data)
        except Exception:
            return pd.DataFrame()

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        if self.parcellation is None:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        chosen = None
        for feat in feats:
            if getattr(feat, "cohort", None) == self.connectivity_cohort:
                chosen = feat
                break
        if chosen is None:
            chosen = feats[0]

        # Compound connectivity features often need indexing to expose .data.
        df = self._extract_connectivity_data(chosen)
        if df.empty:
            try:
                df = self._extract_connectivity_data(chosen[0])
            except Exception:
                df = pd.DataFrame()

        self._connectivity_matrix = df
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        if region is None:
            return None
        exact = [x for x in labels if self._name_of(x) == region.name]
        if exact:
            return exact[0]
        rn = region.name.lower()
        fuzzy = [x for x in labels if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn]
        if fuzzy:
            return fuzzy[0]
        # relaxed token overlap fallback
        region_tokens = {tok for tok in rn.replace("(", " ").replace(")", " ").split() if len(tok) > 2}
        best = None
        best_score = 0
        for label in labels:
            label_name = self._name_of(label).lower()
            label_tokens = {tok for tok in label_name.replace("(", " ").replace(")", " ").split() if len(tok) > 2}
            score = len(region_tokens & label_tokens)
            if score > best_score:
                best = label
                best_score = score
        return best if best_score >= 2 else None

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
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            series = pd.Series(series).sort_values(ascending=False)
            df = series.reset_index()
            df.columns = ["connected_region", "value"]
            df["connected_region"] = df["connected_region"].map(self._name_of)
            df = df[df["connected_region"] != region.name]
            return df.head(max_rows).reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """
        Return a submatrix among resolved disorder-relevant regional nodes.

        Rows and columns are renamed to the model's stable node keys so the
        result remains readable even if atlas labels vary slightly.
        """
        matrix = self._get_connectivity_matrix()
        if matrix.empty or not self.region_objects:
            return pd.DataFrame()

        selected_index = []
        node_keys = []
        for node_key, region in self.region_objects.items():
            label = self._match_region_label(list(matrix.index), region)
            if label is None:
                label = self._match_region_label(list(matrix.columns), region)
            if label is None:
                continue
            selected_index.append(label)
            node_keys.append(node_key)

        if not selected_index:
            return pd.DataFrame()

        try:
            sub = matrix.loc[selected_index, selected_index].copy()
        except Exception:
            return pd.DataFrame()

        rename_map = {label: key for label, key in zip(selected_index, node_keys)}
        sub.index = [rename_map.get(idx, self._name_of(idx)) for idx in sub.index]
        sub.columns = [rename_map.get(col, self._name_of(col)) for col in sub.columns]
        return sub

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
        connectivity_rows: int = 15,
    ) -> Dict[str, Any]:
        nodes = []
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self.region_resolution = {}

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
            description = self.region_descriptions.get(key, "Atlas-backed proxy node")
            if region is None:
                warnings.warn(f"Could not resolve a region for node '{key}'")
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame()
                self.region_resolution[key] = {
                    "node_key": key,
                    "resolved": False,
                    "requested_candidates": list(candidates),
                    "resolved_name": None,
                    "identifier": None,
                }
                nodes.append(
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "node_type": "region_proxy",
                        "description": f"{description} Unresolved in this environment.",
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
            self.region_resolution[key] = {
                "node_key": key,
                "resolved": True,
                "requested_candidates": list(candidates),
                "resolved_name": region.name,
                "identifier": getattr(region, "identifier", None),
            }
            nodes.append(
                {
                    "key": key,
                    "label": region.name,
                    "node_type": "region_proxy" if key in self.proxy_region_nodes else "region",
                    "description": description,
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
            "region_resolution": pd.DataFrame(self.region_resolution.values()),
            "receptors": self.receptors,
            "genes": self.genes,
            "connectivity_profiles": self.connectivity_profiles,
            "circuit_connectivity": self.circuit_connectivity(),
        }

    def simulate(
        self,
        inhalant_exposure: float = 0.7,
        chronicity: float = 0.7,
        genetic_vulnerability: float = 0.5,
        hypoxic_burden: float = 0.4,
        toxic_metabolite_burden: float = 0.4,
        vasodilator_burden: float = 0.1,
        depression_load: float = 0.3,
        treatment_support: float = 0.3,
        antidepressant_support: float = 0.0,
    ) -> Dict[str, pd.Series]:
        """
        Transparent normalized simulator.

        All values are clipped to [0, 1]. The arithmetic is intentionally simple
        and inspectable, with protective inputs subtracting from downstream loads.
        """
        inputs = {
            "inhalant_exposure": self._clip01(inhalant_exposure),
            "chronicity": self._clip01(chronicity),
            "genetic_vulnerability": self._clip01(genetic_vulnerability),
            "hypoxic_burden": self._clip01(hypoxic_burden),
            "toxic_metabolite_burden": self._clip01(toxic_metabolite_burden),
            "vasodilator_burden": self._clip01(vasodilator_burden),
            "depression_load": self._clip01(depression_load),
            "treatment_support": self._clip01(treatment_support),
            "antidepressant_support": self._clip01(antidepressant_support),
        }

        x = inputs

        latents = {
            "gabaergic_depressant_tone": self._clip01(
                0.60 * x["inhalant_exposure"]
                + 0.15 * x["chronicity"]
                - 0.10 * x["treatment_support"]
            ),
            "glutamatergic_nmda_suppression": self._clip01(
                0.50 * x["inhalant_exposure"]
                + 0.20 * x["chronicity"]
                + 0.10 * x["hypoxic_burden"]
            ),
            "serotonergic_noradrenergic_dysregulation": self._clip01(
                0.30 * x["inhalant_exposure"]
                + 0.35 * x["depression_load"]
                - 0.25 * x["antidepressant_support"]
                - 0.10 * x["treatment_support"]
            ),
            "compulsive_reuse_drive": self._clip01(
                0.40 * x["inhalant_exposure"]
                + 0.20 * x["chronicity"]
                + 0.20 * x["genetic_vulnerability"]
                + 0.10 * x["depression_load"]
                - 0.25 * x["treatment_support"]
            ),
            "hypoxic_tissue_stress": self._clip01(
                0.55 * x["hypoxic_burden"]
                + 0.15 * x["inhalant_exposure"]
                + 0.15 * x["vasodilator_burden"]
                - 0.05 * x["treatment_support"]
            ),
            "toxic_metabolite_injury": self._clip01(
                0.60 * x["toxic_metabolite_burden"]
                + 0.20 * x["chronicity"]
                + 0.10 * x["hypoxic_burden"]
            ),
        }

        latents["white_matter_disconnection"] = self._clip01(
            0.30 * x["chronicity"]
            + 0.25 * latents["hypoxic_tissue_stress"]
            + 0.25 * latents["toxic_metabolite_injury"]
            + 0.15 * latents["glutamatergic_nmda_suppression"]
            - 0.10 * x["treatment_support"]
        )
        latents["diffuse_neurodegeneration"] = self._clip01(
            0.30 * x["chronicity"]
            + 0.30 * latents["toxic_metabolite_injury"]
            + 0.20 * latents["hypoxic_tissue_stress"]
            + 0.10 * latents["white_matter_disconnection"]
            - 0.10 * x["treatment_support"]
        )
        latents["frontolimbic_control_failure"] = self._clip01(
            0.35 * latents["white_matter_disconnection"]
            + 0.25 * latents["compulsive_reuse_drive"]
            + 0.20 * latents["serotonergic_noradrenergic_dysregulation"]
            + 0.10 * latents["diffuse_neurodegeneration"]
            - 0.20 * x["treatment_support"]
        )
        latents["cerebellar_brainstem_burden"] = self._clip01(
            0.35 * latents["diffuse_neurodegeneration"]
            + 0.25 * latents["hypoxic_tissue_stress"]
            + 0.15 * latents["gabaergic_depressant_tone"]
        )
        latents["basal_ganglia_toxicity"] = self._clip01(
            0.45 * latents["toxic_metabolite_injury"]
            + 0.20 * latents["hypoxic_tissue_stress"]
            + 0.10 * x["chronicity"]
        )
        latents["visual_toxicity"] = self._clip01(
            0.50 * latents["toxic_metabolite_injury"]
            + 0.15 * latents["hypoxic_tissue_stress"]
            + 0.10 * x["vasodilator_burden"]
        )

        regional_state = {
            "prefrontal_cortex_proxy": self._clip01(
                0.45 * latents["frontolimbic_control_failure"]
                + 0.25 * latents["white_matter_disconnection"]
                + 0.10 * latents["diffuse_neurodegeneration"]
            ),
            "limbic_proxy": self._clip01(
                0.35 * latents["compulsive_reuse_drive"]
                + 0.25 * latents["serotonergic_noradrenergic_dysregulation"]
                + 0.15 * latents["gabaergic_depressant_tone"]
            ),
            "motor_cortex_proxy": self._clip01(
                0.30 * latents["cerebellar_brainstem_burden"]
                + 0.25 * latents["basal_ganglia_toxicity"]
                + 0.20 * latents["white_matter_disconnection"]
            ),
            "cerebellum_proxy": self._clip01(
                0.50 * latents["cerebellar_brainstem_burden"]
                + 0.25 * latents["diffuse_neurodegeneration"]
            ),
            "brainstem_proxy": self._clip01(
                0.45 * latents["cerebellar_brainstem_burden"]
                + 0.20 * latents["hypoxic_tissue_stress"]
                + 0.20 * x["vasodilator_burden"]
            ),
            "basal_ganglia_proxy": self._clip01(
                0.55 * latents["basal_ganglia_toxicity"]
                + 0.15 * latents["toxic_metabolite_injury"]
            ),
        }

        symptoms = {
            "intoxication_disinhibition": self._clip01(
                0.55 * latents["gabaergic_depressant_tone"]
                + 0.20 * regional_state["prefrontal_cortex_proxy"]
            ),
            "cognitive_impairment": self._clip01(
                0.30 * latents["glutamatergic_nmda_suppression"]
                + 0.30 * latents["white_matter_disconnection"]
                + 0.20 * latents["diffuse_neurodegeneration"]
                + 0.10 * regional_state["prefrontal_cortex_proxy"]
            ),
            "motor_incoordination": self._clip01(
                0.35 * regional_state["cerebellum_proxy"]
                + 0.25 * regional_state["motor_cortex_proxy"]
                + 0.15 * regional_state["brainstem_proxy"]
            ),
            "emotional_lability": self._clip01(
                0.35 * regional_state["limbic_proxy"]
                + 0.25 * latents["frontolimbic_control_failure"]
                + 0.20 * latents["serotonergic_noradrenergic_dysregulation"]
            ),
            "impulsive_judgment_failure": self._clip01(
                0.40 * regional_state["prefrontal_cortex_proxy"]
                + 0.20 * latents["compulsive_reuse_drive"]
                + 0.15 * latents["white_matter_disconnection"]
            ),
            "visual_disturbance": self._clip01(
                0.55 * latents["visual_toxicity"]
                + 0.20 * regional_state["basal_ganglia_proxy"]
            ),
            "hypotension_syncope_risk": self._clip01(
                0.55 * x["vasodilator_burden"]
                + 0.15 * regional_state["brainstem_proxy"]
            ),
        }
        symptoms["compulsive_use"] = self._clip01(
            0.45 * latents["compulsive_reuse_drive"]
            + 0.25 * symptoms["impulsive_judgment_failure"]
            + 0.10 * symptoms["emotional_lability"]
            - 0.15 * x["treatment_support"]
        )
        symptoms["relapse_vulnerability"] = self._clip01(
            0.35 * symptoms["compulsive_use"]
            + 0.25 * latents["frontolimbic_control_failure"]
            + 0.20 * symptoms["emotional_lability"]
            - 0.15 * x["treatment_support"]
        )

        phenotypes = {
            "depressant_intoxication_profile": self._clip01(
                (
                    symptoms["intoxication_disinhibition"]
                    + symptoms["cognitive_impairment"]
                    + symptoms["motor_incoordination"]
                )
                / 3.0
            ),
            "neurotoxic_disconnectivity_profile": self._clip01(
                (
                    symptoms["cognitive_impairment"]
                    + symptoms["impulsive_judgment_failure"]
                    + symptoms["emotional_lability"]
                    + latents["white_matter_disconnection"]
                )
                / 4.0
            ),
            "compulsive_addiction_profile": self._clip01(
                (
                    symptoms["compulsive_use"]
                    + symptoms["relapse_vulnerability"]
                    + latents["compulsive_reuse_drive"]
                )
                / 3.0
            ),
            "visual_methanol_toxicity_profile": self._clip01(
                (
                    symptoms["visual_disturbance"]
                    + regional_state["basal_ganglia_proxy"]
                    + latents["visual_toxicity"]
                )
                / 3.0
            ),
            "vasodilatory_collapse_profile": self._clip01(
                (
                    symptoms["hypotension_syncope_risk"]
                    + regional_state["brainstem_proxy"]
                    + latents["hypoxic_tissue_stress"]
                )
                / 3.0
            ),
        }

        return {
            "inputs": pd.Series(inputs, name="value"),
            "latents": pd.Series(latents, name="value"),
            "regional_state": pd.Series(regional_state, name="value"),
            "symptoms": pd.Series(symptoms, name="value"),
            "phenotypes": pd.Series(phenotypes, name="value"),
        }

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI coordinate to Julich regions.

        Returns an empty dataframe if siibra or map resources are unavailable.
        """
        if self.siibra is None or self.parcellation is None:
            warnings.warn("siibra resources are unavailable; returning empty assignment.")
            return pd.DataFrame()

        try:
            if self._pmap is None:
                with self.siibra.QUIET:
                    self._pmap = self.siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space,
                        maptype="statistical",
                    )

            point = self.siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space)
            with self.siibra.QUIET:
                assignments = self._pmap.assign(point)

            if not isinstance(assignments, pd.DataFrame):
                assignments = pd.DataFrame(assignments)

            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in assignments.columns:
                    assignments = assignments.sort_values(candidate, ascending=False)
                    break
            return assignments.reset_index(drop=True)
        except Exception as exc:
            warnings.warn(f"Coordinate assignment failed: {exc!r}")
            return pd.DataFrame()

    def region_mask(self, node_key: str) -> Any:
        """
        Fetch a regional mask for a resolved node.

        Returns a Nifti image if available, otherwise None.
        """
        region = self.region_objects.get(node_key)
        if region is None:
            warnings.warn(f"No resolved region available for '{node_key}'.")
            return None
        try:
            mask = region.get_regional_mask(space=self.assignment_space, maptype="labelled")
            return mask.fetch() if hasattr(mask, "fetch") else mask
        except Exception as exc:
            warnings.warn(f"Could not fetch region mask for '{node_key}': {exc!r}")
            return None


if __name__ == "__main__":
    model = InhalantUseDisorderModel()
    bundle = model.build()

    print("\n=== Nodes (head) ===")
    print(bundle["nodes"].head(12).to_string(index=False))

    print("\n=== Edges (head) ===")
    print(bundle["edges"].head(12).to_string(index=False))

    print("\n=== Region resolution ===")
    rr = bundle["region_resolution"]
    if isinstance(rr, pd.DataFrame) and not rr.empty:
        print(rr.to_string(index=False))
    else:
        print("No region resolution information available.")

    print("\n=== Example connectivity subgraph ===")
    cc = bundle["circuit_connectivity"]
    if isinstance(cc, pd.DataFrame) and not cc.empty:
        print(cc.to_string())
    else:
        print("No circuit connectivity matrix available in this environment.")

    print("\n=== Example receptor table (first non-empty region) ===")
    printed = False
    for key, df in bundle["receptors"].items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            print(f"[{key}]")
            print(df.head(10).to_string(index=False))
            printed = True
            break
    if not printed:
        print("No receptor fingerprint available in this environment.")

    print("\n=== Example gene table (first non-empty region) ===")
    printed = False
    for key, df in bundle["genes"].items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            print(f"[{key}]")
            print(df.head(10).to_string(index=False))
            printed = True
            break
    if not printed:
        print("No gene-expression table available in this environment.")

    print("\n=== Example connectivity profile (first non-empty region) ===")
    printed = False
    for key, df in bundle["connectivity_profiles"].items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            print(f"[{key}]")
            print(df.head(10).to_string(index=False))
            printed = True
            break
    if not printed:
        print("No connectivity profile available in this environment.")

    print("\n=== Simulation example ===")
    sim = model.simulate(
        inhalant_exposure=0.85,
        chronicity=0.80,
        genetic_vulnerability=0.55,
        hypoxic_burden=0.50,
        toxic_metabolite_burden=0.45,
        vasodilator_burden=0.10,
        depression_load=0.35,
        treatment_support=0.20,
        antidepressant_support=0.10,
    )
    for name, series in sim.items():
        print(f"\n[{name}]")
        print(series.sort_values(ascending=False).to_string())

    # Example coordinate assignment, if siibra is installed and resources are available:
    # print(model.assign_mni_point((30, -22, 54)).head())
