# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

"""
Other (or Unknown) Substance Intoxication siibra scaffold.

This script turns a chapter-level biological summary of Other (or Unknown)
Substance Intoxication into a transparent, atlas-grounded mechanistic scaffold
using siibra. It is intended for research prototyping, feature exploration, and
educational modeling.

It is not a diagnostic, prognostic, or treatment tool.
"""

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

try:
    import siibra  # type: ignore
except Exception as exc:  # pragma: no cover - environment dependent
    siibra = None  # type: ignore[assignment]
    _SIIBRA_IMPORT_ERROR = exc
else:  # pragma: no cover - environment dependent
    _SIIBRA_IMPORT_ERROR = None


DEFAULT_OUSI_GENE_PANEL = [
    # Dopaminergic reward / psychosis sensitivity
    "SLC6A3",
    "DRD1",
    "DRD2",
    "COMT",
    # Glutamatergic / NMDA signaling
    "GRIN1",
    "GRIN2B",
    "SLC1A2",
    # GABAergic inhibition
    "GAD1",
    "GABRA1",
    "SLC6A1",
    # Neuroplasticity / sensitization / transcriptional adaptation
    "BDNF",
    "CREB1",
    "FOSB",
    # Severe overdose / opioid-respiratory vulnerability example pathway
    "OPRM1",
]


class OtherUnknownSubstanceIntoxicationModel:
    """
    Atlas-grounded mechanistic scaffold for Other (or Unknown) Substance Intoxication.

    Conceptual flow
    ---------------
    inputs -> latent biology -> regional state -> symptoms -> phenotype summaries

    Modeling choices
    ----------------
    - Treats the chapter as a multi-phenotype intoxication framework rather than a
      single transmitter disorder.
    - Keeps dopamine, glutamate, GABA, NMDA antagonism, sensitization, and
      epigenetic adaptation primarily as latent biology.
    - Atlas-anchors only the regions actually named or strongly implied by the chapter:
      VTA proxy, nucleus accumbens / ventral striatum proxy, amygdala, PFC control,
      hippocampus, basal ganglia proxy, and cerebellum proxy.
    - Represents acute intoxication as chiefly functional disruption, while allowing a
      separate severe hypoxic-ischemic pathway for respiratory depression.
    - Uses normalized 0..1 values for interpretability.
    """

    def __init__(
        self,
        atlas_spec: str = "human",
        parcellation_spec: str = "julich",
        space_spec: str = "icbm 2009c asym",
        assignment_space_spec: str = "mni152",
        connectivity_cohort: str = "HCP",
    ) -> None:
        if siibra is None:  # pragma: no cover - depends on runtime environment
            raise ImportError(
                "siibra is required to use OtherUnknownSubstanceIntoxicationModel. "
                "Install siibra in your environment before running this scaffold."
            ) from _SIIBRA_IMPORT_ERROR

        self.atlas_spec = atlas_spec
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space_spec = assignment_space_spec
        self.connectivity_cohort = connectivity_cohort

        # Compatibility-first initialization.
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
        try:
            self.assignment_space = (
                self.atlas.get_space(assignment_space_spec)
                if hasattr(self.atlas, "get_space")
                else self.atlas.spaces.get(assignment_space_spec)
            )
        except Exception:
            self.assignment_space = assignment_space_spec

        self.region_candidates: Dict[str, List[str]] = {
            "vta_proxy": [
                "ventral tegmental area left",
                "ventral tegmental area",
                "tegmental area",
                "midbrain left",
                "midbrain",
            ],
            "nucleus_accumbens_proxy": [
                "nucleus accumbens left",
                "accumbens left",
                "nucleus accumbens",
                "accumbens",
                "ventral striatum left",
                "ventral striatum",
                "striatum left",
                "striatum",
            ],
            "amygdala": [
                "LB (Amygdala) left",
                "CM (Amygdala) left",
                "SF (Amygdala) left",
                "amygdala left",
                "amygdala",
            ],
            "pfc_control": [
                "Area 46 left",
                "Area 9 left",
                "Area Fp1 left",
                "Area Fp2 left",
                "prefrontal cortex left",
                "prefrontal cortex",
            ],
            "hippocampus": [
                "CA1 left",
                "CA3 left",
                "DG left",
                "hippocampus left",
                "hippocampus",
            ],
            "basal_ganglia_proxy": [
                "caudate nucleus left",
                "putamen left",
                "globus pallidus left",
                "basal ganglia left",
                "basal ganglia",
                "striatum",
            ],
            "cerebellum_proxy": [
                "cerebellum left",
                "cerebellar cortex left",
                "cerebellum",
                "cerebellar cortex",
            ],
        }

        self.region_node_notes: Dict[str, str] = {
            "vta_proxy": (
                "Conservative mesencephalic dopamine-origin proxy for the ventral tegmental area."
            ),
            "nucleus_accumbens_proxy": (
                "Conservative ventral-striatal reinforcement proxy for nucleus accumbens-related reward drive."
            ),
            "amygdala": (
                "Affective salience and fear/psychosis coupling node within mesolimbic circuitry."
            ),
            "pfc_control": (
                "Conservative prefrontal executive-control proxy; lower simulated values indicate weaker top-down regulation."
            ),
            "hippocampus": (
                "Memory-sensitive and hypoxia-vulnerable node relevant to amnesia and severe overdose injury."
            ),
            "basal_ganglia_proxy": (
                "Conservative deep-gray proxy for psychomotor, movement, and hypoxic injury vulnerability."
            ),
            "cerebellum_proxy": (
                "Conservative cerebellar proxy for severe hypoxic-ischemic injury burden."
            ),
        }

        self.input_nodes: Dict[str, str] = {
            "acute_intoxication_load": (
                "Overall acute pharmacologic burden of the unknown psychoactive exposure."
            ),
            "stimulant_dopamine_drive": (
                "Stimulant-like capacity of the substance to amplify mesolimbic dopamine signaling."
            ),
            "glutamate_gaba_disruption": (
                "Excitatory-inhibitory imbalance via glutamate excess and/or reduced GABAergic braking."
            ),
            "nmda_antagonist_load": (
                "Ketamine/PCP-like NMDA receptor antagonism producing dissociation and psychotomimetic effects."
            ),
            "respiratory_depressant_load": (
                "Opioid/sedative-like load creating risk of respiratory depression and downstream anoxia."
            ),
            "prior_substance_history": (
                "Repeated prior exposure shaping tolerance, sensitization, and altered reactivity."
            ),
            "genetic_vulnerability": (
                "Broad inherited liability affecting reward sensitivity, psychosis vulnerability, and toxic response."
            ),
            "stress_epigenetic_vulnerability": (
                "Stress-linked epigenetic susceptibility amplifying enduring neuroadaptive responses to medications."
            ),
            "medical_stabilization": (
                "Supportive stabilization and airway-protective intervention that can reduce severe downstream injury."
            ),
        }

        self.latent_nodes: Dict[str, str] = {
            "dopamine_surfeit": (
                "Excess dopaminergic signaling in mesolimbic/mesocortical reward circuitry."
            ),
            "reward_circuit_overdrive": (
                "Supraphysiologic recruitment of reward and reinforcement circuitry."
            ),
            "gabaergic_disinhibition": (
                "Loss of inhibitory restraint that permits excessive neuronal firing."
            ),
            "glutamatergic_excitotoxic_pressure": (
                "Excitatory overdrive raising seizure and neurotoxic risk."
            ),
            "nmda_antagonist_dissociation": (
                "Dissociative psychotomimetic state linked to NMDA blockade."
            ),
            "sensitization_liability": (
                "Reverse-tolerance process producing exaggerated stimulant/psychotic responses with repeated exposure."
            ),
            "epigenetic_neuroadaptation": (
                "Enduring molecular adaptation involving transcriptional, phosphorylation, and epigenetic change."
            ),
            "d2_supersensitivity_liability": (
                "D2-linked supersensitivity burden contributing to psychosis and movement disturbance."
            ),
            "prefrontal_control_failure": (
                "Reduced executive regulation over reward, salience, and perception."
            ),
            "global_cerebral_functional_disruption": (
                "Widespread pharmacologic disturbance of cerebral function, conceptually akin to diaschisis-like depression."
            ),
            "hypoxic_ischemic_burden": (
                "Secondary anoxic-ischemic injury burden from severe respiratory depression."
            ),
        }

        self.symptom_nodes: Dict[str, str] = {
            "euphoria_psychomotor_activation": (
                "Euphoria, heightened energy, alertness, and psychomotor activation."
            ),
            "acute_psychosis": (
                "Paranoia, delusions, hallucinations, and psychotic decompensation."
            ),
            "dissociation_amnesia": (
                "Depersonalization, derealization, and memory disruption."
            ),
            "seizure_risk": (
                "Risk of convulsive hypersynchronous neuronal discharge."
            ),
            "altered_consciousness": (
                "Global impairment of consciousness, perception, or mental status."
            ),
            "movement_disorder_risk": (
                "Psychomotor and movement-abnormality risk linked to dopaminergic supersensitivity and basal ganglia burden."
            ),
            "compulsive_medication_seeking_pressure": (
                "Incentive-sensitized pressure toward compulsive medication seeking and reinforcement."
            ),
            "hypoxic_neurologic_injury_risk": (
                "Risk of persistent neurologic injury after severe respiratory compromise."
            ),
        }

        self.edge_table: List[Dict[str, str]] = [
            {
                "source": "acute_intoxication_load",
                "target": "global_cerebral_functional_disruption",
                "relation": "produces widespread functional brain disruption in acute intoxication",
                "ousi_change": "increased",
            },
            {
                "source": "stimulant_dopamine_drive",
                "target": "dopamine_surfeit",
                "relation": "amplifies mesolimbic dopamine release",
                "ousi_change": "increased",
            },
            {
                "source": "stimulant_dopamine_drive",
                "target": "reward_circuit_overdrive",
                "relation": "drives euphoric and reinforcing circuit activation",
                "ousi_change": "increased",
            },
            {
                "source": "glutamate_gaba_disruption",
                "target": "glutamatergic_excitotoxic_pressure",
                "relation": "raises excitatory neurotoxic and seizure pressure",
                "ousi_change": "increased",
            },
            {
                "source": "glutamate_gaba_disruption",
                "target": "gabaergic_disinhibition",
                "relation": "reduces inhibitory restraint on neuronal firing",
                "ousi_change": "increased",
            },
            {
                "source": "nmda_antagonist_load",
                "target": "nmda_antagonist_dissociation",
                "relation": "produces dissociation and psychotomimetic effects via NMDA blockade",
                "ousi_change": "increased",
            },
            {
                "source": "respiratory_depressant_load",
                "target": "hypoxic_ischemic_burden",
                "relation": "raises anoxic-ischemic injury risk after respiratory depression",
                "ousi_change": "increased",
            },
            {
                "source": "prior_substance_history",
                "target": "sensitization_liability",
                "relation": "loads reverse-tolerance and exaggerated later responses",
                "ousi_change": "increased",
            },
            {
                "source": "prior_substance_history",
                "target": "epigenetic_neuroadaptation",
                "relation": "leaves enduring molecular and synaptic adaptations",
                "ousi_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "sensitization_liability",
                "relation": "raises trait vulnerability to atypical reward and psychosis responses",
                "ousi_change": "increased",
            },
            {
                "source": "genetic_vulnerability",
                "target": "dopamine_surfeit",
                "relation": "modulates vulnerability to excessive dopaminergic response",
                "ousi_change": "increased",
            },
            {
                "source": "stress_epigenetic_vulnerability",
                "target": "epigenetic_neuroadaptation",
                "relation": "amplifies stress- and medication-linked enduring transcriptional change",
                "ousi_change": "increased",
            },
            {
                "source": "dopamine_surfeit",
                "target": "reward_circuit_overdrive",
                "relation": "feeds mesolimbic reinforcement and wanting",
                "ousi_change": "increased",
            },
            {
                "source": "dopamine_surfeit",
                "target": "acute_psychosis",
                "relation": "promotes psychotic symptoms when excessive",
                "ousi_change": "increased",
            },
            {
                "source": "reward_circuit_overdrive",
                "target": "nucleus_accumbens_proxy",
                "relation": "loads ventral-striatal reinforcement circuitry",
                "ousi_change": "increased",
            },
            {
                "source": "dopamine_surfeit",
                "target": "vta_proxy",
                "relation": "reflects mesencephalic dopaminergic circuit recruitment",
                "ousi_change": "increased",
            },
            {
                "source": "dopamine_surfeit",
                "target": "amygdala",
                "relation": "heightens affective salience and threat-laden psychosis coupling",
                "ousi_change": "increased",
            },
            {
                "source": "glutamatergic_excitotoxic_pressure",
                "target": "seizure_risk",
                "relation": "drives hypersynchronous discharge and toxic seizure liability",
                "ousi_change": "increased",
            },
            {
                "source": "gabaergic_disinhibition",
                "target": "seizure_risk",
                "relation": "permits uncontrolled excitation and convulsive activity",
                "ousi_change": "increased",
            },
            {
                "source": "nmda_antagonist_dissociation",
                "target": "dissociation_amnesia",
                "relation": "produces depersonalization, derealization, and memory disruption",
                "ousi_change": "increased",
            },
            {
                "source": "sensitization_liability",
                "target": "d2_supersensitivity_liability",
                "relation": "supports longer-lasting dopaminergic supersensitivity",
                "ousi_change": "increased",
            },
            {
                "source": "epigenetic_neuroadaptation",
                "target": "sensitization_liability",
                "relation": "stabilizes exaggerated future stimulant and psychotic responses",
                "ousi_change": "increased",
            },
            {
                "source": "d2_supersensitivity_liability",
                "target": "acute_psychosis",
                "relation": "sustains psychosis vulnerability beyond the immediate medication effect",
                "ousi_change": "increased",
            },
            {
                "source": "d2_supersensitivity_liability",
                "target": "movement_disorder_risk",
                "relation": "raises risk of movement abnormalities",
                "ousi_change": "increased",
            },
            {
                "source": "sensitization_liability",
                "target": "compulsive_medication_seeking_pressure",
                "relation": "supports compulsive wanting and medication-seeking pressure",
                "ousi_change": "increased",
            },
            {
                "source": "reward_circuit_overdrive",
                "target": "compulsive_medication_seeking_pressure",
                "relation": "reinforces incentive salience and wanting",
                "ousi_change": "increased",
            },
            {
                "source": "prefrontal_control_failure",
                "target": "pfc_control",
                "relation": "reduces top-down regulatory control",
                "ousi_change": "decreased",
            },
            {
                "source": "prefrontal_control_failure",
                "target": "acute_psychosis",
                "relation": "weakens executive regulation of aberrant salience and perception",
                "ousi_change": "increased",
            },
            {
                "source": "global_cerebral_functional_disruption",
                "target": "altered_consciousness",
                "relation": "produces diffuse impairment in consciousness and mental status",
                "ousi_change": "increased",
            },
            {
                "source": "global_cerebral_functional_disruption",
                "target": "hippocampus",
                "relation": "burdens memory-sensitive medial temporal function",
                "ousi_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_burden",
                "target": "hippocampus",
                "relation": "injures a highly hypoxia-vulnerable memory structure",
                "ousi_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_burden",
                "target": "basal_ganglia_proxy",
                "relation": "burdens deep-gray structures vulnerable to anoxic injury",
                "ousi_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_burden",
                "target": "cerebellum_proxy",
                "relation": "burdens cerebellar tissue vulnerable to severe anoxia",
                "ousi_change": "increased",
            },
            {
                "source": "hippocampus",
                "target": "dissociation_amnesia",
                "relation": "adds memory disruption when vulnerable or injured",
                "ousi_change": "increased",
            },
            {
                "source": "basal_ganglia_proxy",
                "target": "movement_disorder_risk",
                "relation": "contributes to psychomotor and movement abnormalities",
                "ousi_change": "increased",
            },
            {
                "source": "cerebellum_proxy",
                "target": "hypoxic_neurologic_injury_risk",
                "relation": "adds burden to severe neurologic injury after overdose",
                "ousi_change": "increased",
            },
            {
                "source": "respiratory_depressant_load",
                "target": "altered_consciousness",
                "relation": "can depress consciousness through respiratory compromise",
                "ousi_change": "increased",
            },
            {
                "source": "hypoxic_ischemic_burden",
                "target": "hypoxic_neurologic_injury_risk",
                "relation": "raises persistent neurologic injury risk after anoxia",
                "ousi_change": "increased",
            },
            {
                "source": "medical_stabilization",
                "target": "global_cerebral_functional_disruption",
                "relation": "can blunt severe downstream cerebral destabilization",
                "ousi_change": "decreased",
            },
            {
                "source": "medical_stabilization",
                "target": "hypoxic_ischemic_burden",
                "relation": "can reduce progression to severe hypoxic injury",
                "ousi_change": "decreased",
            },
        ]

        self.region_objects: Dict[str, Any] = {}
        self.receptors: Dict[str, pd.DataFrame] = {}
        self.genes: Dict[str, pd.DataFrame] = {}
        self.connectivity_profiles: Dict[str, pd.DataFrame] = {}

        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()
        self._pmap: Optional[Any] = None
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
        generic_penalty = 1 if name in {
            "amygdala",
            "hippocampus",
            "prefrontal cortex",
            "basal ganglia",
            "cerebellum",
            "midbrain",
            "striatum",
        } else 0
        proxy_penalty = 1 if any(token in name for token in ["cortex", "brain", "lobe"]) and "area" not in name else 0
        return (left_bonus, right_penalty, generic_penalty, proxy_penalty)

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
                matches = sorted(matches, key=self._region_rank)
                return matches[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        seen = set()
        for region in sorted(self._julich_matches(keyword), key=self._region_rank):
            record = (
                self._name_of(region),
                getattr(region, "identifier", None),
                getattr(getattr(region, "parcellation", None), "name", ""),
            )
            if record in seen:
                continue
            seen.add(record)
            rows.append(
                {
                    "name": record[0],
                    "identifier": record[1],
                    "parcellation": record[2],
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
        centroid_xyz = tuple(float(x) for x in centroid) if centroid is not None else None
        volume_mm3 = getattr(main, "volume", None)
        return centroid_xyz, (float(volume_mm3) if volume_mm3 is not None else None)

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
                )
                return out.reset_index(drop=True)
            return df.reset_index(drop=True)
        return pd.DataFrame()

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix

        feats = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        if not feats:
            self._connectivity_matrix = pd.DataFrame()
            return self._connectivity_matrix

        compound = next(
            (
                f
                for f in feats
                if str(getattr(f, "cohort", "")).lower() == self.connectivity_cohort.lower()
            ),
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
            first = compound[0]
            first_data = getattr(first, "data", None)
            if isinstance(first_data, pd.DataFrame):
                self._connectivity_matrix = first_data.copy()
                return self._connectivity_matrix
        except Exception:
            pass

        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        region_name = self._name_of(region)
        region_id = getattr(region, "identifier", None)

        exact = [x for x in labels if self._name_of(x) == region_name]
        if exact:
            return exact[0]

        if region_id is not None:
            id_matches = [x for x in labels if getattr(x, "identifier", None) == region_id]
            if id_matches:
                return id_matches[0]

        rn = region_name.lower()
        fuzzy = [
            x
            for x in labels
            if rn in self._name_of(x).lower() or self._name_of(x).lower() in rn
        ]
        if fuzzy:
            return fuzzy[0]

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
            series = matrix.loc[label] if axis == "index" else matrix[label]
            df = pd.DataFrame(
                {
                    "connected_region": [self._name_of(idx) for idx in series.index],
                    "value": pd.to_numeric(series.values, errors="coerce"),
                }
            )
            df = df[df["connected_region"] != region.name]
            df = df.dropna(subset=["value"]).sort_values("value", ascending=False)
            return df.head(max_rows).reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def circuit_connectivity(self) -> pd.DataFrame:
        """Return a compact pairwise connectivity view for resolved circuit nodes."""
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        keys = list(self.region_objects.keys())
        for i, src_key in enumerate(keys):
            src = self.region_objects[src_key]
            src_label = self._match_region_label(list(matrix.index), src)
            if src_label is None:
                src_label = self._match_region_label(list(matrix.columns), src)
            if src_label is None:
                continue

            for dst_key in keys[i + 1 :]:
                dst = self.region_objects[dst_key]
                dst_label = self._match_region_label(list(matrix.columns), dst)
                if dst_label is None:
                    dst_label = self._match_region_label(list(matrix.index), dst)
                if dst_label is None:
                    continue

                value = None
                try:
                    value = matrix.loc[src_label, dst_label]
                except Exception:
                    try:
                        value = matrix.loc[dst_label, src_label]
                    except Exception:
                        value = None
                if value is None:
                    continue
                try:
                    value = float(value)
                except Exception:
                    continue

                rows.append(
                    {
                        "source_key": src_key,
                        "source_region": self._name_of(src),
                        "target_key": dst_key,
                        "target_region": self._name_of(dst),
                        "value": value,
                    }
                )

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("value", ascending=False).reset_index(drop=True)

    def build(
        self,
        gene_panel: Sequence[str] = DEFAULT_OUSI_GENE_PANEL,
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
            note = self.region_node_notes.get(key, "Atlas-backed circuit node or conservative proxy.")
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
                        "node_type": "region",
                        "description": f"{note} Unresolved in this runtime.",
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
                    "description": note,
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

    def region_mask(self, node_key: str) -> Any:
        """Return a regional mask if the node resolved to an atlas region."""
        region = self.region_objects.get(node_key)
        if region is None:
            return None

        space_candidates = [self.assignment_space, self.assignment_space_spec, self.space, self.space_spec]
        for space in space_candidates:
            try:
                return region.get_regional_mask(space)
            except Exception:
                continue
        return None

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """
        Probabilistically assign an MNI coordinate to Julich regions.

        Uses a statistical/probabilistic parcellation map when available.
        """
        if len(xyz) != 3:
            raise ValueError("xyz must contain exactly three coordinates.")

        if self._pmap is None:
            try:
                with siibra.QUIET:
                    self._pmap = siibra.get_map(
                        parcellation=self.parcellation_spec,
                        space=self.assignment_space_spec,
                        maptype="statistical",
                    )
            except Exception:
                with siibra.QUIET:
                    self._pmap = self.atlas.get_map(
                        space=self.assignment_space,
                        parcellation=self.parcellation,
                        maptype="statistical",
                    )

        point = siibra.Point(tuple(float(v) for v in xyz), space=self.assignment_space_spec)
        with siibra.QUIET:
            assignments = self._pmap.assign(point)

        if isinstance(assignments, pd.DataFrame):
            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in assignments.columns:
                    return assignments.sort_values(candidate, ascending=False).reset_index(drop=True)
            return assignments.reset_index(drop=True)

        try:
            df = pd.DataFrame(assignments)
            for candidate in ("map value", "correlation", "intersection over union"):
                if candidate in df.columns:
                    return df.sort_values(candidate, ascending=False).reset_index(drop=True)
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    def simulate(
        self,
        acute_intoxication_load: float = 0.60,
        stimulant_dopamine_drive: float = 0.50,
        glutamate_gaba_disruption: float = 0.45,
        nmda_antagonist_load: float = 0.20,
        respiratory_depressant_load: float = 0.15,
        prior_substance_history: float = 0.40,
        genetic_vulnerability: float = 0.40,
        stress_epigenetic_vulnerability: float = 0.35,
        medical_stabilization: float = 0.00,
    ) -> Dict[str, pd.Series]:
        """
        Run a transparent one-pass simulation on normalized 0..1 inputs.

        High values indicate more dysregulation / burden, except for pfc_control,
        where higher values indicate relatively preserved top-down regulation.

        In keeping with the chapter, acute intoxication is modeled primarily as a
        functional disruption process, while severe respiratory depression can add a
        separate hypoxic-injury pathway.
        """
        inputs = pd.Series(
            {
                "acute_intoxication_load": self._clip01(acute_intoxication_load),
                "stimulant_dopamine_drive": self._clip01(stimulant_dopamine_drive),
                "glutamate_gaba_disruption": self._clip01(glutamate_gaba_disruption),
                "nmda_antagonist_load": self._clip01(nmda_antagonist_load),
                "respiratory_depressant_load": self._clip01(respiratory_depressant_load),
                "prior_substance_history": self._clip01(prior_substance_history),
                "genetic_vulnerability": self._clip01(genetic_vulnerability),
                "stress_epigenetic_vulnerability": self._clip01(stress_epigenetic_vulnerability),
                "medical_stabilization": self._clip01(medical_stabilization),
            },
            name="value",
        )

        dopamine_surfeit = self._clip01(
            0.50 * inputs["stimulant_dopamine_drive"]
            + 0.20 * inputs["acute_intoxication_load"]
            + 0.15 * inputs["prior_substance_history"]
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.05 * inputs["stress_epigenetic_vulnerability"]
        )

        reward_circuit_overdrive = self._clip01(
            0.45 * dopamine_surfeit
            + 0.20 * inputs["stimulant_dopamine_drive"]
            + 0.15 * inputs["acute_intoxication_load"]
            + 0.10 * inputs["prior_substance_history"]
            + 0.10 * inputs["genetic_vulnerability"]
        )

        gabaergic_disinhibition = self._clip01(
            0.50 * inputs["glutamate_gaba_disruption"]
            + 0.15 * inputs["acute_intoxication_load"]
            + 0.15 * inputs["stimulant_dopamine_drive"]
            + 0.10 * inputs["prior_substance_history"]
            + 0.10 * inputs["stress_epigenetic_vulnerability"]
        )

        glutamatergic_excitotoxic_pressure = self._clip01(
            0.45 * inputs["glutamate_gaba_disruption"]
            + 0.15 * inputs["stimulant_dopamine_drive"]
            + 0.15 * inputs["acute_intoxication_load"]
            + 0.15 * gabaergic_disinhibition
            + 0.10 * inputs["stress_epigenetic_vulnerability"]
        )

        nmda_antagonist_dissociation = self._clip01(
            0.65 * inputs["nmda_antagonist_load"]
            + 0.15 * inputs["acute_intoxication_load"]
            + 0.10 * dopamine_surfeit
            + 0.10 * inputs["genetic_vulnerability"]
        )

        sensitization_liability = self._clip01(
            0.35 * inputs["prior_substance_history"]
            + 0.20 * dopamine_surfeit
            + 0.15 * inputs["stress_epigenetic_vulnerability"]
            + 0.15 * inputs["genetic_vulnerability"]
            + 0.15 * reward_circuit_overdrive
        )

        epigenetic_neuroadaptation = self._clip01(
            0.35 * inputs["prior_substance_history"]
            + 0.25 * inputs["stress_epigenetic_vulnerability"]
            + 0.20 * sensitization_liability
            + 0.10 * inputs["genetic_vulnerability"]
            + 0.10 * inputs["acute_intoxication_load"]
        )

        d2_supersensitivity_liability = self._clip01(
            0.45 * sensitization_liability
            + 0.25 * dopamine_surfeit
            + 0.15 * inputs["prior_substance_history"]
            + 0.15 * epigenetic_neuroadaptation
        )

        prefrontal_control_failure = self._clip01(
            0.30 * dopamine_surfeit
            + 0.20 * nmda_antagonist_dissociation
            + 0.20 * inputs["acute_intoxication_load"]
            + 0.15 * glutamatergic_excitotoxic_pressure
            + 0.15 * epigenetic_neuroadaptation
            - 0.15 * inputs["medical_stabilization"]
        )

        global_cerebral_functional_disruption = self._clip01(
            0.30 * inputs["acute_intoxication_load"]
            + 0.20 * nmda_antagonist_dissociation
            + 0.20 * inputs["respiratory_depressant_load"]
            + 0.15 * glutamatergic_excitotoxic_pressure
            + 0.15 * prefrontal_control_failure
            - 0.15 * inputs["medical_stabilization"]
        )

        hypoxic_ischemic_burden = self._clip01(
            0.55 * inputs["respiratory_depressant_load"]
            + 0.20 * global_cerebral_functional_disruption
            + 0.15 * inputs["acute_intoxication_load"]
            + 0.10 * inputs["prior_substance_history"]
            - 0.35 * inputs["medical_stabilization"]
        )

        latents = pd.Series(
            {
                "dopamine_surfeit": dopamine_surfeit,
                "reward_circuit_overdrive": reward_circuit_overdrive,
                "gabaergic_disinhibition": gabaergic_disinhibition,
                "glutamatergic_excitotoxic_pressure": glutamatergic_excitotoxic_pressure,
                "nmda_antagonist_dissociation": nmda_antagonist_dissociation,
                "sensitization_liability": sensitization_liability,
                "epigenetic_neuroadaptation": epigenetic_neuroadaptation,
                "d2_supersensitivity_liability": d2_supersensitivity_liability,
                "prefrontal_control_failure": prefrontal_control_failure,
                "global_cerebral_functional_disruption": global_cerebral_functional_disruption,
                "hypoxic_ischemic_burden": hypoxic_ischemic_burden,
            },
            name="value",
        )

        pfc_load = self._clip01(
            0.60 * prefrontal_control_failure
            + 0.20 * global_cerebral_functional_disruption
            + 0.20 * nmda_antagonist_dissociation
        )

        regional_state = pd.Series(
            {
                "vta_proxy": self._clip01(
                    0.55 * dopamine_surfeit
                    + 0.20 * reward_circuit_overdrive
                    + 0.15 * sensitization_liability
                    + 0.10 * inputs["acute_intoxication_load"]
                ),
                "nucleus_accumbens_proxy": self._clip01(
                    0.50 * reward_circuit_overdrive
                    + 0.25 * dopamine_surfeit
                    + 0.15 * d2_supersensitivity_liability
                    + 0.10 * inputs["prior_substance_history"]
                ),
                "amygdala": self._clip01(
                    0.45 * dopamine_surfeit
                    + 0.20 * nmda_antagonist_dissociation
                    + 0.20 * global_cerebral_functional_disruption
                    + 0.15 * inputs["stress_epigenetic_vulnerability"]
                ),
                "pfc_control": self._clip01(1.0 - pfc_load),
                "hippocampus": self._clip01(
                    0.45 * global_cerebral_functional_disruption
                    + 0.35 * hypoxic_ischemic_burden
                    + 0.20 * nmda_antagonist_dissociation
                ),
                "basal_ganglia_proxy": self._clip01(
                    0.35 * d2_supersensitivity_liability
                    + 0.30 * dopamine_surfeit
                    + 0.20 * hypoxic_ischemic_burden
                    + 0.15 * glutamatergic_excitotoxic_pressure
                ),
                "cerebellum_proxy": self._clip01(
                    0.50 * hypoxic_ischemic_burden
                    + 0.30 * global_cerebral_functional_disruption
                    + 0.20 * inputs["acute_intoxication_load"]
                ),
            },
            name="value",
        )

        euphoria_psychomotor_activation = self._clip01(
            0.35 * regional_state["nucleus_accumbens_proxy"]
            + 0.25 * regional_state["vta_proxy"]
            + 0.25 * dopamine_surfeit
            + 0.15 * prefrontal_control_failure
        )

        acute_psychosis = self._clip01(
            0.30 * dopamine_surfeit
            + 0.20 * d2_supersensitivity_liability
            + 0.20 * regional_state["amygdala"]
            + 0.15 * nmda_antagonist_dissociation
            + 0.15 * (1.0 - regional_state["pfc_control"])
        )

        dissociation_amnesia = self._clip01(
            0.45 * nmda_antagonist_dissociation
            + 0.25 * global_cerebral_functional_disruption
            + 0.15 * regional_state["hippocampus"]
            + 0.15 * (1.0 - regional_state["pfc_control"])
        )

        seizure_risk = self._clip01(
            0.45 * glutamatergic_excitotoxic_pressure
            + 0.25 * gabaergic_disinhibition
            + 0.15 * global_cerebral_functional_disruption
            + 0.15 * inputs["acute_intoxication_load"]
        )

        altered_consciousness = self._clip01(
            0.35 * global_cerebral_functional_disruption
            + 0.25 * inputs["respiratory_depressant_load"]
            + 0.15 * nmda_antagonist_dissociation
            + 0.15 * hypoxic_ischemic_burden
            + 0.10 * regional_state["hippocampus"]
        )

        movement_disorder_risk = self._clip01(
            0.40 * d2_supersensitivity_liability
            + 0.30 * regional_state["basal_ganglia_proxy"]
            + 0.20 * dopamine_surfeit
            + 0.10 * hypoxic_ischemic_burden
        )

        compulsive_medication_seeking_pressure = self._clip01(
            0.35 * reward_circuit_overdrive
            + 0.25 * sensitization_liability
            + 0.20 * d2_supersensitivity_liability
            + 0.20 * regional_state["nucleus_accumbens_proxy"]
        )

        hypoxic_neurologic_injury_risk = self._clip01(
            0.50 * hypoxic_ischemic_burden
            + 0.20 * inputs["respiratory_depressant_load"]
            + 0.15 * regional_state["hippocampus"]
            + 0.10 * regional_state["basal_ganglia_proxy"]
            + 0.05 * regional_state["cerebellum_proxy"]
        )

        symptoms = pd.Series(
            {
                "euphoria_psychomotor_activation": euphoria_psychomotor_activation,
                "acute_psychosis": acute_psychosis,
                "dissociation_amnesia": dissociation_amnesia,
                "seizure_risk": seizure_risk,
                "altered_consciousness": altered_consciousness,
                "movement_disorder_risk": movement_disorder_risk,
                "compulsive_medication_seeking_pressure": compulsive_medication_seeking_pressure,
                "hypoxic_neurologic_injury_risk": hypoxic_neurologic_injury_risk,
            },
            name="value",
        )

        phenotypes = pd.Series(
            {
                "stimulant_like_intoxication": self._clip01(
                    (
                        euphoria_psychomotor_activation
                        + acute_psychosis
                        + dopamine_surfeit
                    )
                    / 3.0
                ),
                "psychosis_vulnerable_intoxication": self._clip01(
                    (
                        acute_psychosis
                        + d2_supersensitivity_liability
                        + (1.0 - regional_state["pfc_control"])
                    )
                    / 3.0
                ),
                "dissociative_intoxication": self._clip01(
                    (
                        dissociation_amnesia
                        + nmda_antagonist_dissociation
                        + altered_consciousness
                    )
                    / 3.0
                ),
                "seizure_excitotoxicity_profile": self._clip01(
                    (
                        seizure_risk
                        + glutamatergic_excitotoxic_pressure
                        + gabaergic_disinhibition
                    )
                    / 3.0
                ),
                "hypoxic_overdose_profile": self._clip01(
                    (
                        altered_consciousness
                        + hypoxic_neurologic_injury_risk
                        + inputs["respiratory_depressant_load"]
                    )
                    / 3.0
                ),
                "sensitized_response_profile": self._clip01(
                    (
                        compulsive_medication_seeking_pressure
                        + sensitization_liability
                        + epigenetic_neuroadaptation
                    )
                    / 3.0
                ),
            },
            name="value",
        )

        return {
            "inputs": inputs,
            "latents": latents,
            "regional_state": regional_state,
            "symptoms": symptoms,
            "phenotypes": phenotypes,
        }


if __name__ == "__main__":  # pragma: no cover - example usage
    try:
        model = OtherUnknownSubstanceIntoxicationModel()
    except ImportError as exc:
        print(exc)
        raise SystemExit(1)

    print("Building Other (or Unknown) Substance Intoxication scaffold...\n")
    bundle = model.build(connectivity_rows=10)

    print("NODES")
    print(bundle["nodes"][["key", "node_type", "atlas_region", "feature_summary"]].to_string(index=False))

    print("\nEDGES")
    print(bundle["edges"][["source", "target", "relation", "ousi_change"]].to_string(index=False))

    if "amygdala" in bundle["receptors"] and not bundle["receptors"]["amygdala"].empty:
        print("\nAMYGDALA RECEPTOR FINGERPRINT (head)")
        print(bundle["receptors"]["amygdala"].head().to_string(index=False))

    if "hippocampus" in bundle["genes"] and not bundle["genes"]["hippocampus"].empty:
        print("\nHIPPOCAMPUS GENE SUMMARY (head)")
        print(bundle["genes"]["hippocampus"].head().to_string(index=False))

    if not bundle["circuit_connectivity"].empty:
        print("\nCIRCUIT CONNECTIVITY")
        print(bundle["circuit_connectivity"].head(20).to_string(index=False))

    print("\nSIMULATION EXAMPLE")
    sim = model.simulate(
        acute_intoxication_load=0.85,
        stimulant_dopamine_drive=0.80,
        glutamate_gaba_disruption=0.55,
        nmda_antagonist_load=0.30,
        respiratory_depressant_load=0.20,
        prior_substance_history=0.60,
        genetic_vulnerability=0.45,
        stress_epigenetic_vulnerability=0.50,
        medical_stabilization=0.35,
    )
    for name, series in sim.items():
        print(f"\n{name.upper()}")
        print(series.sort_values(ascending=False).to_string())

    # Example coordinate assignment:
    # print(model.assign_mni_point((-12, 10, -8)).head())
