# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Chapter 53 Adjustment Disorders: atlas-grounded mechanistic research scaffold.

Extraction worksheet: current life stressor, biological diathesis, developmental
programming and coping/support -> HPA/SAM, epigenetic stress sensitization,
serotonin, norepinephrine, dopamine, inflammation and BDNF/plasticity -> amygdala,
hippocampus, ACC and PFC/OFC regulation -> anxiety, depression, anhedonia, somatic,
cognitive, sleep and adaptation burdens -> descriptive phenotype summaries.
The book names ACC, PFC, mPFC and OFC at systems level. ACC subdivisions and the
frontopolar PFC parcel are explicit proxies. Chemistry remains latent biology.
Early-life programming and biological diathesis aggregate developmental/lifespan
vulnerability. Coping represents social buffering, reappraisal and relaxation;
it does not estimate a medication effect or prescribe treatment.

The chapter explicitly reports sparse direct AD neurobiology and extrapolation
from stress, depression, anxiety and PTSD. This normalized, one-pass scaffold
preserves chapter directions and uses hand-specified skill-range coefficients,
following local prolonged-grief/PTSD examples. No patient dataset or numerical
book calibration exists. Scores are dimensionless burdens, not probabilities,
measured cortisol/BDNF, tissue volume loss, diagnosis or clinical severity.
Atlas features are optional reference evidence, never fitted simulator weights.
No temporal recovery or diagnostic timeline is simulated. Default CLI mode is
fully numerical/offline; --atlas requests siibra reference evidence and reports
unresolved parcels, missing features and query failures in diagnostics.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Optional import is deferred until the caller asks for atlas evidence.
siibra = None

MODEL_METADATA = {
    "version": "chapter-skill-remake-2026-10-12",
    "chapter_number": 53,
    "chapter_file": "053_adjustment_disorders.md",
    "calibration_status": "Chapter-derived, example-tuned; not empirically fitted",
    "coefficient_basis": "Manual skill ranges: major 0.30-0.45, moderate 0.15-0.25, weak 0.05-0.10, protective -0.10 to -0.25; equal-weight phenotype summaries.",
    "reference_models": ["prolonged_grief_disorder_model.py", "PosttraumaticStressDisorderModel.py"],
    "evidence_scope": "Chapter 53 explicitly reports sparse direct Adjustment Disorder biology. Most mechanisms extrapolate stress, depression, anxiety and PTSD evidence. Atlas reference features do not calibrate the simulator.",
    "source_chapter": "chapters/053_adjustment_disorders.md",
    "skill": "create-comp-neuro-code-SKILL.md",
    "assumptions": [
        "Current life_stressor multiplicatively expresses vulnerability; this gate is an assumed diathesis-stress interaction, not fitted kinetics.",
        "Coping aggregates adaptive control, relaxation and support; protective coefficients are not measured treatment effects.",
        "Regional state is modeled functional burden, not measured activation, volume loss or receptor abundance.",
        "Epigenetic susceptibility is a persistent trait proxy; no stress gives zero modeled current symptoms, not a clinical recovery prediction.",
        "ACC subdivisions and frontopolar PFC are labelled functional proxies for systems-level chapter anatomy.",
    ],
    "sources": ["https://doi.org/10.1002/9780470515167.ch81", "https://doi.org/10.1073/pnas.1415191111", "https://doi.org/10.1016/j.ynstr.2015.06.001"],
}

# Candidate expression panel, not validated AD biomarkers. BDNF/HTR1A restore
# the chapter's plasticity/serotonin mechanisms. Other entries are explicitly
# candidate system anchors, not disorder-specific causal genetic associations.
DEFAULT_GENE_PANEL = ["NR3C1", "FKBP5", "CRH", "CRHR1", "SLC6A4", "HTR1A",
    "SLC6A2", "DBH", "ADRA2A", "DRD2", "SLC6A3", "COMT", "MAOA", "BDNF",
    "IL1B", "IL6", "TNF"]


class AdjustmentDisorderModel:
    """Chapter-grounded research scaffold; optional siibra reference evidence."""

    def __init__(self, atlas_spec: str = "human", parcellation_spec: str = "julich",
                 space_spec: str = "icbm 2009c asym", connectivity_cohort: str = "HCP",
                 enable_atlas: bool = False) -> None:
        self.atlas = self.parcellation = self.space = None
        self.parcellation_spec = parcellation_spec
        self.space_spec = space_spec
        self.assignment_space = "mni152"
        self.connectivity_cohort = connectivity_cohort
        self.diagnostics = []
        self.connectivity_source = {}
        if enable_atlas:
            global siibra
            try:
                import siibra as siibra_module
                siibra = siibra_module
                self.atlas = siibra.atlases.get(atlas_spec)
                self.parcellation = (self.atlas.get_parcellation(parcellation_spec)
                    if hasattr(self.atlas, "get_parcellation") else self.atlas.parcellations.get(parcellation_spec))
                self.space = (self.atlas.get_space(space_spec)
                    if hasattr(self.atlas, "get_space") else self.atlas.spaces.get(space_spec))
            except Exception as exc:
                self.atlas = self.parcellation = self.space = None
                self._diagnostic("atlas_initialization", "unavailable", exc)
                warnings.warn("Atlas initialization failed; numerical simulation remains available.")
        else:
            self._diagnostic("atlas_initialization", "skipped", "Offline mode; enable_atlas=True requests reference data.")
        self.region_candidates = {
            "amygdala": ["LB (Amygdala) left", "CM (Amygdala) left", "SF (Amygdala) left", "amygdala left", "amygdala"],
            "hippocampus": ["CA1 (Hippocampus) left", "CA1 left", "DG left", "CA3 left", "hippocampus left", "hippocampus"],
            "pacc": ["Area p32 (pACC) left", "Area p32 left", "p32 left", "pACC"],
            "sacc": ["Area s32 (sACC) left", "Area s32 left", "s32 left", "sACC"],
            "acc": ["Area 33 (ACC) left", "Area p24ab left", "Area a24pr left", "anterior cingulate cortex left", "ACC"],
            "pfc": ["Area Fp2 (FPole) left", "Area Fp1 (FPole) left", "Area Fp2 left", "Area Fp1 left", "frontopolar left"],
            "ofc": ["Area Fo4 (OFC) left", "Area Fo3 (OFC) left", "Area Fo4 left", "Area Fo3 left", "orbitofrontal left", "orbitofrontal"],
        }
        self.region_descriptions = {
            "amygdala": "Threat-reactivity burden; representative left amygdala subdivision.",
            "hippocampus": "Stress/plasticity contextual-memory burden; representative left subfield.",
            "pacc": "pACC proxy for chapter-level ACC/PFC emotional regulation.",
            "sacc": "sACC proxy for chapter-level ACC affective regulation.",
            "acc": "Representative ACC subdivision: emotion/pain integration and conflict monitoring.",
            "pfc": "Frontopolar parcel proxy for broadly described prefrontal/medial-PFC control, not full mPFC coverage.",
            "ofc": "Representative OFC parcel proxy for chapter-level top-down emotional control.",
        }
        self.input_nodes = {
            "life_stressor": "Current identifiable psychosocial stressor or its continuing consequences.",
            "biological_diathesis": "Broad affective/anxiety, temperamental and biological vulnerability; no AD genetic test is implied.",
            "early_life_programming": "Developmental adversity and acquired stress sensitization; not measured methylation.",
            "coping_resources": "Protective support, coping flexibility, adaptive regulation and autonomic relaxation.",
        }
        self.latent_nodes = {
            "epigenetic_susceptibility": "Early-life programming trait proxy, retained independently of current stress.",
            "stress_sensitization": "Stress-expressed diathesis/developmental vulnerability; assumed interaction gate.",
            "epigenetic_stress_embedding": "Stress-expressed epigenetic vulnerability burden, not a methylation measurement.",
            "hpa_axis_dysregulation": "Cortisol/CRH feedback and chronic stress-regulation burden, not cortisol concentration.",
            "sam_axis_hyperarousal": "Sympathetic-adrenomedullary fight-or-flight burden.",
            "noradrenergic_arousal": "Catecholamine arousal/vigilance pressure.",
            "serotonergic_affective_dysregulation": "Hypothesized stress-linked mood/anxiety regulation burden.",
            "dopamine_reward_dysregulation": "Stress-related motivation/reward burden, not dopamine abundance.",
            "inflammatory_signalling": "Stress-associated cytokine/sickness-behavior burden.",
            "bdnf_plasticity_burden": "Stress-associated loss of neurotrophic/plasticity support, not measured BDNF or tissue loss.",
            "frontolimbic_regulation_failure": "Stress/monoamine/plasticity pressure on top-down emotional regulation.",
        }
        self.symptom_nodes = {
            "anxious_arousal": "Stress-related worry, vigilance and physiological arousal.",
            "depressed_mood": "Stress-associated low mood burden.",
            "anhedonia": "Reduced reward engagement and motivation.",
            "somatic_distress": "Autonomic discomfort, fatigue and pain/interoceptive distress.",
            "executive_dyscontrol": "Planning, cognitive flexibility and problem-solving burden.",
            "emotional_overreactivity": "Heightened emotional reactivity with reduced regulation.",
            "poor_concentration": "Attention/contextual-memory burden.",
            "sleep_disturbance": "Arousal/mood-related sleep-disruption burden.",
            "impaired_adaptation": "Stress-associated failure to adapt; no diagnostic cutoff or timeline.",
        }
        self.phenotype_nodes = {
            "anxious_adjustment_profile": ["anxious_arousal", "emotional_overreactivity", "sleep_disturbance"],
            "depressive_adjustment_profile": ["depressed_mood", "anhedonia", "poor_concentration"],
            "somatic_adjustment_profile": ["somatic_distress", "sleep_disturbance", "poor_concentration"],
            "adaptation_failure_profile": ["impaired_adaptation", "executive_dyscontrol", "emotional_overreactivity"],
        }
        self.edge_table = self._make_edges()
        self.region_objects = {}
        self.receptors = {}
        self.genes = {}
        self.connectivity_profiles = {}
        self.nodes_df = pd.DataFrame()
        self.edges_df = pd.DataFrame()
        self._pmap = None
        self._connectivity_matrix = None

    def _diagnostic(self, operation: str, status: str, detail: Any) -> None:
        row = {"operation": operation, "status": status, "detail": str(detail)}
        if row not in self.diagnostics:
            self.diagnostics.append(row)

    @staticmethod
    def _quiet():
        return getattr(siibra, "QUIET", nullcontext())

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    def _make_edges(self) -> List[Dict[str, Any]]:
        # Literal coefficients mirror simulate. Gate annotations distinguish
        # multiplicative diathesis-stress assumptions from additive parents.
        parents = {'stress_sensitization': [('biological_diathesis', 0.4, 'life_stressor gate'),
                                  ('early_life_programming', 0.35, 'life_stressor gate')],
         'epigenetic_stress_embedding': [('epigenetic_susceptibility', 0.4, 'life_stressor gate'),
                                         ('stress_sensitization', 0.25, ''),
                                         ('coping_resources', -0.1, '')],
         'hpa_axis_dysregulation': [('life_stressor', 0.4, ''),
                                    ('stress_sensitization', 0.25, ''),
                                    ('epigenetic_stress_embedding', 0.15, ''),
                                    ('coping_resources', -0.15, '')],
         'sam_axis_hyperarousal': [('life_stressor', 0.4, ''),
                                   ('stress_sensitization', 0.25, ''),
                                   ('hpa_axis_dysregulation', 0.15, ''),
                                   ('coping_resources', -0.15, '')],
         'noradrenergic_arousal': [('sam_axis_hyperarousal', 0.45, ''),
                                   ('stress_sensitization', 0.2, ''),
                                   ('life_stressor', 0.2, ''),
                                   ('coping_resources', -0.1, '')],
         'serotonergic_affective_dysregulation': [('stress_sensitization', 0.35, ''),
                                                  ('hpa_axis_dysregulation', 0.25, ''),
                                                  ('epigenetic_stress_embedding', 0.15, ''),
                                                  ('life_stressor', 0.1, ''),
                                                  ('coping_resources', -0.1, '')],
         'inflammatory_signalling': [('life_stressor', 0.4, ''),
                                     ('hpa_axis_dysregulation', 0.25, ''),
                                     ('stress_sensitization', 0.2, ''),
                                     ('coping_resources', -0.1, '')],
         'dopamine_reward_dysregulation': [('hpa_axis_dysregulation', 0.35, ''),
                                           ('stress_sensitization', 0.25, ''),
                                           ('life_stressor', 0.2, ''),
                                           ('inflammatory_signalling', 0.1, ''),
                                           ('coping_resources', -0.1, '')],
         'bdnf_plasticity_burden': [('hpa_axis_dysregulation', 0.4, ''),
                                    ('epigenetic_stress_embedding', 0.2, ''),
                                    ('inflammatory_signalling', 0.15, ''),
                                    ('life_stressor', 0.1, ''),
                                    ('coping_resources', -0.1, '')],
         'frontolimbic_regulation_failure': [('bdnf_plasticity_burden', 0.35, ''),
                                             ('noradrenergic_arousal', 0.25, ''),
                                             ('serotonergic_affective_dysregulation', 0.2, ''),
                                             ('hpa_axis_dysregulation', 0.1, ''),
                                             ('coping_resources', -0.15, '')],
         'hippocampus': [('bdnf_plasticity_burden', 0.4, ''),
                         ('hpa_axis_dysregulation', 0.25, ''),
                         ('epigenetic_stress_embedding', 0.15, '')],
         'pfc': [('frontolimbic_regulation_failure', 0.4, ''),
                 ('bdnf_plasticity_burden', 0.25, ''),
                 ('hpa_axis_dysregulation', 0.15, '')],
         'ofc': [('frontolimbic_regulation_failure', 0.4, ''),
                 ('serotonergic_affective_dysregulation', 0.25, ''),
                 ('bdnf_plasticity_burden', 0.15, '')],
         'pacc': [('frontolimbic_regulation_failure', 0.4, ''),
                  ('hpa_axis_dysregulation', 0.25, ''),
                  ('serotonergic_affective_dysregulation', 0.15, '')],
         'sacc': [('serotonergic_affective_dysregulation', 0.4, ''),
                  ('inflammatory_signalling', 0.25, ''),
                  ('frontolimbic_regulation_failure', 0.15, '')],
         'acc': [('inflammatory_signalling', 0.4, ''),
                 ('frontolimbic_regulation_failure', 0.25, ''),
                 ('noradrenergic_arousal', 0.15, '')],
         'amygdala': [('noradrenergic_arousal', 0.4, ''),
                      ('life_stressor', 0.25, ''),
                      ('pfc', 0.15, ''),
                      ('pacc', 0.1, ''),
                      ('ofc', 0.1, '')],
         'anxious_arousal': [('noradrenergic_arousal', 0.4, ''),
                             ('amygdala', 0.25, ''),
                             ('sam_axis_hyperarousal', 0.2, ''),
                             ('pacc', 0.1, '')],
         'depressed_mood': [('serotonergic_affective_dysregulation', 0.4, ''),
                            ('sacc', 0.25, ''),
                            ('inflammatory_signalling', 0.2, ''),
                            ('dopamine_reward_dysregulation', 0.1, '')],
         'anhedonia': [('dopamine_reward_dysregulation', 0.45, ''),
                       ('inflammatory_signalling', 0.25, ''),
                       ('serotonergic_affective_dysregulation', 0.15, ''),
                       ('pfc', 0.1, '')],
         'somatic_distress': [('inflammatory_signalling', 0.35, ''),
                              ('sam_axis_hyperarousal', 0.25, ''),
                              ('acc', 0.2, ''),
                              ('noradrenergic_arousal', 0.1, '')],
         'executive_dyscontrol': [('pfc', 0.45, ''), ('hippocampus', 0.25, ''), ('acc', 0.2, '')],
         'emotional_overreactivity': [('amygdala', 0.4, ''),
                                      ('pacc', 0.25, ''),
                                      ('ofc', 0.2, ''),
                                      ('sacc', 0.1, '')],
         'poor_concentration': [('hippocampus', 0.4, ''),
                                ('pfc', 0.25, ''),
                                ('noradrenergic_arousal', 0.2, '')],
         'sleep_disturbance': [('noradrenergic_arousal', 0.35, ''),
                               ('sam_axis_hyperarousal', 0.25, ''),
                               ('serotonergic_affective_dysregulation', 0.2, ''),
                               ('inflammatory_signalling', 0.1, '')],
         'impaired_adaptation': [('executive_dyscontrol', 0.35, ''),
                                 ('emotional_overreactivity', 0.25, ''),
                                 ('anhedonia', 0.2, ''),
                                 ('poor_concentration', 0.1, ''),
                                 ('coping_resources', -0.1, '')]}
        relations = {
            "hpa_axis_dysregulation": "Stress/vulnerability load CRH-glucocorticoid feedback regulation",
            "sam_axis_hyperarousal": "Stress-system burden increases sympathetic fight-or-flight pressure",
            "noradrenergic_arousal": "Stress/SAM burden increases vigilance and catecholamine arousal",
            "serotonergic_affective_dysregulation": "Stress vulnerability plausibly disrupts mood/anxiety regulation",
            "dopamine_reward_dysregulation": "Stress/immune burden plausibly weakens reward engagement",
            "inflammatory_signalling": "Stress/immune activation supplies sickness-behavior pressure",
            "bdnf_plasticity_burden": "Stress burden plausibly reduces neurotrophic/plasticity support",
            "frontolimbic_regulation_failure": "Stress chemistry and plasticity burden weaken top-down regulation",
            "amygdala": "Arousal and reduced regulatory inhibition increase threat-reactivity burden",
            "hippocampus": "Glucocorticoid/plasticity pressure impairs contextual memory and stress regulation",
            "pfc": "Stress/plasticity burden impairs prefrontal control and planning",
            "ofc": "Affective/regulatory burden impairs OFC top-down emotional regulation",
            "pacc": "Stress/affective burden impairs representative ACC regulatory support",
            "sacc": "Mood/immune burden impairs representative ACC affective regulation",
            "acc": "Inflammatory/regulatory burden disrupts pain, emotion and conflict integration",
            "stress_sensitization": "Current stress expresses diathesis/developmental susceptibility (assumed gate)",
            "epigenetic_stress_embedding": "Current stress expresses epigenetic susceptibility burden",
        }
        edges = []
        for target, entries in parents.items():
            section = "Brain Structure and Function" if target in self.region_candidates or target == "frontolimbic_regulation_failure" else "Neurobiological Systems"
            if target in {"stress_sensitization", "epigenetic_stress_embedding", "bdnf_plasticity_burden"}:
                section = "Genetic and Molecular Basis"
            for source, weight, interaction in entries:
                edges.append({"source": source, "target": target, "weight": weight,
                    "relation": "Coping/social/relaxation resources buffer burden" if weight < 0 else relations.get(target, "Chapter-derived mechanistic parent contributes to symptom burden"),
                    "ad_change": "protective reduction" if weight < 0 else "increased burden",
                    "interaction": interaction, "chapter_section": "Treatment Mechanisms" if weight < 0 else section,
                    "weight_basis": "manually specified skill-range weight; not measured effect",
                    "evidence_status": "chapter-derived hypothesis; mostly adjacent-disorder extrapolation"})
        edges.extend([
            {"source":"early_life_programming", "target":"epigenetic_susceptibility", "relation":"Persistent trait proxy preserves input", "ad_change":"increased susceptibility", "weight":None, "chapter_section":"Developmental Neurobiology"},
            {"source":"life_stressor", "target":"stress_sensitization", "relation":"Assumed multiplicative gate of diathesis and developmental vulnerability", "ad_change":"stress expression", "weight":None, "chapter_section":"Genetic and Molecular Basis"},
            {"source":"life_stressor", "target":"epigenetic_stress_embedding", "relation":"Assumed multiplicative gate of susceptibility parent", "ad_change":"stress expression", "weight":None, "chapter_section":"Genetic and Molecular Basis"},
            {"source":"hippocampus", "target":"hpa_axis_dysregulation", "relation":"Conceptual feedback: impaired contextual support may weaken HPA feedback; NOT iterated numerically", "ad_change":"conceptual feedback", "weight":None, "chapter_section":"Brain Structure and Function"},
        ])
        for phenotype, members in self.phenotype_nodes.items():
            for member in members:
                edges.append({"source":member, "target":phenotype, "relation":"Equal-weight descriptive summary; not clinical subtype classification", "ad_change":"summary", "weight":None, "chapter_section":"Introduction"})
        return edges

    @staticmethod
    def _clip01(x: float) -> float:
        value = float(x)
        if not np.isfinite(value):
            raise ValueError("Normalized model values must be finite numbers.")
        return max(0.0, min(1.0, round(value, 4)))

    @staticmethod
    def _name_of(obj: Any) -> str:
        return str(getattr(obj, "name", obj))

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
        if siibra is None or self.atlas is None or concept is None:
            return []
        failures = []
        for modality in modalities:
            try:
                with self._quiet():
                    features = list(siibra.features.get(concept, modality, **kwargs))
                if features:
                    return features
            except Exception as exc:
                failures.append(f"{self._name_of(modality)}: {exc}")
        self._diagnostic(f"features:{self._name_of(concept)}:{self._name_of(modalities[-1])}",
            "unavailable" if failures else "empty", "; ".join(failures) or "No matching reference features returned.")
        return []

    def _julich_matches(self, query: str) -> List[Any]:
        if self.atlas is None or self.parcellation is None:
            return []
        try:
            matches = self.atlas.find_regions(query, all_versions=False,
                filter_children=False, find_topmost=False)
        except Exception as exc:
            self._diagnostic(f"region_search:{query}", "unavailable", exc)
            return []
        out = []
        for region in matches:
            parcellation = getattr(region, "parcellation", None)
            if "julich" not in self._name_of(parcellation).lower():
                continue
            if (parcellation is self.parcellation or
                self._name_of(parcellation) == self._name_of(self.parcellation)):
                out.append(region)
        return out

    def _region_rank(self, region: Any, preferred_hemi: Optional[str] = None) -> Tuple[int, int, int, int, str]:
        name = self._name_of(region).lower()
        if preferred_hemi == "right":
            hemi_bonus = 0 if "right" in name else 1
            opposite_penalty = 1 if "left" in name else 0
        else:
            hemi_bonus = 0 if "left" in name else 1
            opposite_penalty = 1 if "right" in name else 0
        specific = any(token in name for token in ("area", "ca1", "ca3", "dg", "lb", "cm", "sf"))
        generic_penalty = 0 if specific else 1
        parcellation = self._name_of(getattr(region, "parcellation", None)).lower()
        julich_penalty = 0 if "julich" in parcellation else 1
        return (hemi_bonus, generic_penalty, julich_penalty, opposite_penalty, name)

    def _resolve_region(self, candidates: Sequence[str]) -> Optional[Any]:
        if self.atlas is None or self.parcellation is None:
            return None
        for candidate in candidates:
            for lookup in (
                lambda: self.atlas.get_region(candidate, parcellation=self.parcellation),
                lambda: self.parcellation.get_region(candidate),
            ):
                try:
                    region = lookup()
                    if region is not None:
                        return region
                except Exception:
                    pass
            matches = self._julich_matches(candidate)
            if matches:
                hemisphere = self._preferred_hemi(candidate)
                return sorted(matches, key=lambda region: self._region_rank(region, hemisphere))[0]
        return None

    def suggest_regions(self, keyword: str, limit: int = 25) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        seen = set()
        preferred_hemi = self._preferred_hemi(keyword)
        matches = self._julich_matches(keyword)
        for region in sorted(matches, key=lambda r: self._region_rank(r, preferred_hemi)):
            row = (
                self._name_of(region),
                getattr(region, "identifier", getattr(region, "id", None)),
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
        return pd.DataFrame(rows, columns=["name", "identifier", "parcellation"]).head(max(0, int(limit)))

    def _spatial_props_list(self, region: Any) -> List[Any]:
        try:
            props = region.spatial_props(space=self.space)
        except Exception as exc:
            self._diagnostic(f"spatial:{self._name_of(region)}", "unavailable", exc)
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
        properties = self._spatial_props_list(region)
        if not properties:
            return None, None
        def volume(component):
            try:
                value = float(getattr(component, "volume", 0.0))
                return value if np.isfinite(value) else 0.0
            except (TypeError, ValueError):
                return 0.0
        main = max(properties, key=volume)
        xyz = self._coerce_xyz(getattr(main, "centroid", None))
        if xyz is not None and not all(np.isfinite(xyz)):
            xyz = None
        size = volume(main)
        return xyz, size if size > 0 else None

    def _receptor_table(self, region: Any) -> pd.DataFrame:
        for feature in self._safe_features_any(region, self._modality_candidates("receptor")):
            try:
                table = feature.data
                if not isinstance(table, pd.DataFrame) or table.empty:
                    continue
                table = table.copy().reset_index()
                return table.rename(columns={"index": "receptor"}) if "receptor" not in table.columns else table
            except Exception as exc:
                self._diagnostic(f"receptor_data:{self._name_of(region)}", "unavailable", exc)
        return pd.DataFrame()

    def _gene_table(self, region: Any, genes: Sequence[str]) -> pd.DataFrame:
        tables = []
        for feature in self._safe_features_any(region, self._modality_candidates("gene"), gene=list(genes)):
            try:
                table = feature.data
                if not isinstance(table, pd.DataFrame) or table.empty:
                    continue
                table = table.copy().rename(columns={column: str(column).lower() for column in table.columns})
                if "gene" not in table.columns:
                    gene = getattr(feature, "gene", None)
                    if gene is not None:
                        table["gene"] = self._name_of(gene)
                tables.append(table)
            except Exception as exc:
                self._diagnostic(f"gene_data:{self._name_of(region)}", "unavailable", exc)
        if not tables:
            return pd.DataFrame()
        table = pd.concat(tables, ignore_index=True)
        if {"gene", "level", "zscore"}.issubset(table.columns):
            for column in ("level", "zscore"):
                table[column] = pd.to_numeric(table[column], errors="coerce")
            return table.groupby("gene", dropna=False).agg(
                level_mean=("level", "mean"), level_std=("level", "std"),
                probe_count=("level", "count"), zscore_mean=("zscore", "mean"),
                zscore_std=("zscore", "std")).reset_index().sort_values("gene")
        return table

    def _get_connectivity_matrix(self) -> pd.DataFrame:
        if self._connectivity_matrix is not None:
            return self._connectivity_matrix
        features = self._safe_features_any(self.parcellation, self._modality_candidates("connectivity"))
        matching = [feature for feature in features
            if str(getattr(feature, "cohort", "")).casefold() == self.connectivity_cohort.casefold()]
        if features and not matching:
            self._diagnostic("connectivity_cohort", "unavailable",
                f"Requested {self.connectivity_cohort}; available: {[getattr(feature, 'cohort', None) for feature in features]}")
        for compound in matching:
            # Compound .data is typically an aggregate; cf[0].data is an element.
            # Source identity is recorded, never mistaken for patient fitting.
            candidates = [(compound, "compound.data")]
            try:
                candidates.append((compound[0], "compound[0].data"))
            except Exception:
                pass
            for element, access in candidates:
                try:
                    matrix = element.data
                    if isinstance(matrix, pd.DataFrame) and not matrix.empty:
                        self._connectivity_matrix = matrix.copy()
                        self.connectivity_source = {"cohort": self.connectivity_cohort,
                            "access": access, "feature": self._name_of(compound),
                            "element": self._name_of(element),
                            "interpretation": "Reference streamline counts; no directed causal inference or clinical calibration."}
                        return self._connectivity_matrix
                except Exception as exc:
                    self._diagnostic(f"connectivity_data:{access}", "unavailable", exc)
        self._connectivity_matrix = pd.DataFrame()
        return self._connectivity_matrix

    @staticmethod
    def _normalize_label(text: Any) -> str:
        value = str(text).lower()
        for ch in "()[],;:-_/":
            value = value.replace(ch, " ")
        return " ".join(value.split())

    def _match_region_label(self, labels: Sequence[Any], region: Any) -> Optional[Any]:
        name = self._name_of(region).casefold()
        identifier = str(getattr(region, "id", getattr(region, "identifier", ""))).casefold()
        for label in labels:
            value = self._name_of(label).casefold()
            label_identifier = str(getattr(label, "id", getattr(label, "identifier", label))).casefold()
            if value == name or (identifier and label_identifier == identifier):
                return label
        normalized = self._normalize_label(name)
        exact = [label for label in labels if self._normalize_label(self._name_of(label)) == normalized]
        if len(exact) == 1:
            return exact[0]
        fuzzy = []
        generic = {"area", "insula", "amygdala", "hippocampus", "striatum", "basal ganglia", "cingulate", "anterior cingulate cortex", "prefrontal cortex"}
        for label in labels:
            value = self._normalize_label(self._name_of(label))
            anatomy = " ".join(word for word in value.split() if word not in {"left", "right", "lh", "rh"})
            if len(value) < 5 or not anatomy or anatomy in generic or not any(character.isalpha() for character in value):
                continue
            if ("left" in normalized and "right" in value) or ("right" in normalized and "left" in value):
                continue
            if normalized in value or value in normalized:
                fuzzy.append(label)
        # Ambiguous labels remain missing; do not substitute another hemisphere.
        return fuzzy[0] if len(fuzzy) == 1 else None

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
        columns = ["source_key", "source_region", "target_key", "target_region",
            "mean_streamline_count", "n_matrix_directions"]
        matrix = self._get_connectivity_matrix()
        if matrix.empty:
            return pd.DataFrame(columns=columns)
        resolved = {key: region for key, region in self.region_objects.items() if region is not None}
        rows = []
        keys = list(resolved)
        for index, source in enumerate(keys):
            for target in keys[index + 1:]:
                values = []
                for left, right in ((source, target), (target, source)):
                    row = self._match_region_label(list(matrix.index), resolved[left])
                    column = self._match_region_label(list(matrix.columns), resolved[right])
                    if row is None or column is None:
                        continue
                    value = self._lookup_connectivity_value(matrix, row, column)
                    if value is not None:
                        values.append(value)
                if values:
                    rows.append({"source_key": source, "source_region": self._name_of(resolved[source]),
                        "target_key": target, "target_region": self._name_of(resolved[target]),
                        "mean_streamline_count": round(sum(values) / len(values), 6),
                        "n_matrix_directions": len(values)})
        # Directions within one reference matrix are not independent subjects.
        return pd.DataFrame(rows, columns=columns)

    def build(self, gene_panel: Sequence[str] = DEFAULT_GENE_PANEL,
              connectivity_rows: int = 15) -> Dict[str, Any]:
        nodes = []
        self.region_objects.clear()
        for node_type, definitions in (("input", self.input_nodes),
            ("latent_biology", self.latent_nodes), ("symptom", self.symptom_nodes),
            ("phenotype", {key: "Equal-weight summary of " + ", ".join(members)
                for key, members in self.phenotype_nodes.items()})):
            for key, description in definitions.items():
                nodes.append({"key": key, "label": key.replace("_", " ").title(),
                    "node_type": node_type, "description": description, "is_proxy": False,
                    "atlas_region": None, "region_identifier": None,
                    "centroid_mni": None, "volume_mm3": None, "feature_summary": None})
        for key, candidates in self.region_candidates.items():
            region = self._resolve_region(candidates)
            centroid, volume = (None, None)
            self.region_objects[key] = region
            if region is None:
                self.receptors[key] = pd.DataFrame()
                self.genes[key] = pd.DataFrame()
                self.connectivity_profiles[key] = pd.DataFrame(columns=["connected_region", "value"])
                status = "skipped" if self.atlas is None else "unresolved"
                self._diagnostic(f"region:{key}", status, "; ".join(candidates))
            else:
                centroid, volume = self._main_component(region)
                self.receptors[key] = self._receptor_table(region)
                self.genes[key] = self._gene_table(region, gene_panel)
                self.connectivity_profiles[key] = self._connectivity_profile(region, connectivity_rows)
                status = "resolved"
            availability = {"receptor_available": not self.receptors[key].empty,
                "gene_available": not self.genes[key].empty,
                "connectivity_available": not self.connectivity_profiles[key].empty}
            nodes.append({"key": key, "label": key.upper() if region is None else self._name_of(region),
                "node_type": "region", "description": self.region_descriptions[key],
                "is_proxy": key in {"pfc", "ofc", "pacc", "sacc", "acc"},
                "atlas_status": status, "atlas_region": None if region is None else self._name_of(region),
                "region_identifier": None if region is None else getattr(region, "identifier", getattr(region, "id", None)),
                "centroid_mni": centroid, "volume_mm3": volume, **availability,
                "feature_summary": status + "; " + "; ".join(f"{label}={value}" for label, value in availability.items())})
        self.nodes_df = pd.DataFrame(nodes)
        self.edges_df = pd.DataFrame(self.edge_table)
        circuit = self.circuit_connectivity()
        return {"nodes": self.nodes_df, "edges": self.edges_df, "regions": self.region_objects,
            "receptors": self.receptors, "genes": self.genes,
            "connectivity_profiles": self.connectivity_profiles, "circuit_connectivity": circuit,
            "diagnostics": pd.DataFrame(self.diagnostics), "connectivity_source": dict(self.connectivity_source),
            "metadata": dict(MODEL_METADATA)}

    def region_mask(self, node_key: str, maptype: str = "labelled") -> Any:
        region = self.region_objects.get(node_key)
        if region is None:
            self._diagnostic(f"mask:{node_key}", "unresolved", "Call build in atlas mode and inspect resolution.")
            return None
        try:
            return region.get_regional_mask(space=self.space, maptype=maptype)
        except Exception as exc:
            self._diagnostic(f"mask:{node_key}", "unavailable", exc)
            return None

    def assign_mni_point(self, xyz: Sequence[float]) -> pd.DataFrame:
        """Optional probabilistic Julich assignment in MNI152 statistical map."""
        if siibra is None or self.atlas is None:
            self._diagnostic("mni_assignment", "unavailable", "Atlas mode is required.")
            return pd.DataFrame()
        try:
            if self._pmap is None:
                with self._quiet():
                    try:
                        self._pmap = siibra.get_map(parcellation=self.parcellation,
                            space=self.assignment_space, maptype="statistical")
                    except (AttributeError, TypeError):
                        self._pmap = self.atlas.get_map(parcellation=self.parcellation,
                            space=self.assignment_space, maptype="statistical")
            point = siibra.Point(tuple(float(value) for value in xyz), space=self.assignment_space)
            with self._quiet():
                assignments = self._pmap.assign(point)
            for column in ("map value", "correlation", "intersection over union"):
                if column in assignments.columns:
                    return assignments.sort_values(column, ascending=False)
            return assignments
        except Exception as exc:
            self._diagnostic("mni_assignment", "unavailable", exc)
            return pd.DataFrame()

    def simulate(self, life_stressor: float = 0.75,
                 biological_diathesis: float = 0.50,
                 early_life_programming: float = 0.40,
                 coping_resources: float = 0.30) -> Dict[str, pd.Series]:
        """Chapter 53's hypothesized adaptation biology as normalized burden.

        Inputs are clipped 0..1 and every stage is rounded to four decimals.
        Major .30-.45, moderate .15-.25, weak .05-.10 and protective -.10 to
        -.25 weights are manually specified skill/example tuning, NOT empirical
        calibration, probabilities or measured treatment effects. Current
        stress multiplicatively expresses diathesis/programming: an explicit
        modeling assumption. Epigenetic susceptibility is a trait; zero modeled
        current symptoms does not predict clinical recovery. Regions are burden
        proxies. Atlas features are not used to fit or rescale these outputs.
        """
        stress = self._clip01(life_stressor)
        diathesis = self._clip01(biological_diathesis)
        early = self._clip01(early_life_programming)
        coping = self._clip01(coping_resources)
        inputs = pd.Series({"life_stressor": stress, "biological_diathesis": diathesis,
            "early_life_programming": early, "coping_resources": coping}, name="inputs", dtype=float)
        # Input -> latent biology; gate only current stress expression, preserving
        # the upstream trait. All protective terms subtract as the skill requires.
        susceptibility = early
        sensitization = self._clip01(stress * (.40 * diathesis + .35 * early))
        embedding = self._clip01(.40 * stress * susceptibility + .25 * sensitization - .10 * coping)
        hpa = self._clip01(.40 * stress + .25 * sensitization + .15 * embedding - .15 * coping)
        sam = self._clip01(.40 * stress + .25 * sensitization + .15 * hpa - .15 * coping)
        noradrenaline = self._clip01(.45 * sam + .20 * sensitization + .20 * stress - .10 * coping)
        serotonin = self._clip01(.35 * sensitization + .25 * hpa + .15 * embedding + .10 * stress - .10 * coping)
        inflammation = self._clip01(.40 * stress + .25 * hpa + .20 * sensitization - .10 * coping)
        dopamine = self._clip01(.35 * hpa + .25 * sensitization + .20 * stress + .10 * inflammation - .10 * coping)
        bdnf = self._clip01(.40 * hpa + .20 * embedding + .15 * inflammation + .10 * stress - .10 * coping)
        frontolimbic = self._clip01(.35 * bdnf + .25 * noradrenaline + .20 * serotonin + .10 * hpa - .15 * coping)
        latents = pd.Series({"epigenetic_susceptibility": susceptibility,
            "stress_sensitization": sensitization, "epigenetic_stress_embedding": embedding,
            "hpa_axis_dysregulation": hpa, "sam_axis_hyperarousal": sam,
            "noradrenergic_arousal": noradrenaline, "serotonergic_affective_dysregulation": serotonin,
            "inflammatory_signalling": inflammation, "dopamine_reward_dysregulation": dopamine,
            "bdnf_plasticity_burden": bdnf, "frontolimbic_regulation_failure": frontolimbic}, name="latents", dtype=float)
        # Biology -> regional burden. Reduced inhibition is a positive burden;
        # evaluate PFC/ACC/OFC before amygdala, without numerical feedback loops.
        hippocampus = self._clip01(.40 * bdnf + .25 * hpa + .15 * embedding)
        pfc = self._clip01(.40 * frontolimbic + .25 * bdnf + .15 * hpa)
        ofc = self._clip01(.40 * frontolimbic + .25 * serotonin + .15 * bdnf)
        pacc = self._clip01(.40 * frontolimbic + .25 * hpa + .15 * serotonin)
        sacc = self._clip01(.40 * serotonin + .25 * inflammation + .15 * frontolimbic)
        acc = self._clip01(.40 * inflammation + .25 * frontolimbic + .15 * noradrenaline)
        amygdala = self._clip01(.40 * noradrenaline + .25 * stress + .15 * pfc + .10 * pacc + .10 * ofc)
        regional_state = pd.Series({"amygdala": amygdala, "hippocampus": hippocampus,
            "pacc": pacc, "sacc": sacc, "acc": acc, "pfc": pfc, "ofc": ofc}, name="regional_state", dtype=float)
        # Regions/biology -> symptoms, restoring sleep and concentration pathways
        # explicitly named by the source chapter.
        anxious = self._clip01(.40 * noradrenaline + .25 * amygdala + .20 * sam + .10 * pacc)
        depressed = self._clip01(.40 * serotonin + .25 * sacc + .20 * inflammation + .10 * dopamine)
        anhedonia = self._clip01(.45 * dopamine + .25 * inflammation + .15 * serotonin + .10 * pfc)
        somatic = self._clip01(.35 * inflammation + .25 * sam + .20 * acc + .10 * noradrenaline)
        executive = self._clip01(.45 * pfc + .25 * hippocampus + .20 * acc)
        emotional = self._clip01(.40 * amygdala + .25 * pacc + .20 * ofc + .10 * sacc)
        concentration = self._clip01(.40 * hippocampus + .25 * pfc + .20 * noradrenaline)
        sleep = self._clip01(.35 * noradrenaline + .25 * sam + .20 * serotonin + .10 * inflammation)
        adaptation = self._clip01(.35 * executive + .25 * emotional + .20 * anhedonia + .10 * concentration - .10 * coping)
        symptoms = pd.Series({"anxious_arousal": anxious, "depressed_mood": depressed,
            "anhedonia": anhedonia, "somatic_distress": somatic, "executive_dyscontrol": executive,
            "emotional_overreactivity": emotional, "poor_concentration": concentration,
            "sleep_disturbance": sleep, "impaired_adaptation": adaptation}, name="symptoms", dtype=float)
        # Descriptive equal means; no clinical thresholds or artificial rescaling.
        phenotypes = pd.Series({"anxious_adjustment_profile": self._clip01(self._mean([anxious, emotional, sleep])),
            "depressive_adjustment_profile": self._clip01(self._mean([depressed, anhedonia, concentration])),
            "somatic_adjustment_profile": self._clip01(self._mean([somatic, sleep, concentration])),
            "adaptation_failure_profile": self._clip01(self._mean([adaptation, executive, emotional]))}, name="phenotypes", dtype=float)
        return {"inputs": inputs, "latents": latents, "regional_state": regional_state,
            "symptoms": symptoms, "phenotypes": phenotypes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", action="store_true", help="Request live siibra reference features; default numerical mode is offline.")
    args = parser.parse_args()
    model = AdjustmentDisorderModel(enable_atlas=args.atlas)
    bundle = model.build()
    print(MODEL_METADATA["calibration_status"])
    for name in ("nodes", "edges", "circuit_connectivity", "diagnostics"):
        print(f"\n=== {name.upper()} ===")
        print(bundle[name].to_string(index=False) if not bundle[name].empty else "No reference data available.")
    for key in model.region_candidates:
        for kind in ("receptors", "genes", "connectivity_profiles"):
            print(f"\n=== {key}: {kind} ===")
            table = bundle[kind][key]
            print(table.head(12).to_string(index=False) if not table.empty else "No reference data retrieved; not assumed zero.")
    for name, series in model.simulate().items():
        print(f"\n=== {name.upper()} ===\n{series.to_string()}")
    # Optional atlas-mode exploration:
    # print(model.suggest_regions("prefrontal"))
    # print(model.assign_mni_point((-8, 34, 20)))
    # mask = model.region_mask("amygdala")
