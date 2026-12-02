# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only chapter and bibliography adapter for the local disorder library.

Mappings are explicit: no fuzzy match is used at runtime. The chapter filenames,
first headings, and model titles were compared when this manifest was created.
The generic Compulsive and Related Disorder scaffold maps to chapter 047, not
the distinct obsessive-compulsive disorder chapter 042. Short neurocognitive
model filenames map to their full "major or mild" etiology chapters.

Book chapter labels are removed from Markdown title headings for the website
and saved reports. The original files, scientific prose, and citation titles
remain unchanged. References are also extracted from the final bibliography
for a separate source list. This module does not validate the medical claims.
"""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import re

MODEL_DIR = Path(__file__).resolve().parents[1] / "Comp-Neuro-code"
CHAPTER_DIR = Path(os.environ.get(
    "BRAIN_CHAPTER_DIR",
    str(MODEL_DIR.parent / "chapters"),
)).expanduser()

# Exact filenames preserve parentheticals, singular/plural aliases, and source
# taxonomy. The .py.py Hoarding source is an existing duplicate model file.
CHAPTER_FILES = {
    'Acute-Stress-Disorder.py': '052_acute_stress_disorder.md',
    'Agoraphobia.py': '038_agoraphobia.md',
    'Alcohol-Withdrawal.py': '099_alcohol_withdrawal.md',
    'Anorexia-Nervosa.py': '066_anorexia_nervosa.md',
    'Antisocial-Personality-Disorder.py': '138_antisocial_personality_disorder.md',
    'Anxiety-Disorder-Due-to-Another-Medical-Condition.py': '041_anxiety_disorder_due_to_another_medical_condition.md',
    'Autism-Spectrum-Disorder.py': '006_autism_spectrum_disorder.md',
    'Avoidant-Personality-Disorder.py': '142_avoidant_personality_disorder.md',
    'Binge-Eating-Disorder.py': '068_binge-eating_disorder.md',
    'Bipolar-I-Disorder.py': '022_bipolar_i_disorder.md',
    'Bipolar-II-Disorder.py': '023_bipolar_ii_disorder.md',
    'Bipolar-and-Related-Disorder-Due-to-Another-Medical-Condition.py': '026_bipolar_and_related_disorder_due_to_another_medical_condition.md',
    'Body-Dysmorphic-Disorder.py': '043_body_dysmorphic_disorder.md',
    'Borderline-Personality-Disorder.py': '139_borderline_personality_disorder.md',
    'Brief-Psychotic-Disorder.py': '015_brief_psychotic_disorder.md',
    'Bulimia-Nervosa.py': '067_bulimia_nervosa.md',
    'Cannabis-Intoxication.py': '101_cannabis_intoxication.md',
    'Cannabis-Use-Disorder.py': '100_cannabis_use_disorder.md',
    'Cannabis-Withdrawal.py': '102_cannabis_withdrawal.md',
    'Catatonic-Disorder-Due-to-Another-Medical-Condition.py': '021_catatonic_disorder_due_to_another_medical_condition.md',
    'Central-Sleep-Apnea.py': '075_central_sleep_apnea.md',
    'Childhood-Onset-Fluency-Disorder-Stuttering.py': '004_childhood-onset_fluency_disorder_(stuttering).md',
    'Circadian-Rhythm-Sleep-Wake-Disorder.py': '077_circadian_rhythm_sleep-wake_disorders.md',
    'Compulsive-and-Related-Disorder.py': '047_compulsive_and_related_disorder.md',
    'Conduct-Disorder.py': '094_conduct_disorder.md',
    'Cyclothymic-Disorder.py': '024_cyclothymic_disorder.md',
    'DelayedEjaculationModel.py': '083_delayed_ejaculation.md',
    'Dissociative-Amnesia.py': '056_dissociative_amnesia.md',
    'ErectileDisorderModel.py': '084_erectile_disorder.md',
    'ExcoriationSkinPickingDisorderModel.py': '046_excoriation_(skin-picking)_disorder.md',
    'HoardingDisorderModel.py': '044_hoarding_disorder.md',
    'HoardingDisorderModel.py.py': '044_hoarding_disorder.md',
    'LanguageDisorderModel.py': '002_language_disorder.md',
    'LewyBodyDiseaseModel.py': '125_lewy_bodies.md',
    'NonRapidEyeMovementSleepArousalDisordersModel.py': '078_non–rapid_eye_movement_sleep_arousal_disorders.md',
    'ObsessiveCompulsiveRelatedDisorderDueToAnotherMedicalConditionModel.py': '048_obsessive-compulsive_and_related_disorder_due_to_another_medical_condition.md',
    'PosttraumaticStressDisorderModel.py': '051_posttraumatic_stress_disorder.md',
    'PrematureEjaculationModel.py': '089_premature_(early)_ejaculation.md',
    'SexualMasochismDisorderModel.py': '149_sexual_masochism_disorder.md',
    'SleepRelatedHypoventilationModel.py': '076_sleep-related_hypoventilation.md',
    'SocialPragmaticCommunicationDisorderModel.py': '005_social_(pragmatic)_communication_disorder.md',
    'adjustment-disorder.py': '053_adjustment_disorders.md',
    'alcohol_intoxication_siibra_model.py': '098_alcohol_intoxication.md',
    'alzheimers_disease_neurocognitive_disorder_model.py': '123_major_or_mild_neurocognitive_disorder_due_to_alzheimer’s_disease.md',
    'delirium_model.py': '121_delirium.md',
    'delusional_disorder_siibra_scaffold.py': '014_delusional_disorder.md',
    'dependent_personality_disorder_model.py': '143_dependent_personality_disorder.md',
    'depressive_disorder_due_to_another_medical_condition_model.py': '032_depressive_disorder_due_to_another_medical_condition.md',
    'developmental_coordination_disorder_model.py': '009_developmental_coordination_disorder.md',
    'disinhibited_social_engagement_disorder_model.py': '050_disinhibited_social_engagement_disorder.md',
    'disruptive_mood_dysregulation_disorder_model.py': '027_disruptive_mood_dysregulation_disorder.md',
    'dissociative_identity_disorder_siibra_model.py': '055_dissociative_identity_disorder.md',
    'encopresis_model.py': '070_encopresis.md',
    'enuresis_model.py': '069_enuresis.md',
    'exhibitionistic_disorder_model.py': '147_exhibitionistic_disorder.md',
    'factitious_disorder_imposed_on_another_model.py': '063_factitious_disorder_imposed_on_another.md',
    'factitious_disorder_siibra_scaffold.py': '062_factitious_disorder.md',
    'female_orgasmic_disorder_model.py': '085_female_orgasmic_disorder.md',
    'fetishistic_disorder_model.py': '152_fetishistic_disorder.md',
    'frotteuristic_disorder_model.py': '148_frotteuristic_disorder.md',
    'functional_neurological_symptom_disorder_siibra_model.py': '060_functional_neurological_symptom_disorder_(conversion_disorder).md',
    'gender_dysphoria_siibra_scaffold.py': '091_gender_dysphoria.md',
    'generalized_anxiety_disorder_siibra_model.py': '039_generalized_anxiety_disorder.md',
    'histrionic_personality_disorder_model.py': '140_histrionic_personality_disorder.md',
    'hypersomnolence_disorder_model.py': '072_hypersomnolence_disorder.md',
    'illness_anxiety_disorder_model.py': '059_illness_anxiety_disorder.md',
    'inhalant_intoxication_siibra_scaffold.py': '108_inhalant_intoxication.md',
    'inhalant_use_disorder_model.py': '107_inhalant_use_disorder.md',
    'insomnia_disorder_siibra_model.py': '071_insomnia_disorder.md',
    'intellectual_developmental_disorder_model.py': '001_intellectual_developmental_disorder_(intellectual_disability).md',
    'intermittent_explosive_disorder_model.py': '093_intermittent_explosive_disorder.md',
    'kleptomania_siibra_model.py': '096_kleptomania.md',
    'major_depressive_disorder_model.py': '028_major_depressive_disorder.md',
    'major_neurocognitive_disorder_siibra_scaffold.py': '122_major_neurocognitive_disorder.md',
    'major_or_mild_frontotemporal_neurocognitive_disorder_model.py': '124_major_or_mild_frontotemporal_neurocognitive_disorder.md',
    'major_or_mild_neurocognitive_disorder_due_to_hiv_infection_model.py': '129_major_or_mild_neurocognitive_disorder_due_to_hiv_infection.md',
    'major_or_mild_neurocognitive_disorder_due_to_huntingtons_disease_siibra_model.py': '132_major_or_mild_neurocognitive_disorder_due_to_huntington’s_disease.md',
    'male_hypoactive_sexual_desire_disorder_siibra_scaffold.py': '088_male_hypoactive_sexual_desire_disorder.md',
    'mild_neurocognitive_disorder_model.py': '128_mild_neurocognitive_disorder.md',
    'multiple_etiologies_neurocognitive_disorder_siibra_scaffold.py': '134_major_or_mild_neurocognitive_disorder_due_to_multiple_etiologies.md',
    'narcissistic_personality_disorder_siibra_model.py': '141_narcissistic_personality_disorder.md',
    'narcolepsy_model.py': '073_narcolepsy.md',
    'neurocognitive_disorder_due_to_another_medical_condition_model.py': '133_major_or_mild_neurocognitive_disorder_due_to_another_medical_condition.md',
    'nightmare_disorder_siibra_model.py': '079_nightmare_disorder.md',
    'obsessive_compulsive_disorder_model.py': '042_obsessive-compulsive_disorder.md',
    'obsessive_compulsive_personality_disorder_model.py': '144_obsessive-compulsive_personality_disorder.md',
    'obstructive_sleep_apnea_hypopnea_model.py': '074_obstructive_sleep_apnea_hypopnea.md',
    'opioid_intoxication_model.py': '110_opioid_intoxication.md',
    'opioid_use_disorder_siibra_model.py': '109_opioid_use_disorder.md',
    'opioid_withdrawal_model.py': '111_opioid_withdrawal.md',
    'oppositional_defiant_disorder_siibra_model.py': '092_oppositional_defiant_disorder.md',
    'other_hallucinogen_intoxication_model.py': '106_other_hallucinogen_intoxication.md',
    'other_hallucinogen_use_disorder_model.py': '104_other_hallucinogen_use_disorder.md',
    'other_or_unknown_substance_use_disorder_siibra_scaffold.py': '118_other_(or_unknown)_substance_use_disorder.md',
    'other_or_unknown_substance_withdrawal_model.py': '120_other_(or_unknown)_substance_withdrawal.md',
    'other_unknown_substance_intoxication_model.py': '119_other_(or_unknown)_substance_intoxication.md',
    'panic_disorder_model.py': '037_panic_disorder.md',
    'paranoid_personality_disorder_siibra_scaffold.py': '135_paranoid_personality_disorder.md',
    'parkinsons_disease_neurocognitive_disorder_siibra_model.py': '131_major_or_mild_neurocognitive_disorder_due_to_parkinson’s_disease.md',
    'pedophilic_disorder_siibra_model.py': '151_pedophilic_disorder.md',
    'persistent_depressive_disorder_siibra_model.py': '029_persistent_depressive_disorder.md',
    'persistent_tic_disorder_model.py': '012_persistent_(chronic)_motor_or_vocal_tic_disorder.md',
    'personality_change_due_to_another_medical_condition_model.py': '145_personality_change_due_to_another_medical_condition.md',
    'phencyclidine_intoxication_model.py': '105_phencyclidine_intoxication.md',
    'premenstrual_dysphoric_disorder_model.py': '030_premenstrual_dysphoric_disorder.md',
    'prion_disease_neurocognitive_disorder_model.py': '130_major_or_mild_neurocognitive_disorder_due_to_prion_disease.md',
    'prolonged_grief_disorder_model.py': '054_prolonged_grief_disorder.md',
    'provisional_tic_disorder_model.py': '013_provisional_tic_disorder.md',
    'psychological_factors_affecting_other_medical_conditions_model.py': '061_psychological_factors_affecting_other_medical_conditions.md',
    'psychotic_disorder_due_to_another_medical_condition_model.py': '020_psychotic_disorder_due_to_another_medicalcondition.md',
    'pyromania_model.py': '095_pyromania.md',
    'rapid_eye_movement_sleep_behavior_disorder_siibra_model.py': '080_rapid_eye_movement_sleep_behavior_disorder.md',
    'reactive_attachment_disorder_model.py': '049_reactive_attachment_disorder.md',
    'restless_legs_syndrome_siibra_model.py': '081_restless_legs_syndrome.md',
    'rumination_disorder_model.py': '064_rumination_disorder.md',
    'schizoaffective_disorder_siibra_scaffold.py': '018_schizoaffective_disorder.md',
    'schizoid_personality_disorder_model.py': '136_schizoid_personality_disorder.md',
    'schizophrenia_siibra_scaffold.py': '017_schizophrenia.md',
    'schizophreniform_disorder_model.py': '016_schizophreniform_disorder.md',
    'schizotypal_personality_disorder_siibra_scaffold.py': '137_schizotypal_personality_disorder.md',
    'sedative_hypnotic_or_anxiolytic_intoxication_siibra_model.py': '113_sedative,_hypnotic,_or_anxiolytic_intoxication.md',
    'sedative_hypnotic_or_anxiolytic_use_disorder_model.py': '112_sedative,_hypnotic,_or_anxiolytic_use_disorder.md',
    'selective_mutism_model.py': '034_selective_mutism.md',
    'separation_anxiety_disorder_siibra_model.py': '033_separation_anxiety_disorder.md',
    'sexual_sadism_disorder_model.py': '150_sexual_sadism_disorder.md',
    'social_anxiety_disorder_model.py': '036_social_anxiety_disorder.md',
    'somatic_symptom_disorder_model.py': '058_somatic_symptom_disorder.md',
    'specific_phobia_model.py': '035_specific_phobia.md',
    'speech_sound_disorder_model.py': '003_speech_sound_disorder.md',
    'stereotypic_movement_disorder_model.py': '010_stereotypic_movement_disorder.md',
    'stimulant_intoxication_model.py': '115_stimulant_intoxication.md',
    'stimulant_use_disorder_siibra_model.py': '114_stimulant_use_disorder.md',
    'stimulant_withdrawal_siibra_model.py': '116_stimulant_withdrawal.md',
    'tobacco_use_disorder_model.py': '117_tobacco_use_disorder.md',
    'tourette_disorder_model.py': '011_tourette’s_disorder.md',
    'transvestic_disorder_model.py': '153_transvestic_disorder.md',
    'traumatic_brain_injury_neurocognitive_disorder_model.py': '127_major_or_mild_neurocognitive_disorder_due_to_traumatic_brain_injury.md',
    'trichotillomania_siibra_scaffold.py': '045_trichotillomania_(hair-pulling_disorder).md',
    'vascular_neurocognitive_disorder_model.py': '126_major_or_mild_vascular_neurocognitive_disorder.md',
    'voyeuristic_disorder_model.py': '146_voyeuristic_disorder.md',
    'GlobalDevelopmentalDelayModel.py': '154_global_developmental_delay.md',
    'AttentionDeficitHyperactivityDisorderModel.py': '007_attention_deficit_hyperactivity_disorder.md',
    'SpecificLearningDisorderModel.py': '008_specific_learning_disorder.md',
    'DepersonalizationDerealizationDisorderModel.py': '057_depersonalization_derealization_disorder.md',
    'PicaModel.py': '155_pica.md',
    'AvoidantRestrictiveFoodIntakeDisorderModel.py': '065_avoidant_restrictive_food_intake_disorder.md',
    'FemaleSexualInterestArousalDisorderModel.py': '086_female_sexual_interest_arousal_disorder.md',
    'GenitoPelvicPainPenetrationDisorderModel.py': '087_genito_pelvic_pain_penetration_disorder.md',
    'AlcoholUseDisorderModel.py': '097_alcohol_use_disorder.md',
    'CaffeineIntoxicationModel.py': '156_caffeine_intoxication.md',
    'CaffeineWithdrawalModel.py': '157_caffeine_withdrawal.md',
    'PhencyclidineUseDisorderModel.py': '103_phencyclidine_use_disorder.md',
    'HallucinogenPersistingPerceptionDisorderModel.py': '158_hallucinogen_persisting_perception_disorder.md',
    'SedativeHypnoticAnxiolyticWithdrawalModel.py': '159_sedative_hypnotic_anxiolytic_withdrawal.md',
    'TobaccoWithdrawalModel.py': '160_tobacco_withdrawal.md',
    'GamblingDisorderModel.py': '161_gambling_disorder.md',
}

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
BIBLIOGRAPHY = re.compile(r"^(?:references|bibliography|sources)$", re.I)
LIST_PREFIX = re.compile(r"^(?:\d+[.)]\s+|[-*+]\s+)")
CHAPTER_TITLE_PREFIX = re.compile(
    r"^(?P<emphasis>\*\*|__|\*|_)?Chapter(?:\s+(?:\d+|[IVXLCDM]+))?"
    r"\s*[:.\-–—]\s*", re.I,
)
CHAPTER_TITLE_ONLY = re.compile(r"^Chapter(?:\s+(?:\d+|[IVXLCDM]+))?\s*[:.\-–—]?\s*$", re.I)


def _plain_heading(value):
    return value.replace("**", "").replace("__", "").strip()


def normalize_chapter_text(content):
    """Remove book labels from title headings without rewriting other text.

    Some originals include a second title with a different number or the Roman
    placeholder X. Numberless ``Chapter:`` headings receive the same treatment.
    Numbers in section headings and bibliographic titles remain intact.
    """
    cleaned = []
    for line in content.splitlines(keepends=True):
        heading = HEADING.match(line.rstrip("\r\n"))
        if heading:
            title = heading[2]
            if CHAPTER_TITLE_ONLY.fullmatch(_plain_heading(title).strip("*_")):
                continue
            prefix = CHAPTER_TITLE_PREFIX.match(title)
            if prefix:
                # Preserve existing heading level, emphasis, closing hashes,
                # whitespace outside the label, and the source's line endings.
                start = heading.start(2) + len(prefix["emphasis"] or "")
                end = heading.start(2) + prefix.end()
                line = line[:start] + line[end:]
        cleaned.append(line)
    return "".join(cleaned)


def _headings(content):
    result = []
    for index, line in enumerate(content.splitlines()):
        match = HEADING.match(line)
        if match:
            result.append({"level": len(match[1]), "title": _plain_heading(match[2]), "line": index + 1})
    return result


def _references(content):
    """Extract the final bibliography; retain source spelling and URLs.

    Six source chapters contain an earlier draft References heading followed by
    their final numbered bibliography. Using the last heading avoids including
    draft placeholders/fragments as citations. Citation entries remain intact.
    """
    lines = content.splitlines()
    starts = [(index, len(match[1])) for index, line in enumerate(lines)
              if (match := HEADING.match(line)) and BIBLIOGRAPHY.fullmatch(_plain_heading(match[2]))]
    if not starts:
        return [], content, 0
    start, level = starts[-1]
    selected = []
    for line in lines[start + 1:]:
        heading = HEADING.match(line)
        if heading and len(heading[1]) <= level:
            break
        selected.append(line)

    entries = []
    current = []
    has_list = any(LIST_PREFIX.match(line.strip()) for line in selected)
    for line in selected:
        stripped = line.strip()
        if not stripped:
            if current:
                entries.append(" ".join(current))
                current = []
            continue
        is_item = bool(LIST_PREFIX.match(stripped))
        if is_item or (not has_list and current):
            if current:
                entries.append(" ".join(current))
                current = []
        current.append(LIST_PREFIX.sub("", stripped, count=1))
    if current:
        entries.append(" ".join(current))
    return entries, "\n".join(lines[:start]).rstrip() + "\n", len(starts)


def _source_links(references):
    links = []
    for index, reference in enumerate(references):
        for match in re.finditer(r"https?://[^\s]+", reference):
            url = match[0].rstrip(".,;")
            # A closing parenthesis can be valid in a DOI; remove only surplus
            # punctuation outside the URL, as in a parenthesized link.
            while url.endswith(")") and url.count(")") > url.count("("):
                url = url[:-1]
            links.append({"reference_index": index, "title": reference, "url": url})
    return links


@lru_cache(maxsize=256)
def _read_chapter(source_file, mtime_ns, size):
    path = Path(source_file)
    content = normalize_chapter_text(path.read_text(encoding="utf-8"))
    headings = _headings(content)
    references, body, reference_sections = _references(content)
    first = headings[0]["title"] if headings else path.stem
    title = first
    return {
        "title": title,
        "chapter_number": int(path.name.split("_", 1)[0]),
        "source_file": str(path),
        "source_name": path.name,
        "content": content,
        "body_content": body,
        "references": references,
        "reference_sections": reference_sections,
        "source_links": _source_links(references),
        "headings": headings,
        "matched": True,
    }


def get_chapter(model_id):
    """Return JSON-ready chapter data for an exact catalog model filename.

    Unknown IDs or unavailable local files produce matched=False and a readable
    reason, never an approximate match. IDs without the final .py are accepted
    only when appending it identifies an explicit manifest entry.
    """
    if not isinstance(model_id, str):
        model_id = ""
    if model_id not in CHAPTER_FILES and model_id + ".py" in CHAPTER_FILES:
        model_id += ".py"
    chapter_name = CHAPTER_FILES.get(model_id)
    empty = {"model_id": model_id, "title": "Chapter unavailable", "source_file": None,
             "source_name": None, "content": "", "body_content": "", "references": [],
             "source_links": [], "headings": [], "matched": False}
    if not chapter_name:
        return {**empty, "reason": "No verified chapter mapping exists for this model."}
    source = CHAPTER_DIR / chapter_name
    try:
        stat = source.stat()
        return {**deepcopy(_read_chapter(str(source), stat.st_mtime_ns, stat.st_size)), "model_id": model_id}
    except (OSError, UnicodeError) as exc:
        return {**empty, "source_file": str(source), "source_name": chapter_name,
                "reason": "The mapped chapter could not be read from the local library: " + str(exc)}


def mapping_report():
    """Summarize actual model coverage and expected duplicate chapter aliases."""
    model_ids = {path.name for path in MODEL_DIR.glob("*.py")}
    groups = defaultdict(list)
    for model_id in sorted(model_ids):
        if model_id in CHAPTER_FILES:
            groups[CHAPTER_FILES[model_id]].append(model_id)
    missing_files = sorted(name for name in groups if not (CHAPTER_DIR / name).is_file())
    used = set(groups)
    return {
        "model_count": len(model_ids),
        "mapped_count": len(model_ids & CHAPTER_FILES.keys()),
        "distinct_chapter_count": len(groups),
        "unmatched_models": sorted(model_ids - CHAPTER_FILES.keys()),
        "stale_mappings": sorted(CHAPTER_FILES.keys() - model_ids),
        "missing_chapter_files": missing_files,
        "duplicate_chapter_mappings": {name: ids for name, ids in groups.items() if len(ids) > 1},
        "chapters_without_models": sorted(path.name for path in CHAPTER_DIR.glob("*.md") if path.name not in used),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(mapping_report(), indent=2))
