#!/usr/bin/env python3
# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Reproduce the October 12 three-model numerical/remake evidence offline.

Run: python brain-ui/validate_skill_models.py
Only the UI's audited numerical methods are compiled. Source module imports,
constructors, atlas access and example programs are never executed. No network
or measured patient data is used. Reports describe synthetic scenario checks,
not empirical calibration, clinical validation or between-disorder severity.
"""

from __future__ import annotations

import argparse
import ast
from codecs import BOM_UTF8
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

import chapters
import engine


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "Comp-Neuro-code"
BACKUP_DIR = ROOT / "backups/comp_neuro_skill_remake_before_20261012"
OUTPUT_DIR = Path(__file__).resolve().parent / "model-validation"
BASELINE_FILE = OUTPUT_DIR / "non-target-source-baseline.json"
ATLAS_OBSERVATION_FILE = OUTPUT_DIR / "atlas-region-observation.json"
REQUIRED_SECTIONS = ("inputs", "latents", "regional_state", "symptoms", "phenotypes")
TARGETS = {
    "Acute-Stress-Disorder.py": {
        "name": "Acute Stress Disorder",
        "protective": "psychosocial_support",
        "structural_examples": ("PosttraumaticStressDisorderModel.py", "generalized_anxiety_disorder_siibra_model.py"),
        "design": "Trauma-expressed vulnerability feeds stress chemistry, fear-memory and regulation pathways; symptoms include dissociation, intrusion and arousal.",
    },
    "adjustment-disorder.py": {
        "name": "Adjustment Disorder",
        "protective": "coping_resources",
        "structural_examples": ("PosttraumaticStressDisorderModel.py", "prolonged_grief_disorder_model.py"),
        "design": "Life stress expresses diathesis/developmental vulnerability; HPA/SAM, serotonin, dopamine, inflammatory and BDNF/plasticity routes feed adaptation burdens.",
    },
    "HoardingDisorderModel.py": {
        "name": "Hoarding Disorder",
        "protective": "recovery_support",
        "structural_examples": ("PosttraumaticStressDisorderModel.py", "obsessive_compulsive_disorder_model.py"),
        "design": "Developmental/ADHD executive vulnerability and stress/attachment pathways feed control, valuation and acquisition/discarding burdens.",
    },
}
REFERENCE_FILES = (
    "PosttraumaticStressDisorderModel.py",
    "generalized_anxiety_disorder_siibra_model.py",
    "prolonged_grief_disorder_model.py",
    "obsessive_compulsive_disorder_model.py",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_adapter(path: Path) -> dict[str, Any]:
    """Read source/metadata and compile exactly the UI's numeric adapter."""
    source = path.read_text(encoding="utf-8")
    tree, parse_note = engine._parse_source(source, str(path))
    cls = engine._simulation_class(tree)
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "simulate")
    parameters = engine._parameters(fn, tree)
    numeric = engine._load_numeric_class(source, str(path), cls.name)
    return {
        "path": str(path.resolve()),
        "sha256": digest(path),
        "class_name": cls.name,
        "parameters": parameters,
        "defaults": {parameter["key"]: parameter["default"] for parameter in parameters},
        "metadata": engine._model_metadata(tree),
        "parse_note": parse_note,
        "tree": tree,
        "class_ast": cls,
        "simulate_ast": fn,
        "instance": numeric(),
    }


def numerical_output(adapter: dict[str, Any], inputs: dict[str, float]) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    raw = adapter["instance"].simulate(**inputs)
    output = {}
    failures = []
    series_contract = True
    for section, values in raw.items():
        series_contract &= isinstance(values, pd.Series) and values.name == section
        section_values = {str(key): float(value) for key, value in values.items()}
        output[str(section)] = section_values
        for key, value in section_values.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                failures.append(f"{section}.{key}: outside finite 0..1 range")
            if abs(value - round(value, 4)) > 1e-10:
                failures.append(f"{section}.{key}: exceeds four-decimal precision")
    return output, {"finite_normalized_four_decimals": not failures, "failures": failures, "named_series_contract": bool(series_contract)}


def flattened_burdens(output: dict[str, dict[str, float]]) -> dict[str, float]:
    return {f"{section}.{key}": value for section, values in output.items() if section != "inputs" for key, value in values.items()}


def structural_summary(adapter: dict[str, Any]) -> dict[str, Any]:
    """Describe arithmetic and interface patterns, without fitting coefficients."""
    fn = adapter["simulate_ast"]
    names = {node.name for node in adapter["class_ast"].body if isinstance(node, ast.FunctionDef)}
    coefficients = []

    def walk(node: ast.AST, sign: int = 1) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            walk(node.left, sign)
            walk(node.right, -sign)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for factor, parent in ((node.left, node.right), (node.right, node.left)):
                if isinstance(factor, ast.Constant) and isinstance(factor.value, (int, float)) and not isinstance(factor.value, bool):
                    number = float(factor.value)
                    if 0 < number <= 1:
                        coefficients.append({"coefficient": sign * number, "parent_expression": ast.unparse(parent)})
                    break
        for child in ast.iter_child_nodes(node):
            walk(child, sign)

    walk(fn)
    output, checks = numerical_output(adapter, adapter["defaults"])
    expected_helpers = {
        "build", "simulate", "suggest_regions", "_julich_matches", "_region_rank",
        "_resolve_region", "_spatial_props_list", "_main_component", "_modality_candidates",
        "_safe_features_any", "_safe_features", "_receptor_table", "_gene_table",
        "_get_connectivity_matrix", "_match_region_label", "_connectivity_profile",
        "circuit_connectivity", "assign_mni_point", "region_mask",
    }
    return {
        "path": adapter["path"], "sha256": adapter["sha256"], "class_name": adapter["class_name"],
        "input_names": list(adapter["defaults"]),
        "output_counts_at_defaults": {section: len(values) for section, values in output.items()},
        "named_series_contract": checks["named_series_contract"],
        "clip_call_count": sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_clip01" for node in ast.walk(fn)),
        "multiplicative_coefficient_terms": coefficients,
        "positive_coefficient_range": [min((row["coefficient"] for row in coefficients if row["coefficient"] > 0), default=None), max((row["coefficient"] for row in coefficients if row["coefficient"] > 0), default=None)],
        "protective_coefficient_range": [min((row["coefficient"] for row in coefficients if row["coefficient"] < 0), default=None), max((row["coefficient"] for row in coefficients if row["coefficient"] < 0), default=None)],
        "atlas_scaffold_helpers_present": sorted(names & expected_helpers),
        "comparison_scope": "Interface, explicit weighted arithmetic, clipping, subtractive protection and atlas-scaffold structure only; no coefficient fitting or cross-disorder score matching.",
    }


def profiles(defaults: dict[str, float], protective: str) -> dict[str, dict[str, float]]:
    result = {"current_defaults": dict(defaults)}
    for name, value in (("low_risk", .20), ("mid_risk", .50), ("high_risk", .80)):
        result[name] = {key: .25 if key == protective else value for key in defaults}
    result["high_risk_protective_support"] = dict(result["high_risk"], **{protective: .80})
    return result


def comparison(prior: dict[str, dict[str, float]], current: dict[str, dict[str, float]]) -> dict[str, Any]:
    old = flattened_burdens(prior)
    new = flattened_burdens(current)
    common = sorted(set(old) & set(new))
    return {
        "exactly_matching_section_and_key_changes": {key: {"prior": old[key], "current": new[key], "delta": round(new[key] - old[key], 4)} for key in common},
        "added_section_keys": sorted(set(new) - set(old)),
        "removed_section_keys": sorted(set(old) - set(new)),
        "interpretation": "Exact-name comparisons only. Renamed/expanded biology is not assumed equivalent; no aggregate old-vs-new severity or improvement is inferred.",
    }


def validate_target(filename: str, specification: dict[str, Any], references: dict[str, Any]) -> dict[str, Any]:
    current = source_adapter(MODEL_DIR / filename)
    prior = source_adapter(BACKUP_DIR / filename)
    if set(current["defaults"]) != set(prior["defaults"]):
        raise ValueError(f"Input names changed for {filename}; an explicit input mapping is required.")
    protective = specification["protective"]
    scenarios = []
    for name, inputs in profiles(current["defaults"], protective).items():
        new_output, new_checks = numerical_output(current, inputs)
        old_output, old_checks = numerical_output(prior, inputs)
        scenarios.append({"profile": name, "inputs_used_for_both_versions": inputs,
            "prior_output": old_output, "current_output": new_output,
            "prior_checks": old_checks, "current_checks": new_checks,
            "comparison": comparison(old_output, new_output)})
    default = scenarios[0]["current_output"]
    corners = []
    for values in itertools.product((0.0, 1.0), repeat=len(current["defaults"])):
        inputs = dict(zip(current["defaults"], values))
        output, checks = numerical_output(current, inputs)
        corners.append({"inputs": inputs, "checks": checks,
            "section_ranges": {section: {"minimum": min(rows.values()), "maximum": max(rows.values()), "count": len(rows)} for section, rows in output.items()}})
    sweeps = []
    for parameter in current["defaults"]:
        previous = None
        violations = []
        levels = []
        endpoints = {}
        for index in range(21):
            value = round(index / 20, 2)
            inputs = dict(current["defaults"], **{parameter: value})
            output, checks = numerical_output(current, inputs)
            values = flattened_burdens(output)
            if previous is not None:
                for key in values:
                    difference = values[key] - previous[key]
                    if (parameter == protective and difference > 1e-9) or (parameter != protective and difference < -1e-9):
                        violations.append({"input_value": value, "output_key": key, "difference": round(difference, 4)})
            if index in (0, 20):
                endpoints[str(value)] = output
            levels.append({"input_value": value, "checks": checks})
            previous = values
        sweeps.append({"parameter": parameter, "baseline_other_inputs": current["defaults"],
            "expected_direction": "nonincreasing" if parameter == protective else "nondecreasing",
            "levels": levels, "direction_violations": violations, "endpoint_outputs": endpoints,
            "outputs_checked": list(previous),
            "interpretation": "Synthetic sensitivity at current defaults; constant trait proxies and clipped plateaus are permitted. This is not a measured dose-response or treatment effect."})
    declared = current["metadata"].get("reference_models", [])
    reference_details = []
    for reference in specification["structural_examples"]:
        summary = references[reference]
        reference_details.append({"name": reference, "path": str((MODEL_DIR / reference).resolve()),
            "declared_in_model_metadata": reference in declared,
            "shared_output_sections": sorted(set(default) & set(summary["output_counts_at_defaults"])),
            "example_structure": summary})
    chapter_filename = chapters.CHAPTER_FILES[filename]
    chapter_path = chapters.CHAPTER_DIR / chapter_filename
    metadata_chapter = current["metadata"].get("source_chapter") or current["metadata"].get("chapter_path")
    chapter = {"ui_path": str(chapter_path), "resolved_path": str(chapter_path.resolve()),
        "sha256": digest(chapter_path), "model_metadata_path": metadata_chapter,
        "metadata_path_sha256": digest(Path(metadata_chapter)) if metadata_chapter and Path(metadata_chapter).is_file() else None}
    return {"name": specification["name"], "filename": filename,
        "current_source": {"path": current["path"], "sha256": current["sha256"]},
        "prior_source": {"path": prior["path"], "sha256": prior["sha256"]},
        "model_metadata": current["metadata"], "chapter": chapter,
        "design": specification["design"], "current_default_inputs": current["defaults"],
        "prior_original_defaults_for_context_only": prior["defaults"],
        "current_five_series_counts": {section: len(rows) for section, rows in default.items()},
        "five_named_series_contract": tuple(default) == REQUIRED_SECTIONS and scenarios[0]["current_checks"]["named_series_contract"],
        "current_structure": structural_summary(current), "reference_comparisons": reference_details,
        "profiles": scenarios, "corners": corners, "per_input_sweeps": sweeps,
        "checks_passed": all(row["checks"]["finite_normalized_four_decimals"] and row["checks"]["named_series_contract"] for row in corners)
            and all(not row["direction_violations"] and all(level["checks"]["finite_normalized_four_decimals"] for level in row["levels"]) for row in sweeps)
            and all(row["current_checks"]["finite_normalized_four_decimals"] for row in scenarios)}


LICENSE_NOTICE = (
    b"# Contact dan@danbroz.com to arrange sharing under a different license.",
    b"# SPDX-License-Identifier: GPL-3.0-only",
)
ENCODING_COOKIE = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")


def historical_source(source: bytes) -> bytes | None:
    """Remove one exact project notice only at its canonical Python header position."""
    bom = BOM_UTF8 if source.startswith(BOM_UTF8) else b""
    lines = source[len(bom):].splitlines(keepends=True)
    for index in range(min(3, len(lines) - 1)):
        if not lines[index].startswith(LICENSE_NOTICE[0]):
            continue
        original = lines[:index] + lines[index + 2:]
        first, second = (original[:2] + [b"", b""])[:2]
        eol = b"\r\n" if first.endswith(b"\r\n") else b"\n"
        if lines[index:index + 2] != [line + eol for line in LICENSE_NOTICE]:
            continue
        if ENCODING_COOKIE.match(first):
            expected_index = 1
        elif (not first.strip() or first.lstrip(b" \t\f").startswith(b"#")) and ENCODING_COOKIE.match(second):
            expected_index = 2
        else:
            expected_index = int(first.startswith(b"#!"))
        if index == expected_index:
            return bom + b"".join(original)
    return None


def scope_checks() -> dict[str, Any]:
    baseline = json.loads(BASELINE_FILE.read_text())
    comparisons = []
    for filename, expected in sorted(baseline.items()):
        path = MODEL_DIR / filename
        source = path.read_bytes() if path.is_file() else None
        actual = hashlib.sha256(source).hexdigest() if source is not None else None
        historical = historical_source(source) if source is not None and actual != expected else None
        before_notice = hashlib.sha256(historical).hexdigest() if historical is not None else None
        comparisons.append({"filename": filename, "baseline_sha256": expected, "current_sha256": actual,
            "unchanged": actual == expected, "sha256_before_license_notice": before_notice,
            "preserved": expected in (actual, before_notice)})
    excluded = set(TARGETS) | {"HoardingDisorderModel.py.py"}
    actual_names = {path.name for path in MODEL_DIR.glob("*.py")} - excluded
    backup_manifest = json.loads((BACKUP_DIR / "manifest.json").read_text())
    backup_checks = [{"filename": name, "manifest_sha256": record["sha256"],
        "actual_sha256": digest(BACKUP_DIR / name), "matches_manifest": digest(BACKUP_DIR / name) == record["sha256"]}
        for name, record in sorted(backup_manifest.items())]
    canonical = MODEL_DIR / "HoardingDisorderModel.py"
    duplicate = MODEL_DIR / "HoardingDisorderModel.py.py"
    duplicate_identity = {"canonical_path": str(canonical), "duplicate_path": str(duplicate),
        "canonical_sha256": digest(canonical), "duplicate_sha256": digest(duplicate),
        "byte_identical": canonical.read_bytes() == duplicate.read_bytes()}
    return {"non_target_baseline_path": str(BASELINE_FILE), "expected_non_target_count": 136,
        "observed_baseline_count": len(baseline), "unchanged_count": sum(row["unchanged"] for row in comparisons),
        "all_non_targets_unchanged": len(baseline) == 136 and all(row["unchanged"] for row in comparisons),
        "preserved_count": sum(row["preserved"] for row in comparisons),
        "all_non_targets_preserved": len(baseline) == 136 and all(row["preserved"] for row in comparisons),
        "unexpected_non_target_files": sorted(actual_names - set(baseline)),
        "missing_non_target_files": sorted(set(baseline) - actual_names),
        "per_file_hashes": comparisons, "hoarding_duplicate": duplicate_identity,
        "backup_integrity": backup_checks}


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Three-model remake: reproducible numerical evidence",
        "",
        "Validation for the October 12, 2026 chapter/skill remake of Acute Stress Disorder, Adjustment Disorder and Hoarding Disorder.",
        "",
        "**These are chapter-derived, example-tuned research scaffolds. No empirical fitting or clinical calibration was performed.** The checks below evaluate synthetic numerical behavior. Atlas reference data and patient observations are not loaded. Scores and profile summaries cannot be compared as severity between disorders, diagnoses, probabilities or expected treatment effects.",
        "",
        "Reproduce from the repository with `python brain-ui/validate_skill_models.py`. The script uses the same audited AST numerical adapter as Digital Lab Rat; it never executes source constructors, imports or atlas feature calls. Full prior/current outputs and hashes are in [skill-model-validation.json](skill-model-validation.json).",
        "",
        "## Scope and preservation",
        "",
    ]
    scope = report["scope_checks"]
    lines += [f"- **{scope['preserved_count']}/{scope['expected_non_target_count']} historical source hashes match**. "
        f"{scope['unchanged_count']} match byte for byte. The other matches exclude only the new project license notice. "
        f"[Durable baseline]({scope['non_target_baseline_path']}).",
        f"- Canonical Hoarding source and existing `.py.py` duplicate: **{'byte-identical' if scope['hoarding_duplicate']['byte_identical'] else 'DIFFERENT'}**.",
        f"- Original backup manifest: **{sum(row['matches_manifest'] for row in scope['backup_integrity'])}/{len(scope['backup_integrity'])} hashes match**.",
        f"- Added/missing non-target files: {len(scope['unexpected_non_target_files'])}/{len(scope['missing_non_target_files'])}."]
    atlas = report.get("separate_atlas_resolution_record")
    if atlas:
        lines += [f"- Separate installed-siibra initialization/region-resolution record: **{atlas['resolved_region_count']}/20 named region/proxy nodes**. [Saved observation]({atlas['path']}). This offline script reads the saved record without repeating atlas calls. Receptor, gene, geometry and connectivity retrieval were not evaluated. The record contains no per-model source hashes and does not establish clinical calibration."]
    lines += ["",
        "## Structural examples and coefficient provenance",
        "",
        "The four local examples below provide interface and modeling patterns: explicit clipped weighted pathways, subtractive protection and named output sections. No coefficients were statistically estimated from their outputs, and no target model was scaled to match another disorder's scores. Positive/negative ranges describe constants found in each `simulate()` method; they are modeling assumptions, not biological effect estimates.",
        "",
        "| Local example | Inputs | Output counts (inputs / latents / regional state / symptoms / phenotypes) | Positive terms | Protective terms |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for name, row in report["reference_examples"].items():
        counts = " / ".join(str(row["output_counts_at_defaults"].get(key, 0)) for key in REQUIRED_SECTIONS)
        lines.append(f"| [{name}]({row['path']}) | {len(row['input_names'])} | {counts} | {row['positive_coefficient_range']} | {row['protective_coefficient_range']} |")
    for model in report["models"]:
        counts = model["current_five_series_counts"]
        lines += ["", f"## {model['name']}", "", model["design"], "",
            f"Calibration status: **{model['model_metadata']['calibration_status']}**.", "",
            model["model_metadata"]["coefficient_basis"], "",
            f"Source chapter: [{Path(model['chapter']['ui_path']).name}](<{model['chapter']['ui_path']}>); resolved source: `{model['chapter']['resolved_path']}`.", "",
            f"Current source: [{model['filename']}]({model['current_source']['path']}); SHA256 `{model['current_source']['sha256']}`.", "",
            f"Prior reviewed source: [backup]({model['prior_source']['path']}); SHA256 `{model['prior_source']['sha256']}`.", "",
            "Structural examples: " + ", ".join(f"[{row['name']}]({row['path']})" for row in model["reference_comparisons"]) + ".", "",
            "| Named Series | Count |", "| --- | ---: |"]
        lines += [f"| {name} | {count} |" for name, count in counts.items()]
        lines += ["", f"Checks: **{'PASS' if model['checks_passed'] else 'FAIL'}**; {len(model['corners'])} input corners; {len(model['per_input_sweeps'])} per-input sweeps with 21 levels each. Every current value must be finite, normalized to 0..1 and rounded to four decimals. Risk inputs must not decrease downstream burden; protective support must not increase it. Clipped plateaus and constant traits are permitted.", "",
            "Prior and current calculations use the **same current default inputs** and the identical synthetic profiles below. A low/mid/high profile sets every risk input to 0.20/0.50/0.80 while holding support at 0.25; the protective profile holds the high-risk inputs at 0.80 and raises support to 0.80. These are scenario settings, not clinical measurements.", "",
            "| Scenario | Inputs used for both versions | Current phenotype summaries |", "| --- | --- | --- |"]
        for scenario in model["profiles"]:
            inputs = "; ".join(f"{name}={value:.2f}" for name, value in scenario["inputs_used_for_both_versions"].items())
            phenotype = "; ".join(f"{name}={value:.4f}" for name, value in scenario["current_output"].get("phenotypes", {}).items())
            lines.append(f"| {scenario['profile']} | {inputs} | {phenotype} |")
        lines += ["", "Historical output at the same current default inputs (prior schema and precision are retained; the new five-Series/four-decimal contract is required only of the remade version):", "",
            "| Prior section.key | Value |", "| --- | ---: |"]
        for section, values in model["profiles"][0]["prior_output"].items():
            if section == "inputs":
                continue
            lines += [f"| {section}.{name} | {value:.6g} |" for name, value in values.items()]
        default_comparison = model["profiles"][0]["comparison"]
        changes = default_comparison["exactly_matching_section_and_key_changes"]
        lines += ["", "Exact matching named-output changes at current defaults:", "", "| Section.key | Prior | Current | Delta |", "| --- | ---: | ---: | ---: |"]
        if changes:
            for name, values in changes.items():
                lines.append(f"| {name} | {values['prior']:.4f} | {values['current']:.4f} | {values['delta']:+.4f} |")
        else:
            lines.append("| No exact section/key correspondence | — | — | — |")
        lines += ["", "Expanded or renamed sections are not treated as equivalent to prior sections. Full outputs for both versions, added/removed keys, all scenario comparisons and per-input endpoint outputs are retained in JSON. Changes reflect a new heuristic specification, not evidence of better clinical accuracy.", "",
            "| Input sweep | Expected direction | Violations |", "| --- | --- | ---: |"]
        lines += [f"| {row['parameter']} | {row['expected_direction']} | {len(row['direction_violations'])} |" for row in model["per_input_sweeps"]]
    lines += ["", "## Limits of this evidence", "",
        "The book supplies qualitative mechanism directions and sources, not measured input/output pairs or fitted coefficients. Structural comparison and synthetic sweeps establish inspectability and numerical consistency only. Sparse disorder-specific evidence, candidate genes, proxy anatomy, aggregation choices and static one-pass assumptions remain material limitations. Live atlas data quality, longitudinal behavior, clinical thresholds, patient prediction and treatment response are outside this report.", "",
        f"Overall requested numerical/scope checks: **{'PASS' if report['overall_passed'] else 'FAIL'}**.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    references = {name: structural_summary(source_adapter(MODEL_DIR / name)) for name in REFERENCE_FILES}
    scope = scope_checks()
    models = [validate_target(filename, specification, references) for filename, specification in TARGETS.items()]
    passed = (scope["all_non_targets_preserved"] and scope["hoarding_duplicate"]["byte_identical"]
        and not scope["unexpected_non_target_files"] and not scope["missing_non_target_files"]
        and all(row["matches_manifest"] for row in scope["backup_integrity"])
        and all(model["checks_passed"] and model["five_named_series_contract"] for model in models))
    atlas_record = ATLAS_OBSERVATION_FILE
    atlas = None
    if atlas_record.is_file():
        saved = json.loads(atlas_record.read_text())
        atlas = {"path": str(atlas_record), "sha256": digest(atlas_record),
            "scope": saved.get("scope"),
            "resolved_region_count": sum(sum(bool(region.get("name") and region.get("identifier"))
                for region in model.get("regions", {}).values()) for model in saved.get("models", [])),
            "network_or_atlas_calls_by_this_validator": False,
            "per_model_source_hash_binding_in_saved_record": False,
            "observation": saved}
    report = {"report_version": "2026-10-12-three-model-synthetic-validation-v1",
        "method": "Offline UI AST numerical adapter; current defaults reused identically for current/prior sources; synthetic profiles, all 0/1 corners and 21-level independent sweeps.",
        "calibration_interpretation": "Chapter-derived, example-tuned; not empirically fitted. Synthetic numerical tuning is not empirical calibration or evidence of clinical accuracy.",
        "between_disorder_comparison": "Not supported: scores are model-specific dimensionless burdens without a shared clinical scale.",
        "scope_checks": scope, "separate_atlas_resolution_record": atlas,
        "reference_examples": references, "models": models, "overall_passed": bool(passed)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "skill-model-validation.json"
    md_path = args.output_dir / "skill-model-validation.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    print(f"{'PASS' if passed else 'FAIL'}: {sum(len(model['corners']) for model in models)} corners; "
        f"{sum(len(model['per_input_sweeps']) for model in models)} × 21-level sweeps; "
        f"{scope['preserved_count']}/136 historical non-target source hashes preserved "
        f"({scope['unchanged_count']} byte-identical); Hoarding duplicate identity={scope['hoarding_duplicate']['byte_identical']}.")
    print(json_path)
    print(md_path)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
