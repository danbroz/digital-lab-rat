#!/usr/bin/env python3
# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Stage only Digital Lab Rat runtime files, numerical models and mapped chapters.

The repository also contains private research and patent output. Never submit the
repository root as a Docker or Cloud Build context. This script resolves the
explicit chapter manifest without importing model source and records every
staged file's SHA256 digest in a deterministic build manifest.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from dsm import validate_model_coverage
from literature import CORPUS_FILES, LOCAL_DIR, build_public_catalog
from molecular import binding_inputs, evidence

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "brain-ui"
EXPECTED_MODEL_COUNT = 156
EXPECTED_CHAPTER_COUNT = 155
DEFAULT_CHAPTER_DIR = str(REPO / "chapters")
APP_FILES = (
    "server.py", "engine.py", "reference.py", "reference_circuit.py", "reference_reports.py", "comparison_reports.py", "chapters.py", "report_store.py", "definitions.py", "term_definitions.json",
    "dsm.py", "dsm_categories.json", "literature.py", "seo.py",
    "study_timelines.py", "study_psychiatric.json", "study_neuro.json", "study_other.json",
    "molecular.py", "molecular_reports.py", "molecular_studies/evidence.json", "molecular_studies/dopamine.json",
    "molecular_catalog/catalog.json", "molecular_catalog/build_catalog.py",
    "molecular_catalog/broad.py", "molecular_catalog/workbook.py",
    "gunicorn.conf.py", "requirements.txt",
)
STATIC_FILES = ("index.html", "app.js", "style.css", "term-help.js", "parameter-help.js", "disorder-report.js", "reference-import.js", "reference.html", "reference.js", "reference.css",
                "reference-circuit.js", "reference-circuit.css", "model-comparison.js", "model-comparison.css", "gray726.png", "favicon.svg",
                "comparison-time.js", "comparison-time.css",
                "course-figures.js", "home-time.js", "home-time.css",
                "comparison-study.js", "comparison-study.css", "molecular.js", "molecular.css",
                "social-preview.png", "structured-data.json", "robots.txt", "sitemap.xml")
FONT_FILES = ("LICENSE-WenQuanYi.txt", "LICENSE-GPL-2.txt",
              "NotoSansThai-Regular.ttf", "NotoSans-Regular.ttf", "LICENSE-Noto.txt")
MANIFEST_NAME = "build-manifest.json"
MANIFEST_FORMAT = "neuroworkbench-build-context-v1"


def chapter_mapping():
    """Read CHAPTER_FILES as literal data; do not execute application modules."""
    tree = ast.parse((APP / "chapters.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CHAPTER_FILES"
            for target in node.targets
        ):
            mapping = ast.literal_eval(node.value)
            if not isinstance(mapping, dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                and Path(k).name == k and Path(v).name == v
                and k.endswith(".py") and v.endswith(".md")
                for k, v in mapping.items()
            ):
                raise ValueError("CHAPTER_FILES must map simple model filenames to Markdown filenames.")
            return mapping
    raise ValueError("No literal CHAPTER_FILES manifest found in chapters.py.")


def staged_sources(chapter_dir, literature_dir=LOCAL_DIR):
    mapping = chapter_mapping()
    models = sorted((REPO / "Comp-Neuro-code").glob("*.py"))
    chapter_names = sorted(set(mapping.values()))
    if len(models) != EXPECTED_MODEL_COUNT or len(chapter_names) != EXPECTED_CHAPTER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MODEL_COUNT} model files and {EXPECTED_CHAPTER_COUNT} chapters; "
            f"found {len(models)} model files and {len(chapter_names)} chapters. "
            "Review the library and update the explicit counts before packaging."
        )
    if {p.name for p in models} != set(mapping):
        raise ValueError("The model files and explicit chapter mappings differ.")
    validate_model_coverage(p.name for p in models)
    if not set(CORPUS_FILES).issubset(mapping) or len(CORPUS_FILES) != 16:
        raise ValueError("The sixteen retrieved literature mappings must identify packaged models.")
    sources = {
        "Dockerfile": APP / "Dockerfile",
        ".dockerignore": APP / ".dockerignore",
        "LICENSE": REPO / "LICENSE",
        "LICENSING.md": REPO / "LICENSING.md",
    }
    sources.update({"brain-ui/" + name: APP / name for name in APP_FILES})
    for pair in evidence()['pairs']:
        for path in [APP / 'molecular_binding' / (pair + '.json'), *binding_inputs(pair)]:
            sources[path.relative_to(REPO).as_posix()] = path
    sources.update({"brain-ui/static/" + name: APP / "static" / name for name in STATIC_FILES})
    sources.update({"brain-ui/fonts/" + name: APP / "fonts" / name for name in FONT_FILES})
    sources.update({"Comp-Neuro-code/" + p.name: p for p in models})
    sources.update({"chapters/" + name: chapter_dir / name for name in chapter_names if (chapter_dir / name).is_file()})
    sources["chapters/README.md"] = REPO / "chapters" / "README.md"
    sources.update({"literature/" + name: literature_dir / name for name in sorted(set(CORPUS_FILES.values()))})
    for relative, path in sources.items():
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or symlinked allowlisted source: {relative} ({path})")
    return sources


def check_replaceable(output):
    """Only replace a prior script-created context with no untracked contents."""
    if not output.exists():
        return
    if output.is_symlink() or not output.is_dir():
        raise ValueError(f"Output must be a directory, without a symlink: {output}")
    contents = list(output.rglob("*"))
    if not contents:
        return
    manifest_path = output / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = set(manifest["files"]) | {MANIFEST_NAME}
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"Refusing to replace a nonempty directory without a valid build manifest: {output}") from None
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"Refusing to replace an unrecognized build context: {output}")
    found = {p.relative_to(output).as_posix() for p in contents if p.is_file()}
    if found != expected or any(p.is_symlink() for p in contents):
        raise ValueError(f"Refusing to replace a context with added or missing files: {output}")


def stage(output, chapter_dir, literature_dir=LOCAL_DIR):
    sources = staged_sources(chapter_dir, literature_dir)
    check_replaceable(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + "-staging-", dir=output.parent))
    try:
        files = {}
        for relative, source in sorted(sources.items()):
            if relative.startswith('literature/'):
                public = build_public_catalog(source)
                if public['summary']['paper_count'] != 2000:
                    raise ValueError('Each new model must have its complete 2,000-paper catalog: ' + relative)
                data = (json.dumps(public, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
            else:
                data = source.read_bytes()
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o644)
            # Make timestamps deterministic across rebuilds of unchanged files.
            os.utime(target, (0, 0))
            files[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        manifest = {
            "format": MANIFEST_FORMAT,
            "context_sha256": digest,
            "model_count": EXPECTED_MODEL_COUNT,
            "chapter_count": sum(k.startswith("chapters/") and k != "chapters/README.md" for k in files),
            "mapped_chapter_count": EXPECTED_CHAPTER_COUNT,
            "literature_catalog_count": len(CORPUS_FILES),
            "retrieved_paper_count": len(CORPUS_FILES) * 2000,
            "file_count": len(files),
            "files": files,
        }
        manifest_path = temporary / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.utime(manifest_path, (0, 0))
        if output.exists():
            shutil.rmtree(output)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "tmp/brain-ui-cloudrun/context")
    parser.add_argument("--chapter-dir", type=Path, default=Path(os.environ.get("BRAIN_CHAPTER_DIR", DEFAULT_CHAPTER_DIR)))
    parser.add_argument("--literature-dir", type=Path, default=Path(os.environ.get('BRAIN_LITERATURE_DIR', str(LOCAL_DIR))))
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    chapter_dir = args.chapter_dir.expanduser().absolute()
    try:
        manifest = stage(output, chapter_dir, args.literature_dir.expanduser().absolute())
    except (OSError, ValueError) as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps({"context": str(output), **{k: v for k, v in manifest.items() if k != "files"}}, indent=2))


if __name__ == "__main__":
    main()
