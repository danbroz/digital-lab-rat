# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Build the versioned Digital Lab Rat molecular catalog with public releases.

python build_catalog.py --cache /path/to/cache --output catalog.json [--broad broad.json]
Reuse a completed cache with --offline. Uses the Python standard library.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://www.ebi.ac.uk/chembl/api/data/"
CHEMBL = "https://www.ebi.ac.uk/chembl/explore/"
DC = "https://drugcentral.org"
DC_TSV = "https://unmtid-dbs.net/download/DrugCentral/2027/drug.target.interaction.tsv.gz"
DC_STRUCT = "https://unmtid-dbs.net/download/DrugCentral/2021_09_01/structures.smiles.tsv"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
RELEASE = "ChEMBL_37"
ACT_FIELDS = (
    "activity_id,molecule_chembl_id,assay_chembl_id,target_chembl_id,document_chembl_id,"
    "standard_type,standard_relation,standard_value,standard_units,activity_comment,"
    "potential_duplicate,data_validity_comment,standard_flag"
)
PRIMARY = {"Ki", "Kd", "Kd1", "app Ki"}


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def slug(name):
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


def target_id(accessions):
    atlas = {"P31645": "sert", "P14416": "d2"}
    accessions = sorted(set(accessions))
    return atlas.get("|".join(accessions), "uniprot-" + "-".join(accessions).lower())


def source(key, title, url, locator):
    return {"id": key, "title": title, "url": url, "locator": locator}


def groups(items, n=75):
    items = sorted(set(items))
    return [items[i : i + n] for i in range(0, len(items), n)]


class Inputs:
    def __init__(self, cache, offline):
        self.cache = cache
        self.offline = offline
        self.manifest = {}
        cache.mkdir(exist_ok=True, parents=True)

    def fetch(self, url):
        key = hashlib.sha256(url.encode()).hexdigest()
        path = self.cache / key
        if not path.exists():
            if self.offline:
                raise ValueError("Offline cache lacks " + url)
            for attempt in range(5):
                try:
                    with urlopen(
                        Request(
                            url,
                            headers={
                                "User-Agent": "DigitalLabRat-Catalog/1.0 (offline research import)"
                            },
                        ),
                        timeout=100,
                    ) as r:
                        data = r.read()
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(path)
                    break
                except (HTTPError, URLError, TimeoutError, ConnectionError):
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
        data = path.read_bytes()
        self.manifest[url] = hashlib.sha256(data).hexdigest()
        return data

    def pages(self, resource, params):
        url = API + resource + ".json?" + urlencode(sorted(dict(params, limit=1000).items()))
        rows = []
        while url:
            data = json.loads(self.fetch(url))
            rows.extend(
                data[
                    {
                        "activity": "activities",
                        "assay": "assays",
                        "target": "targets",
                        "document": "documents",
                        "molecule": "molecules",
                    }[resource]
                ]
            )
            nxt = data["page_meta"]["next"]
            url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
        return rows

    def batch(self, resource, params, field, ids, size=75):
        def part(part_ids):
            return self.pages(resource, {**params, field + "__in": ",".join(part_ids)})

        with ThreadPoolExecutor(max_workers=4) as pool:
            return [row for result in pool.map(part, groups(ids, size)) for row in result]


def get_inputs(inputs):
    status = json.loads(inputs.fetch(API + "status.json"))
    if status["chembl_db_version"] != RELEASE:
        raise ValueError("Use the original cache or review the new ChEMBL release before rebuilding.")
    mols = inputs.pages(
        "molecule",
        {
            "atc_classifications__level1": "N",
            "only": "molecule_chembl_id,pref_name,atc_classifications,molecule_structures,molecule_hierarchy,molecule_synonyms",
        },
    )
    drugs = [m["molecule_chembl_id"] for m in mols]
    print(len(mols), "ATC N compounds", flush=True)
    common = {
        "target_organism": "Homo sapiens",
        "assay_type": "B",
        "potential_duplicate": 0,
        "only": ACT_FIELDS,
    }
    affinity = inputs.batch(
        "activity",
        {**common, "standard_type__in": "Ki,Kd,IC50,EC50", "standard_units": "nM", "standard_flag": 1},
        "molecule_chembl_id",
        drugs,
    )
    inactive = inputs.batch(
        "activity", {**common, "activity_comment__iexact": "Inactive"}, "molecule_chembl_id", drugs
    )
    rows = {
        a["activity_id"]: a
        for a in affinity + inactive
        if a["data_validity_comment"] in (None, "Manually validated")
    }
    print(
        len(affinity),
        "quantitative records and",
        len(inactive),
        "explicit inactive records before assay checks",
        flush=True,
    )
    assays = inputs.batch(
        "assay",
        {
            "only": "assay_chembl_id,target_chembl_id,description,confidence_score,assay_type,assay_organism,variant_sequence,document_chembl_id"
        },
        "assay_chembl_id",
        [a["assay_chembl_id"] for a in rows.values()],
    )
    eligible = {
        a["assay_chembl_id"]: a
        for a in assays
        if a["confidence_score"] in (7, 9)
        and a["assay_type"] == "B"
        and not (a.get("variant_sequence") or {}).get("mutation")
    }
    rows = [a for a in rows.values() if a["assay_chembl_id"] in eligible]
    targets = inputs.batch(
        "target",
        {"only": "target_chembl_id,target_type,target_components,organism,pref_name"},
        "target_chembl_id",
        [a["target_chembl_id"] for a in rows],
    )
    documents = inputs.batch(
        "document",
        {"only": "document_chembl_id,title,doi,pubmed_id,year"},
        "document_chembl_id",
        [a["document_chembl_id"] for a in rows if a["document_chembl_id"]],
    )
    dc = list(csv.DictReader(StringIO(gzip.decompress(inputs.fetch(DC_TSV)).decode()), delimiter="\t"))
    structures = list(csv.DictReader(StringIO(inputs.fetch(DC_STRUCT).decode()), delimiter="\t"))
    print(
        len(rows),
        "eligible assay observations,",
        len(targets),
        "target records,",
        len(documents),
        "documents",
        flush=True,
    )
    return mols, rows, eligible, targets, documents, dc, structures


def compound_name(name):
    return name[:1].upper() + name[1:].lower()


def prep_molecules(mols):
    compounds = {}
    by_chembl = {}
    identity = defaultdict(set)
    names = defaultdict(set)
    for m in mols:
        mid = m["molecule_chembl_id"]
        name = compound_name(m["pref_name"])
        key = slug(name)
        if key in compounds:
            key += "-" + mid.lower()
        compounds[key] = {
            "id": key,
            "name": name,
            "url": CHEMBL + "compound/" + mid,
            "atc": sorted(m["atc_classifications"]),
            "chembl_id": mid,
        }
        by_chembl[mid] = key
        names[m["pref_name"].casefold()].add(key)
        inchikey = (m["molecule_structures"] or {}).get("standard_inchi_key")
        if inchikey:
            identity[inchikey].add(key)
            compounds[key]["inchikey"] = inchikey
    return compounds, by_chembl, names, identity


def number(value):
    if value in (None, ""):
        return None
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("Unexpected non-finite measurement.")
    return int(n) if n.is_integer() else n


def add_target(targets, name, accessions, genes, category, url):
    tid = target_id(accessions)
    targets.setdefault(
        tid,
        {
            "id": tid,
            "name": name,
            "gene": " / ".join(genes),
            "url": url,
            "accessions": sorted(set(accessions)),
            "target_class": category,
        },
    )
    return tid


def uniprot_url(accessions):
    if len(accessions) == 1:
        return "https://www.uniprot.org/uniprotkb/" + accessions[0] + "/entry"
    query = " OR ".join("accession:" + acc for acc in accessions)
    return "https://www.uniprot.org/uniprotkb?" + urlencode({"query": query})


def add_record(records, drug, target, obs, citations, classification):
    record = records.setdefault(
        (drug, target),
        {
            "compound": drug,
            "target": target,
            "status": "reported_activity",
            "observations": [],
            "sources": {},
            "classes": set(),
        },
    )
    obs["source_ids"] = [c["id"] for c in citations]
    obs["evidence_type"] = classification
    record["observations"].append(obs)
    record["sources"].update((s["id"], s) for s in citations)
    record["classes"].add(classification)


def row_url(raw):
    return ("https:" + raw[5:]) if raw.startswith("http://") else raw


def drugcentral_data(rows, structs, names, identity, compounds, targets, records):
    structure_keys = {r["ID"]: r["InChIKey"] for r in structs}
    for r in rows:
        if r["ORGANISM"] != "Homo sapiens" or not r["ACCESSION"]:
            continue
        struct = r["STRUCT_ID"]
        exact_names = names.get(r["DRUG_NAME"].casefold(), set())
        exact_inchis = identity.get(structure_keys.get(struct, ""), set())
        # Full InChIKey, including stereochemistry, permits synonyms. Do not pool a salt, racemate or isomer.
        candidates = (
            exact_names & exact_inchis if exact_names and exact_inchis else exact_inchis or exact_names
        )
        # A matching name cannot override two deposited structures with different stereo/salt keys.
        reported_key = structure_keys.get(struct)
        if reported_key and exact_names and not exact_inchis:
            candidates = {c for c in candidates if not compounds[c].get("inchikey")}
            if not candidates:
                form = "drugcentral-form-" + struct
                compounds.setdefault(
                    form,
                    {
                        "id": form,
                        "name": compound_name(r["DRUG_NAME"])
                        + " (DrugCentral structure "
                        + struct
                        + ")",
                        "url": DC + "/drugcard/" + struct,
                        "atc": [],
                        "drugcentral_id": struct,
                        "inchikey": reported_key,
                        "aliases": [r["DRUG_NAME"], reported_key],
                        "identity_note": "The DrugCentral deposited structure has a different full InChIKey from the ChEMBL substance with this name.",
                    },
                )
                candidates = {form}
        if len(candidates) != 1:
            continue
        drug = next(iter(candidates))
        accs = r["ACCESSION"].split("|")
        tid = add_target(
            targets, r["TARGET_NAME"], accs, r["GENE"].split("|"), r["TARGET_CLASS"], uniprot_url(accs)
        )
        base = source(
            "dc-" + struct,
            "DrugCentral · " + r["DRUG_NAME"],
            DC + "/drugcard/" + struct,
            "Bioactivity summary, human "
            + r["TARGET_NAME"]
            + ". Source collection: "
            + (r["ACT_SOURCE"] or "DrugCentral")
            + ".",
        )
        # A card is a pair-level citation. Different source collections may contribute independent rows.
        refs = [base]
        if drug.startswith("drugcentral-form-"):
            refs.append(
                source(
                    "dc-current-inchi-" + struct,
                    "DrugCentral structure record " + struct,
                    DC + "/drug/" + struct + "/inchi",
                    "Current InChI comparison matches the DrugCentral structure export.",
                )
            )
            refs.append(
                source(
                    "dc-structure-" + struct,
                    "DrugCentral deposited chemical identity",
                    DC_STRUCT,
                    "Structure ID " + struct + ", full InChIKey " + reported_key + ".",
                )
            )
        for field, label in (("ACT_SOURCE_URL", "activity"), ("MOA_SOURCE_URL", "mechanism")):
            url = row_url(r[field])
            if url.startswith("https://") and not any(s["url"] == url for s in refs):
                refs.append(
                    source(
                        "dc-ref-" + hashlib.sha256(url.encode()).hexdigest()[:16],
                        "DrugCentral "
                        + label
                        + " reference · "
                        + (r["ACT_SOURCE"] if label == "activity" else r["MOA_SOURCE"]),
                        url,
                        r["DRUG_NAME"]
                        + " / "
                        + r["TARGET_NAME"]
                        + "; linked by the "
                        + label
                        + " record.",
                    )
                )
        value = number(r["ACT_VALUE"])
        kind = r["ACT_TYPE"] or ("Mechanism" if r["MOA"] else "Interaction")
        affinity = r["ACT_TYPE"] in PRIMARY and value is not None
        obs = {
            "type": kind,
            "value": value,
            "unit": "−log10(M)" if value is not None else "",
            "relation": r["RELATION"],
            "action": r["ACTION_TYPE"].lower(),
            "assay": r["ACT_COMMENT"] or ("DrugCentral " + (r["ACT_SOURCE"] or "curated") + " record."),
            "provider": "DrugCentral",
            "mechanism": r["MOA"] == "1",
        }
        add_record(
            records, drug, tid, obs, refs, "measured_affinity" if affinity else "reported_activity"
        )


def chembl_data(rows, assays, targets_raw, docs_raw, drugs, targets, records):
    protein = {}
    for t in targets_raw:
        if t["organism"] != "Homo sapiens" or t["target_type"] not in (
            "SINGLE PROTEIN",
            "PROTEIN COMPLEX",
        ):
            continue
        components = t["target_components"]
        if not components or any(
            c["component_type"] != "PROTEIN" or not c["accession"] for c in components
        ):
            continue
        accs = [c["accession"] for c in components]
        genes = [
            s["component_synonym"]
            for c in components
            for s in c["target_component_synonyms"]
            if s["syn_type"] == "GENE_SYMBOL"
        ]
        cid = t["target_chembl_id"]
        protein[cid] = add_target(
            targets, t["pref_name"], accs, genes, t["target_type"].lower(), CHEMBL + "target/" + cid
        )
    docs = {d["document_chembl_id"]: d for d in docs_raw}
    for row in sorted(rows, key=lambda r: r["activity_id"]):
        tid = protein.get(row["target_chembl_id"])
        if not tid:
            continue
        mid = row["molecule_chembl_id"]
        aid = row["assay_chembl_id"]
        assay = assays[aid]
        docid = row["document_chembl_id"]
        doc = docs.get(docid, {})
        refs = [
            source(
                "assay-" + aid,
                "ChEMBL binding assay " + aid,
                CHEMBL + "assay/" + aid,
                "ChEMBL 37, target "
                + row["target_chembl_id"]
                + ", assignment confidence "
                + str(assay["confidence_score"])
                + ".",
            )
        ]
        if doc:
            url = (
                "https://pubmed.ncbi.nlm.nih.gov/" + str(doc["pubmed_id"]) + "/"
                if doc.get("pubmed_id")
                else "https://doi.org/" + doc["doi"]
                if doc.get("doi")
                else CHEMBL + "document/" + docid
            )
            refs.append(
                source(
                    "doc-" + docid,
                    doc.get("title") or ("ChEMBL document " + docid),
                    url,
                    "Source document "
                    + docid
                    + (" (" + str(doc["year"]) + ")" if doc.get("year") else "")
                    + ".",
                )
            )
        kind = row.get("standard_type") or "Binding assay"
        comment = (row.get("activity_comment") or "").strip()
        value = number(row["standard_value"])
        if comment.casefold() in ("inactive", "not active"):
            classification = "measured_inactive"
        elif kind in PRIMARY and value is not None:
            classification = "measured_affinity"
        else:
            classification = "reported_activity"
        obs = {
            "type": kind,
            "value": value,
            "unit": row.get("standard_units") or "",
            "relation": row.get("standard_relation") or "",
            "action": "",
            "assay": assay["description"] or aid,
            "activity_comment": comment,
            "activity_id": row["activity_id"],
            "provider": "ChEMBL",
        }
        add_record(records, drugs[mid], tid, obs, refs, classification)


def finish_records(rows):
    output = []
    for key in sorted(rows):
        pair = rows[key]
        pair["sources"] = list(pair["sources"].values())
        classes = pair.pop("classes")
        pair["status"] = next(
            (c for c in ("measured_affinity", "measured_inactive") if c in classes), "reported_activity"
        )
        if "measured_inactive" in classes:
            pair["has_inactive_evidence"] = True
        output.append(pair)
    return output


def base_catalog(raw, inputs):
    mols, rows, assays, targets_raw, docs, dc, structs = raw
    compounds, by_chembl, names, identity = prep_molecules(mols)
    targets, records = {}, {}
    drugcentral_data(dc, structs, names, identity, compounds, targets, records)
    # Verify the exact chemical form against the current provider record as well as its tabular export.
    identifiers = {r["ID"]: r["InChI"] for r in structs}
    for compound in compounds.values():
        struct = compound.get("drugcentral_id")
        if (
            struct
            and inputs.fetch(DC + "/drug/" + struct + "/inchi").decode().strip() != identifiers[struct]
        ):
            raise ValueError("DrugCentral chemical identity changed for structure " + struct)
    chembl_data(rows, assays, targets_raw, docs, by_chembl, targets, records)
    metadata = {
        "title": "Human molecular target evidence for nervous-system compounds",
        "url": "https://www.ebi.ac.uk/chembl/",
        "version": "ChEMBL 37 / DrugCentral 2027 (September 2026 release)",
        "license": "CC BY-SA 4.0",
        "license_url": LICENSE,
        "scope": "Nervous-system compounds classified in ATC group N by ChEMBL. Human protein and complex targets from DrugCentral and direct human ChEMBL binding assays. An empty pairing has no record in the included sources.",
        "sources": [
            source(
                "chembl",
                "ChEMBL 37 · EMBL-EBI",
                "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/",
                "ATC group N molecule records; human-target binding assays with direct target assignment scores 7 or 9. Curated Ki, Kd, IC50 and EC50 values and explicit inactive assay outcomes. Original release from EMBL-EBI under CC BY-SA 3.0 Unported (https://creativecommons.org/licenses/by-sa/3.0/).",
            ),
            source(
                "dc",
                "DrugCentral 2027 · University of New Mexico",
                "https://drugcentral.org/download",
                "Human drug–target interactions from the September 2026 release. Numeric values use the published −log10(molar) scale. Concentration-based ChEMBL values retain their native standardized units. Original release under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).",
            ),
            source(
                "license",
                "Catalog data license · CC BY-SA 4.0",
                LICENSE,
                "Filtered, grouped and linked by Digital Lab Rat from ChEMBL and DrugCentral. Numerical values, original relations and source identifiers are preserved.",
            ),
        ],
    }
    return {
        "metadata": metadata,
        "compounds": list(compounds.values()),
        "targets": list(targets.values()),
        "interactions": finish_records(records),
    }


def unique(items):
    """Preserve display order for strings or structured citation/metadata rows."""
    seen = set()
    result = []
    for item in items:
        mark = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if mark not in seen:
            result.append(item)
            seen.add(mark)
    return result


def merge_fields(existing, incoming):
    """Keep the established display identity while enriching provider-specific metadata."""
    for key, value in incoming.items():
        if key in ("id", "name", "url") or value in (None, "", [], {}):
            continue
        if key not in existing or existing[key] in (None, "", [], {}):
            existing[key] = value
        elif isinstance(value, list) and isinstance(existing[key], list):
            existing[key] = unique([*existing[key], *value])
        elif isinstance(value, dict) and isinstance(existing[key], dict):
            merge_fields(existing[key], value)
    if incoming.get("name") and incoming["name"].casefold() != existing.get("name", "").casefold():
        existing["aliases"] = unique([*existing.get("aliases", []), incoming["name"]])


def supplement(base, extra):
    remap = {}
    for kind in ("compounds", "targets"):
        entity = {r["id"]: r for r in base[kind]}
        identities = defaultdict(set)
        identity_fields = ("inchikey", "chembl_id") if kind == "compounds" else ()
        for key, r in entity.items():
            for f in identity_fields:
                if r.get(f):
                    identities[(f, r[f])].add(key)
        incoming_ids = defaultdict(set)
        for item in extra.get(kind, []):
            for field in identity_fields:
                if item.get(field):
                    incoming_ids[(field, item[field])].add(item["id"])
        remap[kind] = {}
        for item in extra.get(kind, []):
            ident = item["id"]
            matched = {
                x
                for field in identity_fields
                if item.get(field) and len(incoming_ids[(field, item[field])]) == 1
                for x in identities[(field, item[field])]
            }
            dest = next(iter(matched)) if len(matched) == 1 else ident
            if dest in entity:
                for field in identity_fields:
                    old = entity[dest].get(field)
                    new = item.get(field)
                    if old and new and old != new:
                        # Keep distinct salts, stereoisomers or unresolved source identity collisions.
                        dest = ident if ident not in entity else ident + "-" + slug(str(new))
                        break
            if dest in entity:
                merge_fields(entity[dest], item)
            else:
                entity[dest] = {**item, "id": dest}
            remap[kind][ident] = dest
        base[kind] = list(entity.values())
    records = {(r["compound"], r["target"]): r for r in base["interactions"]}
    for r in extra.get("interactions", []):
        drug = remap["compounds"][r["compound"]]
        target = remap["targets"][r["target"]]
        k = (drug, target)
        if k not in records:
            records[k] = {**r, "compound": drug, "target": target}
            continue
        out = records[k]
        out["observations"] = unique(out["observations"] + r["observations"])
        sources = {}
        for s in out["sources"] + r["sources"]:
            if s["id"] in sources and sources[s["id"]]["url"] != s["url"]:
                raise ValueError("Different source URLs share ID " + s["id"])
            sources.setdefault(s["id"], s)
        out["sources"] = list(sources.values())
        classes = {out["status"], r["status"]}
        if "measured_inactive" in classes or r.get("has_inactive_evidence"):
            out["has_inactive_evidence"] = True
        out["status"] = next(
            (c for c in ("measured_affinity", "measured_inactive") if c in classes), "reported_activity"
        )
    base["interactions"] = list(records.values())
    meta = extra.get("metadata", {})
    if meta:
        for k, value in meta.items():
            if k not in base["metadata"] and k not in ("supplements", "sources"):
                base["metadata"][k] = value
        base["metadata"].setdefault("supplements", []).append(
            {k: v for k, v in meta.items() if k != "sources"}
        )
        base["metadata"]["sources"] = unique(base["metadata"]["sources"] + meta.get("sources", []))


def validate_catalog(catalog):
    ids = {}
    for kind in ("targets", "compounds"):
        ids[kind] = {r["id"] for r in catalog[kind]}
        if len(ids[kind]) != len(catalog[kind]):
            raise ValueError("Duplicate identifiers in " + kind)
        for row in catalog[kind]:
            if not row["name"] or not re.fullmatch("[a-z0-9][a-z0-9_-]*", row["id"]):
                raise ValueError("Invalid identity " + repr(row["id"]))
    seen = set()
    for r in catalog["interactions"]:
        k = (r["compound"], r["target"])
        if k in seen or k[0] not in ids["compounds"] or k[1] not in ids["targets"]:
            raise ValueError("Invalid interaction " + str(k))
        seen.add(k)
        if (
            r["status"] not in ("measured_affinity", "measured_inactive", "reported_activity")
            or not r["observations"]
        ):
            raise ValueError("Missing source-backed observation " + str(k))
        cited = {s["id"]: s for s in r["sources"]}
        if not cited or any(not s["url"].startswith("https://") for s in cited.values()):
            raise ValueError("Missing source URL: " + str(k))
        for o in r["observations"]:
            if not o.get("source_ids") or not set(o["source_ids"]).issubset(cited):
                raise ValueError("Unresolved observation source: " + str(k))


def write_result(result, path):
    # One row per entity keeps the machine-readable catalog diffable.
    with path.open("w", encoding="utf-8") as out:
        out.write('{"metadata":' + json_bytes(result["metadata"]).decode().rstrip())
        for k in ("compounds", "targets", "interactions"):
            out.write(',\n"' + k + '":[\n')
            out.write(",\n".join(json_bytes(row).decode().rstrip() for row in result[k]))
            out.write("\n]")
        out.write("}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--broad", type=Path)
    p.add_argument("--supplement", type=Path, action="append", default=[])
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--manifest", type=Path, help="Save source URLs and SHA-256 fingerprints for the input files."
    )
    args = p.parse_args()
    cache = Inputs(args.cache, args.offline)
    result = base_catalog(get_inputs(cache), cache)
    for extra in ([args.broad] if args.broad else []) + args.supplement:
        supplement(result, json.loads(extra.read_bytes()))
    if result["metadata"].get("supplements"):
        result["metadata"]["title"] = "Molecular targets, compounds and assay evidence"
        result["metadata"]["scope"] = (
            "ChEMBL nervous-system compounds, DrugCentral human-target records, and the "
            "named supplemental releases. Workbook records preserve human receptor and separately identified "
            "species or assembly evidence. A pair without an observation has no record in the included sources."
        )
    for key in ("compounds", "targets"):
        result[key].sort(key=lambda r: (r["name"].casefold(), r["id"]))
    result["interactions"].sort(key=lambda r: (r["compound"], r["target"]))
    counts = {k: len(result[k]) for k in ("compounds", "targets", "interactions")}
    counts["observations"] = sum(len(r["observations"]) for r in result["interactions"])
    result["metadata"]["counts"] = counts
    validate_catalog(result)
    write_result(result, args.output)
    if args.manifest:
        args.manifest.write_text(
            json.dumps(cache.manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    print(counts, flush=True)


if __name__ == "__main__":
    main()
