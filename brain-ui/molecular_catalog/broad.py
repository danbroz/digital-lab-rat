# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Convert Broad's drug annotations and HGNC gene identifiers into a sparse catalog.

Run with the two unmodified TSV releases listed below, then pass the output to
build_catalog.py. Inputs are local files; running the site needs no network access.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

BROAD = 'https://repo-hub.broadinstitute.org/public/data/repo-drug-annotation-20250818.txt'
HGNC = ('https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/'
        'hgnc_complete_set_2026-10-06.txt')
BROAD_SHA = '5f8284538e73c19a316d1cf45ea10300de6e15c555d75ced7c1b7387457fc523'
HGNC_SHA = '8bf6f686e640dbc864a346484626953621b0500d900d26cd085a35c2782d725d'
HUB = 'https://repo-hub.broadinstitute.org/repurposing/'
PUBLICATION = {'id': 'broad-hub-paper', 'title': 'Corsello et al. (2017). The Drug Repurposing Hub.',
               'url': 'https://doi.org/10.1038/nm.4306', 'locator': 'Resource design and drug annotation methods.'}


def read_rows(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'{path.name} differs from the cited release. Check the source and version.')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader((line for line in stream if not line.startswith('!')), delimiter='\t')


def split(value):
    return {token.strip() for token in value.split('|') if token.strip()}


def generate(drugs_path, genes_path):
    approved, former = {}, defaultdict(list)
    for gene in read_rows(genes_path, HGNC_SHA):
        if gene['status'] == 'Approved':
            approved[gene['symbol']] = gene
            for symbol in split(gene['prev_symbol']):
                former[symbol].append(gene)

    compounds, targets, interactions = {}, {}, []
    seen_rows = {}
    unresolved = set()
    for row in read_rows(drugs_path, BROAD_SHA):
        if 'neurology/psychiatry' not in split(row['disease_area']):
            continue
        name = row['pert_iname']
        plain = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().lower()
        plain = plain.replace('(+)', 'dextrorotatory').replace('(-)', 'levorotatory')
        compound = re.sub(r'[^a-z0-9]+', '-', plain).strip('-')
        identity = (name.replace('-', ' ').casefold(), row['clinical_phase'], split(row['target']))
        if compound in seen_rows:
            if seen_rows[compound] == identity:
                continue
            raise ValueError(f'Ambiguous compound identifier: {name}')
        seen_rows[compound] = identity
        compounds[compound] = {'id': compound, 'name': name, 'url': HUB, 'atc': [],
                               'broad_name': name, 'broad_phase': row['clinical_phase'] or 'Unspecified'}
        for symbol in sorted(split(row['target'])):
            gene = approved.get(symbol)
            if gene is None and len(former[symbol]) == 1:
                gene = former[symbol][0]
            if gene is None:
                unresolved.add(symbol)
                continue
            ids = sorted(split(gene['uniprot_ids']))
            # Multiple accessions for one gene do not identify a protein complex.
            target = ('uniprot-' + ids[0].lower() if len(ids) == 1
                      else gene['hgnc_id'].replace(':', '-').lower())
            target = {'uniprot-p31645': 'sert', 'uniprot-p14416': 'd2'}.get(target, target)
            targets[target] = {'id': target, 'name': gene['name'], 'gene': gene['symbol'], 'accessions': ids,
                               'url': 'https://www.genenames.org/data/gene-symbol-report/#!/hgnc_id/' + gene['hgnc_id']}
            source = {'id': 'broad-20250818-' + compound,
                      'title': 'Broad Institute Drug Repurposing Hub · compound annotations',
                      'url': BROAD, 'locator': f'August 18, 2025 release. Compound row {name}, target field {symbol}.'}
            observation = {'type': 'Target annotation', 'value': None, 'relation': '', 'unit': '',
                           'action': '', 'assay': 'Broad Institute drug annotation',
                           'display': f'The Broad Institute lists {symbol} as a target of {name}. '
                                      'This annotation supplies no quantitative affinity or target-specific action.',
                           'source_ids': [source['id'], PUBLICATION['id']]}
            interactions.append({'compound': compound, 'target': target, 'status': 'reported_activity',
                                 'observations': [observation], 'sources': [source, PUBLICATION]})
    return {'metadata': {'title': 'Broad Institute Drug Repurposing Hub', 'url': HUB,
                         'version': '2025-08-18 / HGNC 2026-10-06',
                         'license': 'Broad compound metadata CC BY 4.0; HGNC identifiers CC0.',
                         'scope': 'Records with the neurology/psychiatry disease area. Includes research compounds.',
                         'sources': [PUBLICATION, {'id': 'broad-release', 'title': 'Broad drug annotation release',
                                      'url': BROAD, 'locator': 'August 18, 2025, SHA-256 ' + BROAD_SHA},
                                     {'id': 'hgnc-20261006', 'title': 'HGNC human gene identifier release',
                                      'url': HGNC, 'locator': 'October 6, 2026, SHA-256 ' + HGNC_SHA}],
                         'unresolved_gene_symbols': sorted(unresolved)},
            'compounds': list(compounds.values()), 'targets': list(targets.values()), 'interactions': interactions}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('drugs', type=Path)
    parser.add_argument('genes', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = generate(args.drugs, args.genes)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
