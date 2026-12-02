# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Extract public pharmacology fields from the user-supplied receptor workbook.

Run: python workbook.py receptor_list_completed_with_taxonomy.xlsx --output workbook.json
Requires openpyxl only for the read-only import. The simulator uses the merged JSON.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

TITLE = 'receptor_list_completed_with_taxonomy.xlsx'
GUIDE = 'https://www.guidetopharmacology.org'
RELEASE = 'GtoPdb 2026.3'
ORIGIN = 'IUPHAR/BPS Guide to PHARMACOLOGY'
DOWNLOAD = GUIDE + '/download.jsp'
SOURCES = [
    {'id': 'gtop-2026-3', 'title': ORIGIN + ' · 2026.3', 'url': DOWNLOAD,
     'locator': 'Release 2026.3 (16 September 2026), reproduced in the supplied dated workbook.'},
    {'id': 'gtop-method', 'title': 'The IUPHAR/BPS Guide to PHARMACOLOGY in 2026',
     'url': 'https://doi.org/10.1093/nar/gkaf1067', 'locator': 'Database description and attribution.'},
    {'id': 'gtop-license', 'title': 'IUPHAR/BPS Guide to PHARMACOLOGY licensing and attribution',
     'url': GUIDE + '/about.jsp', 'locator': 'Database ODbL. Database contents CC BY-SA 4.0. Source-labelled selection and normalization.'},
]
AXES = ('primary_action','binding_topology','allosteric_mode','antagonism_mechanism','bias_status')
LEVEL = {'reported_activity': 1, 'measured_inactive': 2, 'measured_affinity': 3}


def text(value):
    return str(value).strip() if value is not None else ''


def parts(value, separator='|'):
    return [part.strip() for part in text(value).split(separator) if part.strip()]


def identity_id(prefix, *values):
    return prefix + '-' + hashlib.sha256('|'.join(values).encode()).hexdigest()[:16]


def records(workbook, sheet):
    it = workbook[sheet].values
    head = next(it)
    for i, row in enumerate(it, 2):
        yield i, dict(zip(head, row))


def reference(sheet, row, url, detail=''):
    return {'id': 'workbook-' + sheet.lower().replace(' ', '-') + '-' + str(row),
            'title': f'{TITLE} · {sheet}, row {row}', 'url': url or DOWNLOAD,
            'locator': f'{sheet}, row {row}. {detail}'.strip()}


def paper(pmid):
    return {'id': 'gtop-pmid-' + pmid, 'title': 'Source publication · PMID ' + pmid,
            'url': 'https://pubmed.ncbi.nlm.nih.gov/' + pmid + '/', 'locator': 'Publication cited by the source workbook.'}


def qualifiers(r):
    return {k: text(r[k]) for k in AXES if text(r.get(k)) not in ('', 'unknown', 'not applicable')}


def short(value):
    return f'{value:.5g}' if isinstance(value, float) else text(value)


def make_catalog(path):
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True)
    taxdefs = {r['term']: {k: r[k] for k in ('axis','term','parent_term','definition') if r[k]}
               for _, r in records(workbook, 'Taxonomy Reference')}
    matrix = {text(r['Target ID']): (row, r) for row,r in records(workbook, 'Taxonomy Matrix')}
    receptors = list(records(workbook, 'Receptor List Completed'))
    acc_counts = Counter(text(r['Human UniProt']) for _,r in receptors if r.get('Human UniProt'))
    targets, by_target, compounds, by_ligand = {}, {}, {}, {}
    for row,r in receptors:
        oid = text(r['Target ID'])
        acc = text(r['Human UniProt'])
        # A subunit's accession cannot stand for an assembly, even for homomeric assemblies.
        if re.fullmatch(r'[A-Z0-9]{6,10}', acc) and acc_counts[acc] == 1 and not r['Subunit IDs']:
            tid = {'P14416':'d2', 'P31645':'sert'}.get(acc, 'uniprot-' + acc.lower())
        else:
            tid = 'gtop-target-' + oid
        n, mx = matrix[oid]
        terms = set(parts(mx['Current supported terms across assays'], ';'))
        terms.update(k for k in taxdefs if mx.get(k))
        tax = dict(target_id=oid, receptor=r['Receptor'], gene=text(r['Gene Symbol']), target_class=r['Target Class'],
                   family=r['Family'], subunits=text(r['Subunit IDs']), composition=text(r['Subunit composition']),
                   uniprot=acc, sheet='Receptor List Completed', row=row, url=r['Target URL'], terms=sorted(terms))
        refs = [reference('Receptor List Completed', row, r['Target URL'], 'GtoPdb receptor record ' + oid + '.'),
                reference('Taxonomy Matrix', n, r['Target URL'], 'Action terms aggregated across ligands and assays.')]
        targets[tid] = dict(id=tid, name=r['Receptor'], url=r['Target URL'], gene=tax['gene'], species='Human',
                            uniprot=acc, taxonomy=[tax], workbook_sources=refs, aliases=[r['Receptor']],
                            terms=[oid, *filter(None, (tax['gene'], acc, tax['target_class'], tax['family'],
                                                        tax['composition'])), *sorted(terms)])
        by_target[oid] = tid

    aliases = defaultdict(set)
    for row,r in records(workbook, 'Ligand Reference'):
        lid = text(r['Ligand ID'])
        cid = 'gtop-ligand-' + lid
        names = list(dict.fromkeys([r['Name'], *parts(r['INN']), *parts(r['Synonyms'])]))
        src = reference('Ligand Reference', row, r['Ligand URL'], RELEASE + ' ligand ' + lid + '.')
        compounds[cid] = dict(id=cid,name=r['Name'],url=r['Ligand URL'],aliases=names,atc=[],gtop_id=lid,
                              inchikey=text(r['InChIKey']),chembl_id=text(r['ChEMBL ID']),
                              pubchem_cid=text(r['PubChem CID']),ligand_type=r['Type'],workbook_sources=[src])
        for name in names:
            aliases[name.casefold()].add(cid)
        by_ligand[lid] = cid

    catalog = {}
    def add(cid, tid, status, obs, references):
        key = cid,tid
        entry = catalog.setdefault(key, dict(compound=cid,target=tid,status='reported_activity',observations=[],sources={}))
        if LEVEL[status] > LEVEL[entry['status']]:
            entry['status'] = status
        entry['observations'].append(dict(obs, source_ids=[r['id'] for r in references]))
        for ref in references:
            entry['sources'][ref['id']] = ref

    for row,r in records(workbook, 'Current Human Interactions'):
        lid, oid = text(r['Ligand ID']), text(r['Target ID'])
        unit, action = text(r['Affinity Units']), text(r['Action']) or text(r['Type'])
        median, low, high = (r.get('Affinity ' + k) for k in ('Median','Low','High'))
        measured = any(x not in (None, '') for x in (median,low,high)) and unit not in ('', '-')
        original_relation = text(r['Original Affinity Relation'])
        # The source inequality describes concentration. pX = -log10(X) reverses its direction.
        prelation = {'>':'<','<':'>','~':'~','=':'='}.get(original_relation, '') if measured else ''
        numeric = [f'{unit} {prelation} {short(median)}'.strip()] if measured and median is not None else []
        if measured and (low is not None or high is not None):
            limits = [k + ' ' + short(v) for k,v in [('low',low),('high',high)] if v is not None]
            numeric.append(unit + ' ' + ', '.join(limits))
        q = qualifiers(r)
        display = ' · '.join([*numeric, *dict.fromkeys([v for v in [action,*q.values()] if v and v.casefold()!=action.casefold()] or [action])])
        # Keep the original drug action alongside independent taxonomy qualifiers.
        if action and action.casefold() not in display.casefold():
            display += ' · ' + action
        obs = dict(type=unit if measured else 'Action annotation', value=median, unit=unit if measured else '',
                   relation=prelation, low=low, high=high, action=action, species='Human', taxonomy=q, display=display.strip(' ·'),
                   sheet='Current Human Interactions',row=row,release=RELEASE,
                   interaction_id=text(r['Interaction ID']),id_join_status=r['ID join status'],source_csv_row=r['Source CSV data index'])
        original = {k:r[k] for k in ('Original Affinity Units','Original Affinity Relation','Original Affinity Low nm',
                                     'Original Affinity Median nm','Original Affinity High nm') if r.get(k) not in ('',None,'-')}
        if original:
            obs['original_measurement'] = original
        for dest,field in [('assay','Assay Description'),('ligand_context','Ligand Context'),('site','Receptor Site')]:
            if r.get(field):
                obs[dest] = r[field]
        refs = [reference('Current Human Interactions',row,r['Target URL'],
                          f"{RELEASE}. Source CSV data index {r['Source CSV data index']}. Interaction ID {r['Interaction ID']}"
                          f" ({r['ID join status']}).")]
        refs.extend(paper(p) for p in re.findall(r'\d+',text(r['PubMed ID'])))
        status = 'measured_affinity' if measured and unit in ('pKi','pKd') else 'reported_activity'
        add(by_ligand[lid],by_target[oid],status,obs,refs)

    for row,r in records(workbook, 'Action Records'):
        lname = text(r.get('Ligand name')) or text(r['ligand_id'])
        if not lname:
            continue
        cid = by_ligand.get(text(r['GtoPdb ligand ID']))
        if not cid:
            matches = aliases[lname.casefold()]
            cid = next(iter(matches)) if len(matches)==1 else identity_id('workbook-ligand',lname.casefold())
        publication = text(r['Source URL'])
        pmids = re.findall(r'\d+',text(r['source_pubmed_ids']))
        url = publication or (paper(pmids[0])['url'] if pmids else text(r['Target URL']) or DOWNLOAD)
        ref = reference('Action Records',row,url,text(r['Record origin']) + ' · ' + text(r['Mapping level']) + '.')
        compounds.setdefault(cid,dict(id=cid,name=lname,aliases=[lname],atc=[],url=url,workbook_sources=[ref]))
        oid = text(r.get('target_id'))
        species = text(r['Target species'])
        assembly = text(r['Receptor assembly'])
        tid = by_target.get(oid)
        if r['Mapping level']=='receptor_assembly' or (species and species != 'Human'):
            if not assembly:
                assembly = text(r['Receptor'])
            tid = identity_id('workbook-assembly', assembly, species)
            label = f'{assembly} ({species})'
            related = text(r.get('Related target IDs') or oid)
            tax = dict(target_id=related, receptor=label, gene='', target_class='Study-specific assembly',
                       family='',subunits='',composition=assembly,uniprot='',sheet='Action Records',
                       row=row,url=url,terms=[])
            targets.setdefault(tid,dict(id=tid,name=label,aliases=[assembly],gene='',terms=[assembly,species],
                                        species=species,url=url,taxonomy=[tax],workbook_sources=[ref]))
        if not tid:
            raise ValueError(f'Missing target at Action Records row {row}')
        q = qualifiers(r)
        potency = text(r.get('source_potency'))
        action = text(r['primary_action'])
        desc = list(dict.fromkeys(v for v in [action,*q.values(),potency,species] if v))
        mapping = text(r['Mapping level'])
        obs = dict(type='Workbook action annotation', value=None, unit='', action=action,
                   display=' · '.join(desc) + ' · ' + text(r['Record origin']), taxonomy=q, species=species,
                   potency_as_reported=potency,sheet='Action Records',row=row,mapping_level=mapping)
        if assembly: obs['assembly']=assembly
        if r.get('Assay context'): obs['assay']=r['Assay context']
        # Keep earlier examples as dated annotations, never as additional independent human assays.
        add(cid,tid,'reported_activity',obs,[ref,*[paper(p) for p in pmids]])

    workbook.close()
    for it in catalog.values():
        it['sources'] = list(it['sources'].values())
    meta = dict(title='User-supplied receptor taxonomy workbook · ' + RELEASE, version=RELEASE,
                url=DOWNLOAD,sources=SOURCES,workbook_filename=TITLE,
                workbook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),taxonomy_definitions=taxdefs,
                license='GtoPdb database ODbL; its contents CC BY-SA 4.0.', provider='GtoPdb')
    return dict(metadata=meta,compounds=list(compounds.values()),targets=list(targets.values()),interactions=list(catalog.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=make_catalog(args.workbook)
    args.output.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    print({key:len(result[key]) for key in ('compounds','targets','interactions')})
