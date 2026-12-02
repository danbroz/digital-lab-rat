# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Match curated molecular observations to an explicit pathway in a local disorder model."""
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from chapters import CHAPTER_FILES
from engine import MODEL_DIR, catalog, numerical_sections
from reference import compare_model_defaults

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = 'major_depressive_disorder_model.py'
REPORT_TYPE = 'molecular-target-experiment-v1'

METHOD = (
    'At each observed visit, the selected model starts at its disorder-default inputs. '
    'The experimental pathway value is its original score plus coupling × observed occupancy / 100, '
    'bounded to 0–1. The original downstream equations then run with that value. '
    'Positive coupling increases the selected pathway score and negative coupling decreases it. '
    'Zero reproduces the original equations. The hypothetical neurotypical reference stays fixed. '
    'The coupling is a user assumption. The imaging study measured target occupancy, '
    'and the model scores have no clinical calibration. Each visit is evaluated independently.'
)


@lru_cache(maxsize=1)
def evidence():
    pairs, models = {}, {}
    for filename in ('evidence.json', 'dopamine.json'):
        data = json.loads((ROOT / 'molecular_studies' / filename).read_text(encoding='utf-8'))
        if pairs.keys() & data['pairs'].keys():
            raise ValueError('Duplicate compound–target record.')
        pairs.update(data['pairs'])
        for model, mapping in data['models'].items():
            for pair in mapping['pairs']:
                models.setdefault(model, {})[pair] = mapping
    return {'pairs': pairs, 'models': models}


@lru_cache(maxsize=8)
def binding(pair):
    if pair not in evidence()['pairs'] or not pair.replace('-', '').isalnum():
        raise ValueError('Choose a compound and target listed for this model.')
    record = json.loads((ROOT / 'molecular_binding' / (pair + '.json')).read_text(encoding='utf-8'))
    if record['id'] != pair:
        raise ValueError('The binding record does not match the selected pair.')
    return record


def _model_pairs(model, entry=None):
    mappings = evidence()['models']
    if model in mappings:
        return mappings[model]
    # The catalog identifies legacy aliases by their matching source fingerprint.
    if entry is None:
        entry = next((m for m in catalog() if m['id'] == model), {})
    return mappings.get(entry.get('duplicate_of'), {})


# These IDs retain the four shareable experiments published before the catalog expansion.
BENCHMARKS = {'escitalopram-sert': ('escitalopram', 'sert'), 'paroxetine-sert': ('paroxetine', 'sert'),
              'sertraline-sert': ('sertraline', 'sert'), 'risperidone-d2': ('risperidone', 'd2')}
BENCHMARK_IDS = {values: pair for pair, values in BENCHMARKS.items()}
AFFINITY_LABELS = {
    'measured_affinity': ('Measured affinity', 'The catalog includes a binding-affinity measurement for this pair.'),
    'measured_inactive': ('Reported inactive in an assay', 'The source explicitly reports inactivity under its assay conditions.'),
    'reported_activity': ('Reported interaction', 'The source describes an interaction. Its assay or mechanism is identified below.'),
    'unreported': ('No catalog interaction record', 'This catalog has no interaction record for this combination. Its affinity remains unknown.'),
}
MANUAL_METHOD = ('The user selects one disorder input and its absolute value. The original model runs with '
                 'all other inputs at their disorder defaults. The neurotypical reference stays fixed. '
                 'This hypothetical change has no measured relationship to the selected compound or target.')


@lru_cache(maxsize=1)
def compound_catalog():
    raw = json.loads((ROOT / 'molecular_catalog' / 'catalog.json').read_text(encoding='utf-8'))
    return (raw['metadata'], {x['id']: x for x in raw['compounds']}, {x['id']: x for x in raw['targets']},
            {(x['compound'], x['target']): x for x in raw['interactions']})


def _pair_id(compound, target):
    return BENCHMARK_IDS.get((compound, target), compound + '~' + target)


def _constituents(pair):
    if pair in BENCHMARKS:
        return BENCHMARKS[pair]
    parts = pair.split('~')
    if len(parts) != 2:
        raise ValueError('Choose a compound and target from the catalog.')
    return tuple(parts)


@lru_cache(maxsize=1)
def catalog_options():
    metadata, compounds, targets, records = compound_catalog()
    known = {}
    for c, t in sorted(records.keys() | BENCHMARK_IDS.keys()):
        if c in compounds and t in targets:
            known.setdefault(c, []).append(t)
    def picker(entity):
        fields = ('id', 'name', 'aliases', 'atc', 'gene', 'terms', 'species', 'accessions',
                  'gtop_id', 'chembl_id', 'pubchem_cid', 'target_class')
        return {k: entity[k] for k in fields if entity.get(k)}
    return {'compounds': [picker(x) for x in compounds.values()], 'targets': [picker(x) for x in targets.values()],
            'known_targets': known, 'metadata': {k:v for k,v in metadata.items() if k != 'supplements'}}


def molecular_targets(model, include_options=True):
    if not isinstance(model, str) or model not in CHAPTER_FILES:
        raise ValueError('Choose a disorder model from this library.')
    entries = catalog()
    models = [{'id': m['id'], 'name': m['name']} for m in entries if m['available'] and not m.get('duplicate_of')]
    models.sort(key=lambda m: (m['id'] != DEFAULT_MODEL, m['name'].casefold()))
    mapped = _model_pairs(model, next(m for m in entries if m['id'] == model))
    pairs = [{**{k: binding(pair)[k] for k in ('id', 'compound', 'target')},
              'compound_id': c, 'target_id': t, 'mapped': pair in mapped} for pair, (c, t) in BENCHMARKS.items()]
    pairs.sort(key=lambda p: not p['mapped'])
    result = {'model_id': model, 'models': models, 'pairs': pairs}
    return {**catalog_options(), **result} if include_options else result


def _bounded(value, low, high, query, field):
    if query and isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            value = None
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError(f'{field} must be a finite number from {low} to {high}.')
    return float(value)


def parse_settings(settings, *, query=False):
    keys = {'model', 'pair', 'compound', 'target', 'study', 'coupling', 'input_key', 'input_value'}
    if not isinstance(settings, dict) or set(settings) - keys:
        raise ValueError('Choose a model, compound and target with valid experiment settings.')
    model, pair = settings.get('model'), settings.get('pair')
    if not isinstance(model, str) or model not in CHAPTER_FILES:
        raise ValueError('Choose a disorder model from this library.')
    _, compounds, targets, _ = compound_catalog()
    if pair is not None and not isinstance(pair, str):
        raise ValueError('Choose a compound and target from the catalog.')
    if 'compound' in settings or 'target' in settings:
        c, t = settings.get('compound'), settings.get('target')
        if not isinstance(c, str) or not isinstance(t, str) or c not in compounds or t not in targets:
            raise ValueError('Choose both a compound and a target from the catalog.')
        if pair is not None and _constituents(pair) != (c, t):
            raise ValueError('The compound and target must match the selected pair.')
    elif pair:
        c, t = _constituents(pair)
        if c not in compounds or t not in targets:
            raise ValueError('Choose a compound and target from the catalog.')
    else:
        raise ValueError('Choose both a compound and a target from the catalog.')
    pair = _pair_id(c, t)
    coupling = _bounded(settings.get('coupling', 0), -1, 1, query, 'Coupling')
    study = settings.get('study')
    studies = evidence()['pairs'].get(pair, {}).get('studies', [])
    if study is None:
        study = studies[0]['id'] if studies else None
    elif not isinstance(study, str) or not any(s['id'] == study for s in studies):
        raise ValueError('Choose a published occupancy study listed for this compound and target.')
    if 'input_key' not in settings and 'input_value' not in settings:
        return model, pair, study, coupling
    key = settings.get('input_key')
    entry = next(m for m in catalog() if m['id'] == model)
    if pair in _model_pairs(model, entry):
        raise ValueError('This model and pair use the curated pathway sensitivity.')
    if not isinstance(key, str) or key not in {p['key'] for p in entry['parameters']}:
        raise ValueError('Choose a real editable input of the selected disorder model.')
    value = _bounded(settings.get('input_value'), 0, 1, query, 'Input value')
    return model, pair, study, coupling, key, value


@lru_cache(maxsize=32)
def _baseline(model, digest):
    result = compare_model_defaults(model)
    if result['source_sha256'] != digest:
        raise ValueError('The selected equation has changed. Reload the model.')
    return result


def affinity_for(compound, target):
    """Return the catalog observations and source citations for a resolved pair."""
    metadata, compounds, targets, interactions = compound_catalog()
    record = interactions.get((compound, target), {})
    status = record.get('status', 'unreported')
    label, description = AFFINITY_LABELS[status]
    if status != 'measured_inactive' and record.get('has_inactive_evidence'):
        description += ' At least one assay also reports inactivity under its own conditions.'
    record_sources = list(record.get('sources', []))
    references = [*compounds[compound].get('workbook_sources', []), *targets[target].get('workbook_sources', [])]
    for item, kind in [(compounds[compound], 'Compound'), (targets[target], 'Target')]:
        if item.get('url'):
            references.append({'title': item['name'], 'url': item['url'], 'locator': kind + ' record in the source catalog.'})
    references.extend(metadata.get('sources', []))
    if metadata.get('url'):
        references.append({'title': metadata['title'], 'url': metadata['url'],
                           'locator': 'Source catalog · ' + str(metadata.get('version', ''))})
    existing = {(s.get('id'), s['url'], s.get('locator')) for s in record_sources}
    for item in references:
        key = item.get('id'), item.get('url'), item.get('locator')
        if item.get('url') and key not in existing:
            existing.add(key)
            record_sources.append(item)
    observations = []
    for row in record.get('observations', []):
        display = row.get('display')
        if not display:
            fields = [row.get('type'), row.get('relation'), row.get('value'), row.get('unit'),
                      row.get('action'), row.get('assay')]
            display = ' '.join(str(x) for x in fields if x is not None and x != '')
        if row.get('sheet') == 'Current Human Interactions' and row.get('value') is None:
            original_relation = row.get('original_measurement', {}).get('Original Affinity Relation')
            if original_relation in ('<', '>', '~'):
                display += f' · source concentration qualifier {original_relation} (range endpoints as reported)'
        comment = row.get('activity_comment')
        if comment and comment.casefold() not in display.casefold():
            display += ' · ' + comment
        observations.append({**row, 'display': display})
    return {**record, 'status': status, 'label': label, 'description': description, 'observations': observations,
            'sources': record_sources}


def experiment(model, pair, study_id, coupling, input_key=None, input_value=None):
    entry = next(m for m in catalog() if m['id'] == model)
    baseline = _baseline(model, entry['source_sha256'])
    c, t = _constituents(pair)
    metadata, compounds, targets, _ = compound_catalog()
    raw_mapping = _model_pairs(model, entry).get(pair)
    mapping = None
    if raw_mapping:
        mapping = {**raw_mapping, 'sources': [s for s in raw_mapping['sources'] if pair in s.get('pairs', [pair])]}
    studies = evidence()['pairs'].get(pair, {}).get('studies', [])
    study = next((s for s in studies if s['id'] == study_id), None)
    defaults = {p['key']: p['default'] for p in entry['parameters']}
    source = (model, entry['class_name'], entry['source_sha256'])
    inputs = [{'id': r['key'], 'name': r['name'], 'default': defaults[r['key']], 'reference': r['reference'],
               'description': r['definition']} for r in baseline['inputs']]
    outputs = [{'section_key': s['key'], 'key': r['key'], 'name': r['name'], 'reference': r['reference'],
                'baseline': r['value']} for s in baseline['sections'] for r in s['rows']]
    manual = None
    if input_key is not None:
        scenario = numerical_sections(*source, defaults | {input_key: input_value})
        values = {(s['key'], r['key']): r['value'] for s in scenario for r in s['rows']}
        for row in outputs:
            row['scenario'] = values[row['section_key'], row['key']]
        manual = {'input_key': input_key, 'input_value': input_value, 'default': defaults[input_key],
                  'input_name': next(p['name'] for p in inputs if p['id'] == input_key), 'method': MANUAL_METHOD}
    target = targets[t]
    if target.get('taxonomy'):
        labels = {term for tax in target['taxonomy'] for term in tax.get('terms', [])}
        abbreviations = {'PAM': 'positive allosteric modulator (PAM)', 'NAM': 'negative allosteric modulator (NAM)',
                         'SAM': 'silent allosteric modulator (SAM/NAL)', 'biased': 'biased ligand'}
        labels.update(abbreviations[term] for term in tuple(labels) if term in abbreviations)
        definitions = {term: data for term, data in metadata.get('taxonomy_definitions', {}).items() if term in labels}
        target = {**target, 'taxonomy_definitions': [definitions[k] for k in sorted(definitions)]}
    has_benchmark = pair in BENCHMARKS
    sensitivity = {'coupling': coupling, 'method': 'This combination has no curated link from measured '
                   'target occupancy to a disorder equation. The model defaults and fixed reference are available.',
                   'series': []}
    if mapping and study:
        sensitivity = _sensitivity(mapping, study, source, defaults, outputs, coupling)
    return {'report_type': REPORT_TYPE, 'model_id': model, 'model': entry['name'], 'pair': pair,
            'compound': compounds[c], 'target': target, 'catalog_metadata': metadata,
            'affinity': affinity_for(c, t), 'availability': {'binding': has_benchmark, 'study': bool(study),
            'mapping': bool(mapping), 'sensitivity': bool(mapping and study)},
            'source': entry['source'], 'source_sha256': entry['source_sha256'],
            'binding': binding(pair) if has_benchmark else None,
            'replay_url': '/api/molecular-replay?pair=' + pair if has_benchmark else None,
            'mapping': mapping, 'study': study, 'studies': [{'id': s['id'], 'title': s['title']} for s in studies],
            'profiles': {'disorder_defaults': defaults, 'neurotypical_reference': {r['id']: r['reference'] for r in inputs}},
            'inputs': inputs, 'baseline_outputs': outputs, 'manual': manual, 'sensitivity': sensitivity}


def _sensitivity(mapping, study, source, defaults, outputs, coupling):
    selected_node = mapping['node']
    series = {(row['section_key'], row['key']): {**row, 'values': []} for row in outputs}
    original = {key: line['baseline'] for key, line in series.items()}
    if sum(key[1] == selected_node for key in series) != 1:
        raise ValueError('The mapped pathway must identify one reported output in this model.')
    samples = {0.0: original}
    for point in study['points']:
        occupancy = point['value']
        if not math.isfinite(occupancy) or not 0 <= occupancy <= 100:
            raise ValueError('Occupancy is outside the supported study range.')
        shift = coupling * occupancy / 100
        if shift not in samples:
            sections = numerical_sections(*source, defaults,
                                          pathway=mapping.get('variable', selected_node), pathway_shift=shift)
            samples[shift] = {(s['key'], r['key']): r['value'] for s in sections if s['key'] != 'inputs'
                              for r in s['rows']}
        for key, line in series.items():
            line['values'].append(samples[shift][key])
    ordered = sorted(series.values(), key=lambda line: (line['key'] != selected_node,
                     -max(abs(v - line['baseline']) for v in line['values']), line['name']))
    return {'coupling': coupling, 'method': METHOD, 'series': ordered}


def binding_inputs(pair):
    """Resolve only the reviewed, local files specified by this binding benchmark."""
    base = ROOT / 'molecular_binding'
    paths = []
    for name in binding(pair)['replay_files']:
        path = base / name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.resolve() != path or not path.is_file():
            raise ValueError('A required docking input is unavailable.')
        paths.append(path)
    return paths


def replay_archive(pair):
    record = binding(pair)
    base = ROOT / 'molecular_binding'
    buffer = BytesIO()
    # The reproducible deployment image timestamps source files at the Unix epoch.
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED, strict_timestamps=False) as archive:
        for name in ('LICENSING.md', 'LICENSE'):
            archive.write(ROOT.parent / name, name)
        for path in binding_inputs(pair):
            archive.write(path, path.relative_to(base).as_posix())
        archive.write(base / (pair + '.json'), 'published-result.json')
        archive.writestr('README.txt', 'Digital Lab Rat · ' + record['compound'] + ' and ' + record['target'] +
                         '\n\nFrom the extracted directory, with Python 3 and ' + record['docking']['engine'] +
                         ' available as vina on PATH, run:\n\n' + record['replay_command'] +
                         '\n\nCompare result.json with published-result.json. The prepared inputs, atom correspondence, '
                         'random seed and search settings are included. The preparation script records how '
                         'the deposited experimental structure was processed.\n')
    return buffer.getvalue()


def capture_files(result):
    """Capture the exact software and data needed to replay both parts of the experiment."""
    model = MODEL_DIR / result['model_id']
    files = [ROOT.parent / 'LICENSING.md', ROOT.parent / 'LICENSE', model,
             *(ROOT / name for name in ('molecular.py', 'reference.py', 'reference_circuit.py',
             'engine.py', 'chapters.py', 'definitions.py', 'dsm.py', 'dsm_categories.json', 'term_definitions.json')),
             ROOT / 'molecular_studies' / 'evidence.json', ROOT / 'molecular_studies' / 'dopamine.json',
             ROOT / 'molecular_catalog' / 'build_catalog.py', ROOT / 'molecular_catalog' / 'broad.py',
             ROOT / 'molecular_catalog' / 'workbook.py']
    # The legacy alias needs its identical canonical source present for offline catalog matching.
    entry = next(m for m in catalog() if m['id'] == result['model_id'])
    if entry.get('duplicate_of'):
        files.append(MODEL_DIR / entry['duplicate_of'])
    if result['binding']:
        files.extend([ROOT / 'molecular_binding' / (result['pair'] + '.json'), *binding_inputs(result['pair'])])
    records = []
    for path in dict.fromkeys(files):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if path == model and digest != result['source_sha256']:
            raise ValueError('The equation source changed during this run.')
        if path.is_relative_to(ROOT / 'molecular_binding'):
            expected = result['binding']['input_sha256'].get(path.relative_to(ROOT / 'molecular_binding').as_posix())
            if expected is not None and expected != digest:
                raise ValueError('The prepared docking input has changed since this benchmark was recorded.')
        records.append({'source': path.relative_to(ROOT.parent).as_posix(), 'title': path.name,
                        'kind': 'model' if path == model else 'support',
                        'source_sha256': digest, 'content': raw.decode('utf-8')})
    # Archive just the selected catalog rows, under their original schema. This lets the
    # archived code reproduce an unreported combination, too, without bundling unrelated drugs.
    meta, compounds, targets, interactions = compound_catalog()
    c, t = _constituents(result['pair'])
    selection = {'metadata': meta, 'compounds': [compounds[c]], 'targets': [targets[t]],
                 'interactions': [interactions[c, t]] if (c, t) in interactions else []}
    content = json.dumps(selection, ensure_ascii=False, sort_keys=True, indent=2) + '\n'
    records.append({'source': 'brain-ui/molecular_catalog/catalog.json', 'title': 'Selected source catalog records',
                    'kind': 'data', 'source_sha256': hashlib.sha256(content.encode()).hexdigest(), 'content': content})
    return {'status': 'captured', 'files': records, 'unavailable': []}
