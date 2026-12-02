# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Discovery and unambiguous selection from the local Digital Lab Rat catalogs."""

from collections import defaultdict
from functools import cached_property
import unicodedata

from dsm import classification_for_model
from engine import catalog
from molecular import BENCHMARK_IDS, compound_catalog


def _fold(text):
    # Keep signs and punctuation that distinguish chemical forms and stereoisomers.
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _sort_key(row):
    return (_fold(row['name']), row['id'])


class Catalog:
    def __init__(self):
        self._exact = {}
        self._search_text = {}

    @cached_property
    def _model_rows(self):
        return [row for row in catalog() if row['available']]

    @cached_property
    def models(self):
        return {row['id']: row for row in self._model_rows if not row.get('duplicate_of')}

    @cached_property
    def compounds(self):
        return compound_catalog()[1]

    @cached_property
    def targets(self):
        return compound_catalog()[2]

    def _rows(self, kind):
        if kind not in ('models', 'compounds', 'targets'):
            raise ValueError('Choose models, compounds, or targets.')
        return getattr(self, kind)

    def _index(self, kind):
        if kind in self._exact:
            return
        rows = self._rows(kind)
        names = defaultdict(set)
        searchable = {}
        model_aliases = defaultdict(list)
        if kind == 'models':
            for row in self._model_rows:
                model_aliases[row.get('duplicate_of') or row['id']].extend(
                    [row['id'], row['id'].removesuffix('.py')])

        for key, row in rows.items():
            identities = [key, row['name'], *row.get('aliases', [])]
            context = []
            if kind == 'models':
                identities.extend([row['class_name'], *model_aliases[key],
                                   *classification_for_model(key)['dsm_labels']])
                context.append(row['category']['name'])
            elif kind == 'compounds':
                identities.extend(row.get(field, '') for field in
                                  ('broad_name', 'inchikey', 'chembl_id', 'pubchem_cid', 'gtop_id', 'drugcentral_id'))
                identities.extend(row.get('atc', []))
                context.extend([row.get('ligand_type', ''), row.get('broad_phase', '')])
            else:
                identities.append(row.get('gene', ''))
                accessions = row.get('accessions', [])
                if len(accessions) == 1:
                    identities.extend(accessions)
                for record in row.get('taxonomy', []):
                    identities.extend([record.get('receptor', ''), record.get('target_id', '')])
                if not accessions:
                    # Some workbook assemblies name just one subunit accession. Keep
                    # those records searchable by accession without treating it as an alias.
                    if not any(t.get('subunits') for t in row.get('taxonomy', [])):
                        identities.append(row.get('uniprot', ''))
                terms = row.get('terms', [])
                definitions = compound_catalog()[0].get('taxonomy_definitions', {})
                context.extend(definitions[t]['definition'] for t in terms if t in definitions)
                context.extend([*accessions, *terms, row.get('species', ''), row.get('target_class', '')])
            for value in identities:
                if value:
                    names[_fold(str(value))].add(key)
            searchable[key] = _fold(' '.join(str(v) for v in [*identities, *context] if v))
        self._exact[kind], self._search_text[kind] = names, searchable

    def resolve(self, kind, selector):
        rows = self._rows(kind)
        if not isinstance(selector, str) or not selector.strip():
            raise ValueError(f'Enter a nonempty {kind[:-1]} name or ID.')
        selector = selector.strip()
        if selector in rows:
            return selector
        self._index(kind)
        candidates = self._exact[kind].get(_fold(selector), set())
        if len(candidates) == 1:
            return next(iter(candidates))
        if candidates:
            choices = sorted((rows[key] for key in candidates), key=_sort_key)
            message = f'Ambiguous {kind[:-1]} {selector!r}. Choose an exact ID.'
        else:
            choices = self.search(kind, selector)
            message = f'Unknown {kind[:-1]} {selector!r}. Search the {kind} catalog for a name or ID.'
        if choices:
            examples = ', '.join(f"{row['name']} [{row['id']}]" for row in choices[:8])
            message += ' Matches: ' + examples
            if len(choices) > 8:
                message += f' ({len(choices)} total)'
        raise ValueError(message)

    def search(self, kind, query=''):
        rows = self._rows(kind)
        self._index(kind)
        words = _fold(query).split()
        return sorted((rows[key] for key, text in self._search_text[kind].items()
                       if all(word in text for word in words)), key=_sort_key)

    @cached_property
    def _documented(self):
        by_compound = defaultdict(set)
        for compound, target in compound_catalog()[3].keys() | BENCHMARK_IDS.keys():
            by_compound[compound].add(target)
        return by_compound

    def targets_for(self, compound_id):
        if compound_id not in self.compounds:
            raise ValueError(f'Unknown compound ID {compound_id!r}.')
        return sorted(self._documented.get(compound_id, ()),
                      key=lambda target: ((compound_id, target) not in BENCHMARK_IDS, _sort_key(self.targets[target])))

    def inputs_for(self, model_id):
        return self.models[self.resolve('models', model_id)]['parameters']
