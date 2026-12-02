# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Explicit DSM-5-TR chapter placement for the existing numerical library.

This module reads reviewed classification data only. Chapter placement does not
validate a numerical model or turn a broad scaffold into a diagnostic test.
"""
import copy
from functools import lru_cache
import json
from pathlib import Path


DATA_PATH = Path(__file__).with_name('dsm_categories.json')
SCHEMA = 'neuroworkbench-dsm-chapters-v1'
MAPPING_STATUSES = {'exact', 'alias', 'umbrella', 'chapter_scaffold'}


def validate_taxonomy(data):
    """Reject malformed category data, unresolved mappings, and alias drift."""
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError('Unrecognized DSM chapter data format.')
    category_rows = data.get('categories')
    models = data.get('models')
    if not isinstance(category_rows, list) or not category_rows or not isinstance(models, dict) or not models:
        raise ValueError('DSM chapter data must contain categories and model mappings.')
    categories_by_id, orders = {}, set()
    for category in category_rows:
        if not isinstance(category, dict) or set(category) != {'id', 'name', 'order'}:
            raise ValueError('A DSM category must contain its id, name, and chapter order.')
        category_id, name, order = category['id'], category['name'], category['order']
        if not isinstance(category_id, str) or not category_id or not isinstance(name, str) or not name.strip():
            raise ValueError('DSM category identifiers and names must be nonempty text.')
        if isinstance(order, bool) or not isinstance(order, int) or order <= 0:
            raise ValueError('DSM chapter order must be a positive integer.')
        if category_id in categories_by_id or order in orders:
            raise ValueError('DSM categories must have unique identifiers and chapter orders.')
        categories_by_id[category_id] = category
        orders.add(order)
    for model_id, mapping in models.items():
        if not isinstance(model_id, str) or Path(model_id).name != model_id or not model_id.endswith('.py'):
            raise ValueError('DSM mappings must use simple numerical-model filenames.')
        if not isinstance(mapping, dict) or mapping.get('category_id') not in categories_by_id:
            raise ValueError('DSM model mapping references an unknown category: ' + model_id)
        if mapping.get('mapping_status') not in MAPPING_STATUSES:
            raise ValueError('DSM model mapping has an unknown mapping status: ' + model_id)
        labels = mapping.get('dsm_labels')
        if not isinstance(labels, list) or not labels or not all(isinstance(label, str) and label.strip() for label in labels):
            raise ValueError('DSM model mapping must record its reviewed classification labels: ' + model_id)
        references = mapping.get('cross_reference_categories', [])
        if not isinstance(references, list) or any(reference not in categories_by_id for reference in references):
            raise ValueError('DSM cross-reference uses an unknown category: ' + model_id)
        canonical = mapping.get('duplicate_of')
        if canonical is not None:
            if canonical == model_id or canonical not in models:
                raise ValueError('DSM duplicate mapping has no canonical model: ' + model_id)
            if models[canonical].get('category_id') != mapping['category_id']:
                raise ValueError('Duplicate models must share their DSM chapter: ' + model_id)
    return data


@lru_cache(maxsize=1)
def taxonomy_source():
    return DATA_PATH.read_bytes()


@lru_cache(maxsize=1)
def _taxonomy():
    return validate_taxonomy(json.loads(taxonomy_source().decode('utf-8')))


def categories():
    """Return an independent copy of the complete Section II chapter order."""
    return copy.deepcopy(sorted(_taxonomy()['categories'], key=lambda category: category['order']))


def category_for_model(model_id):
    """Look up reviewed chapter placement; never infer it from filename words."""
    mapping = _taxonomy()['models'].get(model_id)
    if mapping is None:
        raise ValueError('No reviewed DSM chapter mapping for model: ' + str(model_id))
    category_id = mapping['category_id']
    return next(dict(category) for category in _taxonomy()['categories'] if category['id'] == category_id)


def classification_for_model(model_id):
    """Expose the reviewed name/status notes without claiming diagnostic validity."""
    category = category_for_model(model_id)
    mapping = copy.deepcopy(_taxonomy()['models'][model_id])
    mapping['category'] = category
    return mapping


def validate_model_coverage(model_ids):
    """Require an explicit mapping for every packaged source and no stale entries."""
    actual = set(model_ids)
    mapped = set(_taxonomy()['models'])
    missing, stale = sorted(actual - mapped), sorted(mapped - actual)
    if missing or stale:
        raise ValueError('DSM model coverage differs from the library; missing=' + repr(missing) + '; stale=' + repr(stale))

