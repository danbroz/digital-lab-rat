# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Plain-language glossary for model controls, output rows and sections.

The checked-in glossary is authored from source-model descriptions and primary
reference material. It explains terminology, not clinical model validity.
"""
from functools import lru_cache
import json
from pathlib import Path
import re

GLOSSARY_PATH = Path(__file__).with_name('term_definitions.json')


def term_key(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')


@lru_cache(maxsize=1)
def glossary_source():
    return GLOSSARY_PATH.read_bytes()


@lru_cache(maxsize=1)
def glossary():
    data = json.loads(glossary_source().decode('utf-8'))
    terms = data['terms']
    if not isinstance(terms, dict):
        raise ValueError('Invalid model glossary.')
    for key, entry in terms.items():
        if (term_key(key) != key or not isinstance(entry, dict)
                or not isinstance(entry.get('definition'), str)
                or not entry['definition'].strip()):
            raise ValueError('Invalid glossary entry: ' + key)
    return terms


def definition_fields(key):
    """Require a substantive explicit definition; never invent a fallback."""
    entry = glossary().get(term_key(key))
    if entry is None:
        raise ValueError('Missing term definition: ' + str(key))
    return {'definition': entry['definition'],
            'definition_sources': list(entry.get('sources', []))}
