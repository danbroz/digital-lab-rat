# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Read-only, explicit catalog of locally retrieved disorder papers.

Full abstracts remain in the local research library. Public catalogs retain
bibliographic metadata, relevance tiers and the SHA256 of that original JSON.
Only the sixteen reviewed filenames are accessible; runtime never scans a
directory or accepts a client-supplied path.
"""
from copy import deepcopy
from functools import lru_cache
import hashlib
from html import unescape
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlencode, urlparse

SCHEMA = 'neuroworkbench-literature-v1'
LOCAL_DIR = Path(__file__).resolve().parents[1] / 'literature'
PACKAGED_DIR = Path('/app/literature')
LITERATURE_DIR = Path(os.environ.get('BRAIN_LITERATURE_DIR',
    str(PACKAGED_DIR if PACKAGED_DIR.is_dir() else LOCAL_DIR))).expanduser()
CORPUS_FILES = {
    'GlobalDevelopmentalDelayModel.py': 'global_developmental_delay_local_top2000_20261012.json',
    'AttentionDeficitHyperactivityDisorderModel.py': 'attention_deficit_hyperactivity_disorder_local_top2000_20261012.json',
    'SpecificLearningDisorderModel.py': 'specific_learning_disorder_local_top2000_20261012.json',
    'DepersonalizationDerealizationDisorderModel.py': 'depersonalization_derealization_disorder_local_top2000_20261012.json',
    'PicaModel.py': 'pica_local_top2000_20261012.json',
    'AvoidantRestrictiveFoodIntakeDisorderModel.py': 'avoidant_restrictive_food_intake_disorder_local_top2000_20261012.json',
    'FemaleSexualInterestArousalDisorderModel.py': 'female_sexual_interest_arousal_disorder_local_top2000_20261012.json',
    'GenitoPelvicPainPenetrationDisorderModel.py': 'genito_pelvic_pain_penetration_disorder_local_top2000_20261012.json',
    'AlcoholUseDisorderModel.py': 'alcohol_use_disorder_local_top2000_20261012.json',
    'CaffeineIntoxicationModel.py': 'caffeine_intoxication_local_top2000_20261012.json',
    'CaffeineWithdrawalModel.py': 'caffeine_withdrawal_local_top2000_20261012.json',
    'PhencyclidineUseDisorderModel.py': 'phencyclidine_use_disorder_local_top2000_20261012.json',
    'HallucinogenPersistingPerceptionDisorderModel.py': 'hallucinogen_persisting_perception_disorder_local_top2000_20261012.json',
    'SedativeHypnoticAnxiolyticWithdrawalModel.py': 'sedative_hypnotic_anxiolytic_withdrawal_local_top2000_20261012.json',
    'TobaccoWithdrawalModel.py': 'tobacco_withdrawal_local_top2000_20261012.json',
    'GamblingDisorderModel.py': 'gambling_disorder_local_top2000_20261012.json',
}
TIERS = ('condition_specific', 'mechanistic_context')
DEFAULT_METHOD = 'Papers ranked by relevance to the disorder and its biological mechanisms in the local abstracts collection.'
DEFAULT_LIMITATIONS = 'Search relevance is not a measure of study quality or proof of a chapter claim. Mechanistic context may concern related conditions.'


def _text(value, limit=2000):
    return str(value or '').strip()[:limit]


def _url(value):
    value = _text(value, 4000)
    parsed = urlparse(value)
    return value if parsed.scheme in ('https', 'http') and parsed.hostname and not parsed.username and not parsed.password else ''


def _author(value):
    if isinstance(value, dict):
        value = value.get('display_name') or value.get('name') or ''
    return _text(value, 300)


def _title(value):
    # Publisher typography tags sometimes survive in corpus titles. Display
    # their text while preserving scientific inequalities and the raw source.
    value = _text(value)
    while True:
        decoded = unescape(value)
        if decoded == value:
            break
        value = decoded
    return re.sub(r'</?(?:scp|i|b|em|strong|sup|sub|span|italic|jats:[\w-]+)(?:\s[^>]*)?>', '', value, flags=re.I)


def _abstract_available(paper):
    """Distinguish actual abstract prose from missing or URL-only fields."""
    for key in ('abstract_available', 'has_usable_abstract'):
        if isinstance(paper.get(key), bool):
            return paper[key]
    value = str(paper.get('abstract') or '').strip()
    return len(re.findall(r'\b[A-Za-z][A-Za-z-]*\b', value)) >= 30 and not re.fullmatch(r'https?://\S+', value)


def _public_paper(paper, position):
    if not isinstance(paper, dict) or not _text(paper.get('title')):
        raise ValueError('A retrieved paper has no title.')
    authors = paper.get('authors', [])
    if not isinstance(authors, list):
        authors = [authors] if authors else []
    doi = _text(paper.get('doi'), 4000)
    doi = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', doi, flags=re.I).removeprefix('doi:').strip()
    doi = 'https://doi.org/' + doi if re.fullmatch(r'10\.[0-9]{4,9}/\S+', doi) else ''
    tier = paper.get('evidence_tier')
    if tier not in TIERS:
        raise ValueError('A retrieved paper has an unreviewed relevance tier.')
    year = paper.get('year')
    year = year if isinstance(year, int) and not isinstance(year, bool) and 1000 <= year <= 2100 else None
    score = paper.get('retrieval_score')
    score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) else None
    venue = paper.get('venue', '')
    if isinstance(venue, dict):
        venue = venue.get('display_name') or venue.get('name') or ''
    identifier = _text(paper.get('openalex_id'), 4000)
    if re.fullmatch(r'W[0-9]+', identifier):
        identifier = 'https://openalex.org/' + identifier
    openalex_url = _url(identifier)
    return {'rank': position, 'title': _title(paper['title']),
            'authors': [name for value in authors[:80] if (name := _author(value))],
            'year': year, 'venue': _text(venue, 700), 'doi': _url(doi),
            'source_url': _url(paper.get('source_url') or paper.get('preferred_source_url') or paper.get('download_url')) or _url(doi) or openalex_url,
            'openalex_id': openalex_url, 'retrieval_score': score,
            'evidence_tier': tier, 'abstract_available': _abstract_available(paper)}


def _validate_public(data):
    if not isinstance(data, dict) or data.get('schema') != SCHEMA:
        raise ValueError('Invalid retrieved-paper catalog format.')
    summary, papers = data.get('summary'), data.get('papers')
    if not isinstance(summary, dict) or not isinstance(papers, list) or not papers or len(papers) > 2000:
        raise ValueError('Invalid retrieved-paper catalog contents.')
    digest = summary.get('source_file_sha256', '')
    if len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
        raise ValueError('Retrieved-paper catalog has no original source hash.')
    if summary.get('paper_count') != len(papers):
        raise ValueError('Retrieved-paper count differs from the catalog.')
    # Reconstruct the public allowlist even for a packaged catalog. Unexpected
    # fields, including abstracts or local index paths, are never returned.
    rows = [_public_paper(row, position) for position, row in enumerate(papers, 1)]
    counts = {tier: sum(row['evidence_tier'] == tier for row in rows) for tier in TIERS}
    abstract_count = sum(row['abstract_available'] for row in rows)
    return {'schema': SCHEMA, 'disorder': _text(data.get('disorder'), 300),
            'summary': {'paper_count': len(rows), 'generated_at': _text(summary.get('generated_at'), 100),
                'method': _text(summary.get('method') or DEFAULT_METHOD, 3000),
                'limitations': _text(summary.get('limitations') or DEFAULT_LIMITATIONS, 3000),
                'tier_counts': counts, 'abstract_available_count': abstract_count,
                'missing_abstract_count': len(rows) - abstract_count,
                'source_file_sha256': digest}, 'papers': rows}


def build_public_catalog(source_file):
    """Return the allowlisted metadata derivative for packaging and local use."""
    raw = Path(source_file).read_bytes()
    data = json.loads(raw)
    if isinstance(data, dict) and data.get('schema') == SCHEMA:
        return _validate_public(data)
    if not isinstance(data, dict) or not isinstance(data.get('papers'), list):
        raise ValueError('Invalid local paper JSON.')
    papers = data['papers']
    if data.get('paper_count') != len(papers):
        raise ValueError('Local paper count differs from its source JSON.')
    retrieval = data.get('retrieval', {})
    if not isinstance(retrieval, dict):
        raise ValueError('Invalid local retrieval provenance.')
    limitations = retrieval.get('limitations') or DEFAULT_LIMITATIONS
    if isinstance(limitations, list):
        limitations = ' '.join(_text(item, 1000) for item in limitations)
    public = {'schema': SCHEMA, 'disorder': data.get('disorder'), 'papers': papers,
        'summary': {'paper_count': len(papers), 'generated_at': data.get('generated_at'),
            'method': retrieval.get('method') or DEFAULT_METHOD, 'limitations': limitations,
            'source_file_sha256': hashlib.sha256(raw).hexdigest()}}
    return _validate_public(public)


@lru_cache(maxsize=16)
def _read(path, mtime_ns, size):
    return build_public_catalog(path)


def catalog_for_model(model_id):
    filename = CORPUS_FILES.get(model_id) if isinstance(model_id, str) else None
    if filename is None:
        return None
    path = LITERATURE_DIR / filename
    if path.is_symlink():
        raise ValueError('Symlinked paper catalogs are not supported.')
    stat = path.stat()
    return deepcopy(_read(str(path), stat.st_mtime_ns, stat.st_size))


def summary_for_model(model_id):
    data = catalog_for_model(model_id)
    if data is None:
        return None
    query = urlencode({'model': model_id})
    return {**data['summary'], 'disorder': data['disorder'],
        'catalog_url': '/api/literature?' + query,
        'download_url': '/api/literature/download?' + query}


def search_catalog(model_id, query='', page=1, page_size=25):
    if not isinstance(query, str) or len(query) > 200:
        raise ValueError('Search must be at most 200 characters.')
    if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= 1000:
        raise ValueError('Page must be between 1 and 1000.')
    if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 100:
        raise ValueError('Page size must be between 1 and 100.')
    data = catalog_for_model(model_id)
    if data is None:
        return None
    words = query.casefold().split()
    matched = [paper for paper in data['papers'] if all(word in ' '.join([
        paper['title'], ' '.join(paper['authors']), paper['venue'], str(paper['year'] or ''),
        paper['doi'], paper['evidence_tier'].replace('_', ' ')]).casefold() for word in words)]
    pages = max(1, math.ceil(len(matched) / page_size))
    page = min(page, pages)
    start = (page - 1) * page_size
    return {'model_id': model_id, 'disorder': data['disorder'], 'summary': summary_for_model(model_id),
        'query': query, 'page': page, 'page_size': page_size, 'total_matches': len(matched),
        'total_pages': pages, 'papers': matched[start:start + page_size]}
