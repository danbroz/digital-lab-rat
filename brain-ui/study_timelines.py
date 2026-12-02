# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Local, diagnosis-matched observations transcribed from the cited primary studies."""
from functools import lru_cache
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from chapters import CHAPTER_FILES


CATALOGS = ('study_psychiatric.json', 'study_neuro.json', 'study_other.json')
FIELDS = ('id', 'title', 'population', 'outcome', 'time_origin', 'value_unit',
          'citation', 'locator', 'limitations')
TIME_UNITS = {'minutes', 'hours', 'days', 'weeks', 'months', 'years', 'treatment cycles'}


@lru_cache(maxsize=1)
def study_catalog():
    by_model = {model_id: [] for model_id in CHAPTER_FILES}
    ids = set()
    for name in CATALOGS:
        entries = json.loads(Path(__file__).with_name(name).read_text(encoding='utf-8'))
        for record in entries:
            if not all(isinstance(record.get(k), str) and record[k].strip() for k in FIELDS):
                raise ValueError(f'Incomplete study metadata in {name}.')
            if (record['id'] in ids or record['phase'] not in ('progression', 'recovery', 'recurrence')
                    or record['time_unit'] not in TIME_UNITS):
                raise ValueError(f'Invalid study identity or time unit in {name}.')
            parts = urlsplit(record['url'])
            if parts.scheme != 'https' or not parts.hostname or parts.username or parts.password:
                raise ValueError(f'Invalid publication link in {name}.')
            previous = -math.inf
            if (not record['points'] and not record.get('windows')) or not record['model_ids']:
                raise ValueError(f'Study missing observations or diagnosis in {name}.')
            rule = record.get('event_weight')
            if rule is not None and (rule not in ('remaining', 'affected') or not record['points']):
                raise ValueError(f'Invalid event weighting in {name}.')
            for window in record.get('windows', []):
                if not window.get('label') or not all(type(window[k]) in (int, float) and
                        math.isfinite(window[k]) for k in ('start', 'end')) or not 0 <= window['start'] <= window['end']:
                    raise ValueError(f'Invalid study time window in {name}.')
            for point in record['points']:
                if not all(type(point[k]) in (int, float) and math.isfinite(point[k]) for k in ('time', 'value')):
                    raise ValueError(f'Invalid study observation in {name}.')
                if point['time'] < 0 or point['time'] <= previous:
                    raise ValueError(f'Study visits must be nonnegative and chronological in {name}.')
                if rule and not 0 <= point['value'] <= 100:
                    raise ValueError(f'Event percentages must lie between 0 and 100 in {name}.')
                previous = point['time']
            for model_id in record['model_ids']:
                by_model[model_id].append(record)
            ids.add(record['id'])
    return by_model


def studies_for(model_id):
    if model_id not in CHAPTER_FILES:
        raise ValueError('Select a disorder model from the library.')
    if model_id == 'HoardingDisorderModel.py.py':
        model_id = 'HoardingDisorderModel.py'
    return study_catalog()[model_id]


def selected_study(model_id, study_id):
    for study in studies_for(model_id):
        if study['id'] == study_id:
            return study
    raise ValueError('Select a published study listed for this disorder.')
