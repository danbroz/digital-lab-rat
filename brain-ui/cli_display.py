# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Plain-text results for local Digital Lab Rat batch runs."""
from bisect import bisect_left
from textwrap import fill


def _number(value):
    return '—' if value is None else f'{value:.6g}'


def _table(headers, rows):
    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows)]
    return ['  '.join(cell.ljust(width) if i == 0 else cell.rjust(width)
                      for i, (cell, width) in enumerate(zip(row, widths))).rstrip()
            for row in (headers, *rows)]


def _daily(model, all_outputs):
    run = model['schedule']
    days = run['days']
    indices = list(range(len(days)))
    if not all_outputs and len(days) > 8:
        ramp = min(bisect_left(days, run['ramp_days']), len(days) - 1)
        indices = sorted({round(i * (len(days) - 1) / 6) for i in range(7)} | {ramp})
    outputs = run['outputs']
    web = {(s['section_key'], s['key']): s['values'] for s in model['reference_course']['series']}
    web_positions = {day: i for i, day in enumerate(model['reference_course']['days'])}

    def response(row):
        traces = [*row['values'].values(), row.get('combined', [])]
        effect = max(abs(value - row['baseline']) for trace in traces for value in trace)
        return effect, abs(row['baseline'] - row['reference'])

    lines = ['', 'Daily model scores', fill(run['method'], width=96),
             'The reference-to-default row follows the web simulator’s separate input schedule.']
    if not all_outputs:
        outputs = [max(outputs, key=response)]
        lines.append(f'Showing one of {len(run["outputs"])} outputs and {len(indices)} of {len(days)} '
                     'sampled days. Use --all-outputs for the full tables.')
    for row in outputs:
        lines.extend(['', f'{row["name"]} [{row["section_key"]}/{row["key"]}]'])
        course = web[(row['section_key'], row['key'])]
        for start in range(0, len(indices), 8):
            block = indices[start:start + 8]
            rows = [['Fixed neurotypical reference', *[_number(row['reference']) for _ in block]],
                    ['Disorder default', *[_number(row['baseline']) for _ in block]],
                    ['Reference-to-default schedule', *[_number(course[web_positions[days[i]]]) for i in block]]]
            rows.extend([compound, *[_number(values[i]) for i in block]]
                        for compound, values in row['values'].items())
            if 'combined' in row:
                rows.append(['Combined assumptions', *[_number(row['combined'][i]) for i in block]])
            lines.extend(_table(['Scenario', *[f'Day {days[i]}' for i in block]], rows))
    return lines


def _molecular(experiments, all_outputs, coupling):
    lines = ['', 'Compound and target evidence']
    for experiment in experiments:
        name = experiment['compound_name']
        target = experiment.get('target_name')
        affinity = experiment['affinity']
        if not target:
            lines.append(f'{name} · No documented target in this catalog.')
            continue
        count = len(affinity['observations'])
        noun = 'observation' if count == 1 else 'observations'
        lines.append(f'{name} / {target} · {affinity["label"]} · {count} catalog {noun}')
        sources = {s.get('id'): s['url'] for s in affinity['sources'] if s.get('id') and s.get('url')}
        observations = affinity['observations'] if all_outputs else affinity['observations'][:1]
        for obs in observations:
            lines.append(fill(obs['display'], width=96, initial_indent='  ', subsequent_indent='  '))
            urls = dict.fromkeys(sources[k] for k in obs.get('source_ids', []) if k in sources)
            if urls:
                lines.append('  Source  ' + '  '.join(urls))
        if affinity.get('has_inactive_evidence') and affinity['status'] != 'measured_inactive':
            lines.append('  An assay also reports inactivity under its own test conditions.')
        if binding := experiment.get('binding'):
            lines.append(f'  Docking benchmark · PDB {binding["pdb_id"]} · '
                         f'heavy-atom RMSD {_number(binding["docking"]["rmsd_angstrom"])} Å')
        study = experiment.get('study')
        if not study:
            lines.append('  No published occupancy visits in this catalog for this pair.')
            continue
        points = study['points']
        lines.append(f'  {study["title"]} [{study["id"]}]')
        if study.get('population'):
            lines.append(fill(study['population'], width=96, initial_indent='  ', subsequent_indent='  '))
        if study.get('time_origin'):
            lines.append(fill(study['time_origin'], width=96, initial_indent='  ', subsequent_indent='  '))
        rows = []
        for point in points:
            time = _number(point['time'])
            if point.get('visit'):
                time += ' · ' + point['visit']
            rows.append([time, _number(point['value']), _number(point.get('sd'))])
        lines.extend('  ' + line for line in _table(
            [study['time_unit'], f'Measured mean ({study["value_unit"]})', 'SD'], rows))
        sensitivity = experiment.get('sensitivity') or {}
        series = sensitivity.get('series', [])
        if series:
            lines.append(f'  Hypothetical model scores at those visits · assumed coupling '
                         f'{sensitivity.get("coupling", coupling):+g}')
            traces = series if all_outputs else series[:1]
            rows = [[trace['name'], _number(trace['baseline']), _number(trace['reference']),
                     *map(_number, trace['values'])] for trace in traces]
            headers = ['Output', 'Default', 'Fixed reference',
                       *[f'{_number(point["time"])} {study["time_unit"]}' for point in points]]
            lines.extend('  ' + line for line in _table(headers, rows))
        else:
            lines.append('  This model has no curated occupancy-to-output mapping for this pair.')
        if study.get('sources'):
            lines.append('  Study source  ' + study['sources'][0]['url'])
    return lines


def render_text(report, all_outputs=False):
    settings = report['settings']
    lines = ['Digital Lab Rat · batch simulation',
             f'{settings["days"]}-day duration · {settings["ramp_days"]}-day ramp · '
             f'{settings["step_days"]}-day sampling interval']
    for model in report['models']:
        lines.extend(['', f'{model["name"]} [{model["id"]}]', '', 'Assumed changes to model inputs'])
        changes = [(compound, key, delta) for compound, inputs in model['effects'].items()
                   for key, delta in inputs.items()]
        if changes:
            lines.extend(f'  {compound} · {key} {delta:+.6g}' for compound, key, delta in changes)
        else:
            lines.append('  No changes assigned. Each compound scenario holds the disorder defaults.')
        for event in model['schedule']['clipped']:
            arm = event['compound'] if event['arm'] == 'individual' else 'Combined assumptions'
            first, last = event['first_day'], event['last_day']
            when = f'sampled day {first}' if first == last else f'sampled days {first}–{last}'
            lines.append(f'  Clipped {arm} · {event["input"]} to {_number(event["bound"])} on {when}.')
        lines.extend(_daily(model, all_outputs))
        lines.extend(_molecular(model['experiments'], all_outputs, settings['coupling']))
    return '\n'.join(lines) + '\n'
