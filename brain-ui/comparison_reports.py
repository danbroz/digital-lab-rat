# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Downloadable single-model comparisons of disorder defaults and the reference profile."""
from datetime import datetime, timezone
from functools import partial
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from reference_reports import SOFTWARE_NOTICE, SOURCE_ARCHIVE, attach_source_archive, text_sources

REPORT_TYPE = 'model-default-reference-v1'
TITLE = 'Disorder defaults and neurotypical reference'
RESEARCH_NOTE = ('These are dimensionless outputs from a research model. Direction describes a difference '
                 'in the named measure. Clinical interpretation requires independent validation.')
HEADERS = ('Measure', 'Neurotypical reference', 'Model default', 'Change')
FONT_DIR = Path(__file__).resolve().parent / 'fonts'


def _number(value):
    return format(value, '.12g') if value else '0'


def _delta(value):
    magnitude = _number(value)
    if value > 0:
        return '+' + magnitude, 'Higher'
    if value < 0:
        return magnitude, 'Lower'
    return magnitude, 'Unchanged'


def _target_label(course):
    return 'Editor target' if course['target'] == 'editor_inputs' else 'Model-default target'


def _report_title(course):
    if course is None:
        return TITLE
    return ('Editor inputs and neurotypical reference over time' if course['target'] == 'editor_inputs'
            else 'Disorder defaults and neurotypical reference over time')


def _sections(report):
    course = report.get('time_course')
    heading = 'Target inputs' if course else 'Inputs'
    note = ('Each setting is the fully reached target for its input.' if course else
            'Each input lists the origin of its disorder-model starting value.')
    yield heading, note, report['inputs'], True
    for section in report['sections']:
        heading = ('Full target · ' if course else '') + section['name']
        yield heading, section.get('definition', ''), section['rows'], False


def _description(row, is_input):
    lines = [row['name'], row['key']]
    if is_input:
        if 'target_value' in row:
            lines.append('Target origin · ' + row['origin'])
            if row['origin'] == 'Editor input' and 'library_default_value' in row:
                lines.append('Library starting value · ' + _number(row['library_default_value']) +
                             ' (' + row['library_default_origin'] + ')')
        else:
            lines.append('Default origin · ' + row['origin'])
    if row.get('definition'):
        lines.append(row['definition'])
    return lines


def _summary(report):
    summary = report['summary']
    scope = ' at the full target' if report.get('time_course') else ''
    count = f"{summary['changed_outputs']} of {summary['total_outputs']} outputs changed{scope}."
    if not summary['changed_outputs']:
        return count
    peak = max((r for section in report['sections'] for r in section['rows']), key=lambda r: abs(r['delta']))
    return (f"{count} {peak['name']} showed the largest absolute change "
            f"({_delta(peak['delta'])[0]} from reference).")


def _generated(report):
    when = datetime.fromisoformat(report['generated']).astimezone(timezone.utc)
    return when.strftime('%Y-%m-%d %H:%M UTC')


def _md_cell(text):
    return escape(text).replace('|', r'\|').replace('\n', '<br>')


def _traces(report):
    measured = {(sec['key'], row['key']): (sec['name'], row)
                for sec in report['sections'] for row in sec['rows']}
    return [(*measured[t['section_key'], t['key']], t) for t in report['time_course']['series']]


def _course_summary(course):
    day, ramp = course['days'][-1], course['ramp_days']
    changed = sum(t['values'][-1] != t['reference'] for t in course['series'])
    progress = (f'The last sample is {_number(100 * day / ramp)}% of the way through the input transition.'
                if day < ramp else f'The target inputs were reached on day {ramp}.')
    return (f"{_target_label(course)} · {course['duration_days']} simulated days · {ramp}-day linear transition. "
            f"{progress} At day {day}, {changed} of {len(course['series'])} outputs differ from reference.")


def _run_settings(report):
    values = {p['key']: p.get('target_value', p['default_value']) for p in report['inputs']}
    settings = {'model': report['model_id'], 'reference_parameters': {p['key']: p['reference'] for p in report['inputs']}}
    course = report.get('time_course')
    if course:
        settings.update(target_parameters=values, target=course['target'],
                        duration_days=course['duration_days'], ramp_days=course['ramp_days'])
    else:
        settings['default_parameters'] = values
    if 'study_course' in report:
        settings['study_id'] = report['study_course']['id']
    return settings


def _study_labels(study):
    return [('Course', study['phase'].capitalize()), ('Population', study['population']),
            ('Outcome', study['outcome']), ('Time origin', study['time_origin']),
            ('Source', study['citation']), ('Source location', study['locator']),
            ('Interpretation', study['limitations'])]


def _study_window(window, time_unit):
    timing = _number(window['start'])
    if window['start'] != window['end']:
        timing += ' to ' + _number(window['end'])
    return f"{window['label']} — {timing} {time_unit}"


def _study_text(report, markdown):
    study = report['study_course']
    lines = [('## ' if markdown else '') + study['title'], '']
    for label, body in _study_labels(study):
        lines.extend([label + ' — ' + body, ''])
    lines.extend([study['url'], ''])
    if study['points']:
        lines.append(f"Time ({study['time_unit']}) | {study['value_unit']}")
        if markdown:
            lines.append('---: | ---:')
        lines.extend(f"{_number(p['time'])} | {_number(p['value'])}" for p in study['points'])
        lines.append('')
    for window in study.get('windows', []):
        lines.append(_study_window(window, study['time_unit']))
    projection = report.get('study_projection')
    if projection:
        labels = {(s['key'], r['key']): r['name'] for s in report['sections'] for r in s['rows']}
        lines.extend(['', 'Illustrative model outputs at study visits', '', projection['method'], ''])
        lines.append(f"Output | Time ({study['time_unit']}) | Fixed reference | Study-weighted model")
        if markdown:
            lines.append('--- | ---: | ---: | ---:')
        for trace in projection['series']:
            label = labels[trace['section_key'], trace['key']]
            for p, v in zip(study['points'], trace['values']):
                lines.append(f"{label} | {_number(p['time'])} | {_number(trace['reference'])} | {_number(v)}")
    return lines + ['', 'Fixed model comparison', '']


def _replay_instruction(course):
    args = 'model, duration_days, ramp_days' + (', target_parameters' if course['target'] == 'editor_inputs' else '')
    return ('With the captured brain-ui directory on PYTHONPATH, use the saved settings to call '
            f'reference.compare_model_timecourse({args}).')


def _text_timeline(report, markdown):
    course = report['time_course']
    parts = [('## ' if markdown else '') + 'Simulated time course', '', _course_summary(course), '', course['method'], '',
             'The full-target tables give the values at the requested target. Daily samples follow the input schedule.', '',
             ('### ' if markdown else '') + 'Outputs at the final sampled day', '']
    cols = ('Output', 'Fixed reference', f"Day {course['days'][-1]}", 'Day change', 'Full target')
    if markdown:
        parts.extend(['| ' + ' | '.join(cols) + ' |', '| --- | ---: | ---: | ---: | ---: |'])
    else:
        parts.append('  |  '.join(cols))
    for section, row, trace in _traces(report):
        name = section + ' · ' + row['name']
        last = trace['values'][-1]
        cells = [_md_cell(name) if markdown else name, _number(trace['reference']), _number(last),
                 _delta(last - trace['reference'])[0], _number(row['value'])]
        parts.append('| ' + ' | '.join(cells) + ' |' if markdown else '  |  '.join(cells))
    return parts + ['']


def _text_samples(report, markdown):
    course = report['time_course']
    parts = [('## ' if markdown else '') + 'Daily output samples', '',
             'Each row gives the stored reference and scenario values on that day.', '']
    columns = ('Simulated day', 'Fixed reference', 'Scenario at day', 'Scenario minus reference')
    for section, row, trace in _traces(report):
        prefix = '### ' if markdown else ''
        parts.extend([prefix + section + ' · ' + row['name'], '', 'Output key · ' + trace['key'], ''])
        if markdown:
            parts.extend(['| ' + ' | '.join(columns) + ' |', '| ---: | ---: | ---: | ---: |'])
        else:
            parts.append('  |  '.join(columns))
        for day, value in zip(course['days'], trace['values'], strict=True):
            diff = value - trace['reference']
            delta = format(diff, '+') if diff else '0'
            cells = [str(day), str(trace['reference']), str(value), delta]
            parts.append('| ' + ' | '.join(cells) + ' |' if markdown else '  |  '.join(cells))
        parts.append('')
    return parts


def text_report(report, markdown=False):
    """Render every input and output, in the same column order as the PDF."""
    def heading(text, level):
        return '#' * level + ' ' + text if markdown else text

    course = report.get('time_course')
    headers = (HEADERS[0], HEADERS[1], _target_label(course), HEADERS[3]) if course else HEADERS
    lines = [heading(report['model'], 1), '', _report_title(course), '',
             report['category']['name'] + ' · ' + _generated(report), '',
             _summary(report), '', report['method'], '', RESEARCH_NOTE, '',
             'Target comparison tables show up to 12 significant digits.' if course else
             'Tables show up to 12 significant digits.', '']
    if course:
        lines.extend(_text_timeline(report, markdown))
    if 'study_course' in report:
        lines = [heading(report['model'] + ' · Published study timeline', 1), '',
                 'Digital Lab Rat · ' + _generated(report), '', *_study_text(report, markdown),
                 report['method'], '', RESEARCH_NOTE, '']
    for title, note, rows, is_input in _sections(report):
        lines.extend([heading(title, 2), '', note, ''])
        if markdown:
            lines.extend(['| ' + ' | '.join(headers) + ' |', '| --- | ---: | ---: | --- |'])
        else:
            lines.append('  |  '.join(headers))
        for row in rows:
            labels = _description(row, is_input)
            value = row.get('target_value', row['default_value']) if is_input else row['value']
            change, direction = _delta(row['delta'])
            if markdown:
                diff = (f'**{change}**' if row['delta'] else change) + ' · ' + direction
                lines.append('| ' + ' | '.join([_md_cell('\n'.join(labels)), _number(row['reference']), _number(value), diff]) + ' |')
            else:
                # Keep the three values on a single line even when the definition is long.
                lines.append('  |  '.join([row['name'], _number(row['reference']), _number(value), change + ' · ' + direction]))
                lines.extend('  ' + part for part in labels[1:])
        lines.append('')
    if course:
        lines.extend(_text_samples(report, markdown))
        lines.extend([heading('Replay settings', 2), '', _replay_instruction(course), ''])
        settings = json.dumps(_run_settings(report), ensure_ascii=False, indent=2)
        lines.extend(['~~~json', settings, '~~~', ''] if markdown else [settings, ''])
    lines.extend([heading('Model source', 2), '', report['source'], 'SHA-256 ' + report['source_sha256'], ''])
    return '\n'.join(lines) + '\n' + text_sources(report, markdown)


def _pdf_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    system = Path('/usr/share/fonts/truetype/dejavu')
    normal = system / 'DejaVuSans.ttf'
    bold = system / 'DejaVuSans-Bold.ttf'
    regular = ('ComparisonSans', normal if normal.is_file() else FONT_DIR / 'NotoSans-Regular.ttf')
    heavy = ('ComparisonBold', bold if bold.is_file() else regular[1])
    faces = [regular, heavy, ('ComparisonThai', FONT_DIR / 'NotoSansThai-Regular.ttf'),
             ('ComparisonCJK', Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'))]
    faces = [(name, path) for name, path in faces if path.is_file()]
    for name, path in faces:
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=0))
    return {name: pdfmetrics.getFont(name).face.charToGlyph for name, _ in faces}


def _trend_chart(days, trace):
    from reportlab.graphics.shapes import Circle, Drawing, Line, Path, String
    from reportlab.lib import colors
    plot = Drawing(510, 175)
    ink = colors.HexColor('#344947')
    teal = colors.HexColor('#087a64')
    grid = colors.HexColor('#d4e1dd')
    left, right, bottom, top = 70, 491, 34, 143
    values, reference = trace['values'], trace['reference']
    low, high = min(min(values), reference), max(max(values), reference)
    if low == high:
        # Give identically flat traces a meaningful visible scale.
        low, high = min(0, low), max(1, high)
    else:
        pad = (high - low) * 0.10
        low = max(0, low - pad) if low >= 0 else low - pad
        high = min(1, high + pad) if high <= 1 else high + pad
        if len({format(low + (high - low) * i / 4, '.5g') for i in range(5)}) < 5:
            low, high = min(0, low), max(1, high)

    def x(day):
        return left + (right - left) * (day - days[0]) / (days[-1] - days[0])

    def y(value):
        return bottom + (top - bottom) * (value - low) / (high - low)

    def label(xpos, ypos, value, anchor='start'):
        plot.add(String(xpos, ypos, str(value), fontName='ComparisonSans', fontSize=8,
                        fillColor=ink, textAnchor=anchor))

    label(0, 162, 'Model output')
    plot.add(Line(182, 165, 198, 165, strokeColor=teal, strokeWidth=2.4))
    label(203, 162, 'Scenario')
    plot.add(Line(283, 165, 299, 165, strokeColor=ink, strokeWidth=1.3, strokeDashArray=(4, 3)))
    label(304, 162, 'Fixed reference')
    for i in range(5):
        value = low + (high - low) * i / 4
        plot.add(Line(left, y(value), right, y(value), strokeColor=grid, strokeWidth=0.6))
        label(left - 7, y(value) - 3, format(value, '.5g'), 'end')
    ticks = sorted({days[round((len(days) - 1) * i / 4)] for i in range(5)})
    for day in ticks:
        plot.add(Line(x(day), bottom, x(day), bottom - 3, strokeColor=grid, strokeWidth=0.6))
        label(x(day), bottom - 13, day, 'middle')
    label((left + right) / 2, 3, 'Simulated day', 'middle')
    path = Path(strokeColor=teal, strokeWidth=2.4, fillColor=None)
    path.moveTo(x(days[0]), y(values[0]))
    for day, value in zip(days[1:], values[1:], strict=True):
        path.lineTo(x(day), y(value))
    plot.add(path)
    if len(days) <= 16:
        for day, value in zip(days, values, strict=True):
            plot.add(Circle(x(day), y(value), 2.0, fillColor=teal, strokeColor=None))
    # A dashed line over the solid curve keeps both profiles visible when they coincide.
    plot.add(Line(left, y(reference), right, y(reference), strokeColor=ink, strokeWidth=1.3,
                  strokeDashArray=(4, 3)))
    return plot


def pdf_report(report):
    """Create a printable comparison and embed all captured source files and both profiles."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import KeepTogether, LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

    faces = _pdf_fonts()
    ink = colors.HexColor('#173d36')
    accent = colors.HexColor('#17635a')
    rule = colors.HexColor('#ccdcd5')
    higher = colors.HexColor('#e7f3ed')
    lower = colors.HexColor('#f2edf6')

    def style(name, size, leading, bold=False, **kwargs):
        return ParagraphStyle(name, fontName='ComparisonBold' if bold else 'ComparisonSans',
                              fontSize=size, leading=leading, textColor=ink, **kwargs)
    title_style = style('ComparisonTitle', 22, 27, True, spaceAfter=3)
    subtitle_style = style('ComparisonSubtitle', 12, 16, spaceAfter=8)
    section_style = style('ComparisonSection', 14, 19, True, keepWithNext=True, spaceBefore=10, spaceAfter=3)
    body = style('ComparisonBody', 9, 13, spaceAfter=5)
    cell = style('ComparisonCell', 8.5, 11)
    measure = style('ComparisonMeasure', 9, 12, True)
    header = style('ComparisonHeader', 8, 10, True)
    numeric = style('ComparisonValue', 9, 12, alignment=TA_RIGHT)
    change = style('ComparisonChange', 9, 12, True, alignment=TA_RIGHT)
    direction = style('ComparisonDirection', 8, 10, alignment=TA_RIGHT)
    provenance = style('ComparisonSource', 8, 11, spaceAfter=3)

    def para(text, fmt=body):
        # Label, definition and source punctuation stay selectable, including mixed scripts.
        normal = fmt.fontName
        def face(char):
            return next((name for name in (normal, 'ComparisonCJK', 'ComparisonThai')
                         if ord(char) in faces.get(name, {})), normal)
        fragments = []
        for name, chars in groupby(str(text), key=face):
            run = escape(''.join(chars)).replace('\n', '<br/>')
            fragments.append(run if name == normal else f'<font name="{name}">{run}</font>')
        return Paragraph(''.join(fragments), fmt)

    files = report['source_bundle']['files']
    course = report.get('time_course')
    headers = (HEADERS[0], HEADERS[1], _target_label(course), HEADERS[3]) if course else HEADERS
    title = _report_title(course)
    study = report.get('study_course')
    if study:
        title = 'Published study timeline'
    story = [para(report['model'], title_style), para(title, subtitle_style),
             para(report['category']['name'] + ' · ' + _generated(report)), para(_summary(report), measure),
             Spacer(1, 5), para(report['method']), para(RESEARCH_NOTE), para('Tables show up to 12 significant digits.'),
             para('Simulation source code · ' + report['source'], provenance),
             para('SHA-256 ' + report['source_sha256'], provenance),
             para(f'Open {SOURCE_ARCHIVE} in the PDF Attachments panel for the {len(files)} captured files. '
                  'The generated run-inputs.json records both complete profiles and the model identifier.', provenance)]
    if any(item['source'] == 'LICENSE' for item in files):
        story.append(para(SOFTWARE_NOTICE, provenance))
    if study:
        study_story = [para(study['title'], section_style)]
        for label, body_text in _study_labels(study):
            study_story.append(para(label + ' — ' + body_text))
        study_story.append(Paragraph('<link color="#17635a" href=' + quoteattr(study['url']) + '>'
                                     + escape(study['url']) + '</link>', provenance))
        if study['points']:
            data = [[para(f"Time ({study['time_unit']})", header), para(study['value_unit'], header)]]
            data.extend([para(_number(p['time']), numeric), para(_number(p['value']), numeric)]
                        for p in study['points'])
            study_story.append(LongTable(data, colWidths=[170, 340], repeatRows=1, hAlign='LEFT',
                style=TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e1ece6')),
                                  ('LINEBELOW', (0, 0), (-1, -1), 0.35, rule)])))
        for window in study.get('windows', []):
            study_story.append(para(_study_window(window, study['time_unit'])))
        if 'study_projection' in report:
            projection = report['study_projection']
            study_story.extend([para('Illustrative model outputs at study visits', section_style),
                                para(projection['method']),
                                para('The source ZIP contains published-study.json with every paired model output.', provenance)])
            names = {(s['key'], row['key']): row['name'] for s in report['sections'] for row in s['rows']}
            data = [[para(name, header) for name in ('Output', 'Time (' + study['time_unit'] + ')',
                                                      'Fixed reference', 'Study-weighted model')]]
            for trace in projection['series']:
                for point, value in zip(study['points'], trace['values'], strict=True):
                    data.append([para(names[trace['section_key'], trace['key']], cell),
                                 para(_number(point['time']), numeric), para(_number(trace['reference']), numeric),
                                 para(_number(value), numeric)])
            study_story.append(LongTable(data, colWidths=[224, 72, 94, 120], repeatRows=1, hAlign='LEFT',
                style=TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e1ece6')),
                                  ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                  ('LINEBELOW', (0, 0), (-1, -1), 0.35, rule)])))
        study_story.append(para('Fixed model comparison', section_style))
        story[2:2] = study_story
    if course:
        traces = _traces(report)
        day = course['days'][-1]
        story.extend([para('Simulated time course', section_style), para(_course_summary(course)),
                      para(course['method']), para('The archive also contains time-course.json with every sample. '
                                                   'Its reference value applies to every day for that output.', provenance)])
        if traces:
            section, row, lead = max(traces, key=lambda t: max(abs(v - t[2]['reference']) for v in t[2]['values']))
            observed = max(abs(v - lead['reference']) for v in lead['values'])
            day_peak = next(d for d, v in zip(course['days'], lead['values']) if abs(v - lead['reference']) == observed)
            explanation = (f'The largest sampled absolute difference from reference was {_number(observed)}, first observed '
                           f'on day {day_peak}.' if observed else 'All sampled outputs coincide with their references.')
            story.append(KeepTogether([para(section + ' · ' + row['name'], measure), para(explanation, body),
                                       _trend_chart(course['days'], lead)]))
        endpoint_headers = ('Output', 'Fixed reference', f'Day {day}', 'Day change', 'Full target')
        endpoints = [[[para('Outputs at the final sampled day', section_style),
                       para('Day change is the sampled value minus its fixed reference. The last column gives the '
                            'output at the fully reached target.')], '', '', '', ''],
                     [para(h, header) for h in endpoint_headers]]
        for section, row, trace in traces:
            last = trace['values'][-1]
            diff, _ = _delta(last - trace['reference'])
            endpoints.append([[para(row['name'], measure), para(section + ' · ' + row['key'], cell)],
                              para(_number(trace['reference']), numeric), para(_number(last), numeric),
                              para(diff, change), para(_number(row['value']), numeric)])
        layout = TableStyle([('SPAN', (0, 0), (-1, 0)), ('NOSPLIT', (0, 0), (-1, min(2, len(endpoints) - 1))),
                             ('LEFTPADDING', (0, 0), (0, 0), 0), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                             ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#e1ece6')),
                             ('LINEBELOW', (0, 1), (-1, -1), .35, rule),
                             ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)])
        story.append(LongTable(endpoints, colWidths=[210, 80, 70, 75, 75], repeatRows=(1,), hAlign='LEFT', style=layout))
    for title, note, rows, is_input in _sections(report):
        caption = [para(title, section_style), para(note)]
        data = [[caption, '', '', ''], [para(h, header) for h in ('Measure · ' + title, *headers[1:])]]
        commands = [('SPAN', (0, 0), (-1, 0)), ('NOSPLIT', (0, 0), (-1, 2 if rows else 1)),
                    ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#e1ece6')),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('LINEBELOW', (0, 1), (-1, -1), 0.35, rule),
                    ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                    ('LEFTPADDING', (0, 0), (0, 0), 0)]
        for index, row in enumerate(rows, 2):
            value = row.get('target_value', row['default_value']) if is_input else row['value']
            delta = row['delta']
            signed, word = _delta(delta)
            labels = [para(label, measure if i == 0 else cell) for i, label in enumerate(_description(row, is_input))]
            data.append([labels, para(_number(row['reference']), numeric), para(_number(value), numeric),
                         [para(signed, change if delta else numeric), para(word, direction)]])
            if delta:
                commands.append(('BACKGROUND', (3, index), (3, index), higher if delta > 0 else lower))
        # Keep title, column headings and the first data row together. Only column
        # headings repeat when the rest of the table flows onto another page.
        story.append(LongTable(data, colWidths=[255, 89, 80, 86], repeatRows=(1,), hAlign='LEFT',
                               style=TableStyle(commands)))
    if course:
        story.append(para(_replay_instruction(course), provenance))

    def frame(canvas, doc):
        canvas.setFillColor(accent)
        canvas.setFont('ComparisonBold', 8)
        canvas.drawString(45, 756, 'Digital Lab Rat  /  Model comparison')
        canvas.setStrokeColor(rule)
        canvas.line(45, 748, 567, 748)
        canvas.line(45, 39, 567, 39)
        canvas.setFont('ComparisonSans', 8)
        canvas.drawString(45, 26, 'Research simulation  ·  ' + report['id'][:8])
        canvas.drawRightString(567, 26, 'Page ' + str(doc.page))
    def first_page(canvas, doc):
        frame(canvas, doc)
        published = ({k: report[k] for k in ('study_course', 'study_projection') if k in report} if study else None)
        attach_source_archive(canvas, files, _run_settings(report), time_course=course, published_study=published)

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=(612, 792), leftMargin=45, rightMargin=45,
                                 topMargin=49, bottomMargin=50, title=report['model'] + ' | ' + title,
                                 author='Digital Lab Rat')
    document.build(story, onFirstPage=first_page, onLaterPages=frame, canvasmaker=partial(Canvas, pdfVersion=(1, 7)))
    return buffer.getvalue()
