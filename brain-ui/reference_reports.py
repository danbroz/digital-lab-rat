# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Exports of immutable reference-brain comparisons. Rendering reads only the saved snapshot."""
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import platform
import re
import secrets
import zipfile


REPORT_TYPE = 'reference-brain-v1'
TITLE = 'Neurotypical reference brain'
INTERPRETATION = (
    'Inputs, source-model outputs and population activities use dimensionless model scales. '
    'A positive change means that the named output increased from its own reference. Each model '
    'has its own interpretation, so signs and magnitudes cannot be pooled into a clinical score.'
)
CIRCUIT_METHOD = (
    'Two coupled populations receive a rectangular pulse. The model uses 0.5 ms Euler steps '
    'and 400 ms of settling before recording. E denotes excitatory activity and I inhibitory '
    'activity. The coefficients and three input mappings are experimental assumptions. '
    'The conceptual source is Wilson and Cowan (1972), doi:10.1016/S0006-3495(72)86068-5.'
)


def snapshot(result, context, implementation, notice):
    """Use the profile and selected source captured by this calculation."""
    import numpy
    import pandas
    return {
        **result, **context, 'report_type': REPORT_TYPE, 'model': TITLE,
        'id': secrets.token_urlsafe(18), 'generated': datetime.now(timezone.utc).isoformat(),
        'runtime_versions': {'python': platform.python_version(), 'numpy': numpy.__version__,
                             'pandas': pandas.__version__},
        'implementation_sources': implementation, 'notice': notice, 'interpretation': INTERPRETATION,
        'circuit_method': CIRCUIT_METHOD,
    }


def _edits(report):
    base = report['reference_parameters']
    return [(k, base[k], v) for k, v in sorted(report['scenario_overrides'].items()) if base[k] != v]


def _overview(report):
    c = report['counts']
    model = report['detail']
    generated = datetime.fromisoformat(report['generated']).astimezone(timezone.utc)
    return [
        generated.strftime('Generated %Y-%m-%d %H:%M UTC.'),
        ('Inspected ' + model['name'] + ' (' + model['category']['name'] + ').'
         if model else 'Library comparison without a selected detail model.'),
        f"{report['changed_inputs']:,} of {c['parameters']:,} inputs edited. "
        f"{c['changed_outputs']:,} of {c['outputs']:,} outputs changed across "
        f"{c['changed_models']:,} of {c['models']:,} models. The library spans {c['chapters']:,} DSM-5-TR chapters.",
    ]


@dataclass
class Section:
    title: str
    note: str
    headers: tuple
    widths: tuple
    rows: list


def _peaks(circuit):
    rows = []
    for population in ('excitatory', 'inhibitory'):
        peaks = []
        for profile in ('reference', 'scenario'):
            values = circuit[profile][population]
            peak = max(values)
            peaks.extend((peak, circuit['time_ms'][values.index(peak)]))
        rows.append((population.capitalize(), *peaks))
    return Section('Cortical pulse peaks', 'Peak activity and its first sampled time within the recording.',
                   ('Population', 'Reference peak', 'Time (ms)', 'Scenario peak', 'Time (ms)'),
                   (0.24, 0.22, 0.16, 0.22, 0.16), rows)


def _selected_summary(report):
    detail = report['detail']
    if not detail:
        return ''
    model = next(row for row in report['models'] if row['id'] == detail['id'])
    if not model['changed_outputs']:
        return f"All {model['total_outputs']} outputs in {model['name']} matched their reference values."
    section, row = max(((s, r) for s in detail['sections'] for r in s['rows']), key=lambda pair: abs(pair[1]['delta']))
    return (f"In {model['name']}, {model['changed_outputs']} of {model['total_outputs']} outputs changed. "
            f"{row['name']} ({section['name']}) showed the largest absolute change, moving from "
            f"{row['reference']} to {row['value']}.")


def _sections(report):
    base = report['reference_parameters']
    edits = _edits(report)
    yield Section('Scenario inputs', report['method'] + (
        ' The following edits replace their reference values.' if edits else ' Every input used its reference value.'),
        ('Input key', 'Reference', 'Scenario'), (0.62, 0.19, 0.19), edits)
    selected = report['selected_model_metadata']
    detail = report['detail']
    if selected:
        rows = [(p['key'], base[p['key']], report['scenario_overrides'].get(p['key'], base[p['key']]))
                for p in selected['parameters']]
        yield Section('Selected model · ' + detail['name'], selected['description'],
                      ('Source input', 'Reference', 'Scenario'), (0.62, 0.19, 0.19), rows)
        for section in detail['sections']:
            rows = [(r['name'] + '\n' + r['key'] + '\n' + r['definition'],
                     r['reference'], r['value'], r['delta']) for r in section['rows']]
            yield Section(section['name'], section['definition'],
                          ('Model output', 'Reference', 'Scenario', 'Change'), (0.46, 0.18, 0.18, 0.18), rows)
    yield Section('Model comparisons', 'Each row identifies the original source and its SHA-256 fingerprint. '
                  'The last column is the largest absolute scenario-minus-reference change within that model.',
                  ('Model / source / SHA-256', 'Changed outputs', 'All outputs', 'Max. absolute change'),
                  (0.55, 0.11, 0.12, 0.22),
                  [(m['name'] + '\n' + m['source'] + '\n' + m['source_sha256'],
                    m['changed_outputs'], m['total_outputs'], m['max_abs_delta']) for m in report['models']])
    circuit = report['circuit']
    yield Section('Cortical pulse settings', report['circuit_method'],
                  ('Source input', 'Reference', 'Scenario'), (0.62, 0.19, 0.19),
                  [(key, circuit['reference_inputs'][key], val) for key, val in circuit['inputs'].items()])
    yield Section('Cortical pulse samples', 'Dimensionless activity at each recorded time. '
                  f"The pulse begins at {circuit['pulse_ms'][0]} ms and ends at {circuit['pulse_ms'][1]} ms.",
                  ('Time (ms)', 'Reference E', 'Scenario E', 'Reference I', 'Scenario I'),
                  (0.18, 0.205, 0.205, 0.205, 0.205),
                  list(zip(circuit['time_ms'], circuit['reference']['excitatory'], circuit['scenario']['excitatory'],
                           circuit['reference']['inhibitory'], circuit['scenario']['inhibitory'])))
    yield Section('Reference profile', f"The profile covers the {len(base)} distinct input keys in the "
                  'source models identified above. Every source input absent from this table has reference value '
                  '0.0. Applying the scenario edits to this reference exactly reconstructs the effective profile. '
                  'The JSON download also enumerates every reference key individually.',
                  ('Input with nonzero reference', 'Reference'), (0.77, 0.23),
                  [(key, val) for key, val in sorted(base.items()) if val != 0])
    yield Section('Implementation sources', 'SHA-256 fingerprints recorded for the reference simulator loaded '
                  'by the application process. The companion model fingerprints appear in Model comparisons.',
                  ('Repository path', 'SHA-256'), (0.36, 0.64), sorted(report['implementation_sources'].items()))



SOURCE_ARCHIVE = 'simulation-source.zip'
SOFTWARE_NOTICE = ('Contact dan@danbroz.com to arrange sharing under a different license. '
                   'Digital Lab Rat software is licensed under GPL-3.0-only. '
                   'Third-party materials retain their own terms.')
EXECUTION_NOTE = ('The engine runs each model’s simulate method and its numerical helpers. '
                  'The original files also contain standalone examples and optional atlas routines.')
REPLAY = """PYTHONPATH=brain-ui python - <<'PYTHON'
import json
from pathlib import Path
from reference import run_reference

settings = json.loads(Path("run-inputs.json").read_text(encoding="utf-8"))
result = run_reference(settings["parameters"], settings["model"])
print(result["counts"])
PYTHON"""


def _source_description(bundle):
    available = len(bundle['files'])
    if bundle['status'] == 'captured':
        return f'This run captured {available} original source and data files.'
    total = available + len(bundle['unavailable'])
    return (f'This older run recorded source fingerprints. At export, {available} of '
            f'{total} source and data files could be verified against those fingerprints.')


def _runtime_description(versions):
    return f"This run used Python {versions['python']}, NumPy {versions['numpy']} and pandas {versions['pandas']}."


def text_sources(report, markdown):
    bundle = report['source_bundle']
    parts = ['## Simulation source code' if markdown else 'Simulation source code',
             '', _source_description(bundle), EXECUTION_NOTE]
    if any(item['source'] == 'LICENSE' for item in bundle['files']):
        parts.extend(['', SOFTWARE_NOTICE])
    if report.get('runtime_versions'):
        parts.append(_runtime_description(report['runtime_versions']))
    parts.extend(['Each listing gives its repository path, SHA-256 fingerprint and original UTF-8 byte length.', ''])
    for source in bundle['files']:
        path, content = source['source'], source['content']
        parts.extend([('### ' if markdown else '') + path, '',
                      f"SHA-256 {source['source_sha256']} · {len(content.encode('utf-8'))} UTF-8 bytes", ''])
        if markdown:
            # Source text can contain fenced examples. Fence beyond its longest run.
            longest = max((len(ticks) for ticks in re.findall(r'`+', content)), default=0)
            fence = '`' * max(3, longest + 1)
            language = {'json': 'json', 'py': 'python', 'md': 'markdown'}.get(path.rsplit('.', 1)[-1], 'text')
            parts.extend([fence + language, content + ('' if content.endswith('\n') else '\n') + fence])
        else:
            parts.append(content)
        parts.append('')
    if bundle.get('unavailable'):
        parts.extend([('### ' if markdown else '') + 'Unavailable source files', ''])
        for source in bundle['unavailable']:
            parts.append('- ' + source['source'] + ' · ' + source['reason'])
    return '\n'.join(parts) + '\n'


def _source_zip(files, settings, time_course, published_study=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        def write(path, content):
            # Fixed archive metadata keeps repeated downloads byte-identical.
            archive.writestr(zipfile.ZipInfo(path), content.encode('utf-8'),
                             compress_type=zipfile.ZIP_DEFLATED)
        for source in files:
            write(source['source'], source['content'])
        if settings is not None:
            write('run-inputs.json', json.dumps(settings, ensure_ascii=False, indent=2) + '\n')
        if time_course is not None:
            write('time-course.json', json.dumps(time_course, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        if published_study is not None:
            write('published-study.json', json.dumps(published_study, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    return buffer.getvalue()


def attach_source_archive(canvas, files, settings=None, *, time_course=None, published_study=None):
    # A standard PDF embedded-file name tree works offline in attachment-aware
    # readers and extraction tools, without a PDF postprocessing dependency.
    from reportlab.pdfbase.pdfdoc import PDFArray, PDFDictionary, PDFName, PDFStream, PDFString
    data = _source_zip(files, settings, time_course, published_study)
    doc = canvas._doc
    stream = PDFStream(PDFDictionary({'Type': PDFName('EmbeddedFile'), 'Subtype': '/application#2Fzip',
                                      'Params': PDFDictionary({'Size': len(data)})}),
                       content=data, filters=[])
    filename = PDFString(SOURCE_ARCHIVE)
    spec = PDFDictionary({'Type': PDFName('Filespec'), 'F': filename, 'UF': filename,
                          'Desc': PDFString('Source and data files for this simulation'),
                          'EF': PDFDictionary({'F': doc.Reference(stream)})})
    names = PDFArray([filename, doc.Reference(spec)])
    doc.Catalog.Names = PDFDictionary({'EmbeddedFiles': PDFDictionary({'Names': names})})


def text_report(report, markdown=False):
    def heading(title, level):
        return '#' * level + ' ' + title if markdown else title
    lines = [heading(report['model'], 1), '', 'Digital Lab Rat · Reference simulation report', '',
             *_overview(report), '', _selected_summary(report), '', report['notice'], '', report['interpretation'], '']
    for section in [_peaks(report['circuit']), *_sections(report)]:
        lines.extend([heading(section.title, 2), '', section.note, ''])
        if section.rows:
            if markdown:
                def mdrow(values):
                    cells = [str(v).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                             .replace('|', r'\|').replace('\n', '<br>') for v in values]
                    return '| ' + ' | '.join(cells) + ' |'
                lines.extend([mdrow(section.headers), mdrow(['---'] * len(section.headers))])
                lines.extend(mdrow(row) for row in section.rows)
            else:
                lines.append('  |  '.join(section.headers))
                lines.extend('  |  '.join(str(v).replace('\n', ' / ') for v in row) for row in section.rows)
        lines.append('')
    body = '\n'.join(lines) + '\n'
    bundle = report.get('source_bundle')
    return body + ('\n' + text_sources(report, markdown) if bundle else '')


def _pulse_plot(circuit, font):
    from reportlab.graphics.shapes import Drawing, Line, Path, Rect, String
    from reportlab.lib import colors
    drawing = Drawing(510, 162)
    dark, teal = colors.HexColor('#30434a'), colors.HexColor('#00756f')
    line_color, shade = colors.HexColor('#d9e4e3'), colors.HexColor('#f4e5c8')

    def label(x, y, text, size=8, anchor='start'):
        drawing.add(String(x, y, str(text), fontName=font, fontSize=size, fillColor=dark, textAnchor=anchor))

    times = circuit['time_ms']
    t0, t1 = times[0], times[-1]
    x0, y0, width, height = 24, 41, 211, 82
    label(0, 148, 'Normalized activity')
    for panel, population in enumerate(('excitatory', 'inhibitory')):
        left = x0 + 258 * panel
        def x(t):
            return left + (t - t0) / (t1 - t0) * width
        start, end = map(x, circuit['pulse_ms'])
        drawing.add(Rect(start, y0, end - start, height, strokeColor=None, fillColor=shade))
        label(left, y0 + height + 7, population.capitalize() + ' population', 9)
        for tick in (0, 0.5, 1):
            y = y0 + tick * height
            drawing.add(Line(left, y, left + width, y, strokeColor=line_color, strokeWidth=0.5))
            label(left - 4, y - 3, tick, 7, 'end')
        for t in (t0, circuit['pulse_ms'][0], circuit['pulse_ms'][1], t1):
            label(x(t), y0 - 12, t, 7, 'middle')
        label(left + width / 2, y0 - 25, 'Time (ms)', 7, 'middle')
        for series, ink, dash in [('scenario', teal, ()), ('reference', dark, (3, 2))]:
            path = Path(strokeColor=ink, fillColor=None, strokeWidth=1.6, strokeDashArray=dash)
            values = circuit[series][population]
            path.moveTo(x(times[0]), y0 + height * values[0])
            for t, value in zip(times[1:], values[1:]):
                path.lineTo(x(t), y0 + height * value)
            drawing.add(path)
    drawing.add(Line(0, 4, 16, 4, strokeColor=teal, strokeWidth=1.8))
    label(20, 1, 'Scenario')
    drawing.add(Line(90, 4, 106, 4, strokeColor=dark, strokeDashArray=(3, 2), strokeWidth=1.6))
    label(110, 1, 'Reference')
    drawing.add(Rect(185, 1, 13, 7, strokeColor=None, fillColor=shade))
    label(203, 1, f"Pulse {circuit['pulse_ms'][0]} to {circuit['pulse_ms'][1]} ms")
    return drawing


def pdf_report(report, p, styles, font, bold, code_listing):
    """Use the shared Digital Lab Rat Unicode paragraph renderer and an immutable snapshot."""
    from functools import partial
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle
    buffer = io.BytesIO()
    ink, pale, border = (colors.HexColor(s) for s in ('#193b3d', '#e6f1ed', '#cadad6'))
    for name, size, leading, face in (
        ('RefCell', 8, 10.5, font), ('RefHeader', 8, 10.5, bold),
        ('RefSection', 14, 18, bold), ('RefNote', 9, 13, font),
    ):
        styles.add(ParagraphStyle(name, fontName=face, fontSize=size, leading=leading, textColor=ink,
                                  splitLongWords=True, keepWithNext=name == 'RefSection',
                                  spaceBefore=10 if name == 'RefSection' else 0,
                                  spaceAfter=5 if name in ('RefSection', 'RefNote') else 0))
    styles.add(ParagraphStyle('RefCode', parent=styles['SourceCode'], fontSize=8, leading=11))

    def table(section):
        data = [[p(h, 'RefHeader') for h in section.headers]]
        data.extend([p(str(v), 'RefCell') for v in row] for row in section.rows)
        return LongTable(data, colWidths=[510 * w for w in section.widths], repeatRows=1,
                         hAlign='LEFT', style=TableStyle([
                             ('BACKGROUND', (0, 0), (-1, 0), pale), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                             ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                             ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                             ('LINEBELOW', (0, 0), (-1, -1), 0.3, border),
                         ]))

    story = [p(report['model'], 'Title'), p('Reference simulation report', 'RefSection')]
    story.extend(p(line, 'RefNote') for line in _overview(report))
    edits = _edits(report)
    if edits:
        preview = ', '.join(f'{key} = {value}' for key, _, value in edits[:2])
        if len(edits) > 2:
            preview += f" and {len(edits) - 2} further " + ('edit' if len(edits) == 3 else 'edits')
        story.append(p('Scenario settings include ' + preview + '.', 'RefNote'))
    story.extend([p('Cortical pulse response', 'RefSection'), _pulse_plot(report['circuit'], font),
                  Spacer(1, 10), table(_peaks(report['circuit'])), Spacer(1, 5),
                  p('Peak values use the first recorded sample at maximum activity.', 'RefNote')])
    if report['detail']:
        story.extend([p('Selected model response', 'RefSection'), p(_selected_summary(report), 'RefNote')])
    story.extend([p(report['notice'], 'RefNote'), p(report['interpretation'], 'RefNote')])
    bundle = report.get('source_bundle')
    if bundle:
        story.append(p('Simulation source code', 'RefSection'))
        story.append(p(_source_description(bundle), 'RefNote'))
        if bundle['files']:
            story.append(Paragraph('Open ' + SOURCE_ARCHIVE + ' in your PDF reader’s Attachments panel to extract '
                                   'the files, or jump to the <link href="#source-code" color="#00756f">'
                                   '<u>source appendix</u></link> to read the printed listings.', styles['RefNote']))
    story.append(PageBreak())
    for section in _sections(report):
        story.extend([p(section.title, 'RefSection'), p(section.note, 'RefNote')])
        if section.rows:
            story.append(table(section))

    if bundle:
        story.append(PageBreak())
        appendix = p('Simulation source code', 'Heading1')
        appendix.outline = ('source-code', 'Simulation source code', 0)
        story.extend([appendix, p(_source_description(bundle), 'RefNote'), p(EXECUTION_NOTE, 'RefNote')])
        if any(item['source'] == 'LICENSE' for item in bundle['files']):
            story.append(p(SOFTWARE_NOTICE, 'RefNote'))
        if bundle['files']:
            story.append(p('The PDF attachment ' + SOURCE_ARCHIVE + ' preserves the original files and their '
                           'repository paths. The following pages print the available reference modules and the '
                           'inspected model, with long lines wrapped to the page width.', 'RefNote'))
        if bundle['status'] == 'captured':
            story.append(p('Run this comparison locally', 'RefSection'))
            if report.get('runtime_versions'):
                story.append(p(_runtime_description(report['runtime_versions']), 'RefNote'))
            story.extend([p('Extract the attachment and open a terminal in its root folder. Use a Python environment '
                            'with NumPy and pandas installed. The generated run-inputs.json file contains the saved '
                            'scenario and selected model.', 'RefNote'),
                          code_listing(REPLAY, styles['RefCode'])])
        if bundle['unavailable']:
            story.append(p('Unavailable source files', 'RefSection'))
            for source in bundle['unavailable']:
                story.append(p(source['source'] + ' · ' + source['reason'], 'RefNote'))
        selected_id = report['detail']['id'] if report['detail'] else None
        printed = [s for s in bundle['files'] if s['kind'] == 'implementation' or
                   (s['kind'] == 'model' and s['model_id'] == selected_id)]
        if printed:
            story.append(p('Printed source listings', 'RefSection'))
            for index, source in enumerate(printed):
                link = f'<link href="#source-file-{index}" color="#00756f"><u>{escape(source["source"])}</u></link>'
                story.append(Paragraph(link, styles['RefNote']))
        for index, source in enumerate(printed):
            path = source['source']
            heading = p(path, 'RefSection')
            heading.outline = (f'source-file-{index}', path, 1)
            story.extend([PageBreak(), heading, p(source['title'], 'RefNote'),
                          p('SHA-256 ' + source['source_sha256'], 'RefNote')])
            # Chunk the layout work. A large model can contain thousands of lines;
            # ReportLab would otherwise measure every remaining line on every page.
            lines = source['content'].expandtabs(8).splitlines()
            for i in range(0, len(lines), 50):
                block = code_listing('', styles['RefCode'])
                block.lines = lines[i:i + 50]
                story.append(block)

    class ReportDocument(SimpleDocTemplate):
        def afterFlowable(self, flowable):
            outline = getattr(flowable, 'outline', None)
            if outline:
                dest, title, level = outline
                self.canv.bookmarkPage(dest)
                self.canv.addOutlineEntry(title, dest, level)

    def page_frame(canvas, document):
        canvas.setFont(bold, 8)
        canvas.setFillColor(ink)
        canvas.drawString(45, 758, 'Digital Lab Rat  /  Reference brain')
        canvas.setStrokeColor(border)
        canvas.line(45, 750, 567, 750)
        canvas.line(45, 41, 567, 41)
        canvas.setFont(font, 8)
        canvas.drawString(45, 27, 'Research simulation  ·  ' + report['id'][:8])
        canvas.drawRightString(567, 27, f'Page {document.page}')

    def first_page(canvas, document):
        if bundle and bundle['files']:
            settings = None
            if bundle['status'] == 'captured':
                settings = {'parameters': report['scenario_overrides'],
                            'model': report['detail']['id'] if report['detail'] else None}
            attach_source_archive(canvas, bundle['files'], settings)
        page_frame(canvas, document)

    doc = ReportDocument(buffer, title=TITLE + ' - Simulation report', author='Digital Lab Rat',
                         pagesize=(612, 792), leftMargin=45, rightMargin=45, topMargin=48, bottomMargin=50)
    doc.build(story, onFirstPage=first_page, onLaterPages=page_frame,
              canvasmaker=partial(Canvas, pdfVersion=(1, 7)))
    return buffer.getvalue()
