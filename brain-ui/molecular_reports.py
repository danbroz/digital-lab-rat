# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Source-inclusive exports for molecular binding, human occupancy and model sensitivity."""
import json
from functools import partial
from io import BytesIO
from xml.sax.saxutils import escape, quoteattr

from comparison_reports import _pdf_fonts
from reference_reports import SOFTWARE_NOTICE, SOURCE_ARCHIVE, attach_source_archive, text_sources


def _num(value):
    return f'{value:.12g}' if isinstance(value, (int, float)) else str(value)


def _settings(report):
    result = {'model': report['model_id'], 'pair': report['pair'], 'study': (report.get('study') or {}).get('id'),
              'coupling': report['sensitivity']['coupling']}
    if report.get('manual'):
        result.update({k: report['manual'][k] for k in ('input_key', 'input_value')})
    return result


def _visits(study):
    return [f"{_num(p['time'])} · {p['visit']}" if 'visit' in p else _num(p['time']) for p in study['points']]


def _binding_summary(binding):
    obs, dock = binding['structure'], binding['docking']
    return [
        f"Experimental structure {binding['pdb_id']} · chain {obs['chain']} · ligand {obs['ligand_id']} "
        f"at residue {obs['residue']} · X-ray resolution {_num(obs['resolution_angstrom'])} Å.",
        f"{dock['engine']} · rank {dock['settings']['rank']} of {dock['pose_count']} poses · "
        f"score {_num(dock['score_kcal_mol'])} kcal/mol · fixed-frame heavy-atom RMSD {_num(dock['rmsd_angstrom'])} Å.",
        binding['method'],
        f"The search box was {_num(dock['settings']['box_size_angstrom'][0])} Å on each side. "
        f"Search exhaustiveness was {dock['settings']['exhaustiveness']} and seed was {dock['settings']['seed']}. "
        f"The ligand starting conformer used {dock['settings']['ligand_start']}.",
    ]


def _input_table(report):
    profiles = report['profiles']
    return [['Input', 'Disorder default', 'Neurotypical reference'], *[
        [key, _num(value), _num(profiles['neurotypical_reference'][key])]
        for key, value in profiles['disorder_defaults'].items()]]


def _study_table(study):
    return [[f"Time ({study['time_unit']})", f"Mean ({study['value_unit']})", 'Between-person SD'], *[
        [label, _num(point['value']), _num(point['sd']) if point.get('sd') is not None else 'Unreported']
        for label, point in zip(_visits(study), study['points'], strict=True)]]


def _output_table(report):
    study = report['study']
    visit_names = ([f"Visit {_num(p['time'])}" for p in study['points']] if study['time_unit'] == 'study visit'
                   else [f"{_num(p['time'])} {study['time_unit']}" for p in study['points']])
    header = ['Model output', 'Fixed reference', 'Disorder default',
              *visit_names]
    rows = [[line['name'], _num(line['reference']), _num(line['baseline']), *map(_num, line['values'])]
            for line in report['sensitivity']['series']]
    return [header, *rows]


def _citation_groups(report):
    return [(group, obj.get('sources', [])) for group, key in [('Affinity', 'affinity'), ('Binding', 'binding'),
            ('Time course', 'study'), ('Model sensitivity', 'mapping')] if (obj := report.get(key))]


def _names(report):
    return (report['compound']['name'], report['target']['name']) if 'compound' in report else (
        report['binding']['compound'], report['binding']['target'])


def _affinity_rows(report):
    rows = []
    for o in report['affinity']['observations']:
        fields = [o['display']]
        for key, label in [('species', 'Target species'), ('site', 'Binding site'), ('assembly', 'Assembly'),
                           ('assay', 'Assay')]:
            if o.get(key) and str(o[key]) not in o['display']:
                fields.append(f'{label}: {o[key]}')
        if native := o.get('original_measurement'):
            # Concentration inequalities and their log transforms point in opposite directions.
            unit = native.get('Original Affinity Units', '')
            rel = native.get('Original Affinity Relation', '')
            vals = [name + ' ' + _num(native['Original Affinity ' + name.title() + ' nm']) + ' nM'
                    for name in ('low', 'median', 'high') if 'Original Affinity ' + name.title() + ' nm' in native]
            if vals:
                fields.append('Original ' + unit + ' ' + rel + ' ' + ', '.join(vals))
        if o.get('sheet'):
            fields.append(o['sheet'] + ', row ' + str(o['row']))
        rows.append([' · '.join(fields), ', '.join(str(link) for link in o.get('source_ids', []))])
    return rows


def _taxonomy_text(report):
    target = report.get('target', {})
    lines = []
    for entry in target.get('taxonomy', []):
        details = [('Receptor', 'receptor'), ('Target class', 'target_class'), ('Family', 'family'),
                   ('Gene', 'gene'), ('Subunit IDs', 'subunits'), ('Composition', 'composition'),
                   ('UniProt', 'uniprot'), ('Workbook target ID', 'target_id')]
        lines.append(' · '.join(label + ': ' + str(entry[key]) for label,key in details if entry.get(key)))
        lines.append(f"{entry['sheet']}, row {entry['row']}.")
        if entry.get('terms'):
            lines.append('Terms across source ligands and assays: ' + ', '.join(entry['terms']) + '.')
    for term in target.get('taxonomy_definitions', []):
        lines.append(term['term'] + ' — ' + term['definition'])
    return lines


def _baseline_table(report):
    manual = report.get('manual')
    header = ['Model output', 'Disorder default', 'Fixed reference']
    if manual:
        header += ['What-if', 'Change from default']
    rows = []
    for r in report['baseline_outputs']:
        row = [r['name'], _num(r['baseline']), _num(r['reference'])]
        if manual:
            row += [_num(r['scenario']), _num(r['scenario'] - r['baseline'])]
        rows.append(row)
    return [header, *rows]


def _manual_description(manual):
    return [manual['method'], f"{manual['input_name']} ({manual['input_key']}) · disorder default "
            f"{_num(manual['default'])} · user-selected value {_num(manual['input_value'])}."]


def text_report(report, markdown=False):
    binding, study, sensitivity, mapping = (report[k] for k in ('binding', 'study', 'sensitivity', 'mapping'))
    compound, target = _names(report)
    def h(title, depth=2):
        return '#' * depth + ' ' + title if markdown else title
    def table(rows):
        if markdown:
            def format_row(row):
                return '| ' + ' | '.join(str(s).replace('|', r'\|').replace('\n', ' ') for s in row) + ' |'
            return [format_row(rows[0]), format_row(['---'] * len(rows[0])), *map(format_row, rows[1:])]
        return ['  |  '.join(str(s) for s in row) for row in rows]
    parts = [h('Molecular targets · ' + compound, 1), '', report['model'], target,
             f"Digital Lab Rat · {report['generated']} · report {report['id']}", '']
    if affinity := report.get('affinity'):
        parts.extend([h('Interaction evidence'), '', affinity['label'], affinity['description']])
        if affinity['observations']:
            parts.extend(table([['Published observation', 'Source identifiers'], *_affinity_rows(report)]))
    if taxonomy := _taxonomy_text(report):
        parts.extend(['', h('Target identity and taxonomy'), '', *taxonomy])
    parts.extend(['', h('Binding'), ''])
    if binding:
        parts.extend([*_binding_summary(binding), binding['limitations'], binding['docking']['limitations']])
    else:
        parts.append('This catalog has no prepared structural docking benchmark for this pair.')
    parts.extend(['', h('Time course'), ''])
    if study:
        parts.extend([study['title'], study['population'], study['outcome'], 'Time origin · ' + study['time_origin'],
                      '', *table(_study_table(study)), '', study['limitations']])
    else:
        parts.append('The catalog has no measured occupancy time series for this pair.')
    parts.extend(['', h('Model sensitivity'), ''])
    if mapping and study:
        parts.extend(['Mapped pathway · ' + mapping['node'], 'Coupling · ' + _num(sensitivity['coupling']),
                      mapping['rationale'], sensitivity['method'], '', *table(_output_table(report))])
    else:
        parts.append(sensitivity['method'])
        if report.get('manual'):
            parts.extend(['', h('User-defined what-if', 3), *_manual_description(report['manual'])])
        parts.extend(['', *table(_baseline_table(report))])
    parts.extend(['', h('Input profiles'), '', *table(_input_table(report)), '', h('Sources'), ''])
    for group, sources in _citation_groups(report):
        parts.extend([h(group, 3), ''])
        for ref in sources:
            parts.extend([ref['title'] + (' · ' + str(ref['id']) if ref.get('id') else ''),
                          ref.get('locator', ''), ref['url'], ''])
    parts.extend([h('Replay'), ''])
    if binding:
        parts.extend(['Docking from the captured brain-ui/molecular_binding directory', binding['replay_command']])
    parts.extend(['Experiment settings', json.dumps(_settings(report), ensure_ascii=False), ''])
    return '\n'.join(parts) + '\n' + text_sources(report, markdown)


def _binding_plot(binding):
    from reportlab.graphics.shapes import Circle, Drawing, Line, String
    from reportlab.lib import colors

    plot = Drawing(500, 145)
    observed = [a['xyz'] for a in binding['structure']['atoms']]
    predicted = binding['docking']['predicted_xyz']
    bonds = binding['structure']['bonds']
    xmin, xmax = min(p[0] for p in observed + predicted), max(p[0] for p in observed + predicted)
    ymin, ymax = min(p[1] for p in observed + predicted), max(p[1] for p in observed + predicted)
    scale = min(290 / max(.01, xmax - xmin), 123 / max(.01, ymax - ymin))
    def project(point):
        return 178 + (point[0] - (xmin + xmax) / 2) * scale, 72 + (point[1] - (ymin + ymax) / 2) * scale
    for coords, color, dash, label, y in [
        (observed, '#136d5b', None, 'Experimental ligand', 92),
        (predicted, '#89508c', (3, 2), 'Calculated ligand', 67),
    ]:
        color = colors.HexColor(color)
        for a, b, _order in bonds:
            plot.add(Line(*project(coords[a]), *project(coords[b]), strokeColor=color,
                          strokeWidth=1.7, strokeDashArray=dash))
        for point in coords:
            plot.add(Circle(*project(point), 1.7, fillColor=color, strokeColor=None))
        plot.add(Line(325, y, 352, y, strokeColor=color, strokeWidth=1.7, strokeDashArray=dash))
        plot.add(String(358, y-3, label, fontName='ComparisonSans', fontSize=8.5))
    return plot


def _visits_plot(study, trace=None):
    from reportlab.graphics.shapes import Circle, Drawing, Line, String
    from reportlab.lib import colors

    plot = Drawing(500, 132)
    left, right, bottom, top = 46, 483, 30, 110
    times = [point['time'] for point in study['points']]
    points = study['points']
    maximum = max([100, *(p['value'] + (p.get('sd') or 0) for p in points)]) if trace is None else 1
    minimum = min([0, *(p['value'] - (p.get('sd') or 0) for p in points)]) if trace is None else 0
    def xy(t, v):
        span = max(times) - min(times)
        x = (left + right) / 2 if span == 0 else left + (right-left) * (t-min(times))/span
        return x, bottom + (top-bottom) * (v-minimum)/(maximum-minimum)
    def label(x, y, text, anchor='start'):
        plot.add(String(x, y, str(text), textAnchor=anchor, fontName='ComparisonSans', fontSize=8))
    teal, grid = colors.HexColor('#136d5b'), colors.HexColor('#d8e2dd')
    for i in range(5):
        val = minimum + (maximum-minimum)*i/4
        y = xy(times[0], val)[1]
        plot.add(Line(left,y,right,y,strokeColor=grid,strokeWidth=.6))
        label(left - 9,y-2,_num(val),'end')
    label(left,119,'Mean occupancy (%) with 1 SD' if trace is None else 'Simulated pathway score')
    if trace:
        for key, tone, dash in [('reference', '#955e22', (2,2)), ('baseline', '#475f72', (6,3))]:
            y = xy(times[0], trace[key])[1]
            plot.add(Line(left,y,right,y,strokeColor=colors.HexColor(tone),strokeWidth=1.4,strokeDashArray=dash))
    for i,p in enumerate(points):
        value = trace['values'][i] if trace else p['value']
        x,y = xy(p['time'],value)
        if trace is None and p.get('sd') is not None:
            y1,y2 = xy(p['time'],value-p['sd'])[1],xy(p['time'],value+p['sd'])[1]
            plot.add(Line(x,y1,x,y2,strokeColor=teal,strokeWidth=1.2))
            for cap in (y1,y2):
                plot.add(Line(x-4,cap,x+4,cap,strokeColor=teal,strokeWidth=1.2))
        plot.add(Circle(x,y,3.3,fillColor=teal,strokeColor=None))
        label(x,bottom-12,_num(p['time']),'middle')
    label((left+right)/2,3,'Time ('+study['time_unit']+')','middle')
    return plot


def pdf_report(report):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.platypus import KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, TableStyle

    _pdf_fonts()
    accent = colors.HexColor('#17634e')
    ink = colors.HexColor('#183b31')
    muted = colors.HexColor('#4a655a')
    grid = colors.HexColor('#d6e3db')
    def style(name, size, leading, *, bold=False, tone=ink, **kwargs):
        return ParagraphStyle('Molecular' + name, fontName='ComparisonBold' if bold else 'ComparisonSans',
                              textColor=tone, fontSize=size, leading=leading, **kwargs)
    title = style('Title',23,28,bold=True,spaceAfter=6)
    heading = style('Section',15,19,bold=True,spaceBefore=9,spaceAfter=5,keepWithNext=True)
    small_head = style('Subhead',10,13,bold=True,spaceBefore=7,spaceAfter=3,keepWithNext=True)
    body = style('Body',9,13,spaceAfter=5)
    small = style('Small',8,11,tone=muted,spaceAfter=4)
    column = style('Head',8,10,bold=True)
    cell = style('Cell',8,10)
    number = style('Number',8,10,alignment=2)
    def p(value, fmt=body):
        return Paragraph(escape(str(value)), fmt)
    def table(rows, widths):
        cells = [[p(v,column if i==0 else cell if j==0 else number)
                  for j,v in enumerate(row)] for i,row in enumerate(rows)]
        return LongTable(cells, colWidths=widths, repeatRows=1, hAlign='LEFT', style=TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3ede6')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,-1),.4,grid),
            ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ]))
    def sources(group, items):
        items_flow = [p(group + ' sources', small_head)]
        for ref in items:
            link = '<link href=' + quoteattr(ref['url']) + ' color="#17634e">' + escape(ref['title'] + (' · ' + str(ref['id']) if ref.get('id') else '')) + '</link>'
            items_flow.append(KeepTogether([Paragraph(link, small), p(ref.get('locator', ''),small), p(ref['url'],small)]))
        return items_flow
    binding, study, mapping = report['binding'], report['study'], report['mapping']
    sensitivity = report['sensitivity']
    compound, target = _names(report)
    groups = dict(_citation_groups(report))
    story = [p(compound + ' · ' + report['model'], title), p(target)]
    if affinity := report.get('affinity'):
        story.extend([p('Interaction evidence', heading), p(affinity['label']), p(affinity['description'])])
        if affinity['observations']:
            story.append(table([['Published observation', 'Source identifiers'], *_affinity_rows(report)], [340, 167]))
    if taxonomy := _taxonomy_text(report):
        story.extend([p('Target identity and taxonomy', heading), *[p(item,small) for item in taxonomy]])
    story.append(p('Binding', heading))
    if binding:
        binding_summary = _binding_summary(binding)
        story.extend([p(binding_summary[0]), p(binding_summary[1]), _binding_plot(binding),
                      p('Ligand heavy-atom bonds in the experimental X–Y plane. '
                        'The calculated coordinates retain the receptor frame.', small),
                      *[p(t) for t in binding_summary[2:]], p(binding['limitations'],small),
                      p(binding['docking']['limitations'],small)])
        contacts = binding['structure']['pocket'][:3]
        if contacts:
            story.extend([p('Nearest pocket residues', small_head),
                          table([['Residue', 'Nearest protein atom', 'Distance to observed ligand (Å)'],
                                *[[r['name'],r['atom'],_num(r['distance_angstrom'])] for r in contacts]], [180,150,177])])
    else:
        story.append(p('This catalog has no prepared structural docking benchmark for this pair.'))
    if study:
        story.extend([PageBreak(), p('Time course',title), p(study['title'],small_head), p(study['population']),
                      p(study['outcome']), p('Time origin · ' + study['time_origin']), _visits_plot(study),
                      table(_study_table(study),[247,140,120]), p(study['limitations'],small),
                      *sources('Time course',groups['Time course']), PageBreak()])
    else:
        story.extend([p('Time course', heading), p('The catalog has no measured occupancy time series for this pair.')])
    story.append(p('Model sensitivity', heading))
    if mapping and study:
        trace = next(line for line in sensitivity['series'] if line['key'] == mapping['node'])
        story.extend([p('Mapped pathway · ' + trace['name']), p('Coupling · ' + _num(sensitivity['coupling'])),
                      p(mapping['rationale']), p(sensitivity['method'],small), _visits_plot(study,trace),
                      p('Green dots show the pathway at measured visits. Long dashes show the disorder default '
                        'and short dashes show the fixed reference.',small), p('Outputs at the measured visits',heading),
                      p('Scores are dimensionless. Visit labels use ' + study['time_unit'] + ' from the study time origin.',small)])
        outputs = _output_table(report)
        numbers = len(outputs[0])-1
        story.append(table(outputs,[168]+[339/numbers]*numbers))
    else:
        story.append(p(sensitivity['method']))
        manual = report.get('manual')
        if manual:
            story.extend([p('User-defined what-if',small_head), *[p(s) for s in _manual_description(manual)]])
        story.append(table(_baseline_table(report), [163,84,84,76,100] if manual else [247,130,130]))
    story.extend([p('Input profiles',heading),table(_input_table(report),[270,110,127]), PageBreak(), p('Sources and replay',title)])
    for group, items in groups.items():
        if group != 'Time course':
            story.extend(sources(group, items))
    story.extend([p('Reproduce this experiment',heading), p(f'The PDF attachment {SOURCE_ARCHIVE} contains the original '
                  'model source, available molecular observations and the exact run settings in run-inputs.json.')])
    if binding:
        story.extend([p('Re-run docking in the captured brain-ui/molecular_binding directory with AutoDock Vina 1.2.7.'),
                      p(binding['replay_command'],small)])
    story.extend([p('Re-run with brain-ui on the Python module path and the saved model files in Comp-Neuro-code. '
                    'Read run-inputs.json and call molecular.experiment(*molecular.parse_settings(settings)).'),
                  p('Model source · ' + report['source'],small), p('SHA-256 · ' + report['source_sha256'],small),
                  p('Report generated · ' + report['generated'],small)])
    if any(item['source'] == 'LICENSE' for item in report['source_bundle']['files']):
        story.append(p(SOFTWARE_NOTICE, small))
    def frame(canvas, doc):
        canvas.setFillColor(accent)
        canvas.setFont('ComparisonBold',8)
        canvas.drawString(46,757,'Digital Lab Rat  /  Molecular targets')
        canvas.setStrokeColor(grid)
        canvas.line(46,749,566,749)
        canvas.line(46,39,566,39)
        canvas.setFont('ComparisonSans',8)
        canvas.drawString(46,26,'Research simulation  ·  ' + report['id'][:8])
        canvas.drawRightString(566,26,'Page ' + str(doc.page))
    def first_page(canvas, doc):
        frame(canvas,doc)
        attach_source_archive(canvas, report['source_bundle']['files'], _settings(report))
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=46, rightMargin=46, topMargin=50, bottomMargin=50,
                            title=compound+' · '+report['model']+' · Molecular targets', author='Digital Lab Rat')
    doc.build(story,onFirstPage=first_page,onLaterPages=frame,canvasmaker=partial(Canvas,pdfVersion=(1,7)))
    return buffer.getvalue()
