#!/usr/bin/env python3
# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Digital Lab Rat HTTP app for local use and Gunicorn / Cloud Run."""
import argparse
import gzip
import hashlib
from datetime import datetime, timezone
from functools import lru_cache, partial
import io
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
from urllib.parse import quote, urlparse
from xml.sax.saxutils import escape

from flask import Flask, Response, request
from werkzeug.middleware.proxy_fix import ProxyFix

from definitions import glossary_source
from dsm import taxonomy_source
from engine import MODEL_DIR, catalog, label
from chapters import CHAPTER_FILES, get_chapter, normalize_chapter_text
from literature import catalog_for_model, search_catalog, summary_for_model
from reference import compare_model_defaults, compare_model_timecourse, reference_catalog, run_reference, study_projection
import comparison_reports
import molecular
import molecular_reports
from study_timelines import studies_for, selected_study
import reference_reports
from report_store import load_report, save_report
from seo import structured_data_hashes

ROOT = Path(__file__).resolve().parent
REFERENCE_SOURCES = {
    'reference_circuit.py': 'Cortical pulse experiment',
    'reference.py': 'Reference brain comparison',
    'engine.py': 'Numerical model engine',
}
REFERENCE_SUPPORT = {
    'definitions.py': 'Term definition lookup',
    'dsm.py': 'DSM chapter classification',
    'term_definitions.json': 'Parameter and output glossary',
    'dsm_categories.json': 'Model-to-chapter mapping',
}
# This public protocol marker is a CSRF guard, not authentication. Keeping it
# stable lets pages survive cold starts and requests reaching different workers.
TOKEN = 'neuroworkbench-v1'
CANONICAL_ORIGIN = 'https://digitallabrat.com'
REDIRECT_HOSTS = frozenset({'neuroworkbench.com', 'www.neuroworkbench.com',
                            'www.digitallabrat.com'})
PUBLIC_HOSTS = REDIRECT_HOSTS | {'digitallabrat.com'}
PDF_LOCK = threading.Lock()
CAPACITY = threading.BoundedSemaphore(2)
NOTICE = ('Research simulation. Model scores are unvalidated and are not probabilities, '
          'diagnoses, or treatment recommendations. Numerical mode does not load empirical atlas data.')


def _source_snapshot(path, title, source, read_bytes=None):
    """Read one allowlisted UTF-8 file, hashing the same bytes returned to the caller."""
    if path.is_symlink() or not path.is_file():
        raise OSError('Source unavailable.')
    raw = read_bytes() if read_bytes else path.read_bytes()
    return {'title': title, 'source': source,
            'source_sha256': hashlib.sha256(raw).hexdigest(), 'content': raw.decode('utf-8')}


def software_license_files():
    return [{**_source_snapshot(ROOT.parent / name, name, name), 'kind': 'license'}
            for name in ('LICENSING.md', 'LICENSE')]


# Pin the implementation at process startup. The glossary and taxonomy loaders
# consume these same cached bytes even when a file changes later on disk.
_data_sources = {'term_definitions.json': glossary_source, 'dsm_categories.json': taxonomy_source}
REFERENCE_CODE = {
    'brain-ui/' + name: {
        **_source_snapshot(ROOT / name, title, 'brain-ui/' + name, _data_sources.get(name)),
        'kind': 'implementation' if name in REFERENCE_SOURCES else 'support',
    }
    for name, title in (REFERENCE_SOURCES | REFERENCE_SUPPORT).items()
}
REFERENCE_IMPLEMENTATION = {path: entry['source_sha256'] for path, entry in REFERENCE_CODE.items()
                            if entry['kind'] == 'implementation'}


def reference_source_bundle(result, *, legacy=False):
    """Capture all executed models, or recover an old run's allowlisted hash matches."""
    files, unavailable = [], []
    for path, expected in result['implementation_sources'].items():
        source = REFERENCE_CODE.get(path)
        if source and source['kind'] == 'implementation' and source['source_sha256'] == expected:
            files.append(source)
        else:
            unavailable.append({'source': path, 'source_sha256': expected, 'kind': 'implementation',
                                'title': source['title'] if source else path,
                                'reason': 'Matching implementation revision unavailable.'})

    for model in result['models']:
        model_id = model['id']
        metadata = {'model_id': model_id, 'kind': 'model', 'title': model['name'],
                    'source': model['source'], 'source_sha256': model['source_sha256']}
        # The stored path is used as a label only. Read reviewed model IDs from
        # the same directory and explicit chapter allowlist as the public app.
        if model_id in CHAPTER_FILES and metadata['source'] == 'Comp-Neuro-code/' + model_id:
            try:
                source = _source_snapshot(MODEL_DIR / model_id, model['name'], metadata['source'])
            except (OSError, UnicodeError):
                source = None
            if source and source['source_sha256'] == metadata['source_sha256']:
                files.append({**source, 'model_id': model_id, 'kind': 'model'})
                continue
        unavailable.append({**metadata, 'reason': 'Matching model revision unavailable.'})

    for source in REFERENCE_CODE.values():
        if source['kind'] != 'support':
            continue
        if legacy:
            unavailable.append({'source': source['source'], 'source_sha256': None, 'kind': 'support',
                                'title': source['title'], 'reason': 'This run did not record a fingerprint for this file.'})
        else:
            files.append(source)
    if unavailable and not legacy:
        raise ValueError('A source file changed or became unavailable during the simulation. Run it again.')
    if not legacy:
        files.extend(software_license_files())
    status = ('partial' if unavailable else 'verified') if legacy else 'captured'
    return {'status': status, 'files': files, 'unavailable': unavailable}


def get_source(model_id):
    entry = next((m for m in catalog() if m['id'] == model_id), None)
    if entry is None:
        raise ValueError('Select a model from the library.')
    snapshot = _source_snapshot(MODEL_DIR / model_id, entry.get('name', label(model_id)),
                                'Comp-Neuro-code/' + model_id)
    return {'model_id': model_id, **snapshot}


def _chapter_for_report(chapter):
    """Clean book labels for presentation without changing stored snapshots."""
    title = chapter.get('title') or 'No matching chapter available.'
    title = normalize_chapter_text('# ' + title + '\n').strip().removeprefix('# ')
    return {**chapter, 'title': title or 'Companion reading',
            'content': normalize_chapter_text(chapter.get('content') or '')}


def disorder_score_table(section):
    """Keep historical score tables usable when the stored run predates default comparisons."""
    rows = section['rows']
    compared = bool(rows and 'delta_from_default' in rows[0])
    headers = ['Measure', 'Model score', 'Source default', 'Change'] if compared else ['Measure', 'Model score']
    values = []
    for row in rows:
        cells = [row['name'], f"{row['value']:.6f}"]
        if compared:
            cells.extend([f"{row['default_value']:.6f}", f"{row['delta_from_default']:+.6g}"])
        values.append(cells)
    return headers, values


def report_text(result, markdown=False):
    heading = lambda value, depth=2: ('#' * depth + ' ' if markdown else '') + value
    lines = [heading(result['model'] + ' - Simulation report', 1), '', 'Digital Lab Rat', '', NOTICE, '',
             'Generated: ' + result['generated'], 'Mode: ' + result['mode'], '']
    names = result.get('input_names', {})
    metadata = result.get('metadata', {})
    if metadata:
        lines.extend(['Model version: ' + str(metadata.get('version', '')), 'Tuning: ' + str(metadata.get('calibration_status', '')), 'Coefficient basis: ' + str(metadata.get('coefficient_basis', '')), 'Evidence scope: ' + str(metadata.get('evidence_scope', '')), ''])
    lines.extend([heading('Inputs'), ''])
    lines.extend(f'- {names.get(key, key)}: {value:.6f}' for key, value in result['parameters'].items())
    if result.get('source_note'):
        lines.extend(['', 'Source execution note: ' + result['source_note']])
    lines.extend(['', heading('Model interpretation'), '', result['description']])
    for section in result['sections']:
        lines.extend(['', heading(section['name']), ''])
        headers, rows = disorder_score_table(section)
        if markdown:
            lines.append('| ' + ' | '.join(headers) + ' |')
            lines.append('| ' + ' | '.join(['---'] + ['---:'] * (len(headers) - 1)) + ' |')
            lines.extend('| ' + ' | '.join(cell.replace('|', '/') for cell in row) + ' |' for row in rows)
        else:
            lines.append('  |  '.join(headers))
            lines.extend('  |  '.join(row) for row in rows)
    chapter = _chapter_for_report(result.get('chapter', {}))
    lines.extend(['', heading('Chapter and sources'), '', chapter.get('title', 'No matching chapter available.')])
    if chapter.get('content'):
        lines.extend(['', heading('Full disorder chapter'), '', chapter['content']])
    if chapter.get('references'):
        lines.extend(['', 'References reproduced from the selected local chapter:', ''])
        lines.extend(f'{index}. {reference}' for index, reference in enumerate(chapter['references'], 1))
    literature = result.get('literature')
    if literature:
        lines.extend(['', heading('Retrieved literature'), '',
            f"{literature['paper_count']} retrieved source records; separate from the chapter's cited references.",
            'Retrieved: ' + literature.get('generated_at', ''),
            'Search method: ' + literature.get('method', ''),
            'Relevance coverage: ' + str(literature['tier_counts'].get('condition_specific', 0)) + ' condition-specific; ' + str(literature['tier_counts'].get('mechanistic_context', 0)) + ' mechanistic context.',
            'Evidence limits: ' + literature.get('limitations', ''),
            'Source metadata JSON: ' + literature.get('download_url', '')])
    source = result.get('source_code')
    if source and source.get('content'):
        lines.extend(['', heading('Python source code'), ''])
        if result.get('software_license_files'):
            lines.extend([reference_reports.SOFTWARE_NOTICE, ''])
        if markdown:
            # A source string may itself contain Markdown fences.
            longest = max((len(value) for value in re.findall(r'`+', source['content'])), default=0)
            fence = '`' * max(3, longest + 1)
            lines.extend([fence + 'python', source['content'].rstrip('\n'), fence])
        else:
            lines.append(source['content'])
        for item in result.get('software_license_files', []):
            lines.extend(['', heading(item['source']), '', item['content']])
    return '\n'.join(lines) + '\n'


def report_pdf(result):
    """Produce a paginated report, preserving numeric precision and source text."""
    if result.get('report_type') == molecular.REPORT_TYPE:
        with PDF_LOCK:
            return molecular_reports.pdf_report(result)
    if result.get('report_type') == comparison_reports.REPORT_TYPE:
        with PDF_LOCK:
            return comparison_reports.pdf_report(result)
    from reportlab.lib import colors
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, PageBreak
    buffer = io.BytesIO()
    font, bold = 'Helvetica', 'Helvetica-Bold'
    normal_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    bold_path = normal_path.with_name('DejaVuSans-Bold.ttf')
    if normal_path.exists() and bold_path.exists():
        if 'WorkbenchSans' not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont('WorkbenchSans', str(normal_path)))
            pdfmetrics.registerFont(TTFont('WorkbenchSans-Bold', str(bold_path)))
            pdfmetrics.registerFontFamily('WorkbenchSans', normal='WorkbenchSans', bold='WorkbenchSans-Bold')
        font, bold = 'WorkbenchSans', 'WorkbenchSans-Bold'
    code_font = 'Courier'
    mono_path = normal_path.with_name('DejaVuSansMono.ttf')
    if mono_path.exists():
        if 'WorkbenchMono' not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont('WorkbenchMono', str(mono_path)))
        code_font = 'WorkbenchMono'
    # Embedded fallback faces include Chinese, Japanese and Korean glyphs absent
    # from DejaVu. The mono face supplies code glyphs without changing Latin,
    # Greek or Cyrillic code typography. The font's embedding exception applies.
    cjk_path = Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
    cjk_font, cjk_mono = None, None
    if cjk_path.exists():
        with PDF_LOCK:
            if 'WorkbenchCJK' not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont('WorkbenchCJK', str(cjk_path), subfontIndex=0))
                pdfmetrics.registerFont(TTFont('WorkbenchCJKMono', str(cjk_path), subfontIndex=1))
        cjk_font, cjk_mono = 'WorkbenchCJK', 'WorkbenchCJKMono'
    extra_fonts = []
    with PDF_LOCK:
        for name, filename in [('WorkbenchThai', 'NotoSansThai-Regular.ttf'),
                               ('WorkbenchSymbols', 'NotoSans-Regular.ttf')]:
            path = ROOT / 'fonts' / filename
            if path.exists():
                if name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(name, str(path)))
                extra_fonts.append(name)
    prose_fallbacks = [name for name in [cjk_font, *extra_fonts] if name]
    code_fallbacks = [name for name in [cjk_mono, *extra_fonts] if name]

    def font_runs(text, primary, fallback):
        """Select embedded fallback glyphs only where the primary lacks them."""
        primary_glyphs = getattr(pdfmetrics.getFont(primary).face, 'charToGlyph', {})
        alternatives = fallback if isinstance(fallback, (list, tuple)) else ([fallback] if fallback else [])
        maps = [(name, getattr(pdfmetrics.getFont(name).face, 'charToGlyph', {})) for name in alternatives]
        runs, selected, current = [], None, []
        for character in text:
            # C1 controls in a few original scholarly records have no printable
            # glyph. Omit them only in PDF display; snapshots/TXT/MD stay exact.
            if 0x80 <= ord(character) <= 0x9f:
                continue
            name = primary
            if ord(character) not in primary_glyphs:
                name = next((name for name, glyphs in maps if ord(character) in glyphs), primary)
            if selected is not None and selected != name:
                runs.append((selected, ''.join(current)))
                current = []
            selected = name
            current.append(character)
        if current:
            runs.append((selected, ''.join(current)))
        return runs

    class UnicodePreformatted(Preformatted):
        """Preserve raw code spaces and paginate mixed embedded font runs."""
        def _width(self, line):
            return sum(pdfmetrics.stringWidth(text, name, self.style.fontSize)
                       for name, text in font_runs(line, self.style.fontName, code_fallbacks))

        def wrap(self, availWidth, availHeight):
            # Keep the existing 118-character wrap. Wide CJK glyphs may require
            # an additional visual split measured in points to avoid overflow.
            limit = max(1, availWidth - self.style.leftIndent)
            wrapped = []
            for line in self.lines:
                while line and self._width(line) > limit:
                    width, cut = 0.0, 0
                    for name, run in font_runs(line, self.style.fontName, code_fallbacks):
                        for character in run:
                            next_width = pdfmetrics.stringWidth(character, name, self.style.fontSize)
                            if width + next_width > limit:
                                break
                            width += next_width
                            cut += 1
                        else:
                            continue
                        break
                    cut = max(1, cut)
                    wrapped.append(line[:cut])
                    line = line[cut:]
                wrapped.append(line)
            self.lines = wrapped
            return super().wrap(availWidth, availHeight)

        def split(self, availWidth, availHeight):
            if availHeight < self.style.leading:
                return []
            count = int(availHeight / self.style.leading)
            # Preformatted.split() returns the base type, losing glyph fallback
            # on subsequent pages; keep the Unicode subclass for both pieces.
            return [UnicodePreformatted('\n'.join(self.lines[:count]), self.style),
                    UnicodePreformatted('\n'.join(self.lines[count:]), self.style)]

        def draw(self):
            if self.style.textColor:
                self.canv.setFillColor(self.style.textColor)
            y = self.height - self.style.fontSize
            for line in self.lines:
                text = self.canv.beginText(self.style.leftIndent, y)
                for name, run in font_runs(line, self.style.fontName, code_fallbacks):
                    text.setFont(name, self.style.fontSize)
                    text.textOut(run)
                self.canv.drawText(text)
                y -= self.style.leading
    ink, teal = colors.HexColor('#183b3b'), colors.HexColor('#edf3ef')
    styles = getSampleStyleSheet()
    for name in ('BodyText', 'Normal', 'Title', 'Heading1', 'Heading2'):
        styles[name].fontName = bold if name in ('Title', 'Heading1', 'Heading2') else font
        styles[name].textColor = ink
    styles['BodyText'].fontSize = 9
    styles['BodyText'].leading = 14
    styles['Title'].fontSize = 24
    styles['Title'].leading = 31
    styles['Title'].alignment = 0
    styles['Heading2'].fontSize = 12
    styles['Heading2'].leading = 17
    styles['Heading2'].spaceBefore = 18
    styles['Heading2'].spaceAfter = 8
    styles.add(ParagraphStyle('SmallSource', parent=styles['BodyText'], fontSize=8, leading=12, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle('Brand', parent=styles['BodyText'], fontName=bold, fontSize=10, textColor=colors.HexColor('#587369'), spaceAfter=14))
    styles.add(ParagraphStyle('SourceCode', fontName=code_font, fontSize=7, leading=10, textColor=ink))
    def p(value, style='BodyText'):
        text = str(value).translate(str.maketrans({'\u2010': '-', '\u2011': '-', '\u2013': '-', '\u2014': '-'}))
        markup = ''.join('<font name="' + name + '">' + escape(run).replace('\n', '<br/>') + '</font>'
                         if name in prose_fallbacks else escape(run).replace('\n', '<br/>')
                         for name, run in font_runs(text, styles[style].fontName, prose_fallbacks))
        return Paragraph(markup, styles[style])
    if result.get('report_type') == reference_reports.REPORT_TYPE:
        with PDF_LOCK:
            return reference_reports.pdf_report(result, p, styles, font, bold, UnicodePreformatted)
    story = [p('DIGITAL LAB RAT / COMPUTATIONAL NEUROSCIENCE', 'Brand'), p(result['model'], 'Title'),
             p('Simulation report', 'Heading2'), p(NOTICE), Spacer(1, 12)]
    for line in ['Generated: ' + result['generated'], 'Mode: ' + result['mode']]:
        story.append(p(line, 'SmallSource'))
    if result.get('source_note'):
        story.append(p('Source execution note: ' + result['source_note'], 'SmallSource'))
    metadata = result.get('metadata', {})
    if metadata:
        for key, label in [('version', 'Model version'), ('calibration_status', 'Tuning'), ('coefficient_basis', 'Coefficient basis'), ('evidence_scope', 'Evidence scope')]:
            if metadata.get(key):
                story.append(p(label + ': ' + str(metadata[key]), 'SmallSource'))
    story.append(p('Inputs', 'Heading2'))
    names = result.get('input_names', {})
    def table(rows, headers):
        data = [[p(cell) for cell in row] for row in [headers, *rows]]
        widths = [240, 92, 92, 92] if len(headers) == 4 else [397, 119]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), teal),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('LEFTPADDING', (0, 0), (-1, -1), 10),
                              ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                              ('TOPPADDING', (0, 0), (-1, -1), 7),
                              ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
                              ('LINEBELOW', (0, 0), (-1, -1), .35, colors.HexColor('#dbe4dc'))]))
        return t
    story.append(table([(names.get(k, k), f'{v:.6f}') for k, v in result['parameters'].items()], ('Input', 'Value')))
    story.append(p('Model interpretation', 'Heading2'))
    for block in re.split(r'\n\s*\n', result['description']):
        if block.strip():
            story.extend([p(block.strip()), Spacer(1, 5)])
    for section in result['sections']:
        story.append(p(section['name'], 'Heading2'))
        headers, rows = disorder_score_table(section)
        story.append(table(rows, headers))
    chapter = _chapter_for_report(result.get('chapter', {}))
    story.append(p('Chapter and sources', 'Heading2'))
    story.append(p(chapter.get('title', 'No matching chapter available.')))
    if chapter.get('content'):
        story.extend([PageBreak(), p('Full disorder chapter', 'Heading1')])
        for block in re.split(r'\n\s*\n', chapter['content']):
            if not block.strip():
                continue
            heading = re.match(r'^#{1,6}\s+(.+)$', block.strip())
            if heading:
                story.append(p(heading.group(1).replace('**', ''), 'Heading2'))
            else:
                story.extend([p(block.strip()), Spacer(1, 5)])
    references = chapter.get('references', [])
    if references:
        story.extend([p('References reproduced from the selected local chapter.', 'SmallSource'), Spacer(1, 8)])
        for reference in references:
            # Preserve content, using Unicode fonts for scholarly reference text.
            for block in re.split(r'\n\s*\n', reference):
                if block.strip():
                    story.append(p(block.strip(), 'SmallSource'))
    literature = result.get('literature')
    if literature:
        story.append(p('Retrieved literature', 'Heading2'))
        for line in [f"{literature['paper_count']} retrieved source records; separate from the chapter's cited references.",
                'Retrieved: ' + literature.get('generated_at', ''),
                'Search method: ' + literature.get('method', ''),
                'Relevance coverage: ' + str(literature['tier_counts'].get('condition_specific', 0)) + ' condition-specific; ' + str(literature['tier_counts'].get('mechanistic_context', 0)) + ' mechanistic context.',
                'Evidence limits: ' + literature.get('limitations', ''),
                'Source metadata JSON: ' + literature.get('download_url', '')]:
            story.append(p(line, 'SmallSource'))
    source = result.get('source_code')
    if source and source.get('content'):
        story.extend([PageBreak(), p('Python source code', 'Heading1'), Spacer(1, 8)])
        if result.get('software_license_files'):
            story.append(p(reference_reports.SOFTWARE_NOTICE + ' The attached simulation-source.zip contains the original files.', 'SmallSource'))
        # Preformatted preserves indentation and paginates safely. Visual wraps
        # are added only in PDF; TXT and Markdown retain the exact source text.
        story.append(UnicodePreformatted(source['content'].expandtabs(8), styles['SourceCode'],
                                         maxLineLength=118, splitChars=' ,', newLineChars=''))
    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor('#dbe4dc'))
        canvas.line(48, 40, 564, 40)
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor('#587369'))
        canvas.drawString(48, 26, 'Digital Lab Rat | Research simulation')
        canvas.drawRightString(564, 26, f'Page {doc.page}')
    def first_page(canvas, doc):
        if source and result.get('software_license_files'):
            reference_reports.attach_source_archive(canvas, [source, *result['software_license_files']])
        footer(canvas, doc)
    with PDF_LOCK:
        SimpleDocTemplate(buffer, title=result['model'] + ' - Simulation report', author='Digital Lab Rat',
                          pagesize=(612, 792), rightMargin=48, leftMargin=48,
                          topMargin=42, bottomMargin=58).build(story, onFirstPage=first_page, onLaterPages=footer,
                                                              canvasmaker=partial(Canvas, pdfVersion=(1, 7)))
    return buffer.getvalue()


app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 32768
# Cloud Run terminates HTTPS before forwarding to the container. Only the
# protocol header is trusted; the supplied Host remains the origin boundary.
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1)


def request_hostname():
    """Read the supplied Host without trusting forwarded host headers."""
    return urlparse('//' + request.host).hostname or ''


def public_report_origin():
    """Use the public identity for production links, retaining local dev URLs."""
    hostname = request_hostname()
    if hostname in PUBLIC_HOSTS or hostname.endswith('.run.app'):
        return CANONICAL_ORIGIN
    return request.url_root.rstrip('/')


@app.before_request
def canonical_redirect():
    # Enable only after the new domain's managed HTTPS certificate is ready.
    # API reads and writes stay same-origin for tabs opened before migration.
    if (os.environ.get('BRAIN_CANONICAL_REDIRECTS') != '1'
            or request.method not in ('GET', 'HEAD')
            or request_hostname() not in REDIRECT_HOSTS
            or request.path in ('/healthz', '/api/healthz')
            or (request.path.startswith('/api/')
                and not request.path.startswith('/api/download/'))):
        return None
    # Gunicorn supplies RAW_URI. Preserve encoded paths and the untouched query
    # rather than decoding/re-encoding report IDs, searches, or future routes.
    raw_uri = request.environ.get('RAW_URI') or request.environ.get('REQUEST_URI') or ''
    path = raw_uri.partition('?')[0] if raw_uri.startswith('/') else quote(request.path, safe="/:@!$&'()*+,;=-._~%")
    query = request.query_string.decode('latin-1')
    response = Response(status=308)
    response.headers['Location'] = CANONICAL_ORIGIN + path + ('?' + query if query else '')
    return response


def send(data, status=200, mime='application/json; charset=utf-8', filename=None):
    if isinstance(data, dict):
        data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    if isinstance(data, str):
        data = data.encode()
    response = Response(data, status=status, content_type=mime)
    if filename:
        response.headers['Content-Disposition'] = 'attachment; filename="' + filename + '"'
    return response


@app.after_request
def security_headers(response):
    response.headers.setdefault('Cache-Control', 'no-store')
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' " + structured_data_hashes() + "; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'"
    if request.path.startswith('/api/download/'):
        response.headers['X-Robots-Tag'] = 'noindex, nofollow, noarchive'
    return response


@app.get('/healthz')
@app.get('/api/healthz')
def health():
    # Startup/liveness probes must not load models or access report storage.
    return send({'status': 'ok'})


@app.get('/license')
def software_license():
    return send((ROOT.parent / 'LICENSE').read_bytes(), mime='text/plain; charset=utf-8')


@app.get('/api/models')
def models():
    return send({'models': catalog(), 'token': TOKEN, 'notice': NOTICE})


@app.get('/api/reference')
def reference_models():
    return send({**reference_catalog(), 'token': TOKEN})


@app.get('/api/model-studies')
def model_studies():
    model = request.args.get('model', '')
    if model not in CHAPTER_FILES:
        return send({'error': 'Select a disorder model from the library.'}, 404)
    return send({'model_id': model, 'studies': studies_for(model)})


@lru_cache(maxsize=2)
def molecular_catalog_payload(compressed):
    raw = json.dumps(molecular.catalog_options(), ensure_ascii=False, separators=(',', ':')).encode()
    data = gzip.compress(raw, compresslevel=4, mtime=0) if compressed else raw
    return data, hashlib.sha256(data).hexdigest()


@app.get('/api/molecular-catalog')
def molecular_catalog():
    compressed = request.accept_encodings['gzip'] > 0
    data, digest = molecular_catalog_payload(compressed)
    response = send(data)
    if compressed:
        response.headers['Content-Encoding'] = 'gzip'
    response.headers['Vary'] = 'Accept-Encoding'
    response.headers['Cache-Control'] = 'public, no-cache'
    response.set_etag(digest)
    return response.make_conditional(request)


@app.get('/api/molecular-targets')
def molecular_targets():
    try:
        return send(molecular.molecular_targets(request.args.get('model', molecular.DEFAULT_MODEL),
                                               include_options=request.args.get('view') != 'model'))
    except ValueError as exc:
        return send({'error': str(exc)}, 404)


@app.get('/api/molecular-experiment')
@app.post('/api/molecular-report')
def molecular_experiment():
    save = request.method == 'POST'
    try:
        settings = request.get_json(silent=True) if save else request.args.to_dict()
        args = molecular.parse_settings(settings, query=not save)
        if not CAPACITY.acquire(blocking=False):
            return send({'error': 'Two simulations are already running. Try again shortly.'}, 429)
        try:
            result = molecular.experiment(*args)
            if not save:
                return send(result)
            run_id = secrets.token_urlsafe(18)
            result.update(id=run_id, generated=datetime.now(timezone.utc).isoformat(),
                          downloads=report_downloads(run_id), source_bundle=molecular.capture_files(result))
            try:
                save_report(result)
            except Exception as exc:
                app.logger.warning('Molecular report persistence failed (%s).', type(exc).__name__)
                return send({'error': 'The molecular report could not be saved. Try again shortly.'}, 503)
            return send({'id': run_id, 'downloads': result['downloads']})
        finally:
            CAPACITY.release()
    except ValueError as exc:
        return send({'error': str(exc)}, 400)


@app.get('/api/molecular-replay')
def molecular_replay():
    pair = request.args.get('pair', '')
    try:
        data = molecular.replay_archive(pair)
        return send(data, mime='application/zip', filename=pair + '-docking-replay.zip')
    except ValueError as exc:
        return send({'error': str(exc)}, 404)


@lru_cache(maxsize=16)
def default_time_preview(model):
    """Cache the default chart shared by both landing pages without creating a report."""
    return compare_model_timecourse(model, 30, 14)


@app.get('/api/model-time-preview')
def model_time_preview():
    model = request.args.get('model', '')
    if model not in CHAPTER_FILES:
        return send({'error': 'Select a disorder model from the library.'}, 404)
    return send(default_time_preview(model))


@app.get('/api/chapter')
def chapter():
    model_id = request.args.get('model', '')
    if model_id not in {m['id'] for m in catalog()}:
        return send({'error': 'Select a model from the library.'}, 404)
    try:
        data = get_chapter(model_id)
        summary = summary_for_model(model_id)
        if summary:
            data['literature'] = summary
        return send(data)
    except (OSError, ValueError) as exc:
        app.logger.warning('Chapter read failed (%s).', type(exc).__name__)
        return send({'error': 'Chapter could not be read.'}, 500)


@app.get('/api/source')
@app.get('/api/reference/source')
def source_code():
    try:
        if request.path == '/api/reference/source':
            filename = request.args.get('file', '')
            if filename not in REFERENCE_SOURCES:
                return send({'error': 'Select a reference-brain source file.'}, 404)
            return send(_source_snapshot(ROOT / filename, REFERENCE_SOURCES[filename], 'brain-ui/' + filename))
        return send(get_source(request.args.get('model', '')))
    except (OSError, UnicodeError) as exc:
        app.logger.warning('Source read failed (%s).', type(exc).__name__)
        return send({'error': 'Source code could not be read.'}, 503)
    except ValueError as exc:
        return send({'error': str(exc)}, 404)


@app.get('/api/literature')
def literature_search():
    try:
        page = int(request.args.get('page', '1'))
        page_size = int(request.args.get('page_size', '25'))
        data = search_catalog(request.args.get('model', ''), request.args.get('q', ''), page, page_size)
        if data is None:
            return send({'error': 'No retrieved-paper catalog is linked to this model.'}, 404)
        return send(data)
    except (ValueError, TypeError) as exc:
        return send({'error': str(exc)}, 400)
    except OSError as exc:
        app.logger.warning('Literature read failed (%s).', type(exc).__name__)
        return send({'error': 'The retrieved-paper catalog is temporarily unavailable.'}, 503)


@app.get('/api/literature/download')
def literature_download():
    try:
        model_id = request.args.get('model', '')
        data = catalog_for_model(model_id)
        if data is None:
            return send({'error': 'No retrieved-paper catalog is linked to this model.'}, 404)
        slug = re.sub(r'[^a-z0-9]+', '-', data['disorder'].lower()).strip('-')
        return send(data, filename=slug + '-retrieved-source-metadata.json')
    except (OSError, ValueError, TypeError) as exc:
        app.logger.warning('Literature export failed (%s).', type(exc).__name__)
        return send({'error': 'The retrieved-paper catalog is temporarily unavailable.'}, 503)


@app.get('/api/download/<run_id>')
def download(run_id):
    fmt = request.args.get('format', 'txt')
    if fmt not in ('txt', 'md', 'pdf', 'json'):
        return send({'error': 'Unsupported download format.'}, 400)
    try:
        result = load_report(run_id)
    except Exception as exc:
        app.logger.warning('Report retrieval failed (%s).', type(exc).__name__)
        return send({'error': 'Reports are temporarily unavailable. Try again shortly.'}, 503)
    if result is None:
        return send({'error': 'Report not found. Run the simulation again.'}, 404)
    try:
        report_type = result.get('report_type')
        is_reference = report_type == reference_reports.REPORT_TYPE
        is_comparison = report_type == comparison_reports.REPORT_TYPE
        if is_reference and 'source_bundle' not in result:
            result['source_bundle'] = reference_source_bundle(result, legacy=True)
        if fmt == 'pdf':
            data = report_pdf(result)
        elif fmt == 'json':
            if report_type != molecular.REPORT_TYPE and not is_reference and not isinstance(result.get('sections'), list):
                return send({'error': 'This stored report has no simulation results.'}, 400)
            data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        else:
            render = {reference_reports.REPORT_TYPE: reference_reports.text_report,
                      molecular.REPORT_TYPE: molecular_reports.text_report,
                      comparison_reports.REPORT_TYPE: comparison_reports.text_report}.get(report_type, report_text)
            data = render(result, fmt == 'md')
        mime = {'txt': 'text/plain; charset=utf-8', 'md': 'text/markdown; charset=utf-8',
                'pdf': 'application/pdf', 'json': 'application/json; charset=utf-8'}[fmt]
        stem = 'reference-brain'
        if not is_reference:
            slug = re.sub(r'[^a-z0-9]+', '-', result['model'].lower()).strip('-')
            if report_type == molecular.REPORT_TYPE:
                stem = slug + '-molecular-' + result['pair']
            elif is_comparison and 'study_course' in result:
                stem = f"{slug}-published-study"
            elif is_comparison and 'time_course' in result:
                stem = f"{slug}-time-course-{result['time_course']['duration_days']}d"
            else:
                stem = slug + ('-defaults-vs-reference' if is_comparison else '-simulation')
        return send(data, mime=mime, filename=stem + '-' + run_id[:8] + '.' + fmt)
    except Exception as exc:
        app.logger.warning('Report export failed (%s).', type(exc).__name__)
        return send({'error': 'Report export failed. Try again shortly.'}, 500)


@app.get('/')
@app.get('/reference-brain')
@app.get('/static/parameter-help.js')
@app.get('/static/disorder-report.js')
@app.get('/static/model-comparison.js')
@app.get('/static/model-comparison.css')
@app.get('/static/comparison-time.js')
@app.get('/static/comparison-time.css')
@app.get('/static/course-figures.js')
@app.get('/static/home-time.js')
@app.get('/static/molecular.js')
@app.get('/static/molecular.css')
@app.get('/static/home-time.css')
@app.get('/static/comparison-study.js')
@app.get('/static/comparison-study.css')
@app.get('/static/reference-import.js')
@app.get('/static/term-help.js')
@app.get('/static/reference.js')
@app.get('/static/reference.css')
@app.get('/static/reference-circuit.js')
@app.get('/static/reference-circuit.css')
@app.get('/static/gray726.png')
@app.get('/app.js')
@app.get('/static/app.js')
@app.get('/style.css')
@app.get('/static/style.css')
@app.get('/favicon.svg')
@app.get('/static/social-preview.png')
@app.get('/static/structured-data.json')
@app.get('/robots.txt')
@app.get('/sitemap.xml')
def asset():
    assets = {'/': ('index.html', 'text/html; charset=utf-8'),
              '/reference-brain': ('reference.html', 'text/html; charset=utf-8'),
              '/static/parameter-help.js': ('parameter-help.js', 'application/javascript; charset=utf-8'),
              '/static/disorder-report.js': ('disorder-report.js', 'application/javascript; charset=utf-8'),
              '/static/model-comparison.js': ('model-comparison.js', 'application/javascript; charset=utf-8'),
              '/static/model-comparison.css': ('model-comparison.css', 'text/css; charset=utf-8'),
              '/static/comparison-time.js': ('comparison-time.js', 'application/javascript; charset=utf-8'),
              '/static/comparison-time.css': ('comparison-time.css', 'text/css; charset=utf-8'),
              '/static/course-figures.js': ('course-figures.js', 'application/javascript; charset=utf-8'),
              '/static/home-time.js': ('home-time.js', 'application/javascript; charset=utf-8'),
              '/static/molecular.js': ('molecular.js', 'application/javascript; charset=utf-8'),
              '/static/molecular.css': ('molecular.css', 'text/css; charset=utf-8'),
              '/static/home-time.css': ('home-time.css', 'text/css; charset=utf-8'),
              '/static/comparison-study.js': ('comparison-study.js', 'application/javascript; charset=utf-8'),
              '/static/comparison-study.css': ('comparison-study.css', 'text/css; charset=utf-8'),
              '/static/reference-import.js': ('reference-import.js', 'application/javascript; charset=utf-8'),
              '/static/term-help.js': ('term-help.js', 'application/javascript; charset=utf-8'),
              '/static/reference.js': ('reference.js', 'application/javascript; charset=utf-8'),
              '/static/reference.css': ('reference.css', 'text/css; charset=utf-8'),
              '/static/reference-circuit.js': ('reference-circuit.js', 'application/javascript; charset=utf-8'),
              '/static/reference-circuit.css': ('reference-circuit.css', 'text/css; charset=utf-8'),
              '/static/gray726.png': ('gray726.png', 'image/png'),
              '/app.js': ('app.js', 'application/javascript; charset=utf-8'),
              '/static/app.js': ('app.js', 'application/javascript; charset=utf-8'),
              '/style.css': ('style.css', 'text/css; charset=utf-8'),
              '/static/style.css': ('style.css', 'text/css; charset=utf-8'),
              '/favicon.svg': ('favicon.svg', 'image/svg+xml'),
              '/static/social-preview.png': ('social-preview.png', 'image/png'),
              '/static/structured-data.json': ('structured-data.json', 'application/ld+json; charset=utf-8'),
              '/robots.txt': ('robots.txt', 'text/plain; charset=utf-8'),
              '/sitemap.xml': ('sitemap.xml', 'application/xml; charset=utf-8')}
    name, mime = assets[request.path]
    path = ROOT / 'static' / name
    if path.exists():
        return send(path.read_bytes(), mime=mime)
    return send({'error': 'Not found.'}, 404)


@app.before_request
def validate_run_request():
    if request.method != 'POST' or request.endpoint not in ('run', 'reference_run', 'model_comparison', 'molecular_experiment'):
        return None
    if request.headers.get('X-Run-Token') != TOKEN:
        return send({'error': 'Reload the page before running.'}, 403)
    origin = request.headers.get('Origin')
    if origin:
        parsed_origin = urlparse(origin)
        if (parsed_origin.scheme != request.scheme or parsed_origin.netloc != request.host
                or parsed_origin.path or parsed_origin.query or parsed_origin.fragment):
            return send({'error': 'Run simulations from this application.'}, 403)
    if request.mimetype != 'application/json':
        return send({'error': 'Use application/json for simulation requests.'}, 415)
    return None


@app.post('/api/model-comparison')
def model_comparison():
    try:
        payload = json.loads(request.get_data(cache=False))
        if not isinstance(payload, dict) or not isinstance(payload.get('model'), str):
            raise ValueError('Select a model to compare its default and neurotypical reference profiles.')
        time_course = 'duration_days' in payload
        study = None
        if 'study_id' in payload:
            if set(payload) != {'model', 'study_id'} or not isinstance(payload['study_id'], str):
                raise ValueError('Choose a study and its matching model to use the published visit times.')
            study = selected_study(payload['model'], payload['study_id'])
        allowed = {'model', 'duration_days', 'ramp_days', 'parameters'} if time_course else {'model', 'study_id'}
        if payload.keys() - allowed or (time_course and 'ramp_days' not in payload):
            raise ValueError('A time course requires a model, a duration and a transition length in days.')
        if 'parameters' in payload and not isinstance(payload['parameters'], dict):
            raise ValueError('Provide the selected model’s complete editor inputs.')
        if not CAPACITY.acquire(blocking=False):
            return send({'error': 'Two simulations are already running. Try again shortly.'}, 429)
        try:
            if time_course:
                result = compare_model_timecourse(payload['model'], payload['duration_days'],
                                                  payload['ramp_days'], payload.get('parameters'))
            else:
                result = compare_model_defaults(payload['model'])
                if study is not None:
                    result['study_course'] = study
                    projection = study_projection(result['sections'], study)
                    if projection is not None:
                        result['study_projection'] = projection
            run_id = secrets.token_urlsafe(18)
            result.update(id=run_id, generated=datetime.now(timezone.utc).isoformat(), notice=NOTICE,
                          downloads=report_downloads(run_id))
            sources = reference_source_bundle({'implementation_sources': REFERENCE_IMPLEMENTATION,
                                              'models': [{'id': result['model_id'], 'name': result['model'],
                                                          'source': result['source'],
                                                          'source_sha256': result['source_sha256']}]})
            try:
                save_report({**result, 'source_bundle': sources})
            except Exception as exc:
                app.logger.warning('Model comparison persistence failed (%s).', type(exc).__name__)
                return send({'error': 'The comparison could not be saved. Try again shortly.'}, 503)
            return send(result)
        finally:
            CAPACITY.release()
    except (ValueError, RecursionError) as exc:
        return send({'error': str(exc)}, 400)


def report_downloads(run_id):
    return {fmt: f'/api/download/{run_id}?format={fmt}' for fmt in ('pdf', 'txt', 'md', 'json')}


@app.post('/api/reference/run')
def reference_run():
    # A full profile can include hundreds of source keys and decimals.
    request.max_content_length = 128 * 1024
    try:
        payload = json.loads(request.get_data(cache=False))
        if (not isinstance(payload, dict) or 'parameters' not in payload
                or payload.keys() - {'model', 'parameters', 'save_report'}
                or not isinstance(payload.get('save_report', False), bool)):
            raise ValueError('Provide scenario parameters and an optional source model.')
        if not CAPACITY.acquire(blocking=False):
            return send({'error': 'Two simulations are already running. Try again shortly.'}, 429)
        try:
            capture = payload.get('save_report', False)
            result = run_reference(payload['parameters'], payload.get('model'), capture_report=capture)
            if capture:
                context = result.pop('_report_context')
                saved = reference_reports.snapshot(result, context, REFERENCE_IMPLEMENTATION, NOTICE)
                saved['source_bundle'] = reference_source_bundle(saved)
                downloads = report_downloads(saved['id'])
                saved['downloads'] = downloads
                try:
                    save_report(saved)
                except Exception as exc:
                    app.logger.warning('Reference report persistence failed (%s).', type(exc).__name__)
                    return send({'error': 'The reference report could not be saved. Run the simulation again shortly.'}, 503)
                result.update(id=saved['id'], generated=saved['generated'], downloads=downloads)
            return send(result)
        finally:
            CAPACITY.release()
    except (ValueError, RecursionError) as exc:
        return send({'error': str(exc)}, 400)


@app.post('/api/run')
def run():
    try:
        length = request.content_length or 0
        if not 0 < length <= 32768:
            raise ValueError('Invalid request size.')
        payload = json.loads(request.get_data(cache=False))
        if (not isinstance(payload, dict) or not isinstance(payload.get('model'), str)
                or not isinstance(payload.get('parameters'), dict)):
            raise ValueError('Select a model and provide its numeric inputs.')
        if not CAPACITY.acquire(blocking=False):
            return send({'error': 'Two simulations are already running. Try again shortly.'}, 429)
        try:
            process = subprocess.run([sys.executable, str(ROOT / 'engine.py')], input=json.dumps(payload),
                                     text=True, capture_output=True, timeout=45, cwd=ROOT)
        finally:
            CAPACITY.release()
        try:
            result = json.loads(process.stdout)
        except json.JSONDecodeError:
            raise ValueError('The source model could not produce a report.')
        if process.returncode:
            raise ValueError(result.get('error', 'Model execution failed.'))
        chapter = get_chapter(payload['model'])
        result['chapter'] = {key: chapter.get(key) for key in ('title', 'source_file', 'references', 'matched', 'content')}
        result['source_code'] = get_source(payload['model'])
        result['software_license_files'] = software_license_files()
        if result['source_code']['source_sha256'] != result['source_sha256']:
            raise ValueError('The model source changed during execution. Run it again.')
        summary = summary_for_model(payload['model'])
        if summary:
            result['literature'] = {**summary, 'catalog_url': public_report_origin() + summary['catalog_url'],
                'download_url': public_report_origin() + summary['download_url']}
        entry = next(m for m in catalog() if m['id'] == payload['model'])
        result['input_names'] = {p['key']: p['name'] for p in entry['parameters']}
        result.update(report_type='disorder-simulation-v1', generated=datetime.now(timezone.utc).isoformat(),
                      notice=NOTICE, id=secrets.token_urlsafe(18))
        try:
            save_report(result)
        except Exception as exc:
            app.logger.warning('Report persistence failed (%s).', type(exc).__name__)
            return send({'error': 'The report could not be saved. Try the simulation again shortly.'}, 503)
        return send(result)
    except subprocess.TimeoutExpired:
        return send({'error': 'Simulation exceeded the 45-second limit.'}, 504)
    except (ValueError, TypeError, KeyError, StopIteration) as exc:
        return send({'error': str(exc) or 'Model not found.'}, 400)
    except OSError as exc:
        app.logger.warning('Model source read failed (%s).', type(exc).__name__)
        return send({'error': 'Model source could not be read.'}, 500)


@app.errorhandler(404)
def not_found(_error):
    return send({'error': 'Not found.'}, 404)


@app.errorhandler(405)
def method_not_allowed(_error):
    return send({'error': 'Method not allowed.'}, 405)


@app.errorhandler(413)
def request_too_large(_error):
    return send({'error': 'Invalid request size.'}, 400)


@app.errorhandler(Exception)
def unexpected_error(error):
    app.logger.warning('Unexpected request failure (%s).', type(error).__name__)
    return send({'error': 'The application could not complete this request.'}, 500)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Computational disorder workbench.')
    parser.add_argument('--host', default=os.environ.get('HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', '8765')))
    args = parser.parse_args()
    print(f'Digital Lab Rat: http://{args.host}:{args.port}', flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
