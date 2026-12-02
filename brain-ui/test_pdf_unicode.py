# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Embedded scholarly Unicode and paginated code survive PDF rendering."""
import hashlib
import copy
import io
import unittest
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
import server


def unicode_fixture():
    code = '# Greek α β γ; Cyrillic З; Chinese 中文; Japanese 日本語; Korean 한국어\n'
    code += 'class UnicodeSnapshotModel:\n    def simulate(self):\n'
    code += '        label = "朱秀琴 日本語 한국어 α"\n'
    code += '        # ' + '中文日本語한국어' * 40 + '\n'
    code += ''.join(f'        value_{index:03d} = "中文 日本語 한국어 α β γ"\n' for index in range(180))
    code += '        return "最後の行 한국어 中文"\n'
    return {'model':'Unicode rendering proof','generated':'2026-10-12T00:00:00+00:00',
        'source':'Comp-Neuro-code/UnicodeSnapshotModel.py','source_sha256':hashlib.sha256(code.encode()).hexdigest(),
        'mode':'Numerical simulation; atlas features are not loaded.',
        'parameters':{'alpha':0.123456},'input_names':{'alpha':'Parameter α'},
        'description':'English, Greek α β γ and Cyrillic З remain readable alongside scholarly names.',
        'sections':[{'name':'Results','rows':[{'name':'Measure α','value':0.123456}]}],
        'chapter':{'title':'Unicode chapter','matched':True,'source_file':'chapters/unicode.md',
            'content':'# Unicode chapter\n\nChinese authors 蒲以辉 and 朱秀琴; Japanese 日本語 かな カナ; Korean 한국어.\n\nGreek α β γ and Cyrillic З. Thai จิราภรณ์ วัฒนญาณ.\n',
            'references':['蒲以辉. 日本語 한국어. Scholarly reference α β γ.']},
        'source_code':{'source':'Comp-Neuro-code/UnicodeSnapshotModel.py',
            'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'content':code}}


class PdfUnicodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = unicode_fixture()
        cls.pdf = server.report_pdf(cls.result)
        cls.reader = PdfReader(io.BytesIO(cls.pdf))

    def test_fallback_has_actual_cjk_glyphs_and_is_embedded(self):
        for name in ('WorkbenchCJK','WorkbenchCJKMono'):
            glyphs = pdfmetrics.getFont(name).face.charToGlyph
            self.assertTrue(all(glyphs.get(ord(character),0) for character in '蒲以辉朱秀琴中文日本語かなカナ한국어'))
        fonts = [font.get_object() for page in self.reader.pages for font in page['/Resources']['/Font'].values()]
        cjk = [font for font in fonts if 'WenQuanYi' in str(font.get('/BaseFont',''))]
        self.assertTrue(cjk)
        self.assertTrue(all('/FontFile2' in font['/FontDescriptor'].get_object() for font in cjk))

    def test_unicode_code_continues_across_pages_and_last_line_survives(self):
        text = '\n'.join(page.extract_text() for page in self.reader.pages)
        self.assertGreater(len(self.reader.pages),3)
        for value in ['蒲以辉','朱秀琴','日本語','한국어','α β γ','Cyrillic З','最後の行','value_179','0.123456']:
            self.assertIn(value,text)
        self.assertIn('        label =',text)
        self.assertIn('Digital Lab Rat', text)
        self.assertNotIn('NeuroWorkbench', text)
        self.assertEqual(self.reader.metadata.author, 'Digital Lab Rat')
        self.assertIn('WorkbenchMono',pdfmetrics.getRegisteredFontNames())

    def test_original_snapshot_text_stays_exact_in_text_and_markdown(self):
        result = copy.deepcopy(self.result)
        result['source_code']['content'] += '# Original nonprinting control: \x98\n'
        raw = result['source_code']['content']
        self.assertIn(raw,server.report_text(result))
        self.assertIn(raw.rstrip('\n'),server.report_text(result,True))


if __name__=='__main__':
    unittest.main(verbosity=2)
