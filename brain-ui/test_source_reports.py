# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Verbatim source delivery and immutable full chapter/source report snapshots."""
import hashlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from pypdf import PdfReader
import engine
import server

class SourceReportTests(unittest.TestCase):
    def setUp(self): self.client=server.app.test_client()

    def test_both_workspaces_link_to_license_and_corresponding_source(self):
        license_response = self.client.get('/license')
        self.assertEqual(license_response.status_code, 200)
        self.assertEqual(license_response.mimetype, 'text/plain')
        self.assertEqual(license_response.data, (server.ROOT.parent / 'LICENSE').read_bytes())
        for path in ('/', '/reference-brain'):
            html = self.client.get(path).get_data(as_text=True)
            for fragment in (html.split('id="source-panel"', 1)[1].split('</section>', 1)[0],
                             html.split('<footer', 1)[1].split('</footer>', 1)[0]):
                self.assertLess(fragment.index('mailto:dan@danbroz.com'), fragment.index('href="/license"'))
                self.assertIn('GPL-3.0-only', fragment)
            self.assertIn('href="https://github.com/danbroz/digital-lab-rat"', html.split('<footer', 1)[1])

    def test_each_allowlisted_source_is_delivered_verbatim_without_import(self):
        for entry in engine.catalog():
            with self.subTest(model=entry['id']):
                response=self.client.get('/api/source',query_string={'model':entry['id']})
                self.assertEqual(response.status_code,200)
                raw=(engine.MODEL_DIR/entry['id']).read_bytes()
                self.assertEqual(response.json['content'].encode('utf-8'),raw)
                self.assertEqual(response.json['source_sha256'],hashlib.sha256(raw).hexdigest())
        for invalid in ('','../../etc/passwd','/etc/passwd','server.py','not_a_model.py'):
            self.assertEqual(self.client.get('/api/source',query_string={'model':invalid}).status_code,404)

    def test_reference_source_matches_exact_module_bytes_and_digest(self):
        for filename in ('reference_circuit.py', 'reference.py', 'engine.py'):
            with self.subTest(filename=filename):
                response = self.client.get('/api/reference/source', query_string={'file': filename})
                self.assertEqual(response.status_code, 200)
                raw = (server.ROOT / filename).read_bytes()
                self.assertEqual(response.json['content'].encode('utf-8'), raw)
                self.assertEqual(response.json['source_sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(response.json['source'], 'brain-ui/' + filename)
                self.assertTrue(response.json['title'])
                self.assertEqual(self.client.get('/api/source', query_string={'model': filename}).status_code, 404)

    def test_reference_source_requires_an_available_listed_module(self):
        path = '/api/reference/source'
        for query in ({}, {'file': ''}, {'file': 'server.py'}, {'file': 'Bipolar-I-Disorder.py'},
                      {'file': '../brain-ui/engine.py'}, {'model': 'reference.py'}):
            with self.subTest(query=query):
                self.assertEqual(self.client.get(path, query_string=query).status_code, 404)
        with tempfile.TemporaryDirectory() as folder, patch.object(server, 'ROOT', Path(folder)):
            missing = self.client.get(path, query_string={'file': 'reference.py'})
            self.assertEqual(missing.status_code, 503)
            self.assertNotIn('content', missing.json)

    def test_new_exports_use_saved_chapter_and_code_after_sources_change(self):
        entry=next(m for m in engine.catalog() if m['id']=='Bipolar-I-Disorder.py')
        parameters={p['key']:p['default'] for p in entry['parameters']}
        numeric=engine.run(entry['id'],parameters)
        code='class SnapshotModel:\n    """Verbatim source survives cold starts. ``` inside source."""\n    marker = "'+'x'*280+'"\n    def simulate(self):\n        return 0.123456\n'
        source={'model_id':entry['id'],'title':entry['name'],'source':numeric['source'],'source_sha256':numeric['source_sha256'],'content':code}
        chapter={'title':'Saved chapter title','source_file':'chapters/saved.md','matched':True,'references':['Saved reference.'],'content':'# Saved chapter title\n\nUnique full chapter paragraph survives replacement.\n\n## Biology\n\nSecond chapter paragraph.\n'}
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,{'BRAIN_REPORT_BUCKET':'','BRAIN_REPORT_DIR':directory}),patch.object(server,'get_chapter',return_value=chapter),patch.object(server,'get_source',return_value=source),patch.object(server.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=json.dumps(numeric))):
            run=self.client.post('/api/run',json={'model':entry['id'],'parameters':parameters},headers={'X-Run-Token':server.TOKEN})
            self.assertEqual(run.status_code,200)
            stored=server.load_report(run.json['id'])
            self.assertEqual(stored['chapter']['content'],chapter['content']);self.assertEqual(stored['source_code'],source)
            with patch.object(server,'get_chapter',side_effect=AssertionError('Export loaded changed chapter')),patch.object(server,'get_source',side_effect=AssertionError('Export loaded changed source')):
                for fmt in ('txt','md','pdf'):
                    response=self.client.get('/api/download/'+run.json['id'],query_string={'format':fmt})
                    self.assertEqual(response.status_code,200,fmt)
                    if fmt=='pdf':
                        reader = PdfReader(io.BytesIO(response.data))
                        text='\n'.join(p.extract_text() for p in reader.pages)
                        with ZipFile(io.BytesIO(reader.attachments['simulation-source.zip'][0])) as archive:
                            self.assertEqual(archive.read(source['source']), code.encode())
                            for name in ('LICENSING.md', 'LICENSE'):
                                self.assertEqual(archive.read(name), (server.ROOT.parent / name).read_bytes())
                        self.assertIn('return 0.123456',text)
                    else:
                        text=response.text
                        self.assertIn(chapter['content'],text);self.assertIn(code.rstrip('\n'),text)
                    self.assertIn('Unique full chapter paragraph survives replacement.',text)
                    self.assertIn('Digital Lab Rat',text);self.assertNotIn('NeuroWorkbench',text)
                    self.assertIn('Python source code',text)
                    self.assertLess(text.index('dan@danbroz.com'), text.index('GPL-3.0-only'))
                    self.assertNotIn(source['source_sha256'],text)
                    for label in ('Source file:', 'Source SHA256:', 'Chapter file:', 'Model file:'):
                        self.assertNotIn(label,text)
                    self.assertEqual(stored['source_sha256'], numeric['source_sha256'])
                    self.assertEqual(stored['chapter']['source_file'], chapter['source_file'])
    def test_source_change_during_simulation_cannot_save_false_provenance(self):
        entry=next(m for m in engine.catalog() if m['id']=='Bipolar-I-Disorder.py')
        parameters={p['key']:p['default'] for p in entry['parameters']};numeric=engine.run(entry['id'],parameters)
        changed={**server.get_source(entry['id']),'source_sha256':'f'*64}
        with patch.object(server,'get_source',return_value=changed),patch.object(server.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=json.dumps(numeric))),patch.object(server,'save_report') as save:
            response=self.client.post('/api/run',json={'model':entry['id'],'parameters':parameters},headers={'X-Run-Token':server.TOKEN})
            self.assertEqual(response.status_code,400);save.assert_not_called()
    def test_legacy_chapter_labels_are_cleaned_without_changing_saved_prose_or_code(self):
        code='# Chapter 77: Source comment stays verbatim\nclass SavedModel:\n    pass\n'
        digest=hashlib.sha256(code.encode()).hexdigest()
        result={'model':'Legacy disorder','generated':'2026-10-12T00:00:00+00:00',
            'source':'Comp-Neuro-code/SavedModel.py','source_sha256':digest,'mode':'Numerical simulation',
            'parameters':{},'description':'Saved interpretation.','sections':[],
            'chapter':{'title':'Chapter 6: Legacy disorder','source_file':'chapters/006_legacy.md',
                'content':'# Chapter 6: Legacy disorder\n\n## Chapter X: Biological basis\n\nScientific prose discussing Chapter 6 stays unchanged.\n',
                'references':['An author. Book Chapter 6: a cited title stays unchanged.']},
            'source_code':{'source':'Comp-Neuro-code/SavedModel.py','source_sha256':digest,'content':code}}
        stored=copy.deepcopy(result)
        with patch.object(server,'load_report',return_value=result):
            for fmt in ('txt','md','pdf'):
                response=self.client.get('/api/download/'+'a'*24,query_string={'format':fmt})
                self.assertEqual(response.status_code,200)
                if fmt=='pdf':text='\n'.join(page.extract_text() for page in PdfReader(io.BytesIO(response.data)).pages)
                else:
                    text=response.text
                    self.assertIn('# Legacy disorder\n',text)
                    self.assertIn('## Biological basis\n',text)
                    self.assertIn(code.rstrip('\n'),text)
                self.assertNotIn('Chapter 6: Legacy disorder',text)
                self.assertNotIn('Chapter X: Biological basis',text)
                self.assertIn('Scientific prose discussing Chapter 6 stays unchanged.',text)
                self.assertIn(result['chapter']['references'][0],text)
                self.assertIn('Chapter 77: Source comment stays verbatim',text)
        self.assertEqual(result,stored)

if __name__=='__main__':unittest.main(verbosity=2)
