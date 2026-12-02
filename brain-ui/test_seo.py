# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Published metadata, visible entity claims and crawler-accessible assets."""
import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import struct
import unittest
import xml.etree.ElementTree as ET
import seo
import server

STATIC = Path(__file__).with_name('static')
BASE = 'https://digitallabrat.com/'

class HeadParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.in_head = False; self.meta = {}; self.links = []; self.title = ''; self.in_title = False
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'head': self.in_head = True
        if tag == 'title': self.in_title = True
        if tag == 'meta' and self.in_head:
            key = attrs.get('name', attrs.get('property'))
            if key:
                if key in self.meta: raise AssertionError('Duplicate metadata: '+key)
                self.meta[key] = attrs['content']
        if tag == 'link' and self.in_head: self.links.append(attrs)
    def handle_endtag(self, tag):
        if tag == 'head': self.in_head = False
        if tag == 'title': self.in_title = False
    def handle_data(self, value):
        if self.in_title: self.title += value

class SEOTests(unittest.TestCase):
    def setUp(self):
        self.html = (STATIC/'index.html').read_text(encoding='utf-8')
        self.head = HeadParser(); self.head.feed(self.html)
        self.client = server.app.test_client()
        self.schema = json.loads((STATIC/'structured-data.json').read_text(encoding='utf-8'))
    def test_unique_complete_metadata_uses_canonical_assets_and_handles(self):
        names = ['description','keywords','author','robots','format-detection','og:title','og:description','og:type','og:site_name','og:url','og:image','og:image:alt','twitter:card','twitter:title','twitter:description','twitter:image','twitter:image:alt','twitter:site','twitter:creator']
        for name in names: self.assertTrue(self.head.meta[name], name)
        self.assertEqual(self.head.title, self.head.meta['og:title'])
        self.assertEqual(self.head.title, self.head.meta['twitter:title'])
        self.assertLessEqual(len(self.head.meta['description']), 160)
        self.assertEqual(self.head.meta['description'], self.head.meta['og:description'])
        self.assertEqual(self.head.meta['twitter:site'], '@dan_broz')
        self.assertEqual(self.head.meta['twitter:creator'], '@dan_broz')
        self.assertEqual([link['href'] for link in self.head.links if link['rel']=='canonical'], [BASE])
        self.assertEqual(self.head.meta['og:url'], BASE)
        self.assertEqual(self.head.meta['og:image'], BASE+'static/social-preview.png')
        self.assertEqual({link['hreflang'] for link in self.head.links if 'hreflang' in link}, {'en','x-default'})
    def test_new_brand_is_consistent_across_public_metadata_and_logos(self):
        self.assertEqual(self.head.title, 'Digital Lab Rat | Computational Mental Health Models')
        self.assertEqual(self.head.meta['og:site_name'], 'Digital Lab Rat')
        graph = {row['@type']: row for row in self.schema['@graph']}
        for kind in ('WebSite', 'WebApplication'):
            self.assertEqual(graph[kind]['name'], 'Digital Lab Rat')
        for row in self.schema['@graph']:
            self.assertTrue(row['@id'].startswith(BASE))
            self.assertEqual(row['url'], BASE)
        for name in ('index.html', 'structured-data.json', 'robots.txt', 'sitemap.xml', 'favicon.svg'):
            content = (STATIC / name).read_text(encoding='utf-8')
            self.assertNotIn('NeuroWorkbench', content)
            self.assertNotIn('neuroworkbench.com', content)
        favicon = ET.fromstring((STATIC / 'favicon.svg').read_bytes())
        self.assertEqual(favicon.find('{http://www.w3.org/2000/svg}title').text, 'Digital Lab Rat')
        self.assertIn('aria-label="Digital Lab Rat home"', self.html)
    def test_jsonld_matches_visible_questions_profiles_and_exact_csp_hash(self):
        parser=seo._StructuredDataParser(); parser.feed(self.html)
        self.assertEqual(len(parser.blocks),1); self.assertEqual(json.loads(parser.blocks[0]), self.schema)
        graph={row['@type']:row for row in self.schema['@graph']}
        self.assertEqual(set(graph), {'WebSite','WebApplication','Person','FAQPage'})
        self.assertEqual(graph['Person']['name'],'Daniel Broz'); self.assertEqual(len(graph['Person']['sameAs']),5)
        self.assertIn('https://www.amazon.com/stores/Daniel-Broz/author/B0GWV24XLF/allbooks', graph['Person']['sameAs'])
        for profile in graph['Person']['sameAs']: self.assertIn('href="'+profile+'"', self.html)
        for question in graph['FAQPage']['mainEntity']:
            self.assertIn('<summary>'+question['name']+'</summary>', self.html)
            self.assertIn('<p>'+question['acceptedAnswer']['text']+'</p>', self.html)
        digest="'sha256-"+base64.b64encode(hashlib.sha256(parser.blocks[0].encode()).digest()).decode()+"'"
        policy=self.client.get('/').headers['Content-Security-Policy']
        self.assertIn(digest,policy); self.assertNotIn("'unsafe-inline'",policy)
        self.assertNotIn('aggregateRating',json.dumps(self.schema))
    def test_social_image_and_crawler_files_are_public_and_valid(self):
        preview=self.client.get('/static/social-preview.png')
        self.assertEqual(preview.status_code,200); self.assertEqual(preview.mimetype,'image/png')
        self.assertEqual(preview.data[:8],b'\x89PNG\r\n\x1a\n'); self.assertEqual(struct.unpack('>II',preview.data[16:24]),(1200,630))
        robots=self.client.get('/robots.txt'); self.assertEqual(robots.status_code,200)
        self.assertIn('Sitemap: '+BASE+'sitemap.xml',robots.text); self.assertIn('Disallow: /api/download/',robots.text)
        self.assertNotIn('Disallow: /api/\n',robots.text)
        sitemap=self.client.get('/sitemap.xml'); self.assertEqual(sitemap.status_code,200)
        document=ET.fromstring(sitemap.data)
        reference_url = BASE + 'reference-brain'
        locations = document.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}loc')
        self.assertEqual([node.text for node in locations], [BASE, reference_url])
        reference_head = HeadParser()
        reference_head.feed(self.client.get('/reference-brain').text)
        self.assertEqual([link['href'] for link in reference_head.links if link['rel'] == 'canonical'], [reference_url])
        schema=self.client.get('/static/structured-data.json'); self.assertEqual(schema.status_code,200)
        self.assertEqual(schema.mimetype,'application/ld+json'); self.assertEqual(json.loads(schema.data),self.schema)
    def test_report_urls_have_noindex_even_if_report_is_missing(self):
        response=self.client.get('/api/download/'+'a'*24); self.assertEqual(response.status_code,404)
        self.assertEqual(response.headers['X-Robots-Tag'],'noindex, nofollow, noarchive')

if __name__=='__main__': unittest.main(verbosity=2)
