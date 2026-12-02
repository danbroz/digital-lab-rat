# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Allow only the site's static JSON-LD block through the script policy."""
import base64
from functools import lru_cache
import hashlib
from html.parser import HTMLParser
from pathlib import Path


class _StructuredDataParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.active = False
        self.current = []
        self.blocks = []

    def handle_starttag(self, tag, attrs):
        if tag == 'script' and dict(attrs).get('type') == 'application/ld+json':
            self.active = True
            self.current = []

    def handle_data(self, data):
        if self.active:
            self.current.append(data)

    def handle_endtag(self, tag):
        if tag == 'script' and self.active:
            self.blocks.append(''.join(self.current))
            self.active = False


@lru_cache(maxsize=1)
def structured_data_hashes():
    parser = _StructuredDataParser()
    parser.feed(Path(__file__).with_name('static').joinpath('index.html').read_text(encoding='utf-8'))
    return ' '.join("'sha256-" + base64.b64encode(hashlib.sha256(block.encode('utf-8')).digest()).decode('ascii') + "'" for block in parser.blocks)
