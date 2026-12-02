# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Behavior and offline contracts for the three chapter-based skill remakes."""
import contextlib
from codecs import BOM_UTF8
import importlib.util
import io
import itertools
from pathlib import Path
import runpy
import socket
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import engine
from validate_skill_models import historical_source, LICENSE_NOTICE

TARGETS = ('Acute-Stress-Disorder.py', 'adjustment-disorder.py', 'HoardingDisorderModel.py')
SECTIONS = {'inputs', 'latents', 'regional_state', 'symptoms', 'phenotypes'}
BUILD_KEYS = {'nodes', 'edges', 'regions', 'receptors', 'genes', 'connectivity_profiles', 'circuit_connectivity'}


def no_network(*args, **kwargs):
    raise AssertionError('Offline scaffold attempted networking.')


def module_for(filename):
    path = engine.MODEL_DIR / filename
    spec = importlib.util.spec_from_file_location('skill_model_' + path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HistoricalSourceTests(unittest.TestCase):
    def test_exact_license_notice_preserves_source_bytes(self):
        for bom, eol, preamble in [
            (b"", b"\n", []),
            (b"", b"\n", [b"#!/usr/bin/env python3"]),
            (b"", b"\n", [b"# coding: utf-8"]),
            (b"", b"\n", [b"# ordinary comment", b"# coding: utf-8"]),
            (BOM_UTF8, b"\r\n", [b"#!/usr/bin/env python3", b"# coding: utf-8"]),
        ]:
            with self.subTest(bom=bom, eol=eol, preamble=preamble):
                prefix = bom + b"".join(line + eol for line in preamble)
                notice = eol.join(LICENSE_NOTICE) + eol
                body = b"value = 1  " + eol + b"# no final newline"
                self.assertEqual(historical_source(prefix + notice + body), prefix + body)
                self.assertIsNone(historical_source(prefix + body))

    def test_altered_source_or_notice_cannot_match_the_historical_bytes(self):
        notice = b"\n".join(LICENSE_NOTICE) + b"\n"
        original = b"#!/usr/bin/env python3\n# coding: utf-8\nvalue = 1\n"
        prefix, body = original.rsplit(b"value", 1)
        licensed = prefix + notice + b"value" + body
        for altered in (
            licensed.replace(b"value = 1", b"value = 2"),
            licensed.replace(b"GPL-3.0-only", b"GPL-3.0-or-later"),
            licensed.replace(b"# Contact", b"#  Contact"),
            licensed.replace(notice, notice.replace(b"\n", b"\r\n")),
            licensed.replace(notice, notice + notice),
            notice + original,
            original.replace(b"# coding", notice + b"# coding"),
            original + notice,
        ):
            with self.subTest(altered=altered):
                self.assertNotEqual(historical_source(altered), original)


class SkillModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = {entry['id']: entry for entry in engine.catalog()}
        cls.modules = {name: module_for(name) for name in TARGETS}

    def parameters(self, filename):
        return {parameter['key']: parameter['default'] for parameter in self.catalog[filename]['parameters']}

    def model(self, filename):
        return getattr(self.modules[filename], self.catalog[filename]['class_name'])(enable_atlas=False)

    def test_five_series_and_complete_offline_graph_without_network(self):
        for filename in TARGETS:
            with self.subTest(model=filename), patch.object(socket, 'socket', no_network), patch.object(socket, 'create_connection', no_network):
                model = self.model(filename)
                bundle = model.build()
                self.assertTrue(BUILD_KEYS <= set(bundle))
                self.assertTrue(bundle['nodes'].shape[0])
                self.assertTrue(bundle['edges'].shape[0])
                nodes = set(bundle['nodes']['key'])
                self.assertTrue(set(bundle['edges']['source']) <= nodes)
                self.assertTrue(set(bundle['edges']['target']) <= nodes)
                self.assertTrue(bundle['circuit_connectivity'].empty)
                for kind in ('receptors', 'genes', 'connectivity_profiles'):
                    self.assertTrue(all(frame.empty for frame in bundle[kind].values()))
                outputs = model.simulate(**self.parameters(filename))
                self.assertEqual(set(outputs), SECTIONS)
                for name, series in outputs.items():
                    self.assertIsInstance(series, pd.Series)
                    self.assertEqual(series.name, name)
                    self.assertFalse(series.empty)
                    self.assertTrue((series == series.round(4)).all(), name)
                metadata = self.catalog[filename]['metadata']
                self.assertIn('not empirically fitted', metadata['calibration_status'])
                self.assertTrue(metadata['reference_models'])
                self.assertTrue(metadata['coefficient_basis'])

    def test_boundaries_and_every_control_preserves_burden_direction(self):
        for filename in TARGETS:
            with self.subTest(model=filename):
                model = self.model(filename)
                defaults = self.parameters(filename)
                for corner in itertools.product((0, 1), repeat=len(defaults)):
                    result = model.simulate(**dict(zip(defaults, corner)))
                    for section, series in result.items():
                        self.assertTrue(series.between(0, 1).all(), section)
                        self.assertFalse(series.isna().any(), section)
                for key in defaults:
                    protected = 'support' in key or key == 'coping_resources'
                    previous = None
                    for step in range(11):
                        result = model.simulate(**{**defaults, key: step / 10})
                        current = pd.concat([result[name] for name in ('regional_state', 'symptoms', 'phenotypes')], keys=('regional_state', 'symptoms', 'phenotypes'))
                        if previous is not None:
                            delta = current - previous
                            self.assertTrue((delta <= 1e-9).all() if protected else (delta >= -1e-9).all(), key)
                        previous = current
                    low = model.simulate(**{**defaults, key: 0})['phenotypes']
                    high = model.simulate(**{**defaults, key: 1})['phenotypes']
                    self.assertGreater(float((high - low).abs().max()), 0, key)

    def test_standalone_examples_are_offline_and_show_phenotypes(self):
        for filename in TARGETS:
            with self.subTest(model=filename), patch.object(sys, 'argv', [filename]), patch.object(socket, 'socket', no_network), patch.object(socket, 'create_connection', no_network), contextlib.redirect_stdout(io.StringIO()) as output:
                runpy.run_path(str(engine.MODEL_DIR / filename), run_name='__main__')
                text = output.getvalue().lower()
                self.assertIn('phenotypes', text)
                self.assertIn('not empirically fitted', text)

    def test_atlas_identity_matches_without_substituting_parent_or_hemisphere(self):
        for filename in TARGETS:
            with self.subTest(model=filename):
                model = self.model(filename)
                modern = SimpleNamespace(name='LB (Amygdala) left', id='julich-lb-left')
                legacy = SimpleNamespace(name=modern.name, identifier=modern.id)
                label_object = SimpleNamespace(name='Different display label', id=modern.id)
                for region in (modern, legacy):
                    self.assertEqual(model._match_region_label([modern.id], region), modern.id)
                    self.assertIs(model._match_region_label([label_object], region), label_object)
                    self.assertEqual(model._match_region_label([modern.name], region), modern.name)
                    for wrong in ('left', 'right', 'amygdala', 'amygdala left', 'LB (Amygdala) right', '1'):
                        self.assertIsNone(model._match_region_label([wrong], region), wrong)
                parent = SimpleNamespace(name='amygdala left', id='parent')
                self.assertEqual(model._match_region_label([parent.name], parent), parent.name)
        acute = self.model(TARGETS[0])
        region = SimpleNamespace(name='LB (Amygdala) left', id='julich-lb-left')
        with patch.object(acute, '_resolve_region', return_value=region), patch.object(acute, '_main_component', return_value=(None, None)), patch.object(acute, '_receptor_table', return_value=pd.DataFrame()), patch.object(acute, '_gene_table', return_value=pd.DataFrame()), patch.object(acute, '_connectivity_profile', return_value=pd.DataFrame()), patch.object(acute, '_julich_matches', return_value=[region]):
            regional = acute.build()['nodes'].query("node_type == 'region'")
            self.assertTrue((regional['region_identifier'] == region.id).all())
            self.assertEqual(acute.suggest_regions('amygdala').iloc[0]['identifier'], region.id)


if __name__ == '__main__':
    unittest.main(verbosity=2)
