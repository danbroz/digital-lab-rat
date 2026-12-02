# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Behavioral checks for sixteen added DSM-family research scaffolds."""
import contextlib
import io
import itertools
import runpy
import socket
import sys
import unittest
from unittest.mock import patch
import pandas as pd
import engine
from literature import CORPUS_FILES
from test_skill_models import module_for, no_network, SECTIONS, BUILD_KEYS
TARGETS=tuple(CORPUS_FILES)

class ExpansionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries={row['id']:row for row in engine.catalog()}
        cls.modules={name:module_for(name) for name in TARGETS}
    def defaults(self,name):return {p['key']:p['default'] for p in self.entries[name]['parameters']}
    def model(self,name):return getattr(self.modules[name],self.entries[name]['class_name'])(enable_atlas=False)
    def test_complete_acyclic_offline_graph_matches_all_simulated_nodes(self):
        for name in TARGETS:
            with self.subTest(model=name),patch.object(socket,'socket',no_network),patch.object(socket,'create_connection',no_network):
                model=self.model(name);bundle=model.build();outputs=model.simulate(**self.defaults(name))
                self.assertTrue(BUILD_KEYS<=set(bundle));self.assertEqual(set(outputs),SECTIONS)
                nodes=set(bundle['nodes']['key']);simulated=set().union(*(set(s.index) for s in outputs.values()))
                self.assertEqual(nodes,simulated);edges=set(zip(bundle['edges']['source'],bundle['edges']['target']))
                self.assertTrue(set().union(*(set(e) for e in edges))<=nodes)
                self.assertTrue(set(outputs['inputs'].index).isdisjoint({t for s,t in edges}))
                self.assertEqual(nodes-set(outputs['inputs'].index),{t for s,t in edges})
                ready=set(outputs['inputs'].index)
                while True:
                    added={n for n in nodes-ready if all(s in ready for s,t in edges if t==n)}
                    if not added:break
                    ready|=added
                self.assertEqual(ready,nodes,'Cycle or disconnected computed node')
                self.assertTrue(bundle['circuit_connectivity'].empty)
                for kind in ('receptors','genes','connectivity_profiles'):
                    self.assertTrue(all(frame.empty for frame in bundle[kind].values()))
                for k,series in outputs.items():
                    self.assertIsInstance(series,pd.Series);self.assertEqual(series.name,k)
                    self.assertTrue((series==series.round(4)).all())
                self.assertIn('not empirically fitted',self.entries[name]['metadata']['calibration_status'])
                self.assertEqual(self.entries[name]['metadata']['retrieval_file'],CORPUS_FILES[name])
    def test_all_input_corners_are_bounded_and_declared_controls_respond(self):
        for name in TARGETS:
            with self.subTest(model=name):
                model=self.model(name);defaults=self.defaults(name)
                for corner in itertools.product((0,1),repeat=len(defaults)):
                    result=model.simulate(**dict(zip(defaults,corner)))
                    for section,series in result.items():
                        self.assertTrue(series.between(0,1).all(),section);self.assertFalse(series.isna().any())
                directions=self.entries[name]['metadata']['control_directions']
                self.assertEqual(set(directions),set(defaults))
                for control,expectation in directions.items():
                    keys=expectation['target_phenotypes'];self.assertTrue(keys)
                    sequence=[model.simulate(**{**defaults,control:step/10})['phenotypes'][keys] for step in range(11)]
                    for before,after in zip(sequence,sequence[1:]):
                        delta=after-before
                        self.assertTrue((delta>=-1e-9).all() if expectation['direction']=='increasing' else (delta<=1e-9).all(),control)
                    self.assertGreater(float((sequence[-1]-sequence[0]).abs().max()),0,control)
    def test_source_engine_equivalence_with_network_blocked(self):
        for name in TARGETS:
            with self.subTest(model=name),patch.object(socket,'socket',no_network),patch.object(socket,'create_connection',no_network):
                model=self.model(name);defaults=self.defaults(name)
                for inputs in (defaults,{k:(i%5)/4 for i,k in enumerate(defaults)}):
                    expected={k:{str(a):float(b) for a,b in v.items()} for k,v in model.simulate(**inputs).items()}
                    actual={s['key']:{r['key']:r['value'] for r in s['rows']} for s in engine.run(name,inputs)['sections']}
                    self.assertEqual(actual,expected)
    def test_standalone_examples_require_no_atlas_or_network(self):
        for name in TARGETS:
            with self.subTest(model=name),patch.object(sys,'argv',[name]),patch.object(socket,'socket',no_network),patch.object(socket,'create_connection',no_network),contextlib.redirect_stdout(io.StringIO()) as output:
                runpy.run_path(str(engine.MODEL_DIR/name),run_name='__main__')
                self.assertIn('phenotypes',output.getvalue().lower());self.assertIn('not empirically fitted',output.getvalue().lower())
    def test_withdrawal_requires_prior_adaptation_and_reduction(self):
        for name in ('CaffeineWithdrawalModel.py','TobaccoWithdrawalModel.py','SedativeHypnoticAnxiolyticWithdrawalModel.py'):
            with self.subTest(model=name):
                defaults=self.defaults(name);adaptation=next(k for k in defaults if 'adaptation' in k)
                reduction=next(k for k in defaults if 'reduction' in k)
                for absent in (adaptation,reduction):
                    inputs={k:1 for k in defaults};inputs[absent]=0
                    result=self.model(name).simulate(**inputs)
                    self.assertTrue(all((result[k]==0).all() for k in ('latents','regional_state','symptoms','phenotypes')),absent)
if __name__=='__main__':unittest.main(verbosity=2)
