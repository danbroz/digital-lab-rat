# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Execute original numerical model methods without atlas initialization.

Only simulate() and its audited numeric helpers are compiled from source.
Atlas constructors, imports, build methods, and example programs never run.
"""
import ast
import copy
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import sys

from definitions import definition_fields
from dsm import category_for_model

MODEL_DIR = Path(__file__).resolve().parents[1] / 'Comp-Neuro-code'
MODE = 'Numerical simulation; empirical atlas features are not loaded.'
_ACRONYMS = {
    'acc', 'adhd', 'ad', 'apoe', 'ar', 'bdnf', 'cns', 'co2', 'crh', 'd2',
    'dacc', 'dlpfc', 'dna', 'gaba', 'gi', 'hiv', 'hpa', 'hcp', 'icd', 'ii',
    'iii', 'ifg', 'il6', 'mni', 'mpfc', 'nac', 'nmda', 'nrem', 'ofc', 'pfc',
    'ptsd', 'rem', 'rna', 'sha', 'snri', 'ssri', 'stg', 'tbi', 'tnf', 'vmpfc',
}
_HELPERS = {'simulate', '_clip01', '_mean', '_mean_clip', '_mean01', '_series_from'}


def label(value):
    """Readable source labels with common acronyms and Roman numerals intact."""
    # New models namespace their keys for unambiguous glossary lookup; the
    # selected disorder already supplies that context in the visible interface.
    value = re.sub(r'^(?:gdd|adhd|sld|dpdr|pica|arfid|fsiad|gpppd|aud|cafi|cafw|pcp|hppd|sha|twd|gambling)_', '', str(value))
    value = re.sub(r'(?:\.py)+$', '', str(value))
    value = re.sub(r'(?:_siibra)?_(?:model|scaffold)$|Model$', '', value)
    value = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', value)
    value = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', value)
    words = value.replace('_', ' ').replace('-', ' ').split()
    return ' '.join(w.upper() if w.lower() in _ACRONYMS else w.capitalize() for w in words)


def _parse_source(source, filename):
    """Recover a valid class only when damaged text is after its example block."""
    try:
        return ast.parse(source, filename=filename), ''
    except SyntaxError as exc:
        # Inhalant Intoxication has pasted prose/output in its __main__ tail.
        boundary = re.search(r'^if __name__\s*==\s*[\'"]__main__[\'"]\s*:', source, re.M)
        if not boundary or not exc.lineno or exc.lineno <= source[:boundary.start()].count('\n') + 1:
            raise
        tree = ast.parse(source[:boundary.start()], filename=filename)
        note = ('The source contains non-Python text in its example-program tail. '
                'Only the complete class before __main__ is used; the source file is preserved.')
        return tree, note


def _simulation_class(tree):
    classes = [c for c in tree.body if isinstance(c, ast.ClassDef) and
               any(isinstance(f, ast.FunctionDef) and f.name == 'simulate' for f in c.body)]
    if len(classes) != 1:
        raise ValueError('This source contains atlas methods but no numerical simulate() method.')
    return classes[0]


def _numeric_methods(cls):
    """Audit every reachable self reference before omitting atlas initialization."""
    functions = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
    pending, reached = ['simulate'], set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        if name not in _HELPERS:
            raise ValueError('Simulation depends on a method outside the numeric adapter: ' + name)
        reached.add(name)
        fn = functions[name]
        for decorator in fn.decorator_list:
            if not isinstance(decorator, ast.Name) or decorator.id != 'staticmethod':
                raise ValueError('Unsupported numerical method decorator.')
        for node in ast.walk(fn):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                raise ValueError('Simulation method contains a nonlocal dependency.')
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self':
                if node.attr not in functions or not isinstance(node.ctx, ast.Load):
                    raise ValueError('Simulation depends on constructor state: ' + node.attr)
                pending.append(node.attr)
    return [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in reached]


def _example_inputs(tree):
    values = {}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'simulate':
            for kw in call.keywords:
                try:
                    value = ast.literal_eval(kw.value)
                except (ValueError, TypeError):
                    continue
                if not isinstance(value, bool) and isinstance(value, (int, float)):
                    values.setdefault(kw.arg, value)
    return values


def _input_descriptions(cls):
    """Read literal model-specific input glosses without running the constructor."""
    for assignment in ast.walk(cls):
        if not isinstance(assignment, (ast.Assign, ast.AnnAssign)):
            continue
        targets = assignment.targets if isinstance(assignment, ast.Assign) else [assignment.target]
        if any(isinstance(t, ast.Attribute) and t.attr == 'input_nodes' for t in targets):
            if isinstance(assignment.value, ast.Dict):
                return {k.value: v.value for k, v in zip(assignment.value.keys, assignment.value.values)
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                        and isinstance(v, ast.Constant) and isinstance(v.value, str)}
    return {}


def _parameters(fn, tree):
    if fn.args.posonlyargs or fn.args.vararg or fn.args.kwarg:
        raise ValueError('This simulation signature is unsupported.')
    args = fn.args.args
    if not args or args[0].arg != 'self':
        raise ValueError('simulate() must be an instance method.')
    defaults = dict(zip([a.arg for a in args][-len(fn.args.defaults):], fn.args.defaults)) if fn.args.defaults else {}
    defaults.update({a.arg: d for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults) if d is not None})
    examples = _example_inputs(tree)
    descriptions = _input_descriptions(_simulation_class(tree))
    result = []
    for arg in args[1:] + fn.args.kwonlyargs:
        default = ast.literal_eval(defaults[arg.arg]) if arg.arg in defaults else examples.get(arg.arg, 0.5)
        if isinstance(default, bool) or not isinstance(default, (int, float)) or not math.isfinite(default) or not 0 <= default <= 1:
            raise ValueError('Unsupported non-normalized simulation input: ' + arg.arg)
        origin = 'Model default' if arg.arg in defaults else ('Source example' if arg.arg in examples else 'UI starting value')
        result.append(dict(key=arg.arg, name=label(arg.arg), default=default, origin=origin, min=0, max=1, step=0.01,
                           source_definition=descriptions.get(arg.arg),
                           **definition_fields(arg.arg)))
    return result


def _manifest():
    return tuple((path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in sorted(MODEL_DIR.glob('*.py')))


def _model_metadata(tree):
    """Read literal provenance without executing source module code."""
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if not any(isinstance(target, ast.Name) and target.id == 'MODEL_METADATA' for target in targets):
            continue
        metadata = ast.literal_eval(node.value)
        if not isinstance(metadata, dict) or not all(isinstance(key, str) for key in metadata):
            raise ValueError('Model metadata must be a literal dictionary with text keys.')
        return metadata
    return {}


@lru_cache(maxsize=2)
def _catalog(manifest):
    records, hashes = [], {}
    for filename, _, _ in manifest:
        path = MODEL_DIR / filename
        item = dict(id=filename, name=label(filename), source='Comp-Neuro-code/' + filename,
                    category=category_for_model(filename),
                    parameters=[], available=False, class_name=None, description='')
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        item['source_sha256'] = digest
        if digest in hashes:
            item['duplicate_of'] = hashes[digest]
        else:
            hashes[digest] = filename
        try:
            tree, note = _parse_source(raw.decode('utf-8'), str(path))
            cls = _simulation_class(tree)
            _numeric_methods(cls)
            fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == 'simulate')
            item.update(parameters=_parameters(fn, tree), available=True, class_name=cls.name,
                        description=ast.get_docstring(fn) or ast.get_docstring(cls) or '')
            metadata = _model_metadata(tree)
            if metadata:
                item['metadata'] = metadata
            if note:
                item['source_note'] = note
        except (SyntaxError, ValueError, TypeError, UnicodeError) as exc:
            item['error'] = str(exc)
        records.append(item)
    return records


def catalog():
    # Do not expose cached definitions as mutable objects to UI consumers.
    return copy.deepcopy(_catalog(_manifest()))


def _apply_pathway_hook(simulate, pathway):
    """Wrap just the defining equation, including source models that store it in a Series."""
    matches = []

    def shifted(expression):
        if not (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Attribute)
                and expression.func.attr == '_clip01' and isinstance(expression.func.value, ast.Name)
                and expression.func.value.id == 'self'):
            return expression
        matches.append(expression)
        result = ast.parse('self._clip01(original + self._pathway_shift)', mode='eval').body
        result.args[0].left = expression
        return result

    for statement in simulate.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        target = statement.targets[0]
        if ((isinstance(target, ast.Name) and target.id == pathway) or
                (isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                 and target.slice.value == pathway)):
            statement.value = shifted(statement.value)
        else:
            for node in ast.walk(statement.value):
                if isinstance(node, ast.Dict):
                    for i, key in enumerate(node.keys):
                        if isinstance(key, ast.Constant) and key.value == pathway:
                            node.values[i] = shifted(node.values[i])
    if len(matches) != 1:
        raise ValueError('The mapped pathway must have exactly one bounded equation in this source revision.')


@lru_cache(maxsize=160)
def _load_numeric_class(source, filename, class_name, pathway=None):
    import numpy as np
    import pandas as pd
    tree, _ = _parse_source(source, filename)
    cls = _simulation_class(tree)
    if cls.name != class_name:
        raise ValueError('The source class changed. Reload the model list.')
    methods = _numeric_methods(cls)
    if pathway is not None:
        simulate = next(method for method in methods if method.name == 'simulate')
        _apply_pathway_hook(simulate, pathway)
    numeric_cls = ast.ClassDef(name=cls.name, bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), numeric_cls], type_ignores=[])
    ast.fix_missing_locations(module)
    # No source imports or executable module-level code are evaluated.
    namespace = {'pd': pd, 'np': np, '__name__': 'local_numeric_model'}
    exec(compile(module, filename, 'exec'), namespace)
    return namespace[class_name]


def numerical_sections(model_id, class_name, source_sha256, parameters, *, pathway=None, pathway_shift=0):
    """Run a catalogued source snapshot with previously validated named inputs."""
    path = MODEL_DIR / model_id
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source_sha256:
        raise ValueError('The model source changed during execution. Run it again.')
    cls = _load_numeric_class(raw.decode('utf-8'), str(path), class_name, pathway)
    instance = cls()
    if pathway is not None:
        if type(pathway_shift) not in (int, float) or not -1 <= pathway_shift <= 1:
            raise ValueError('Pathway shifts must be finite and between −1 and 1.')
        instance._pathway_shift = pathway_shift
    output = instance.simulate(**parameters)
    if not hasattr(output, 'items') or not output:
        raise ValueError('Model did not return named numerical result sections.')
    sections = []
    for name, values in output.items():
        if not hasattr(values, 'items'):
            raise ValueError('Model returned an unsupported result section.')
        rows = []
        for key, value in values.items():
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError('Model returned a non-finite result.')
            rows.append(dict(key=str(key), name=label(key), value=numeric, **definition_fields(key)))
        sections.append(dict(key=str(name), name=label(name), rows=sorted(rows, key=lambda r: r['value'], reverse=True),
                             **definition_fields(name)))
    return sections


def validate_values(parameters):
    for value in parameters.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError('Every input must be a finite number between 0 and 1.')


def compare_to_defaults(sections, baseline):
    """Align outputs by source key, since the engine sorts rows by their current value."""
    starting = {(section['key'], row['key']): row['value']
                for section in baseline if section['key'] != 'inputs' for row in section['rows']}
    changed = 0
    for section in sections:
        if section['key'] == 'inputs':
            continue
        for row in section['rows']:
            default_value = starting[section['key'], row['key']]
            row['default_value'] = default_value
            row['delta_from_default'] = row['value'] - default_value
            changed += row['value'] != default_value
    return {'basis': 'source_defaults', 'total_outputs': len(starting), 'changed_outputs': changed}


def run(model_id, parameters):
    if not isinstance(model_id, str) or not isinstance(parameters, dict):
        raise ValueError('Select a model and supply its numeric input values.')
    entry = next((m for m in catalog() if m['id'] == model_id), None)
    if not entry or not entry['available']:
        raise ValueError(entry.get('error', 'Model is unavailable.') if entry else 'Model is unavailable.')
    if set(parameters) != {p['key'] for p in entry['parameters']}:
        raise ValueError('Inputs must match the selected model.')
    validate_values(parameters)
    source = entry['id'], entry['class_name'], entry['source_sha256']
    sections = numerical_sections(*source, parameters)
    defaults = {p['key']: p['default'] for p in entry['parameters']}
    baseline = sections if parameters == defaults else numerical_sections(*source, defaults)
    result = dict(model=entry['name'], model_id=entry['id'], source=entry['source'], category=entry['category'],
                  source_sha256=entry['source_sha256'], parameters=dict(parameters),
                  input_metadata=entry['parameters'], sections=sections, mode=MODE, description=entry['description'],
                  comparison=compare_to_defaults(sections, baseline))
    if entry.get('source_note'):
        result['source_note'] = entry['source_note']
    if entry.get('metadata'):
        result['metadata'] = entry['metadata']
    return result


if __name__ == '__main__':
    import json
    import traceback
    try:
        request = json.load(sys.stdin)
        print(json.dumps(run(request['model'], request['parameters']), allow_nan=False))
    except Exception as exc:
        print(json.dumps({'error': str(exc)}))
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
