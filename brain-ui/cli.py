# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Offline command-line interface for Digital Lab Rat model and compound comparisons."""
import argparse
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

from batch_scenarios import model_scenarios
from cli_catalog import Catalog
import molecular
from reference import compare_model_timecourse


def parser():
    app = argparse.ArgumentParser(prog='digital-lab-rat', description=__doc__)
    commands = app.add_subparsers(dest='command', required=True)
    commands.add_parser('interactive', help='Enter models, compounds, times and optional input changes at prompts.')
    lookup = commands.add_parser('list', help='Search local model, compound, target and occupancy-study identifiers.')
    lookup.add_argument('kind', choices=['models', 'compounds', 'targets', 'studies'])
    lookup.add_argument('query', nargs='*', help='Words in the name, identifier or catalog description.')
    args = commands.add_parser('inputs', help='Show editable model input keys and their disorder defaults.')
    args.add_argument('model', help='Model ID or quoted model name.')
    args = commands.add_parser('run', help='Run each compound across the selected models.')
    for kind in ('model', 'compound', 'target'):
        help_text = 'Name or ID. Quote a multiword name. Accepts multiple values and repeated flags.'
        if kind == 'target':
            help_text += ' Omit to use each compound’s documented targets.'
        args.add_argument('--' + kind, nargs='+', action='extend', required=kind != 'target',
                          metavar=kind.upper(), help=help_text)
    args.add_argument('--days', '--duration-days', type=int, default=30, help='Duration in whole days, 1–365 (default 30).')
    args.add_argument('--ramp-days', type=int, default=14, help='Day at which the selected inputs reach their target, 1–365 (default 14).')
    args.add_argument('--step-days', type=int, default=1, help='Sample every N whole days, also including day 0 and the last day.')
    args.add_argument('--effect', action='append', default=[], metavar='COMPOUND:INPUT=DELTA',
                      help='Assumed signed change from a disorder default, −1 to +1. Repeat for more changes. '
                           'Prefix with MODEL: to scope it to one model.')
    args.add_argument('--combine', action='store_true',
                      help='Also run a hypothetical joint scenario from the explicitly entered changes for each compound.')
    args.add_argument('--coupling', type=float, default=0, help='Signed sensitivity at observed occupancy visits, −1 to +1 (default 0).')
    args.add_argument('--study', action='append', default=[], metavar='STUDY_ID',
                      help='Select a published study arm for a chosen compound–target pair. Default is its first listed arm.')
    args.add_argument('--all-outputs', action='store_true', help='Print every scheduled model readout in the terminal report.')
    args.add_argument('--format', choices=['text', 'json'], help='Output format. A .json output path selects JSON automatically.')
    args.add_argument('--output', type=Path, metavar='FILE', help='Save the report to a local file (default: standard output).')
    args.add_argument('--overwrite', action='store_true', help='Replace an existing output file after a successful run.')
    return app


def resolve_many(catalog, kind, selectors):
    return list(dict.fromkeys(catalog.resolve(kind, name) for name in selectors))


def assumptions(catalog, models, compounds, specs, combine):
    effects = {model: {compound: {} for compound in compounds} for model in models}
    keys = {model: {p['key'] for p in catalog.inputs_for(model)} for model in models}
    for spec in specs:
        left, sep, value = spec.rpartition('=')
        parts = left.rsplit(':', 2)
        if not sep or len(parts) not in (2, 3):
            raise ValueError('Use --effect COMPOUND:INPUT=DELTA or MODEL:COMPOUND:INPUT=DELTA.')
        selected = models if len(parts) == 2 else [catalog.resolve('models', parts[0])]
        compound = catalog.resolve('compounds', parts[-2])
        key = parts[-1].strip()
        if compound not in compounds or any(model not in models for model in selected):
            raise ValueError(f'Effect {spec!r} refers to a model or compound outside this batch.')
        try:
            delta = float(value)
        except ValueError:
            delta = math.nan
        if not -1 <= delta <= 1:
            raise ValueError(f'Effect {spec!r} needs a finite signed change between −1 and +1.')
        for model in selected:
            if key not in keys[model]:
                raise ValueError(f'{model} has no input {key!r}. Run "digital-lab-rat inputs {model}" to see its keys.')
            arm = effects[model][compound]
            if key in arm:
                raise ValueError(f'Duplicate effect for {model}, {compound}, {key}.')
            arm[key] = delta
    if combine:
        if len(compounds) < 2:
            raise ValueError('--combine requires at least two distinct compounds.')
        for model, arms in effects.items():
            for compound, inputs in arms.items():
                if not inputs:
                    raise ValueError(f'--combine needs an explicit --effect for {compound} on {model}. '
                                     'Enter 0 on a real input to assume no change from that compound.')
    return effects


def study_choices(pairs, choices):
    available = molecular.evidence()['pairs']
    lookup = {s['id']: pair for pair, record in available.items() for s in record['studies']}
    selections = {}
    for choice in dict.fromkeys(choices):
        pair = lookup.get(choice)
        if pair is None:
            raise ValueError(f'Unknown study ID {choice!r}. Use "digital-lab-rat list studies".')
        if molecular.BENCHMARKS[pair] not in pairs:
            raise ValueError(f'Study {choice!r} belongs to {pair}, outside the selected compound–target pairs.')
        if pair in selections:
            raise ValueError(f'Choose one study arm per compound–target pair ({pair}).')
        selections[pair] = choice
    return selections


def evidence_for(model, compound, target, catalog, studies, coupling, affinity):
    case = {'compound': compound, 'compound_name': catalog.compounds[compound]['name'],
            'target': target, 'target_name': catalog.targets[target]['name'] if target else None,
            'binding': None, 'mapping': None, 'study': None, 'sensitivity': {'series': []}}
    if target is None:
        case['affinity'] = {'status': 'unreported', 'label': 'No documented targets', 'observations': [], 'sources': []}
        return case
    pair = molecular.BENCHMARK_IDS.get((compound, target))
    if pair is None:
        case['affinity'] = affinity(compound, target)
        return case
    settings = {'model': model, 'pair': pair, 'study': studies.get(pair), 'coupling': coupling}
    result = molecular.experiment(*molecular.parse_settings(settings))
    for key in ('affinity', 'mapping', 'binding', 'study', 'sensitivity'):
        case[key] = result[key]
    return case


def run(args, catalog):
    if not 1 <= args.days <= 365 or not 1 <= args.ramp_days <= 365 or args.step_days < 1:
        raise ValueError('Duration and ramp must be 1–365 whole days. The sampling step must be positive.')
    if not -1 <= args.coupling <= 1:
        raise ValueError('Coupling must be a finite number from −1 to +1.')
    models = resolve_many(catalog, 'models', args.model)
    compounds = resolve_many(catalog, 'compounds', args.compound)
    targets = resolve_many(catalog, 'targets', args.target or [])
    effects = assumptions(catalog, models, compounds, args.effect, args.combine)
    pairs = [(c, t) for c in compounds for t in (targets or catalog.targets_for(c) or [None])]
    studies = study_choices(pairs, args.study)
    affinity = lru_cache(maxsize=None)(molecular.affinity_for)
    settings = {'days': args.days, 'ramp_days': args.ramp_days, 'step_days': args.step_days, 'combine': args.combine,
                'models': models, 'compounds': compounds, 'targets': targets, 'target_mode': 'explicit' if targets else 'documented',
                'coupling': args.coupling, 'studies': studies, 'effects': effects}
    metadata = molecular.compound_catalog()[0]
    report = {'report_type': 'digital-lab-rat-batch-v1', 'settings': settings, 'models': [],
              'catalog': {k: metadata[k] for k in ('title', 'version', 'counts')},
              'runtime': {'python': platform.python_version(), 'numpy': version('numpy'), 'pandas': version('pandas')}}
    for mid in models:
        model = catalog.models[mid]
        schedule = model_scenarios(model, compounds, effects[mid], args.days, args.ramp_days, args.step_days, args.combine)
        source_course = compare_model_timecourse(mid, args.days, args.ramp_days)['time_course']
        reference_course = {**source_course, 'days': schedule['days'],
                            'series': [{**row, 'values': [row['values'][day] for day in schedule['days']]}
                                       for row in source_course['series']]}
        experiments = [evidence_for(mid, c, t, catalog, studies, args.coupling, affinity) for c, t in pairs]
        report['models'].append({'id': mid, 'name': model['name'], 'source': model['source'],
                                 'source_sha256': model['source_sha256'], 'effects': effects[mid],
                                 'input_defaults': {p['key']: p['default'] for p in model['parameters']},
                                 'schedule': schedule, 'reference_course': reference_course, 'experiments': experiments})
    return report


def sources(report):
    root = Path(__file__).resolve().parents[1]
    modules = ('cli.py', 'cli_catalog.py', 'batch_scenarios.py', 'molecular.py', 'engine.py', 'reference.py',
               'reference_circuit.py', 'dsm.py', 'chapters.py', 'definitions.py')
    paths = {f'brain-ui/{module}': None for module in modules}
    paths.update({'LICENSE': None, 'LICENSING.md': None})
    paths.update({m['source']: m['source_sha256'] for m in report['models']})
    files = []
    for name, expected in paths.items():
        raw = (root / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected and digest != expected:
            raise ValueError(f'Model {name} changed during the run. Start the batch again.')
        files.append({'path': name, 'sha256': digest, 'content': raw.decode('utf-8')})
    return files


def write_report(path, value, overwrite):
    if path is None:
        sys.stdout.write(value)
        return
    path = path.expanduser()
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(value)
            handle.close()
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    app = parser()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ['interactive'] if sys.stdin.isatty() else ['--help']
    args = app.parse_args(argv)
    try:
        catalog = Catalog()
        if args.command == 'interactive':
            from cli_interactive import prompt_run
            args = app.parse_args(prompt_run(catalog))
        if args.command == 'list':
            query = ' '.join(args.query)
            if args.kind == 'studies':
                rows = [(study['id'], pair + ' · ' + study['title'])
                        for pair, data in molecular.evidence()['pairs'].items() for study in data['studies']]
                rows = [row for row in rows if all(word in ' '.join(row).casefold() for word in query.casefold().split())]
            else:
                rows = [(row['id'], row['name']) for row in catalog.search(args.kind, query)]
            for key, label in rows:
                print(key, label, sep='\t')
            if not rows:
                print('No matching catalog entries.', file=sys.stderr)
        elif args.command == 'inputs':
            for p in catalog.inputs_for(catalog.resolve('models', args.model)):
                print(p['key'], p['default'], p['name'], sep='\t')
        else:
            fmt = args.format or ('json' if args.output and args.output.suffix.lower() == '.json' else 'text')
            if args.output and args.output.expanduser().exists() and not args.overwrite:
                raise ValueError(f'{args.output} already exists. Choose another path or use --overwrite.')
            report = run(args, catalog)
            if fmt == 'json':
                report['simulation_source'] = sources(report)
                value = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
            else:
                from cli_display import render_text
                value = render_text(report, args.all_outputs).rstrip() + '\n'
            write_report(args.output, value, args.overwrite)
            if args.output:
                print(f'Saved {args.output}', file=sys.stderr)
    except BrokenPipeError:
        return 0
    except (KeyboardInterrupt, EOFError):
        print('Canceled.', file=sys.stderr)
        return 130
    except (ValueError, OSError, ImportError) as exc:
        app.exit(2, f'{app.prog}: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
