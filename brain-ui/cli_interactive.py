# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Collect an ordinary CLI run interactively, keeping prompts off standard output."""

import math
import sys


def _say(message):
    print(message, file=sys.stderr)


def _ask(prompt):
    print(prompt, end=' ', file=sys.stderr, flush=True)
    line = sys.stdin.readline()
    if line == '':
        raise EOFError
    return line.strip()


def _select(catalog, kind, *, optional=False):
    label = kind[:-1].capitalize()
    chosen = []
    while True:
        if chosen:
            prompt = f'Another {label.lower()} (Enter to finish)?'
        elif optional:
            prompt = f'{label} (Enter for documented targets of each compound)?'
        else:
            prompt = f'{label} name or ID?'
        answer = _ask(prompt)
        if not answer:
            if chosen or optional:
                return chosen
            _say(f'Enter at least one {label.lower()}. Type ? followed by a search term to see IDs.')
            continue
        if answer.startswith('?'):
            matches = catalog.search(kind, answer[1:].strip())
            for row in matches[:12]:
                _say(f"  {row['name']}  [{row['id']}]")
            _say(f'{len(matches)} matches.' if len(matches) <= 12 else f'Showing 12 of {len(matches)} matches.')
            continue
        try:
            key = catalog.resolve(kind, answer)
        except ValueError as error:
            _say(str(error))
            continue
        if key not in chosen:
            chosen.append(key)
        _say(f"Selected {getattr(catalog, kind)[key]['name']} [{key}].")


def _days(label, default, maximum=365):
    while True:
        value = _ask(f'{label} in whole days [{default}]?')
        if not value:
            return default
        try:
            days = int(value)
        except ValueError:
            days = 0
        if days >= 1 and (maximum is None or days <= maximum):
            return days
        _say(f'Enter a whole number from 1 to {maximum}.' if maximum else 'Enter a positive whole number.')


def _confirm(prompt, default=False):
    while True:
        answer = _ask(prompt + (' [Y/n]' if default else ' [y/N]')).casefold()
        if not answer:
            return default
        if answer in ('yes', 'y', 'no', 'n'):
            return answer in ('yes', 'y')
        _say('Enter y or n.')


def _effects(catalog, models, compounds, combine):
    options = []
    _say('Enter a signed change from the disorder default, such as 2=+0.15 or input_key=-0.20.')
    for model in models:
        params = catalog.inputs_for(model)
        keys = [p['key'] for p in params]
        _say(f"Inputs for {catalog.models[model]['name']}")
        for index, param in enumerate(params, 1):
            _say(f"  {index}. {param['key']}  (default {param['default']:g})")
        for compound in compounds:
            changes = {}
            name = catalog.compounds[compound]['name']
            while True:
                if changes:
                    prompt = f'Another input change for {name} (Enter to finish)?'
                else:
                    skip = '0 for no change' if combine else 'Enter for no change'
                    prompt = f'Input change for {name} ({skip})?'
                answer = _ask(prompt)
                if not answer:
                    if changes or not combine:
                        break
                    _say('Enter an input change or 0 to explicitly assume no change.')
                    continue
                if answer == '0' and not changes:
                    if combine:
                        changes[keys[0]] = 0.0
                        _say(f'Recording {keys[0]}=0 as the neutral assumption for {name}.')
                    break
                key, sep, delta = answer.partition('=')
                key = key.strip()
                if key.isascii() and key.isdecimal() and len(key) <= len(str(len(keys))):
                    index = int(key)
                    if 1 <= index <= len(keys):
                        key = keys[index - 1]
                if not sep or key not in keys:
                    _say('Choose a listed number or input key followed by = and a signed change.')
                    continue
                try:
                    value = float(delta)
                except ValueError:
                    value = math.nan
                if not -1 <= value <= 1:
                    _say('Enter a finite change from -1 to 1.')
                    continue
                if key in changes:
                    _say('That input already has a change in this arm. Choose another input or press Enter.')
                    continue
                changes[key] = value
            for key, delta in changes.items():
                options.extend(['--effect', f'{model}:{compound}:{key}={delta}'])
    return options


def prompt_run(catalog):
    """Return validated interactive selections as arguments to the standard run command."""
    _say('Digital Lab Rat • local batch run')
    _say('Enter one name or ID per prompt. Type ? followed by a search term to find matches.')
    models = _select(catalog, 'models')
    compounds = _select(catalog, 'compounds')
    targets = _select(catalog, 'targets', optional=True)
    days = _days('Simulation duration', 30)
    ramp = _days('Time to reach the full assumed change', 14)
    step = _days('Interval between samples', 1, maximum=None)
    args = ['run', '--model', *models, '--compound', *compounds, '--days', str(days),
            '--ramp-days', str(ramp), '--step-days', str(step)]
    if targets:
        args.extend(['--target', *targets])
    combine = len(compounds) >= 2 and _confirm('Include a combined hypothetical arm?')
    if combine:
        args.append('--combine')
        _say('The combined arm adds the input changes you specify for each compound.')
    if combine or _confirm('Specify hypothetical model input changes for the individual compounds?'):
        args.extend(_effects(catalog, models, compounds, combine))
    output = _ask('Save full JSON to a new file (Enter for a text summary, - for JSON on stdout)?')
    if output:
        args.extend(['--format', 'json'])
        if output != '-':
            args.append('--output=' + output)
    return args
