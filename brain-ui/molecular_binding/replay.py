# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Re-run a packaged binding benchmark locally with AutoDock Vina 1.2.7.

From this directory run: python replay.py 5I71 --output result.json
The Python replay code uses only the standard library. Provide --vina /path/to/vina
when the executable is outside PATH. The experimental docking site and the four
prepared inputs for the selected PDB entry are supplied with the benchmark.
"""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENTRIES = {
    '5I71': ('sert', '10.1038/nature17629', 'Coleman, Green & Gouaux (2016). X-ray structures and mechanism of the human serotonin transporter. Nature.'),
    '5I6X': ('sert', '10.1038/nature17629', 'Coleman, Green & Gouaux (2016). X-ray structures and mechanism of the human serotonin transporter. Nature.'),
    '6AWO': ('sert', '10.1038/s41594-018-0026-8', 'Coleman & Gouaux (2018). Structural basis for recognition of diverse antidepressants by the human serotonin transporter. Nature Structural & Molecular Biology.'),
    '6CM4': ('d2', '10.1038/nature25758', 'Wang et al. (2018). Structure of the D2 dopamine receptor bound to the atypical antipsychotic drug risperidone. Nature.'),
}
VERSION = 'AutoDock Vina v1.2.7'


def first_pose(output):
    scores = []
    model = None
    coordinates = {}
    for line in output.splitlines():
        if line.startswith('MODEL '):
            model = int(line.split()[1])
        elif line.startswith('REMARK VINA RESULT:'):
            scores.append(float(line.split()[3]))
        elif model == 1 and line.startswith(('ATOM  ', 'HETATM')):
            serial = int(line[6:11])
            coordinates[serial] = [float(line[i:i + 8]) for i in (30, 38, 46)]
    if not scores or not coordinates:
        raise ValueError('Vina did not return a ranked ligand pose.')
    return scores, coordinates


def binding_record(pdb_id, output, version):
    target, doi, citation = ENTRIES[pdb_id]
    inputs = ROOT / 'inputs'
    source_files = [f'inputs/{pdb_id}-{ending}' for ending in
                    ('atoms.json', 'config.txt', 'receptor.pdbqt', 'ligand.pdbqt')]
    mapping = json.loads((inputs / f'{pdb_id}-atoms.json').read_text())
    scores, coordinates = first_pose(output)
    original = [a['xyz'] for a in mapping['atoms']]
    predicted = [coordinates[n] for n in mapping['serials']]
    def rmsd(indices):
        return math.sqrt(sum(math.dist(a, predicted[i]) ** 2
                             for a, i in zip(original, indices, strict=True)) / len(original))
    matching = min(mapping['symmetries'], key=rmsd)
    drug = mapping['compound'].capitalize()
    target_name = 'Human serotonin transporter (SERT)' if target == 'sert' else 'Human dopamine D2 receptor (D2)'
    component = mapping['component']
    residue = mapping['residue']
    omit = ('The receptor is the engineered ts3 structure. Only chain A protein coordinates were retained.'
            if target == 'sert' else
            'The experimental chain contains a T4 lysozyme fusion. Only the two DBREF segments mapped to human DRD2 were retained.')
    return {
        'id': f'{mapping["compound"]}-{target}', 'compound': drug, 'target': target_name, 'pdb_id': pdb_id,
        'method': 'Rigid-protein, flexible-ligand redocking within the experimentally identified binding site.',
        'structure': {
            'chain': 'A', 'ligand_id': component, 'residue': residue,
            'resolution_angstrom': mapping['resolution_angstrom'],
            'atoms': mapping['atoms'], 'bonds': mapping['bonds'], 'pocket': mapping['pocket'],
        },
        'docking': {
            'engine': version, 'score_kcal_mol': scores[0], 'rmsd_angstrom': round(rmsd(matching), 3),
            'predicted_xyz': [predicted[i] for i in matching],
            'settings': {'seed': 42107, 'cpu': 1, 'exhaustiveness': 12, 'num_modes': 9,
                         'box_size_angstrom': [22, 22, 22], 'box_center_angstrom': mapping['center'],
                         'energy_range_kcal_mol': 4, 'scoring': 'vina', 'rank': 1,
                         'ligand_formal_charge': 1, 'ligand_start': 'RDKit ETKDGv3, MMFF94 relaxation',
                         'rdkit': '2025.09.4', 'meeko': '0.8.0'},
            'pose_count': len(scores),
            'limitations': 'The comparison uses the top-scoring pose and the minimum heavy-atom RMSD over stereochemistry-preserving atom symmetries in the fixed experimental frame. Poses are never fitted onto each other. The known site fixes the search box. The score ranks calculated poses within this protocol and has no calibration to clinical response or measured affinity.',
        },
        'sources': [
            {'title': f'RCSB PDB {pdb_id} · experimental {drug.lower()}–{target.upper()} complex',
             'url': f'https://www.rcsb.org/structure/{pdb_id}',
             'locator': f'X-ray coordinates, author chain A, ligand {component} at residue {residue}.'},
            {'title': citation, 'url': f'https://doi.org/{doi}', 'locator': 'Primary structural study and experimental methods.'},
            {'title': f'wwPDB Chemical Component Dictionary · {component}', 'url': f'https://www.rcsb.org/ligand/{component}',
             'locator': 'Heavy atom names, bond orders, ideal geometry and deposited stereochemistry.'},
            {'title': 'Eberhardt et al. (2021). AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings.',
             'url': 'https://doi.org/10.1021/acs.jcim.1c00203', 'locator': 'Docking algorithm and empirical scoring function.'},
        ],
        'limitations': f'{omit} The protein was held fixed. Water, ions, lipids and other nonprotein components were omitted. Incomplete protein residues that Meeko could not prepare were omitted; every observed residue within 5 Å of the ligand was retained. The ligand was prepared with a protonated basic amine. The experiment tests recovery of a deposited binding pose in a known pocket.',
        'replay_files': ['prepare.py', 'replay.py', *source_files],
        'input_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_files},
        'deposition_sha256': {f'{pdb_id}.pdb': mapping['pdb_sha256'], f'{component}.cif': mapping['ccd_sha256']},
        'replay_command': f'python replay.py {pdb_id} --output result.json',
    }


def redock(pdb_id, vina):
    version = subprocess.check_output([vina, '--version'], text=True).strip()
    if version != VERSION:
        raise ValueError(f'This benchmark used {VERSION}, found {version}.')
    inputs = ROOT / 'inputs'
    with tempfile.TemporaryDirectory() as work:
        pose_file = Path(work) / 'poses.pdbqt'
        subprocess.run([vina, '--receptor', str(inputs / f'{pdb_id}-receptor.pdbqt'),
                        '--ligand', str(inputs / f'{pdb_id}-ligand.pdbqt'),
                        '--config', str(inputs / f'{pdb_id}-config.txt'), '--out', str(pose_file)], check=True)
        return binding_record(pdb_id, pose_file.read_text(), version)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdb_id', choices=ENTRIES)
    parser.add_argument('--vina', default='vina')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = redock(args.pdb_id, args.vina)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
