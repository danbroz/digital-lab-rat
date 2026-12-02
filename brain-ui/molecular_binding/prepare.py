# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Prepare frozen redocking inputs from the specified PDB and CCD files.

Offline preparation: python prepare.py DIRECTORY_WITH_PDB_AND_CCD 5I71
Requires Python 3.12, RDKit 2025.09.4, Meeko 0.8.0, Gemmi 0.7.5 and SciPy.
prepare.py uses no network. replay.py only needs the packaged inputs and Vina.
"""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

import gemmi
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem


ROOT = Path(__file__).resolve().parent
SEED = 42107
COMPLEXES = {
    '5I71': ('escitalopram', '68P', 701, 'N03'),
    '5I6X': ('paroxetine', '8PR', 705, 'NAN'),
    '6AWO': ('sertraline', 'SRE', 701, 'N11'),
    '6CM4': ('risperidone', '8NU', 2001, 'N06'),
}


def xyz(line):
    return [float(line[a:a + 8]) for a in (30, 38, 46)]


def ligand_graph(ccd, amine):
    block = gemmi.cif.read(str(ccd)).sole_block()
    atom_data = block.find('_chem_comp_atom.', [
        'atom_id', 'type_symbol', 'charge', 'pdbx_model_Cartn_x_ideal',
        'pdbx_model_Cartn_y_ideal', 'pdbx_model_Cartn_z_ideal', 'pdbx_stereo_config'])
    atoms = {}
    coords = []
    mol = Chem.RWMol()
    expected_stereo = {}
    for name, elem, charge, x, y, z, stereo in atom_data:
        if elem == 'H':
            continue
        atom = Chem.Atom(elem.capitalize())
        atom.SetFormalCharge(1 if name == amine else int(charge))
        index = mol.AddAtom(atom)
        atoms[name] = index
        coords.append([float(x), float(y), float(z)])
        if stereo in ('R', 'S'):
            expected_stereo[index] = stereo
    orders = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE,
              'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}
    for first, second, order in block.find('_chem_comp_bond.', ['atom_id_1', 'atom_id_2', 'value_order']):
        if first in atoms and second in atoms:
            mol.AddBond(atoms[first], atoms[second], orders[order])
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    conformer = Chem.Conformer(len(coords))
    for index, point in enumerate(coords):
        conformer.SetAtomPosition(index, point)
    mol.AddConformer(conformer)
    # Determine stereochemistry from the component dictionary's ideal coordinates.
    # The deposited experimental pose is never used as the docking input conformer.
    Chem.AssignStereochemistryFrom3D(mol)
    detected = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    if any(detected.get(i) != s for i, s in expected_stereo.items()):
        raise ValueError(f'CCD stereocenter assignment mismatch: {expected_stereo} / {detected}')
    mol.RemoveAllConformers()
    return mol, atoms


def prepared_ligand(mol):
    hydrogens = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    if AllChem.EmbedMolecule(hydrogens, params) != 0:
        raise ValueError('Unable to embed the ligand conformer.')
    if AllChem.MMFFOptimizeMolecule(hydrogens, maxIters=1000) != 0:
        raise ValueError('Ligand force-field relaxation did not converge.')
    setup, = MoleculePreparation().prepare(hydrogens)
    pdbqt, ok, error = PDBQTWriterLegacy.write_string(setup, add_index_map=True)
    if not ok:
        raise ValueError(error)
    return pdbqt


def prepare(data_dir, pdb_id):
    drug, component, residue, amine = COMPLEXES[pdb_id]
    pdb = data_dir / f'{pdb_id}.pdb'
    ccd = data_dir / f'{component}.cif'
    lines = pdb.read_text().splitlines()
    protein = [line for line in lines if line.startswith('ATOM  ') and line[21] == 'A' and line[16] in (' ', 'A')]
    if pdb_id == '6CM4':
        # The same author chain also contains engineered T4 lysozyme. Keep the
        # two segments mapped to human DRD2 (P14416) in the deposited DBREFs.
        protein = [line for line in protein
                   if 35 <= int(line[22:26]) <= 222 or 362 <= int(line[22:26]) <= 443]
    ligand = [line for line in lines if line.startswith('HETATM') and line[21] == 'A'
              and line[17:20].strip() == component and int(line[22:26]) == residue and line[16] in (' ', 'A')]
    observed = {l[12:16].strip(): xyz(l) for l in ligand if l[76:78].strip() != 'H'}
    mol, names = ligand_graph(ccd, amine)
    if names.keys() != observed.keys() or len(names) != len(ligand):
        raise ValueError('The experimental ligand does not match the CCD heavy atoms.')
    atoms = [{'name': name, 'element': mol.GetAtomWithIdx(i).GetSymbol(), 'xyz': observed[name]}
             for name, i in names.items()]
    bonds = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()] for b in mol.GetBonds()]
    center = [round(statistics.mean(axis), 3) for axis in zip(*observed.values())]
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    receptor_name = f'{pdb_id}-receptor.pdbqt'
    with tempfile.TemporaryDirectory() as working:
        protein_file = Path(working) / 'chain-A.pdb'
        protein_file.write_text('\n'.join(protein) + '\nEND\n')
        subprocess.run(['mk_prepare_receptor.py', '--read_pdb', str(protein_file), '--default_altloc', 'A',
                        '-x', '-p', str(inputs / receptor_name)], cwd=working, check=True)
    receptor = (inputs / receptor_name).read_text().splitlines()
    kept = {l[22:26].strip() for l in receptor if l.startswith(('ATOM  ', 'HETATM'))}
    pocket = {}
    omitted = set()
    for line in protein:
        if line[76:78].strip() == 'H':
            continue
        number = line[22:26].strip()
        residue_name = f'{line[17:20].strip()} {number}'
        if number not in kept:
            omitted.add(residue_name)
        position = xyz(line)
        distance = min(math.dist(position, other) for other in observed.values())
        if distance <= 5 and (residue_name not in pocket or distance < pocket[residue_name]['distance_angstrom']):
            if number not in kept:
                raise ValueError(f'Pocket residue omitted from receptor: {residue_name}')
            pocket[residue_name] = {'name': residue_name, 'atom': line[12:16].strip(), 'xyz': position,
                                    'distance_angstrom': distance}
    for item in pocket.values():
        item['distance_angstrom'] = round(item['distance_angstrom'], 3)
    ligand_text = prepared_ligand(mol)
    (inputs / f'{pdb_id}-ligand.pdbqt').write_text(ligand_text)
    # Meeko records the RDKit atom index and the movable PDBQT atom serial, both one-based.
    index_pairs = {}
    for line in ligand_text.splitlines():
        if line.startswith('REMARK INDEX MAP '):
            fields = [int(n) for n in line.split()[3:]]
            index_pairs.update(zip(fields[::2], fields[1::2], strict=True))
    config = [f'center_{axis} = {n:.3f}' for axis, n in zip('xyz', center)]
    config.extend(f'size_{axis} = 22' for axis in 'xyz')
    config += ['exhaustiveness = 12', f'seed = {SEED}', 'cpu = 1', 'num_modes = 9', 'energy_range = 4']
    (inputs / f'{pdb_id}-config.txt').write_text('\n'.join(config) + '\n')
    mapping = {
        'compound': drug, 'pdb_id': pdb_id, 'component': component, 'residue': residue,
        'resolution_angstrom': float(next(l for l in lines if l.startswith('REMARK   2 RESOLUTION.')).split()[3]),
        'atoms': atoms, 'bonds': bonds, 'pocket': sorted(pocket.values(), key=lambda p: p['distance_angstrom']),
        'serials': [index_pairs[i + 1] for i in range(len(atoms))],
        'symmetries': mol.GetSubstructMatches(mol, uniquify=False, useChirality=True),
        'center': center, 'omitted_incomplete_protein_residues': sorted(omitted),
        'pdb_sha256': hashlib.sha256(pdb.read_bytes()).hexdigest(),
        'ccd_sha256': hashlib.sha256(ccd.read_bytes()).hexdigest(),
    }
    (inputs / f'{pdb_id}-atoms.json').write_text(json.dumps(mapping, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('pdb_id', choices=COMPLEXES)
    args = parser.parse_args()
    prepare(args.data_dir, args.pdb_id)
