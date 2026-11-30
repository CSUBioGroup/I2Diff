from pathlib import Path
import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
import csv
import os
import re
import subprocess
import tempfile
import warnings
import numpy as np
import torch
import argparse
from rdkit import Chem
from tqdm import tqdm
import utils


def calculate_smina_score(pdb_file, sdf_file):
    command = [
        'smina.static', '-l', str(sdf_file), '-r', str(pdb_file),
        '--score_only',
    ]
    completed = subprocess.run(
        command, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = completed.stdout
    matches = re.findall(
        r"Affinity:[ ]+([+-]?[0-9]*[.]?[0-9]+)[ ]+\(kcal/mol\)", out)
    return [float(x) for x in matches]


def smina_score(rdmols, receptor_file):
    """
    Calculate smina score
    :param rdmols: List of RDKit molecules
    :param receptor_file: Receptor pdb/pdbqt file or list of receptor files
    :return: Smina score for each input molecule (list)
    """

    if isinstance(receptor_file, list):
        scores = []
        for mol, rec_file in zip(rdmols, receptor_file):
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_file = Path(tmp_dir) / 'ligand.sdf'
                utils.write_sdf_file(tmp_file, [mol])
                scores.extend(calculate_smina_score(rec_file, tmp_file))

    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / 'ligands.sdf'
            utils.write_sdf_file(tmp_file, rdmols)
            scores = calculate_smina_score(receptor_file, tmp_file)

    return scores

def sdf_to_pdbqt(sdf_file, pdbqt_outfile, mol_id, partialcharge=None):
    command = [
        'obabel', str(sdf_file), '-O', str(pdbqt_outfile),
        '-f', str(mol_id + 1), '-l', str(mol_id + 1),
    ]
    if partialcharge:
        command.extend(['--partialcharge', partialcharge])
    subprocess.run(command, check=True)
    return pdbqt_outfile


def calculate_qvina2_score(receptor_file, sdf_file, out_dir, size=20,
                           exhaustiveness=16, return_rdmol=False,
                           partialcharge=None):

    receptor_file = Path(receptor_file)
    sdf_file = Path(sdf_file)

    if receptor_file.suffix == '.pdb':
        receptor_pdbqt_file = Path(out_dir, receptor_file.stem + '.pdbqt')
        subprocess.run([
            'prepare_receptor4.py', '-r', str(receptor_file),
            '-O', str(receptor_pdbqt_file),
        ], check=True)
    else:
        receptor_pdbqt_file = receptor_file

    scores = []
    rdmols = []
    suppl = Chem.SDMolSupplier(str(sdf_file), sanitize=False)
    for i, mol in enumerate(suppl):
        ligand_name = f'{sdf_file.stem}_{i}'
        ligand_pdbqt_file = Path(out_dir, ligand_name + '.pdbqt')

        sdf_to_pdbqt(sdf_file, ligand_pdbqt_file, i,
                     partialcharge=partialcharge)

        cx, cy, cz = mol.GetConformer().GetPositions().mean(0)

        command = [
            'qvina2.1', '--receptor', str(receptor_pdbqt_file),
            '--ligand', str(ligand_pdbqt_file),
            '--center_x', f'{cx:.4f}', '--center_y', f'{cy:.4f}',
            '--center_z', f'{cz:.4f}', '--size_x', str(size),
            '--size_y', str(size), '--size_z', str(size),
            '--exhaustiveness', str(exhaustiveness),
        ]
        completed = subprocess.run(
            command, check=False, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = completed.stdout
        if completed.returncode != 0:
            warnings.warn(
                f"QuickVina2 failed for {sdf_file.name} molecule {i}: "
                f"exit code {completed.returncode}")



        if '-----+------------+----------+----------' in out:
            ligand_pdbqt_file.unlink(missing_ok=True)


        if '-----+------------+----------+----------' not in out:
            scores.append(np.nan)
            if return_rdmol:
                rdmols.append(mol)
            continue

        out_split = out.splitlines()
        best_idx = out_split.index('-----+------------+----------+----------') + 1
        best_line = out_split[best_idx].split()
        assert best_line[0] == '1'
        scores.append(float(best_line[1]))

        out_pdbqt_file = Path(out_dir, ligand_name + '_out.pdbqt')
        if out_pdbqt_file.exists():
            out_pdbqt_file.unlink()

        if return_rdmol:
            rdmols.append(mol)

    if return_rdmol:
        return scores, rdmols
    else:
        return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser('QuickVina evaluation')
    parser.add_argument('--pdbqt_dir', type=Path, required=True,
                        help='Receptor files in pdbqt format')
    parser.add_argument('--sdf_dir', type=Path, default=None,
                        help='Ligand files in sdf format')
    parser.add_argument('--sdf_files', type=Path, nargs='+', default=None)
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--write_csv', action='store_true')
    parser.add_argument('--write_dict', action='store_true')
    parser.add_argument('--dataset', type=str, default='moad')
    parser.add_argument(
        '--partialcharge',
        type=str,
        default=None,
        choices=['gasteiger'],
        help='Optional OpenBabel partial charge model for ligand pdbqt conversion. '
             'Default None matches the original DiffSBDD docking script.'
    )
    args = parser.parse_args()

    assert (args.sdf_dir is not None) ^ (args.sdf_files is not None)

    args.out_dir.mkdir(exist_ok=True)

    results = {'receptor': [], 'ligand': [], 'scores': []}
    results_dict = {}
    sdf_files = list(args.sdf_dir.glob('[!.]*.sdf')) \
        if args.sdf_dir is not None else args.sdf_files

    def _norm_ligand_key(p):
        """Normalize paths for reliable resume matching."""
        return os.path.normcase(str(Path(p).resolve()))

    csv_path = Path(args.out_dir, 'qvina2_scores.csv')
    done_ligands = set()
    if args.write_csv:
        if csv_path.exists():
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) >= 2:
                        done_ligands.add(_norm_ligand_key(row[1]))
        else:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(['receptor', 'ligand', 'scores'])

    n_skip = 0
    pbar = tqdm(sdf_files)
    for sdf_file in pbar:
        pbar.set_description(f'Processing {sdf_file.name}')

        ligand_path_str = str(Path(sdf_file).resolve())
        ligand_key = _norm_ligand_key(sdf_file)
        if args.write_csv and ligand_key in done_ligands:
            n_skip += 1
            continue

        if args.dataset == 'moad':
            """
            Ligand file names should be of the following form:
            <receptor-name>_<pocket-id>_<some-suffix>.sdf
            where <receptor-name> and <pocket-id> cannot contain any 
            underscores, e.g.: 1abc-bio1_pocket0_gen.sdf
            """
            ligand_name = sdf_file.stem
            receptor_name, pocket_id, *suffix = ligand_name.split('_')
            suffix = '_'.join(suffix)
            receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')
        elif args.dataset == 'crossdocked':
            ligand_name = sdf_file.stem
            receptor_name_gen = ligand_name[:-4]
            receptor_name = receptor_name_gen.rsplit("_", 1)[0]
            receptor_file = Path(args.pdbqt_dir, receptor_name + '.pdbqt')

        scores, rdmols = calculate_qvina2_score(
            receptor_file, sdf_file, args.out_dir, return_rdmol=True,
            partialcharge=args.partialcharge)
        results['receptor'].append(str(receptor_file))
        results['ligand'].append(str(sdf_file))
        results['scores'].append(scores)

        if args.write_csv:
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow([str(receptor_file), ligand_path_str, str(scores)])
            done_ligands.add(ligand_key)

        if args.write_dict:
            results_dict[ligand_name] = {
                'receptor': str(receptor_file),
                'ligand': str(sdf_file),
                'scores': scores,
                'rmdols': rdmols
            }

    if args.write_dict:
        torch.save(results_dict, Path(args.out_dir, 'qvina2_scores.pt'))

    if args.write_csv and n_skip > 0:
        print(f'Skipped {n_skip} already-done ligands (from {csv_path}).')
