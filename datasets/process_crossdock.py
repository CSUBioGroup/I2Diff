

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from openbabel import openbabel
from rdkit import Chem
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from utils import constants
from utils.constants import covalent_radii, dataset_params


THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def _one_hot(index: int, size: int) -> np.ndarray:
    value = np.zeros(size, dtype=np.float64)
    value[index] = 1.0
    return value


def process_ligand_and_pocket(
    pdbfile: Path,
    sdffile: Path,
    atom_dict: dict[str, int],
    pocket_encoder: dict[str, int],
    dist_cutoff: float,
    ca_only: bool,
):
    """Read one receptor/ligand pair and return the model input arrays."""
    pdb_struct = PDBParser(QUIET=True).get_structure("", pdbfile)
    supplier = Chem.SDMolSupplier(str(sdffile), removeHs=False)
    ligand = supplier[0] if len(supplier) else None
    if ligand is None or ligand.GetNumConformers() == 0:
        raise ValueError(f"cannot read SDF molecule ({sdffile})")

    retained_indices = [
        atom.GetIdx() for atom in ligand.GetAtoms()
        if atom.GetSymbol() != "H"
    ]
    if not retained_indices:
        raise ValueError(f"ligand has no non-hydrogen atoms ({sdffile})")

    symbols = [ligand.GetAtomWithIdx(i).GetSymbol() for i in retained_indices]
    unsupported = sorted({symbol for symbol in symbols if symbol not in atom_dict})
    if unsupported:
        raise KeyError(f"unsupported ligand elements {unsupported} ({sdffile})")

    conformer = ligand.GetConformer(0)
    lig_coords = np.asarray(
        [list(conformer.GetAtomPosition(i)) for i in retained_indices],
        dtype=np.float64,
    )
    lig_one_hot = np.stack([
        _one_hot(atom_dict[symbol], len(atom_dict)) for symbol in symbols
    ])

    pocket_residues = []
    for residue in pdb_struct[0].get_residues():
        if not is_aa(residue.get_resname(), standard=True):
            continue
        residue_coords = np.asarray(
            [atom.get_coord() for atom in residue.get_atoms()],
            dtype=np.float32,
        )
        if residue_coords.size == 0:
            continue
        distances = np.linalg.norm(
            residue_coords[:, None, :] - lig_coords[None, :, :], axis=-1
        )
        if distances.min() < dist_cutoff:
            pocket_residues.append(residue)

    if not pocket_residues:
        raise ValueError(
            f"no pocket residues within {dist_cutoff:g} A ({pdbfile}, {sdffile})"
        )

    pocket_ids = [
        f"{residue.parent.id}:{residue.id[1]}"
        for residue in pocket_residues
    ]

    if ca_only:
        pocket_coords = []
        pocket_one_hot = []
        for residue in pocket_residues:
            residue_code = THREE_TO_ONE.get(residue.get_resname().upper())
            if residue_code is None:
                raise KeyError(
                    f"unsupported residue {residue.get_resname()} ({pdbfile})"
                )
            for atom in residue.get_atoms():
                if atom.name == "CA":
                    pocket_coords.append(atom.coord)
                    pocket_one_hot.append(_one_hot(
                        pocket_encoder[residue_code], len(pocket_encoder)
                    ))
    else:
        pocket_coords = []
        pocket_one_hot = []
        other_index = pocket_encoder["others"]
        encoded_atom = None
        for residue in pocket_residues:
            for atom in residue.get_atoms():
                symbol = (atom.element or "").capitalize()
                if symbol in pocket_encoder:
                    encoded_atom = _one_hot(
                        pocket_encoder[symbol], len(pocket_encoder)
                    )
                elif symbol != "H":
                    encoded_atom = _one_hot(
                        other_index, len(pocket_encoder)
                    )
                elif encoded_atom is None:
                    raise ValueError(
                        f"protein starts with an untyped hydrogen ({pdbfile})"
                    )

                # Preserve the original CrossDocked full-atom preprocessing:
                # protein hydrogens keep their coordinates and inherit the
                # preceding heavy atom's one-hot type.  The published training
                # data and checkpoints were produced with this legacy behavior.
                pocket_coords.append(atom.coord)
                pocket_one_hot.append(encoded_atom)

    if not pocket_coords:
        raise ValueError(f"pocket contains no retained atoms ({pdbfile})")

    ligand_data = {
        "lig_coords": lig_coords,
        "lig_one_hot": lig_one_hot,
    }
    pocket_data = {
        "pocket_coords": np.asarray(pocket_coords, dtype=np.float32),
        "pocket_one_hot": np.asarray(pocket_one_hot, dtype=np.float64),
        "pocket_ids": pocket_ids,
    }
    return ligand_data, pocket_data


def _build_molecule_openbabel(
    positions: np.ndarray,
    atom_types: np.ndarray,
    atom_decoder: list[str],
):
    """Reproduce the original XYZ -> OpenBabel -> RDKit bond inference."""
    symbols = [atom_decoder[index] for index in atom_types]
    xyz = f"{len(positions)}\n\n" + "".join(
        f"{symbol} {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f}\n"
        for symbol, xyz in zip(symbols, positions)
    )
    conversion = openbabel.OBConversion()
    conversion.SetInAndOutFormats("xyz", "sdf")
    ob_molecule = openbabel.OBMol()
    if not conversion.ReadString(ob_molecule, xyz):
        raise ValueError("OpenBabel could not read XYZ")
    mol_block = conversion.WriteString(ob_molecule)
    inferred = Chem.MolFromMolBlock(
        mol_block, sanitize=False, removeHs=False, strictParsing=True
    )
    if inferred is None:
        raise ValueError("RDKit could not read OpenBabel SDF")

    molecule = Chem.RWMol()
    for atom in inferred.GetAtoms():
        molecule.AddAtom(Chem.Atom(atom.GetSymbol()))
    molecule.AddConformer(inferred.GetConformer(0))
    for bond in inferred.GetBonds():
        molecule.AddBond(
            bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType()
        )
    return molecule


def compute_smiles(
    positions: np.ndarray,
    one_hot: np.ndarray,
    mask: np.ndarray,
    atom_decoder: list[str],
):
    """Compute training SMILES with the original coordinate reconstruction."""
    atom_types = one_hot.argmax(axis=-1)
    sections = np.where(np.diff(mask))[0] + 1
    position_groups = np.split(positions, sections)
    atom_groups = np.split(atom_types, sections)
    smiles = []
    for coordinates, types in tqdm(
        zip(position_groups, atom_groups),
        total=len(position_groups),
        desc="train SMILES",
    ):
        try:
            molecule = _build_molecule_openbabel(
                coordinates, types, atom_decoder
            )
            Chem.SanitizeMol(molecule)
            Chem.RemoveStereochemistry(molecule)
            molecule = Chem.RemoveHs(molecule)
            value = Chem.MolToSmiles(molecule)
        except (RuntimeError, ValueError):
            continue
        if value:
            smiles.append(value)
    return smiles


def get_n_nodes(
    lig_mask: np.ndarray,
    pocket_mask: np.ndarray,
    smooth_sigma: float | None = None,
) -> np.ndarray:
    """Compute the joint ligand/pocket node-count distribution."""
    ligand_ids, ligand_counts = np.unique(lig_mask, return_counts=True)
    pocket_ids, pocket_counts = np.unique(pocket_mask, return_counts=True)
    if not np.array_equal(ligand_ids, pocket_ids):
        raise ValueError("ligand and pocket masks contain different sample IDs")

    histogram = np.zeros(
        (int(ligand_counts.max()) + 1, int(pocket_counts.max()) + 1),
        dtype=np.float64,
    )
    for n_ligand, n_pocket in zip(ligand_counts, pocket_counts):
        histogram[n_ligand, n_pocket] += 1

    if smooth_sigma is not None:
        histogram = gaussian_filter(
            histogram,
            sigma=smooth_sigma,
            order=0,
            mode="constant",
            cval=0.0,
            truncate=4.0,
        )
    return histogram


def get_bond_length_arrays(atom_mapping: dict[str, int]):
    arrays = []
    for order in range(1, 4):
        bond_dict = getattr(constants, f"bonds{order}")
        array = np.zeros((len(atom_mapping), len(atom_mapping)))
        for atom_a, index_a in atom_mapping.items():
            for atom_b, index_b in atom_mapping.items():
                array[index_a, index_b] = bond_dict.get(atom_a, {}).get(atom_b, 0)
        if not np.array_equal(array, array.T):
            raise ValueError(f"bond-order-{order} table is not symmetric")
        arrays.append(array)
    return arrays


def get_lennard_jones_rm(atom_mapping: dict[str, int]) -> np.ndarray:
    array = np.zeros((len(atom_mapping), len(atom_mapping)))
    for atom_a, index_a in atom_mapping.items():
        for atom_b, index_b in atom_mapping.items():
            candidates = [
                getattr(constants, name).get(atom_a, {}).get(atom_b)
                for name in ("bonds1", "bonds2", "bonds3")
            ]
            candidates = [value for value in candidates if value is not None]
            if candidates:
                value = min(candidates)
            elif "others" in (atom_a, atom_b):
                value = 0
            else:
                value = covalent_radii[atom_a] + covalent_radii[atom_b]
            array[index_a, index_b] = value
    if not np.array_equal(array, array.T):
        raise ValueError("Lennard-Jones distance table is not symmetric")
    return array


def get_type_histograms(
    lig_one_hot: np.ndarray,
    pocket_one_hot: np.ndarray,
    atom_encoder: dict[str, int],
    pocket_encoder: dict[str, int],
):
    atom_decoder = list(atom_encoder)
    pocket_decoder = list(pocket_encoder)
    atom_counts = {name: 0 for name in atom_decoder}
    pocket_counts = {name: 0 for name in pocket_decoder}
    for index in lig_one_hot.argmax(1):
        atom_counts[atom_decoder[index]] += 1
    for index in pocket_one_hot.argmax(1):
        pocket_counts[pocket_decoder[index]] += 1
    return atom_counts, pocket_counts


def _save_split(output_file: Path, arrays: dict[str, list], names: list[str]):
    if not names:
        raise RuntimeError(f"no valid samples for {output_file.stem} split")
    np.savez(
        output_file,
        names=np.asarray(names),
        lig_coords=np.concatenate(arrays["lig_coords"], axis=0),
        lig_one_hot=np.concatenate(arrays["lig_one_hot"], axis=0),
        lig_mask=np.concatenate(arrays["lig_mask"], axis=0),
        pocket_coords=np.concatenate(arrays["pocket_coords"], axis=0),
        pocket_one_hot=np.concatenate(arrays["pocket_one_hot"], axis=0),
        pocket_mask=np.concatenate(arrays["pocket_mask"], axis=0),
    )


def _load_split(split_path: Path):
    try:
        return torch.load(split_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(split_path, map_location="cpu")


def _load_validation_split(split_path: Path) -> list[tuple[str, str]]:
    saved_split = _load_split(split_path)
    if not isinstance(saved_split, dict) or "val" not in saved_split:
        raise ValueError(f"validation split must contain a 'val' list: {split_path}")
    pairs = [tuple(pair) for pair in saved_split["val"]]
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError(f"invalid pocket/ligand pairs in validation split: {split_path}")
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"validation split contains duplicate pairs: {split_path}")
    return pairs


def process_crossdock(args: argparse.Namespace) -> Path:
    raw_dir = args.basedir / "crossdocked_pocket10"
    split_path = args.basedir / "split_by_name.pt"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"missing extracted CrossDocked directory: {raw_dir}")
    if not split_path.is_file():
        raise FileNotFoundError(f"missing split file: {split_path}")

    dataset_name = "crossdock" if args.ca_only else "crossdock_full"
    dataset_info = dataset_params[dataset_name]
    atom_encoder = dataset_info["atom_encoder"]
    pocket_encoder = dataset_info["aa_encoder"]

    suffix = "_ca_only_temp" if args.ca_only else "_full_temp"
    output_dir = args.outdir or (args.basedir / f"processed_crossdock_noH{suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)

    data_split = _load_split(split_path)
    if "train" not in data_split or "test" not in data_split:
        raise KeyError("split_by_name.pt must contain train and test splits")
    train_pairs = list(data_split["train"])
    validation_split = args.val_split or (args.basedir / "val_split.pt")
    if not validation_split.is_file():
        raise FileNotFoundError(f"missing fixed validation split: {validation_split}")
    validation_pairs = _load_validation_split(validation_split)
    missing_validation_pairs = set(validation_pairs) - set(train_pairs)
    if missing_validation_pairs:
        raise ValueError(
            f"{len(missing_validation_pairs)} validation pairs are absent from the train split"
        )
    data_split = {
        "train": train_pairs,
        "val": validation_pairs,
        "test": list(data_split["test"]),
    }
    counts_before = {name: len(pairs) for name, pairs in data_split.items()}

    counts_after = {}
    failed_count = 0
    for split, pairs in data_split.items():
        arrays = {
            "lig_coords": [], "lig_one_hot": [], "lig_mask": [],
            "pocket_coords": [], "pocket_one_hot": [], "pocket_mask": [],
        }
        names = []
        structure_dir = output_dir / split
        structure_dir.mkdir(exist_ok=True)

        progress = tqdm(pairs, desc=f"{split}: 0 failed")
        for pocket_name, ligand_name in progress:
            pdbfile = raw_dir / pocket_name
            sdffile = raw_dir / ligand_name
            try:
                ligand_data, pocket_data = process_ligand_and_pocket(
                    pdbfile=pdbfile,
                    sdffile=sdffile,
                    atom_dict=atom_encoder,
                    pocket_encoder=pocket_encoder,
                    dist_cutoff=args.dist_cutoff,
                    ca_only=args.ca_only,
                )
            except (KeyError, AssertionError, FileNotFoundError, IndexError,
                    OSError, ValueError):
                failed_count += 1
                progress.set_description(f"{split}: {failed_count} failed total")
                continue

            sample_id = len(names)
            names.append(f"{pocket_name}_{ligand_name}")
            arrays["lig_coords"].append(ligand_data["lig_coords"])
            arrays["lig_one_hot"].append(ligand_data["lig_one_hot"])
            arrays["lig_mask"].append(np.full(
                len(ligand_data["lig_coords"]), sample_id, dtype=np.float64
            ))
            arrays["pocket_coords"].append(pocket_data["pocket_coords"])
            arrays["pocket_one_hot"].append(pocket_data["pocket_one_hot"])
            arrays["pocket_mask"].append(np.full(
                len(pocket_data["pocket_coords"]), sample_id, dtype=np.float64
            ))

            if split in {"val", "test"}:
                receptor_stem = pdbfile.stem.replace("_", "-")
                ligand_stem = (
                    receptor_stem + "_" + sdffile.stem.replace("_", "-")
                )
                shutil.copy2(pdbfile, structure_dir / f"{receptor_stem}.pdb")
                shutil.copy2(sdffile, structure_dir / f"{ligand_stem}.sdf")
                (structure_dir / f"{ligand_stem}.txt").write_text(
                    " ".join(pocket_data["pocket_ids"]), encoding="utf-8"
                )

        _save_split(output_dir / f"{split}.npz", arrays, names)
        counts_after[split] = len(names)

    with np.load(output_dir / "train.npz", allow_pickle=True) as train_data:
        train_smiles = compute_smiles(
            train_data["lig_coords"],
            train_data["lig_one_hot"],
            train_data["lig_mask"],
            list(atom_encoder),
        )
        n_nodes = get_n_nodes(
            train_data["lig_mask"], train_data["pocket_mask"], smooth_sigma=1.0
        )
        bonds1, bonds2, bonds3 = get_bond_length_arrays(atom_encoder)
        rm_lj = get_lennard_jones_rm(atom_encoder)
        atom_hist, pocket_hist = get_type_histograms(
            train_data["lig_one_hot"], train_data["pocket_one_hot"],
            atom_encoder, pocket_encoder,
        )
    np.save(output_dir / "train_smiles.npy", np.asarray(train_smiles))
    np.save(output_dir / "size_distribution.npy", n_nodes)

    summary = ["# SUMMARY", "", "# Before processing"]
    summary.extend(f"num_samples {key}: {value}" for key, value in counts_before.items())
    summary.extend(["", "# After processing"])
    summary.extend(f"num_samples {key}: {value}" for key, value in counts_after.items())
    summary.extend([
        "", "# Info",
        f"'atom_encoder': {atom_encoder}",
        f"'atom_decoder': {list(atom_encoder)}",
        f"'aa_encoder': {pocket_encoder}",
        f"'aa_decoder': {list(pocket_encoder)}",
        f"'bonds1': {bonds1.tolist()}",
        f"'bonds2': {bonds2.tolist()}",
        f"'bonds3': {bonds3.tolist()}",
        f"'lennard_jones_rm': {rm_lj.tolist()}",
        f"'atom_hist': {atom_hist}",
        f"'aa_hist': {pocket_hist}",
        f"'n_nodes': {n_nodes.tolist()}",
        "",
        f"failed_samples: {failed_count}",
    ])
    (output_dir / "summary.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print(f"Processed dataset: {output_dir}")
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "basedir", type=Path,
        help="Directory containing split_by_name.pt and crossdocked_pocket10/.",
    )
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument(
        "--no_H", action="store_true",
        help="Compatibility flag for the original no-hydrogen protocol.",
    )
    parser.add_argument("--ca_only", action="store_true")
    parser.add_argument("--dist_cutoff", type=float, default=8.0)
    parser.add_argument(
        "--val_split", type=Path, default=None,
        help="Fixed validation split (default: <basedir>/val_split.pt).",
    )
    return parser


if __name__ == "__main__":
    process_crossdock(build_parser().parse_args())
