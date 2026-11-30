"""Fragment linking, merging, and growing with the I2Diff checkpoint."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from Bio.PDB import PDBParser
from rdkit import Chem
from torch_scatter import scatter_mean

import utils
from models.i2diff import LigandPocketDDPM
from utils.chemistry import build_molecule, process_molecule
from models.checkpoint import load_lightning_model
from utils.constants import FLOAT_TYPE


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pdbfile", type=Path, required=True)
    parser.add_argument("--ref_ligand", required=True)
    parser.add_argument("--fix_atoms", nargs="+", required=True)
    parser.add_argument("--outfile", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=20)
    parser.add_argument("--add_n_nodes", type=int)
    parser.add_argument("--center", choices=("ligand", "pocket"), default="ligand")
    parser.add_argument("--resamplings", type=int, default=20)
    parser.add_argument("--timesteps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--relax", action="store_true")
    parser.add_argument("--save_traj", action="store_true")
    return parser


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def prepare_from_sdf_files(sdf_files, atom_encoder):
    coordinates = []
    atom_types = []
    for sdf_file in sdf_files:
        molecule = Chem.SDMolSupplier(
            str(sdf_file), sanitize=False, removeHs=False)[0]
        if molecule is None or molecule.GetNumConformers() != 1:
            raise ValueError(f"Cannot read one 3D molecule from {sdf_file}")
        coordinates.append(torch.from_numpy(
            molecule.GetConformer().GetPositions()).to(FLOAT_TYPE))
        indices = torch.tensor([
            atom_encoder[atom.GetSymbol()] for atom in molecule.GetAtoms()
        ])
        atom_types.append(F.one_hot(indices, num_classes=len(atom_encoder)))
    return torch.cat(coordinates), torch.cat(atom_types)


def prepare_from_pdb_atoms(atoms, atom_encoder):
    coordinates = torch.tensor(
        np.asarray([atom.get_coord() for atom in atoms]), dtype=FLOAT_TYPE)
    indices = torch.tensor([
        atom_encoder[atom.element.capitalize()] for atom in atoms
    ])
    return coordinates, F.one_hot(indices, num_classes=len(atom_encoder))


def prepare_substructure(ref_ligand, fixed_items, pdb_model, atom_encoder):
    fixed_paths = [Path(item) for item in fixed_items]
    if all(path.suffix.lower() == ".sdf" for path in fixed_paths):
        return prepare_from_sdf_files(fixed_paths, atom_encoder)

    chain, residue = ref_ligand.split(":")
    ligand = utils.get_residue_with_resi(pdb_model[chain], int(residue))
    names = set(fixed_items)
    atoms = [atom for atom in ligand.get_atoms() if atom.get_name() in names]
    return prepare_from_pdb_atoms(atoms, atom_encoder)


def inpaint_ligand(model, pdb_file, ref_ligand, fixed_items, n_samples,
                   add_n_nodes, center, resamplings, timesteps, cfg_scale,
                   sanitize, relax, save_traj):
    if save_traj and n_samples != 1:
        raise ValueError("--save_traj requires --n_samples 1")

    pdb_model = PDBParser(QUIET=True).get_structure("", pdb_file)[0]
    residues = utils.get_pocket_from_ligand(pdb_model, ref_ligand)
    pocket = model.prepare_pocket(residues, repeats=n_samples)

    fixed_coordinates, fixed_types = prepare_substructure(
        ref_ligand, fixed_items, pdb_model, model.lig_type_encoder)
    fixed_coordinates = fixed_coordinates.to(model.device)
    fixed_types = fixed_types.to(model.device)
    n_fixed = len(fixed_coordinates)

    if add_n_nodes is None:
        ligand_sizes = model.ddpm.size_distribution.sample_conditional(
            n1=None, n2=pocket["size"])
        ligand_sizes = torch.clamp(ligand_sizes, min=n_fixed)
    else:
        ligand_sizes = torch.full(
            (n_samples,), n_fixed + add_n_nodes, dtype=torch.long)

    ligand_mask = utils.num_nodes_to_batch_mask(
        n_samples, ligand_sizes, model.device)
    ligand = {
        "x": torch.zeros(
            (len(ligand_mask), model.x_dims),
            device=model.device, dtype=FLOAT_TYPE),
        "one_hot": torch.zeros(
            (len(ligand_mask), model.atom_nf),
            device=model.device, dtype=FLOAT_TYPE),
        "size": ligand_sizes,
        "mask": ligand_mask,
    }
    ligand_fixed = torch.zeros_like(ligand_mask)

    for sample_index in range(n_samples):
        fixed_indices = torch.where(ligand_mask == sample_index)[0][:n_fixed]
        ligand["x"][fixed_indices] = fixed_coordinates
        ligand["one_hot"][fixed_indices] = fixed_types.to(
            dtype=ligand["one_hot"].dtype, device=model.device)
        ligand_fixed[fixed_indices] = 1

    pocket_com_before = scatter_mean(pocket["x"], pocket["mask"], dim=0)
    frames = timesteps if save_traj else 1
    cfg = {"enabled": True, "scale": cfg_scale}
    xh_ligand, xh_pocket, ligand_mask, pocket_mask = model.ddpm.inpaint(
        ligand, pocket, ligand_fixed, center=center,
        resamplings=resamplings, timesteps=timesteps,
        return_frames=frames, cfg_params=cfg)

    if save_traj:
        xh_ligand = utils.reverse_tensor(xh_ligand)
        xh_pocket = utils.reverse_tensor(xh_pocket)
        ligand_mask = torch.arange(
            xh_ligand.size(0), device=model.device
        ).repeat_interleave(len(ligand_mask))
        pocket_mask = torch.arange(
            xh_pocket.size(0), device=model.device
        ).repeat_interleave(len(pocket_mask))
        xh_ligand = xh_ligand.reshape(-1, xh_ligand.size(2))
        xh_pocket = xh_pocket.reshape(-1, xh_pocket.size(2))

    pocket_com_after = scatter_mean(
        xh_pocket[:, :model.x_dims], pocket_mask, dim=0)
    shift = pocket_com_before - pocket_com_after
    xh_pocket[:, :model.x_dims] += shift[pocket_mask]
    xh_ligand[:, :model.x_dims] += shift[ligand_mask]

    coordinates = xh_ligand[:, :model.x_dims].detach().cpu()
    atom_types = xh_ligand[:, model.x_dims:].argmax(1).detach().cpu()
    ligand_mask = ligand_mask.detach().cpu()
    molecules = []
    for molecule_data in zip(
        utils.batch_to_list(coordinates, ligand_mask),
        utils.batch_to_list(atom_types, ligand_mask),
    ):
        molecule = build_molecule(
            *molecule_data, model.dataset_info, add_coords=True)
        molecule = process_molecule(
            molecule, add_hydrogens=False,
            sanitize=False if save_traj else sanitize,
            relax_iter=0 if save_traj else (200 if relax else 0),
            largest_frag=False)
        if molecule is not None:
            molecules.append(molecule)
    return molecules


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_lightning_model(
        LigandPocketDDPM, args.checkpoint, map_location=device).to(device)
    model.eval()

    molecules = inpaint_ligand(
        model=model,
        pdb_file=args.pdbfile,
        ref_ligand=args.ref_ligand,
        fixed_items=args.fix_atoms,
        n_samples=args.n_samples,
        add_n_nodes=args.add_n_nodes,
        center=args.center,
        resamplings=args.resamplings,
        timesteps=args.timesteps,
        cfg_scale=args.cfg_scale,
        sanitize=args.sanitize,
        relax=args.relax,
        save_traj=args.save_traj,
    )
    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    utils.write_sdf_file(args.outfile, molecules)
    print(f"Saved {len(molecules)} molecules to {args.outfile}")


if __name__ == "__main__":
    main()
