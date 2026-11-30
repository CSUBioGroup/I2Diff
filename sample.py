"""Generate processed ligands for CrossDocked or POKMOL pockets."""

import argparse
from collections import Counter
import random
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from tqdm import tqdm

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--test_dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument( "--dataset", choices=("crossdocked", "pokmol"), required=True)
    parser.add_argument("--test_list", type=Path, default=None)
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--cfg_scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_test_files(test_dir, test_list=None):
    files = sorted(test_dir.glob("[!.]*.sdf"))
    if test_list is None:
        return files
    selected = {
        item.strip()
        for item in test_list.read_text(encoding="utf-8").replace("\n", ",").split(",")
        if item.strip()
    }
    return [path for path in files if path.stem in selected]


def load_model(checkpoint, device, cfg_scale):
    from models.i2diff import LigandPocketDDPM
    from models.checkpoint import load_lightning_model

    model = load_lightning_model(
        LigandPocketDDPM, checkpoint, map_location=device).to(device)
    model.eval()
    model.cfg_guidance_enabled = True
    model.cfg_guidance_scale = cfg_scale
    return model


def pocket_definition(sdf_file, dataset):
    ligand_name = sdf_file.stem
    receptor_name = ligand_name.split("_", 1)[0]
    pdb_file = sdf_file.parent / f"{receptor_name}.pdb"
    if dataset == "pokmol":
        return pdb_file, {"ref_ligand": str(sdf_file)}
    pocket_file = sdf_file.parent / f"{ligand_name}.txt"
    return pdb_file, {
        "pocket_ids": pocket_file.read_text(encoding="utf-8").split()
    }


def sample_pocket(model, sdf_file, dataset, n_samples, batch_size, timesteps):
    from utils.chemistry import process_molecule

    pdb_file, definition = pocket_definition(sdf_file, dataset)
    processed_molecules = []
    attempted = 0
    minimum_batches = (n_samples + batch_size - 1) // batch_size

    for _ in range(max(10, 2 * minimum_batches)):
        if len(processed_molecules) >= n_samples:
            break
        generated = model.generate_ligands(
            pdb_file=pdb_file,
            n_samples=batch_size,
            num_nodes_lig=None,
            sanitize=False,
            largest_frag=False,
            relax_iter=0,
            timesteps=timesteps,
            **definition,
        )
        attempted += batch_size
        for molecule in generated:
            processed = process_molecule(
                molecule,
                add_hydrogens=False,
                sanitize=True,
                relax_iter=0,
                largest_frag=True,
            )
            if processed is not None:
                processed_molecules.append(processed)

    return processed_molecules[:n_samples], attempted


def optimize_pose(molecule):
    work = Chem.Mol(molecule)
    output = Chem.Mol(molecule)
    if work.GetNumConformers() != 1:
        return None
    if not AllChem.UFFHasAllMoleculeParams(work):
        return None

    force_field = AllChem.UFFGetMoleculeForceField(work, confId=0)
    if force_field is None:
        return None
    for atom_index in range(work.GetNumAtoms()):
        force_field.UFFAddPositionConstraint(atom_index, 0.1, 1000.0)
    force_field.Initialize()
    if force_field.Minimize(maxIts=200) != 0:
        return None

    coordinates = np.asarray(work.GetConformer().GetPositions(), dtype=float)
    if not np.isfinite(coordinates).all():
        return None
    conformer = output.GetConformer()
    for atom_index, xyz in enumerate(coordinates):
        conformer.SetAtomPosition(atom_index, Point3D(*map(float, xyz)))
    return output


def optimize_file(input_file, output_file):
    supplier = Chem.SDMolSupplier(
        str(input_file), sanitize=True, removeHs=False, strictParsing=True
    )
    molecules = []
    failures = Counter()
    for molecule in supplier:
        if molecule is None:
            failures["invalid_sdf"] += 1
            continue
        try:
            optimized = optimize_pose(molecule)
        except Exception as exc:
            failures[type(exc).__name__] += 1
            continue
        if optimized is not None:
            molecules.append(optimized)
        else:
            failures["optimization_failed"] += 1

    if output_file.exists():
        output_file.unlink()
    if molecules:
        with Chem.SDWriter(str(output_file)) as writer:
            writer.SetKekulize(False)
            for molecule in molecules:
                writer.write(molecule)
    return len(molecules), len(supplier), dict(failures)


def optimized_name(processed_file, dataset):
    stem = processed_file.stem
    if dataset == "crossdocked":
        stem = stem.split("_", 1)[0]
    elif stem.endswith("_gen"):
        stem = stem[:-4]
    return f"{stem}.sdf"


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.n_samples < 1 or args.batch_size < 1:
        parser.error("--n_samples and --batch_size must be positive")

    set_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device, args.cfg_scale)
    processed_dir = args.outdir / "processed"
    optimized_dir = args.outdir / "optimized"
    processed_dir.mkdir(parents=True, exist_ok=True)
    optimized_dir.mkdir(parents=True, exist_ok=True)

    import utils

    processed_files = []
    for sdf_file in tqdm(
        load_test_files(args.test_dir, args.test_list),
        desc="Sampling pockets",
    ):
        molecules, attempted = sample_pocket(
            model,
            sdf_file,
            args.dataset,
            args.n_samples,
            args.batch_size,
            args.timesteps,
        )
        output_file = processed_dir / f"{sdf_file.stem}_gen.sdf"
        utils.write_sdf_file(output_file, molecules)
        processed_files.append(output_file)
        print(
            f"{sdf_file.stem}: attempted={attempted} "
            f"processed={len(molecules)}"
        )

    for input_file in tqdm(processed_files, desc="UFF relaxation"):
        output_file = optimized_dir / optimized_name(input_file, args.dataset)
        saved, total, failures = optimize_file(input_file, output_file)
        print(
            f"{input_file.name}: optimized={saved}/{total} "
            f"failures={failures}"
        )


if __name__ == "__main__":
    main()
