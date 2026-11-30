"""Precompute per-molecule UFF strain energies for Table 1."""

import argparse
import csv
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

from evaluation.metrics import calculate_strain_energy


FIELDS = [
    "model", "pocket_id", "molecule_index", "source_file", "status", "error",
    "strain_energy", "local_uff_energy", "global_min_uff_energy",
    "local_converged", "global_best_converged", "n_global_candidates",
    "num_confs", "max_displacement", "constraint_force", "max_iters", "seed",
]


def stable_seed(base_seed, model, pocket_id, molecule_index):
    token = f"{model}|{pocket_id}|{molecule_index}".encode("utf-8")
    return (base_seed + zlib.crc32(token)) % 2147483647


def evaluate_job(job):
    metadata, molecule_binary, parameters = job
    try:
        molecule = Chem.Mol(molecule_binary)
        Chem.SanitizeMol(molecule)
        result = calculate_strain_energy(molecule, **parameters)
        return metadata | {"status": "evaluated", "error": ""} | result
    except Exception as exc:
        return metadata | {
            "status": "failed", "error": f"{type(exc).__name__}: {exc}",
            "strain_energy": "", "local_uff_energy": "",
            "global_min_uff_energy": "", "local_converged": "",
            "global_best_converged": "", "n_global_candidates": 0,
        }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Directory containing one multi-molecule SDF per pocket.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Per-molecule strain CSV read later by evaluate.py.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-confs", type=int, default=50)
    parser.add_argument("--max-displacement", type=float, default=0.1)
    parser.add_argument("--constraint-force", type=float, default=100000.0)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-pockets", type=int)
    parser.add_argument("--max-molecules-per-pocket", type=int)
    return parser


def main():
    args = build_parser().parse_args()
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    if args.workers < 1 or args.num_confs < 1 or args.max_iters < 1:
        raise ValueError("workers, num-confs, and max-iters must be positive")

    sdf_files = sorted(model_dir.glob("*.sdf"))
    if args.max_pockets is not None:
        sdf_files = sdf_files[:args.max_pockets]
    if not sdf_files:
        raise ValueError(f"No SDF files found in {model_dir}")

    existing_keys = set()
    output_exists = args.output.is_file()
    if output_exists and not args.resume:
        raise FileExistsError(f"Output exists; use --resume: {args.output}")
    if output_exists:
        with args.output.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["model"] != args.model_name:
                    raise ValueError("Existing strain CSV has a different model name")
                if (
                    int(row["num_confs"]) != args.num_confs
                    or float(row["max_displacement"]) != args.max_displacement
                    or float(row["constraint_force"]) != args.constraint_force
                    or int(row["max_iters"]) != args.max_iters
                ):
                    raise ValueError("Existing strain CSV uses different parameters")
                existing_keys.add((row["pocket_id"], int(row["molecule_index"])))

    parameters = {
        "num_confs": args.num_confs,
        "max_displacement": args.max_displacement,
        "constraint_force": args.constraint_force,
        "max_iters": args.max_iters,
    }
    jobs = []
    RDLogger.DisableLog("rdApp.*")
    for sdf_file in sdf_files:
        supplier = Chem.SDMolSupplier(
            str(sdf_file), sanitize=False, removeHs=False, strictParsing=True
        )
        for molecule_index, molecule in enumerate(supplier):
            if (args.max_molecules_per_pocket is not None
                    and molecule_index >= args.max_molecules_per_pocket):
                break
            key = (sdf_file.stem, molecule_index)
            if key in existing_keys:
                continue
            seed = stable_seed(
                args.seed, args.model_name, sdf_file.stem, molecule_index
            )
            metadata = {
                "model": args.model_name,
                "pocket_id": sdf_file.stem,
                "molecule_index": molecule_index,
                "source_file": sdf_file.name,
                "num_confs": args.num_confs,
                "max_displacement": args.max_displacement,
                "constraint_force": args.constraint_force,
                "max_iters": args.max_iters,
                "seed": seed,
            }
            if molecule is None:
                jobs.append((metadata, None, parameters | {"seed": seed}))
            else:
                jobs.append((metadata, molecule.ToBinary(), parameters | {"seed": seed}))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if output_exists else "w"
    with args.output.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not output_exists:
            writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for completed, row in enumerate(executor.map(evaluate_job, jobs), 1):
                writer.writerow({field: row.get(field, "") for field in FIELDS})
                if completed % 100 == 0:
                    handle.flush()
                    print(f"Strain energy: {completed}/{len(jobs)}", flush=True)

    print(f"Strain records: {len(existing_keys) + len(jobs)}")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
