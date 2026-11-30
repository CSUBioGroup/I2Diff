"""Evaluate the I2Diff Table 1 metrics on generated pocket SDF files."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from evaluation.metrics import (
    IntramolecularGeometry,
    StericCompatibility,
    summarize_strain,
)


OUTPUT_COLUMNS = [
    "Model",
    "Mean clashes",
    "Clash P50",
    "Clash P95",
    "Strain P25",
    "Strain P50",
    "Strain P75",
    "Bond length (%)",
    "Bond angle (%)",
    "No internal clash (%)",
    "Aromatic planarity (%)",
    "Double-bond planarity (%)",
]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Directory containing one multi-molecule SDF per pocket.")
    parser.add_argument("--model-name", required=True,
                        help="Label written to the Model column.")
    parser.add_argument("--receptor-dir", type=Path, required=True,
                        help="Directory containing <pocket_id>.pdb receptors.")
    parser.add_argument("--strain-csv", type=Path, required=True,
                        help="CSV produced by evaluation/strain_energy.py.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-pockets", type=int)
    parser.add_argument("--max-molecules-per-pocket", type=int)
    return parser


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_molecule(molecule):
    if molecule is None:
        raise ValueError("SDF parsing failed")
    molecule = Chem.Mol(molecule)
    Chem.SanitizeMol(molecule)
    if not molecule.GetNumConformers() or not molecule.GetConformer().Is3D():
        raise ValueError("Molecule has no 3D conformer")
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise ValueError("Molecule has non-finite coordinates")
    return molecule


def read_strain(path, model_name, expected_keys):
    values = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model_name:
                continue
            key = (row["pocket_id"], int(row["molecule_index"]))
            if key in values:
                raise ValueError(f"Duplicate strain record: {key}")
            values[key] = (
                float(row["strain_energy"])
                if row["status"] == "evaluated" and row["strain_energy"]
                else None
            )
    missing = expected_keys - values.keys()
    if missing:
        examples = sorted(missing)[:3]
        raise ValueError(
            f"Strain CSV is missing {len(missing)} input molecules; examples={examples}"
        )
    return [values[key] for key in sorted(expected_keys)]


def main():
    args = build_parser().parse_args()
    model_dir = args.model_dir.resolve()
    receptor_dir = args.receptor_dir.resolve()
    strain_csv = args.strain_csv.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    if not receptor_dir.is_dir():
        raise FileNotFoundError(f"Receptor directory does not exist: {receptor_dir}")
    if not strain_csv.is_file():
        raise FileNotFoundError(f"Strain CSV does not exist: {strain_csv}")

    sdf_files = sorted(model_dir.glob("*.sdf"))
    if args.max_pockets is not None:
        sdf_files = sdf_files[:args.max_pockets]
    if not sdf_files:
        raise ValueError(f"No SDF files found in {model_dir}")
    receptors = {
        sdf_file: receptor_dir / f"{sdf_file.stem}.pdb"
        for sdf_file in sdf_files
    }
    missing_receptors = [path for path in receptors.values() if not path.is_file()]
    if missing_receptors:
        raise FileNotFoundError(
            f"Missing {len(missing_receptors)} exact-name receptors; "
            f"first={missing_receptors[0]}"
        )

    input_hashes = {path: digest(path) for path in sdf_files}
    clashes = StericCompatibility(clash_tolerance=0.5)
    geometry = IntramolecularGeometry()
    clash_counts = []
    geometry_results = []
    molecule_keys = set()
    posecheck_failures = 0
    posebusters_failures = 0
    RDLogger.DisableLog("rdApp.*")

    for pocket_number, sdf_file in enumerate(sdf_files, 1):
        posecheck = clashes.prepare_protein(receptors[sdf_file])
        official_verified = False
        supplier = Chem.SDMolSupplier(
            str(sdf_file), sanitize=False, removeHs=False, strictParsing=True
        )
        for molecule_index, raw_molecule in enumerate(supplier):
            if (args.max_molecules_per_pocket is not None
                    and molecule_index >= args.max_molecules_per_pocket):
                break
            key = (sdf_file.stem, molecule_index)
            molecule_keys.add(key)
            try:
                molecule = prepare_molecule(raw_molecule)
                count = clashes.calculate_clash_count(
                    posecheck, molecule, verify_official=not official_verified
                )
                official_verified = True
            except Exception as exc:
                count = None
                posecheck_failures += 1
                print(f"[PoseCheck] {key}: {type(exc).__name__}: {exc}")
            clash_counts.append(count)

            try:
                molecule = prepare_molecule(raw_molecule)
                result = geometry.evaluate_molecule(molecule)
            except Exception as exc:
                result = {test: None for test in geometry.TESTS}
                posebusters_failures += 1
                print(f"[PoseBusters] {key}: {type(exc).__name__}: {exc}")
            geometry_results.append(result)
        print(f"Pockets: {pocket_number}/{len(sdf_files)}", flush=True)

    strain_values = read_strain(strain_csv, args.model_name, molecule_keys)
    clash_summary = clashes.summarize(clash_counts)
    strain_summary = summarize_strain(strain_values)
    geometry_summary = geometry.summarize(geometry_results)

    row = {
        "Model": args.model_name,
        "Mean clashes": clash_summary["mean"],
        "Clash P50": clash_summary["p50"],
        "Clash P95": clash_summary["p95"],
        "Strain P25": strain_summary["p25"],
        "Strain P50": strain_summary["p50"],
        "Strain P75": strain_summary["p75"],
        "Bond length (%)": geometry_summary["bond_lengths_within_bounds"],
        "Bond angle (%)": geometry_summary["bond_angles_within_bounds"],
        "No internal clash (%)": geometry_summary["no_internal_clash"],
        "Aromatic planarity (%)": geometry_summary["aromatic_flatness_passes"],
        "Double-bond planarity (%)": geometry_summary["double_bond_flatness_passes"],
    }
    formatted = {
        column: row[column] if column == "Model" else f"{row[column]:.2f}"
        for column in OUTPUT_COLUMNS
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "table1_metrics.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerow(formatted)

    if any(digest(path) != expected for path, expected in input_hashes.items()):
        raise RuntimeError("An input SDF changed during evaluation")
    print(
        f"Molecules={len(molecule_keys)}; "
        f"PoseCheck evaluated={clash_summary['n_evaluated']} failed={posecheck_failures}; "
        f"Strain evaluated={strain_summary['n_evaluated']}; "
        f"PoseBusters failures={posebusters_failures}"
    )
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
