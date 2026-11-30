"""Prepare the 32 POKMOL-3D receptor-ligand pairs for I2Diff sampling."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "pokmol_raw" / "Targets"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "pokmol_input_noH"

TARGETS = (
    "5HT2A", "AR", "BCL2", "Beta2AR", "BRAF", "BRD4", "BTK", "CDK9",
    "DPP4", "DRD2", "EGFR", "ERK2", "EZH2", "FXR", "HDAC1", "HER2",
    "HIV", "IDO1", "JAK1", "LSD1", "LXRB", "M2", "MGLU5", "MMP8",
    "NAMPT", "PDE4", "PI3K", "PPAR", "PRMT5", "ROCK1", "RXR", "SRC",
)

STANDARD_AMINO_ACIDS = {
    "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU",
    "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
}


def pdb_element(line):
    element = line[76:78].strip().upper()
    if element:
        return element
    atom_name = line[12:16].strip().lstrip("0123456789")
    return atom_name[:1].upper()


def prepare_receptor(source, destination):
    kept_atoms = 0
    removed_hydrogens = 0
    excluded_hetatm = Counter()
    output_lines = [f"HEADER    POKMOL3D MODEL INPUT {destination.stem}"]

    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        record = line[:6].strip()
        if record == "HETATM":
            excluded_hetatm[line[17:20].strip() or "UNKNOWN"] += 1
            continue
        if record != "ATOM":
            continue
        residue = line[17:20].strip()
        if residue not in STANDARD_AMINO_ACIDS:
            raise ValueError(f"Unsupported ATOM residue {residue!r} in {source}")
        if pdb_element(line) in {"H", "D"}:
            removed_hydrogens += 1
            continue
        output_lines.append(line)
        kept_atoms += 1

    if kept_atoms == 0:
        raise ValueError(f"No protein heavy atoms found in {source}")
    output_lines.append("END")
    destination.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    return kept_atoms, removed_hydrogens, excluded_hetatm


def prepare_ligand(source, destination):
    molecules = [
        molecule
        for molecule in Chem.SDMolSupplier(
            str(source), sanitize=True, removeHs=False
        )
        if molecule is not None
    ]
    if len(molecules) != 1:
        raise ValueError(
            f"Expected one valid molecule in {source}, found {len(molecules)}"
        )

    molecule = molecules[0]
    original_atoms = molecule.GetNumAtoms()
    original_hydrogens = sum(
        atom.GetAtomicNum() == 1 for atom in molecule.GetAtoms()
    )
    molecule = Chem.RemoveHs(molecule, sanitize=True)
    if molecule.GetNumConformers() != 1:
        raise ValueError(f"Expected one 3D conformer in {source}")

    writer = Chem.SDWriter(str(destination))
    writer.write(molecule)
    writer.close()
    return original_atoms, original_hydrogens, molecule.GetNumAtoms()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DEFAULT_SOURCE,
        help="Directory containing the 32 POKMOL-3D target subdirectories.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Output directory (default: data/pokmol_input_noH).",
    )
    return parser


def main():
    args = build_parser().parse_args()
    source_root = args.source.resolve()
    output_root = args.output.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"POKMOL-3D source directory not found: {source_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for target_id, target in enumerate(TARGETS):
        target_dir = source_root / target
        pdb_files = sorted(target_dir.glob("*.pdb"))
        sdf_files = sorted(target_dir.glob("*.sdf"))
        if len(pdb_files) != 1 or len(sdf_files) != 1:
            raise ValueError(
                f"Expected one PDB and one SDF for target {target_id} {target}; "
                f"found {len(pdb_files)} PDB and {len(sdf_files)} SDF"
            )

        output_pdb = output_root / f"{target_id}.pdb"
        output_sdf = output_root / f"{target_id}_{target}.sdf"
        protein_atoms, protein_h, excluded_hetatm = prepare_receptor(
            pdb_files[0], output_pdb
        )
        ligand_atoms, ligand_h, ligand_heavy = prepare_ligand(
            sdf_files[0], output_sdf
        )
        rows.append({
            "target_id": target_id,
            "target": target,
            "source_pdb": pdb_files[0].name,
            "source_sdf": sdf_files[0].name,
            "output_pdb": output_pdb.name,
            "output_sdf": output_sdf.name,
            "protein_heavy_atoms": protein_atoms,
            "protein_h_removed": protein_h,
            "ligand_atoms_before": ligand_atoms,
            "ligand_h_removed": ligand_h,
            "ligand_heavy_atoms": ligand_heavy,
            "excluded_hetatm": ";".join(
                f"{name}:{count}"
                for name, count in sorted(excluded_hetatm.items())
            ),
        })

    manifest = output_root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Prepared {len(rows)} targets in {output_root}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
