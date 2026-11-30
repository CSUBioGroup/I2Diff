"""Build the 3M ligand-only Molecule3D pretraining dataset.

The output uses the memmap format consumed by ``Molecule3DMemmapDataset``.
Conversion is resumable and keeps only one molecule in memory at a time.
"""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import requests
from rdkit import Chem


FORMAT = "molecule3d_ligand_memmap_v1"
STATE_FILE = "conversion_state.json"
DATASET_URL = "https://datasets-server.huggingface.co/rows"
RANDOM_SPLIT_SIZES = {
    "train": 2_339_728,
    "validation": 779_903,
    "test": 779_895,
}
ATOM_ENCODER = {
    "C": 0, "N": 1, "O": 2, "S": 3, "B": 4,
    "Br": 5, "Cl": 6, "P": 7, "I": 8, "F": 9,
}
N_ATOM_TYPES = 11


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def normalize_molblock(mol_block):
    lines = mol_block.splitlines()
    count_idx = next(
        (i for i, line in enumerate(lines[:6]) if "V2000" in line), None)
    if count_idx is None:
        raise ValueError("missing V2000 counts line")
    while count_idx < 3:
        lines.insert(count_idx, "")
        count_idx += 1
    return "\n".join(lines) + "\n"


def convert_row(row, min_atoms, max_atoms):
    mol = Chem.MolFromMolBlock(
        normalize_molblock(row["sdf"]), sanitize=True, removeHs=False)
    if mol is None:
        raise ValueError("RDKit MolFromMolBlock failed")
    mol = Chem.RemoveHs(mol, sanitize=True)
    if mol.GetNumConformers() != 1:
        raise ValueError(
            f"expected one conformer, got {mol.GetNumConformers()}")

    n_atoms = mol.GetNumAtoms()
    if not min_atoms <= n_atoms <= max_atoms:
        raise ValueError(f"atom_count_out_of_range:{n_atoms}")

    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    unsupported = sorted(set(symbols) - set(ATOM_ENCODER))
    if unsupported:
        raise ValueError("unsupported_elements:" + ",".join(unsupported))

    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    if coords.shape != (n_atoms, 3) or not np.isfinite(coords).all():
        raise ValueError("invalid_coordinates")

    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if not smiles:
        raise ValueError("empty_canonical_smiles")
    return {
        "cid": int(row["cid"]),
        "smiles": smiles,
        "coords": coords,
        "atom_types": np.asarray(
            [ATOM_ENCODER[symbol] for symbol in symbols], dtype=np.uint8),
        "n_atoms": n_atoms,
    }


def fetch_page(split, offset, length, timeout, retries=5):
    params = {
        "dataset": "maomlab/Molecule3D",
        "config": "Molecule3D_random_split",
        "split": split,
        "offset": offset,
        "length": length,
    }
    error = None
    for attempt in range(retries):
        try:
            response = requests.get(DATASET_URL, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            error = exc
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(
        f"failed to fetch split={split} offset={offset}") from error


def stream_rows(args, start):
    global_base = 0
    for split in args.source_splits:
        split_size = RANDOM_SPLIT_SIZES[split]
        split_end = global_base + split_size
        if start >= split_end:
            global_base = split_end
            continue

        offset = max(0, start - global_base)
        while offset < split_size:
            global_idx = global_base + offset
            if global_idx >= args.max_scan:
                return
            length = min(args.page_size, split_size - offset)
            entries = fetch_page(
                split, offset, length, args.timeout).get("rows", [])
            if not entries:
                return
            for entry in entries:
                global_idx = global_base + offset
                if global_idx >= args.max_scan:
                    return
                yield global_idx, entry["row"], split
                offset += 1
        global_base = split_end
        start = global_base


def open_seen_db(path):
    database = sqlite3.connect(path)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("PRAGMA synchronous=NORMAL")
    database.execute(
        "CREATE TABLE IF NOT EXISTS seen ("
        "smiles TEXT PRIMARY KEY, seq INTEGER NOT NULL UNIQUE)")
    return database


def checkpoint(output_dir, state, handles, database):
    for handle in handles.values():
        handle.flush()
        os.fsync(handle.fileno())
    database.commit()
    state.update({
        "coords_bytes": handles["coords"].tell(),
        "types_bytes": handles["types"].tell(),
        "offsets_bytes": handles["offsets"].tell(),
        "cids_bytes": handles["cids"].tell(),
        "smiles_bytes": handles["smiles"].tell(),
        "failures_bytes": handles["failures"].tell(),
    })
    atomic_json(output_dir / STATE_FILE, state)


def truncate_to_state(output_dir, state, database):
    files = {
        "coords_bytes": "lig_coords.f32",
        "types_bytes": "lig_atom_types.u8",
        "offsets_bytes": "offsets.i64",
        "cids_bytes": "cids.i64",
        "smiles_bytes": "smiles.jsonl",
        "failures_bytes": "conversion_failures.csv",
    }
    for key, filename in files.items():
        with (output_dir / filename).open("a+b") as handle:
            handle.truncate(int(state[key]))
    database.execute(
        "DELETE FROM seen WHERE seq >= ?", (int(state["accepted"]),))
    database.commit()


def finalize(args, state):
    output_dir = args.output_dir
    n_samples = int(state["accepted"])
    offsets = np.fromfile(output_dir / "offsets.i64", dtype=np.int64)
    cids = np.fromfile(output_dir / "cids.i64", dtype=np.int64)
    if len(offsets) != n_samples + 1 or len(cids) != n_samples:
        raise RuntimeError("molecule index files do not match sample count")
    if int(offsets[-1]) != int(state["total_atoms"]):
        raise RuntimeError("final atom offset does not match atom count")

    np.save(output_dir / "offsets.npy", offsets)
    np.save(output_dir / "cids.npy", cids)
    permutation = np.random.default_rng(args.seed).permutation(
        n_samples).astype(np.int64, copy=False)
    n_train = int(round(n_samples * args.train_fraction))
    n_train = min(max(n_train, 1), n_samples - 1)
    train_indices = permutation[:n_train]
    val_indices = permutation[n_train:]
    np.save(output_dir / "train_indices.npy", train_indices)
    np.save(output_dir / "val_indices.npy", val_indices)

    train_sizes = offsets[train_indices + 1] - offsets[train_indices]
    histogram = np.bincount(
        train_sizes, minlength=args.max_atoms + 1).astype(np.float64)[:, None]
    np.save(output_dir / "size_distribution.npy", histogram)

    manifest = {
        "format": FORMAT,
        "source": "maomlab/Molecule3D",
        "source_config": "Molecule3D_random_split",
        "source_splits": args.source_splits,
        "samples": n_samples,
        "n_atoms": int(state["total_atoms"]),
        "n_atom_types": N_ATOM_TYPES,
        "coords_file": "lig_coords.f32",
        "coords_dtype": "float32",
        "atom_types_file": "lig_atom_types.u8",
        "atom_types_dtype": "uint8",
        "offsets_file": "offsets.npy",
        "cids_file": "cids.npy",
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "splits": {
            "train": {
                "indices_file": "train_indices.npy",
                "samples": n_train,
            },
            "val": {
                "indices_file": "val_indices.npy",
                "samples": n_samples - n_train,
            },
        },
        "filter": {
            "min_atoms": args.min_atoms,
            "max_atoms": args.max_atoms,
            "supported_elements": list(ATOM_ENCODER),
            "canonical_smiles_unique": True,
            "explicit_hydrogens_removed": True,
        },
        "processed_source_rows": int(state["processed"]),
        "failures_or_duplicates": int(state["failures"]),
    }
    atomic_json(output_dir / "memmap_manifest.json", manifest)
    state["complete"] = True
    atomic_json(output_dir / STATE_FILE, state)
    print(json.dumps(manifest, indent=2), flush=True)
    print("MOLECULE3D_MEMMAP_CONVERSION_OK", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare 3M unique Molecule3D ligands for I2Diff pretraining")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/molecule3d_pretrain_3m"))
    parser.add_argument("--limit", type=int, default=3_000_000)
    parser.add_argument("--train-fraction", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-scan", type=int, default=3_900_000)
    parser.add_argument("--min-atoms", type=int, default=2)
    parser.add_argument("--max-atoms", type=int, default=100)
    parser.add_argument(
        "--source-splits", default="train,validation,test",
        help="Comma-separated Molecule3D random-split order")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.limit < 2:
        raise ValueError("--limit must be at least 2")
    if not 0 < args.train_fraction < 1:
        raise ValueError("--train-fraction must be between 0 and 1")
    if not 1 <= args.page_size <= 100:
        raise ValueError("--page-size must be between 1 and 100")
    args.source_splits = [
        split.strip() for split in args.source_splits.split(",")
        if split.strip()
    ]
    if set(args.source_splits) - set(RANDOM_SPLIT_SIZES):
        raise ValueError("unknown Molecule3D source split")
    if len(set(args.source_splits)) != len(args.source_splits):
        raise ValueError("--source-splits contains duplicates")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / STATE_FILE
    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"resume state missing: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("complete"):
            print("Dataset conversion is already complete.")
            return
        if int(state["limit"]) != args.limit:
            raise ValueError("resume --limit differs from saved state")
        if state.get("source_splits") != args.source_splits:
            raise ValueError("resume --source-splits differs from saved state")
        database = open_seen_db(args.output_dir / "seen_smiles.sqlite3")
        truncate_to_state(args.output_dir, state, database)
    else:
        if any(args.output_dir.iterdir()):
            raise RuntimeError(
                f"output directory is not empty: {args.output_dir}; "
                "use --resume or choose another directory")
        database = open_seen_db(args.output_dir / "seen_smiles.sqlite3")
        state = {
            "format": FORMAT,
            "limit": args.limit,
            "processed": 0,
            "accepted": 0,
            "failures": 0,
            "total_atoms": 0,
            "source_splits": args.source_splits,
            "complete": False,
        }

    mode = "ab" if args.resume else "wb"
    handles = {
        "coords": (args.output_dir / "lig_coords.f32").open(mode),
        "types": (args.output_dir / "lig_atom_types.u8").open(mode),
        "offsets": (args.output_dir / "offsets.i64").open(mode),
        "cids": (args.output_dir / "cids.i64").open(mode),
        "smiles": (args.output_dir / "smiles.jsonl").open(mode),
        "failures": (args.output_dir / "conversion_failures.csv").open(mode),
    }
    if not args.resume:
        handles["offsets"].write(np.asarray([0], dtype=np.int64).tobytes())
        handles["failures"].write(b"source_row,cid,reason\n")
        checkpoint(args.output_dir, state, handles, database)

    started = time.time()
    accepted_at_start = int(state["accepted"])
    try:
        for row_idx, row, source_split in stream_rows(
                args, int(state["processed"])):
            if int(state["accepted"]) >= args.limit:
                break
            state["processed"] = row_idx + 1
            try:
                item = convert_row(row, args.min_atoms, args.max_atoms)
                try:
                    database.execute(
                        "INSERT INTO seen(smiles, seq) VALUES (?, ?)",
                        (item["smiles"], int(state["accepted"])))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("duplicate_canonical_smiles") from exc

                handles["coords"].write(item["coords"].tobytes(order="C"))
                handles["types"].write(item["atom_types"].tobytes(order="C"))
                handles["cids"].write(
                    np.asarray([item["cid"]], dtype=np.int64).tobytes())
                handles["smiles"].write(
                    (json.dumps(item["smiles"]) + "\n").encode("utf-8"))
                state["total_atoms"] += int(item["n_atoms"])
                handles["offsets"].write(
                    np.asarray(
                        [state["total_atoms"]], dtype=np.int64).tobytes())
                state["accepted"] += 1
            except Exception as exc:
                state["failures"] += 1
                reason = str(exc).replace("\n", " ").replace(",", ";")
                handles["failures"].write(
                    f"{row_idx},{row.get('cid', '')},{reason}\n".encode("utf-8"))

            if (int(state["processed"]) % args.checkpoint_every == 0 or
                    int(state["accepted"]) >= args.limit):
                checkpoint(args.output_dir, state, handles, database)
                elapsed = max(time.time() - started, 1e-6)
                rate = (int(state["accepted"]) - accepted_at_start) / elapsed
                print(
                    f"processed={state['processed']} split={source_split} "
                    f"accepted={state['accepted']}/{args.limit} "
                    f"failed={state['failures']} accepted_per_sec={rate:.2f}",
                    flush=True)
    except BaseException:
        checkpoint(args.output_dir, state, handles, database)
        raise
    finally:
        for handle in handles.values():
            handle.close()
        database.close()

    if int(state["accepted"]) != args.limit:
        raise RuntimeError(
            f"source exhausted after {state['processed']} rows: collected "
            f"{state['accepted']}/{args.limit} valid unique molecules")
    finalize(args, state)


if __name__ == "__main__":
    main()
