import warnings

import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdForceFieldHelpers import UFFOptimizeMolecule, UFFHasAllMoleculeParams
try:
    import openbabel
except ImportError:
    # EDM reconstruction does not require OpenBabel.
    openbabel = None

import utils
from utils.constants import bonds1, bonds2, bonds3, margin1, margin2, margin3, \
    bond_dict, allowed_bonds


def get_bond_order(atom1, atom2, distance):
    distance = 100 * distance

    if atom1 in bonds3 and atom2 in bonds3[atom1] and distance < bonds3[atom1][atom2] + margin3:
        return 3

    if atom1 in bonds2 and atom2 in bonds2[atom1] and distance < bonds2[atom1][atom2] + margin2:
        return 2

    if atom1 in bonds1 and atom2 in bonds1[atom1] and distance < bonds1[atom1][atom2] + margin1:
        return 1

    return 0


def get_bond_order_batch(atoms1, atoms2, distances, dataset_info):
    if isinstance(atoms1, np.ndarray):
        atoms1 = torch.from_numpy(atoms1)
    if isinstance(atoms2, np.ndarray):
        atoms2 = torch.from_numpy(atoms2)
    if isinstance(distances, np.ndarray):
        distances = torch.from_numpy(distances)

    distances = 100 * distances

    bonds1 = torch.tensor(dataset_info['bonds1'], device=atoms1.device)
    bonds2 = torch.tensor(dataset_info['bonds2'], device=atoms1.device)
    bonds3 = torch.tensor(dataset_info['bonds3'], device=atoms1.device)

    bond_types = torch.zeros_like(atoms1)

    bond_types[distances < bonds1[atoms1, atoms2] + margin1] = 1

    bond_types[distances < bonds2[atoms1, atoms2] + margin2] = 2

    bond_types[distances < bonds3[atoms1, atoms2] + margin3] = 3

    return bond_types


def make_mol_openbabel(positions, atom_types, atom_decoder):
    """
    Build an RDKit molecule using openbabel for creating bonds
    Args:
        positions: N x 3
        atom_types: N
        atom_decoder: maps indices to atom types
    Returns:
        rdkit molecule
    """
    if openbabel is None:
        raise ImportError(
            "OpenBabel reconstruction was requested, but the Python "
            "'openbabel' package is not installed. Use use_openbabel=False "
            "for the native DiffSBDD/EDM distance-based bond builder.")

    from pathlib import Path
    import uuid
    atom_types = [atom_decoder[x] for x in atom_types]

    TEMP_DIR = Path("./tmp_files")
    TEMP_DIR.mkdir(exist_ok=True)

    tmp_xyz_path = TEMP_DIR / f"tmp_{uuid.uuid4().hex}.xyz"
    tmp_sdf_path = TEMP_DIR / f"tmp_{uuid.uuid4().hex}.sdf"

    utils.write_xyz_file(positions, atom_types, str(tmp_xyz_path))

    obConversion = openbabel.OBConversion()
    obConversion.SetInAndOutFormats("xyz", "sdf")
    ob_mol = openbabel.OBMol()
    if not obConversion.ReadFile(ob_mol, str(tmp_xyz_path)):
        warnings.warn('OpenBabel failed to read XYZ. Returning None.')
        return None
    if not obConversion.WriteFile(ob_mol, str(tmp_sdf_path)):
        warnings.warn('OpenBabel failed to write SDF. Returning None.')
        return None

    suppl = Chem.SDMolSupplier(str(tmp_sdf_path), sanitize=False)
    if len(suppl) == 0 or suppl[0] is None:
        warnings.warn('RDKit failed to read OpenBabel SDF. Returning None.')
        return None
    tmp_mol = suppl[0]
    if tmp_mol.GetNumConformers() == 0:
        warnings.warn('OpenBabel molecule has no conformer. Returning None.')
        return None

    mol = Chem.RWMol()
    for atom in tmp_mol.GetAtoms():
        mol.AddAtom(Chem.Atom(atom.GetSymbol()))
    mol.AddConformer(tmp_mol.GetConformer(0))

    for bond in tmp_mol.GetBonds():
        mol.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetBondType())

    return mol

def make_mol_edm(positions, atom_types, dataset_info, add_coords):
    """
    Equivalent to EDM's way of building RDKit molecules
    """
    n = len(positions)

    # (X, A, E): atom_types, adjacency matrix, edge_types
    # X: N (int)
    # A: N x N (bool) -> (binary adjacency matrix)
    # E: N x N (int) -> (bond type, 0 if no bond)
    pos = positions.unsqueeze(0)
    dists = torch.cdist(pos, pos, p=2).squeeze(0).view(-1)
    atoms1, atoms2 = torch.cartesian_prod(atom_types, atom_types).T
    E_full = get_bond_order_batch(atoms1, atoms2, dists, dataset_info).view(n, n)
    E = torch.tril(E_full, diagonal=-1)  # Warning: the graph should be DIRECTED
    A = E.bool()
    X = atom_types

    mol = Chem.RWMol()
    for atom in X:
        a = Chem.Atom(dataset_info["atom_decoder"][atom.item()])
        mol.AddAtom(a)

    all_bonds = torch.nonzero(A)
    for bond in all_bonds:
        mol.AddBond(bond[0].item(), bond[1].item(),
                    bond_dict[E[bond[0], bond[1]].item()])

    if add_coords:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (positions[i, 0].item(),
                                     positions[i, 1].item(),
                                     positions[i, 2].item()))
        mol.AddConformer(conf)

    return mol


def make_mol_from_predicted_bonds(positions, atom_types, bond_types,
                                  dataset_info, add_coords=True,
                                  bond_probs=None, respect_valence=True):
    """
    Build an RDKit molecule from predicted bond types.

    Args:
        positions: N x 3 tensor/array.
        atom_types: N tensor/array with DiffSBDD atom type indices.
        bond_types: N x N tensor/array. 0 means no bond; 1/2/3/4 are
            single/double/triple/aromatic.
        dataset_info: dict containing atom_decoder.
        add_coords: whether to attach 3D coordinates as conformer.
        bond_probs: optional N x N tensor/array of selected-class
            probabilities. Used to order bonds when respect_valence is True so
            the most confident bonds are added first.
        respect_valence: if True, skip bonds that would exceed an atom's
            maximum allowed valence. The per-pair predictor has no global
            consistency constraint, so this prevents impossible valences that
            would otherwise make sanitization drop the whole molecule.

    Returns:
        RDKit editable molecule with model-predicted bonds.
    """
    if isinstance(positions, np.ndarray):
        positions = torch.from_numpy(positions)
    if isinstance(atom_types, np.ndarray):
        atom_types = torch.from_numpy(atom_types)
    if isinstance(bond_types, np.ndarray):
        bond_types = torch.from_numpy(bond_types)
    if bond_probs is not None and isinstance(bond_probs, np.ndarray):
        bond_probs = torch.from_numpy(bond_probs)
    if not isinstance(atom_types, torch.Tensor):
        atom_types = torch.tensor(atom_types)
    if not isinstance(bond_types, torch.Tensor):
        bond_types = torch.tensor(bond_types)

    atom_decoder = dataset_info["atom_decoder"]
    mol = Chem.RWMol()
    symbols = []
    for atom in atom_types:
        symbol = atom_decoder[int(atom.item())]
        symbols.append(symbol)
        mol.AddAtom(Chem.Atom(symbol))

    n = atom_types.shape[0]

    def _max_valence(symbol):
        v = allowed_bonds.get(symbol, None)
        if v is None:
            return None
        return max(v) if isinstance(v, (list, tuple)) else v

    # Collect candidate bonds (upper triangle, nonzero, valid bond type).
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            bond_type = int(bond_types[i, j].item())
            if bond_type <= 0:
                continue
            if bond_type >= len(bond_dict) or bond_dict[bond_type] is None:
                continue
            prob = float(bond_probs[i, j].item()) if bond_probs is not None else 1.0
            candidates.append((prob, i, j, bond_type))

    def _add_bond(i, j, bond_type):
        mol.AddBond(i, j, bond_dict[bond_type])
        if bond_type == 4:
            # Aromatic bonds require the participating atoms and the bond to be
            # flagged aromatic, otherwise sanitization raises "aromatic bond on
            # non-aromatic atom". Full ring perception still happens at
            # sanitize time; this just makes the flags self-consistent.
            mol.GetAtomWithIdx(i).SetIsAromatic(True)
            mol.GetAtomWithIdx(j).SetIsAromatic(True)
            mol.GetBondBetweenAtoms(i, j).SetIsAromatic(True)

    if respect_valence:
        # Add the most confident bonds first; skip any that would push an atom
        # past its maximum valence. Aromatic (4) contributes ~1.5 to valence.
        candidates.sort(key=lambda c: c[0], reverse=True)
        current_valence = [0.0] * n
        valence_contrib = {1: 1.0, 2: 2.0, 3: 3.0, 4: 1.5}
        for prob, i, j, bond_type in candidates:
            contrib = valence_contrib.get(bond_type, 1.0)
            max_i = _max_valence(symbols[i])
            max_j = _max_valence(symbols[j])
            if max_i is not None and current_valence[i] + contrib > max_i:
                continue
            if max_j is not None and current_valence[j] + contrib > max_j:
                continue
            _add_bond(i, j, bond_type)
            current_valence[i] += contrib
            current_valence[j] += contrib
    else:
        for _, i, j, bond_type in candidates:
            _add_bond(i, j, bond_type)

    if add_coords:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(positions[i, 0]),
                                     float(positions[i, 1]),
                                     float(positions[i, 2])))
        mol.AddConformer(conf)

    return mol


def build_molecule(positions, atom_types, dataset_info, add_coords=False,
                   use_openbabel=True):
    """
    Build RDKit molecule
    Args:
        positions: N x 3
        atom_types: N
        dataset_info: dict
        add_coords: Add conformer to mol (always added if use_openbabel=True)
        use_openbabel: use OpenBabel to create bonds
    Returns:
        RDKit molecule
    """
    if use_openbabel:
        mol = make_mol_openbabel(positions, atom_types,
                                 dataset_info["atom_decoder"])
    else:
        mol = make_mol_edm(positions, atom_types, dataset_info, add_coords)

    return mol


def process_molecule(rdmol, add_hydrogens=False, sanitize=False, relax_iter=0,
                     largest_frag=False):
    """Copy and filter an RDKit molecule, returning ``None`` on failure."""

    if rdmol is None:
        return None

    mol = Chem.Mol(rdmol)

    if sanitize:
        try:
            Chem.SanitizeMol(mol)
        except ValueError:
            warnings.warn('Sanitization failed. Returning None.')
            return None

    if add_hydrogens:
        mol = Chem.AddHs(mol, addCoords=(len(mol.GetConformers()) > 0))

    if largest_frag:
        mol_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
        if sanitize:
            try:
                Chem.SanitizeMol(mol)
            except ValueError:
                return None

    if relax_iter > 0:
        if not UFFHasAllMoleculeParams(mol):
            warnings.warn('UFF parameters not available for all atoms. '
                          'Returning None.')
            return None

        try:
            uff_relax(mol, relax_iter)
            if sanitize:
                Chem.SanitizeMol(mol)
        except (RuntimeError, ValueError):
            return None

    return mol


def uff_relax(mol, max_iter=200):
    """Optimize a molecule with RDKit's UFF implementation."""
    more_iterations_required = UFFOptimizeMolecule(mol, maxIters=max_iter)
    if more_iterations_required:
        warnings.warn(f'Maximum number of FF iterations reached. '
                      f'Returning molecule after {max_iter} relaxation steps.')
    return more_iterations_required


def filter_rd_mol(rdmol):
    """
    Filter out RDMols if they have a 3-3 ring intersection
    adapted from:
    https://github.com/luost26/3D-Generative-SBDD/blob/main/utils/chem.py
    """
    ring_info = rdmol.GetRingInfo()
    ring_info.AtomRings()
    rings = [set(r) for r in ring_info.AtomRings()]

    # 3-3 ring intersection
    for i, ring_a in enumerate(rings):
        if len(ring_a) != 3:
            continue
        for j, ring_b in enumerate(rings):
            if i <= j:
                continue
            inter = ring_a.intersection(ring_b)
            if (len(ring_b) == 3) and (len(inter) > 0): 
                return False

    return True
