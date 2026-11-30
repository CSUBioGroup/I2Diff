import math
import os
import sys
import time
from contextlib import contextmanager

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED
from evaluation.SA_Score.sascorer import calculateScore

from copy import deepcopy
from pathlib import Path


@contextmanager
def _posecheck_windows_cleanup():
    """Ignore only MDAnalysis' known Windows lock on PoseCheck temp PDBs."""
    original_remove = os.remove

    def remove(path):
        try:
            original_remove(path)
        except PermissionError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) != 32:
                raise

    os.remove = remove
    try:
        yield
    finally:
        os.remove = original_remove


class CategoricalDistribution:
    EPS = 1e-10

    def __init__(self, histogram_dict, mapping):
        histogram = np.zeros(len(mapping))
        for k, v in histogram_dict.items():
            histogram[mapping[k]] = v

        self.p = histogram / histogram.sum()
        self.mapping = deepcopy(mapping)

    def kl_divergence(self, other_sample):
        sample_histogram = np.zeros(len(self.mapping))
        for x in other_sample:
            sample_histogram[x] += 1

        q = sample_histogram / sample_histogram.sum()

        return -np.sum(self.p * np.log(q / self.p + self.EPS))


def rdmol_to_smiles(rdmol):
    mol = Chem.Mol(rdmol)
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol)


class BasicMolecularMetrics(object):
    def __init__(self, dataset_info, dataset_smiles_list=None,
                 connectivity_thresh=1.0):
        self.atom_decoder = dataset_info['atom_decoder']
        if dataset_smiles_list is not None:
            dataset_smiles_list = set(dataset_smiles_list)
        self.dataset_smiles_list = dataset_smiles_list
        self.dataset_info = dataset_info
        self.connectivity_thresh = connectivity_thresh

    def compute_validity(self, generated):
        """ generated: list of couples (positions, atom_types)"""
        if len(generated) < 1:
            return [], 0.0

        valid = []
        for mol in generated:
            try:
                Chem.SanitizeMol(mol)
            except ValueError:
                continue

            valid.append(mol)

        return valid, len(valid) / len(generated)

    def compute_connectivity(self, valid):
        """ Consider molecule connected if its largest fragment contains at
        least x% of all atoms, where x is determined by
        self.connectivity_thresh (defaults to 100%). """
        if len(valid) < 1:
            return [], 0.0

        connected = []
        connected_smiles = []
        for mol in valid:
            mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
            largest_mol = \
                max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
            if largest_mol.GetNumAtoms() / mol.GetNumAtoms() >= self.connectivity_thresh:
                smiles = rdmol_to_smiles(largest_mol)
                if smiles is not None:
                    connected_smiles.append(smiles)
                    connected.append(largest_mol)

        return connected, len(connected_smiles) / len(valid), connected_smiles

    def compute_uniqueness(self, connected):
        """ valid: list of SMILES strings."""
        if len(connected) < 1 or self.dataset_smiles_list is None:
            return [], 0.0

        return list(set(connected)), len(set(connected)) / len(connected)

    def compute_novelty(self, unique):
        if len(unique) < 1:
            return [], 0.0

        num_novel = 0
        novel = []
        for smiles in unique:
            if smiles not in self.dataset_smiles_list:
                novel.append(smiles)
                num_novel += 1
        return novel, num_novel / len(unique)

    def evaluate_rdmols(self, rdmols):
        valid, validity = self.compute_validity(rdmols)
        connected, connectivity, connected_smiles = \
            self.compute_connectivity(valid)
        unique, uniqueness = self.compute_uniqueness(connected_smiles)
        _, novelty = self.compute_novelty(unique)

        return [validity, connectivity, uniqueness, novelty], [valid, connected]

    def evaluate(self, generated):
        """ generated: list of pairs (positions: n x 3, atom_types: n [int])
            the positions and atom types should already be masked. """

        from utils.chemistry import build_molecule

        rdmols = [build_molecule(*graph, self.dataset_info)
                  for graph in generated]
        return self.evaluate_rdmols(rdmols)


class MoleculeProperties:

    @staticmethod
    def calculate_qed(rdmol):
        return QED.qed(rdmol)

    @staticmethod
    def calculate_sa(rdmol):
        sa = calculateScore(rdmol)
        return sa

    @staticmethod
    def calculate_logp(rdmol):
        return Crippen.MolLogP(rdmol)

    @staticmethod
    def calculate_lipinski(rdmol):
        rule_1 = Descriptors.ExactMolWt(rdmol) < 500
        rule_2 = Lipinski.NumHDonors(rdmol) <= 5
        rule_3 = Lipinski.NumHAcceptors(rdmol) <= 10
        logp = Crippen.MolLogP(rdmol)
        rule_4 = -2 <= logp <= 5
        rule_5 = Chem.rdMolDescriptors.CalcNumRotatableBonds(rdmol) <= 10
        return np.sum([int(a) for a in [rule_1, rule_2, rule_3, rule_4, rule_5]])

    @classmethod
    def calculate_diversity(cls, pocket_mols):
        if len(pocket_mols) < 2:
            return 0.0

        fingerprints = [Chem.RDKFingerprint(mol) for mol in pocket_mols]
        div = 0.0
        total = 0
        for i, fingerprint in enumerate(fingerprints[:-1]):
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprint, fingerprints[i + 1:])
            div += sum(1.0 - similarity for similarity in similarities)
            total += len(similarities)
        return div / total

    @staticmethod
    def similarity(mol_a, mol_b):
        fp1 = Chem.RDKFingerprint(mol_a)
        fp2 = Chem.RDKFingerprint(mol_b)
        return DataStructs.TanimotoSimilarity(fp1, fp2)

    def evaluate(self, pocket_rdmols):
        """
        Run full evaluation
        Args:
            pocket_rdmols: list of lists, the inner list contains all RDKit
                molecules generated for a pocket
        Returns:
            QED, SA, LogP, Lipinski (per molecule), and Diversity (per pocket)
        """

        cleaned_pockets = []
        for pocket in pocket_rdmols:
            cleaned = []
            for mol in pocket:
                if not isinstance(mol, Chem.Mol):
                    continue
                if mol is None:
                    continue
                try:
                    Chem.SanitizeMol(mol)
                    cleaned.append(mol)
                except Exception:
                    try:
                        Chem.SanitizeMol(
                            mol,
                            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
                        )
                        cleaned.append(mol)
                    except Exception:
                        continue
            if len(cleaned) > 0:
                cleaned_pockets.append(cleaned)

        if len(cleaned_pockets) == 0:
            raise ValueError("No valid molecules after sanitization.")

        all_qed = []
        all_sa = []
        all_logp = []
        all_lipinski = []
        per_pocket_diversity = []
        for pocket in cleaned_pockets:
            all_qed.append([self.calculate_qed(mol) for mol in pocket])
            all_sa.append([self.calculate_sa(mol) for mol in pocket])
            all_logp.append([self.calculate_logp(mol) for mol in pocket])
            all_lipinski.append([self.calculate_lipinski(mol) for mol in pocket])
            per_pocket_diversity.append(self.calculate_diversity(pocket))

        return all_qed, all_sa, all_logp, all_lipinski, per_pocket_diversity

    def evaluate_mean(self, rdmols):
        """
        Run full evaluation and return mean of each property
        Args:
            rdmols: list of RDKit molecules
        Returns:
            QED, SA, LogP, Lipinski, and Diversity
        """

        if len(rdmols) < 1:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        for mol in rdmols:
            Chem.SanitizeMol(mol)
            assert mol is not None, "only evaluate valid molecules"

        qed = np.mean([self.calculate_qed(mol) for mol in rdmols])
        sa = np.mean([self.calculate_sa(mol) for mol in rdmols])
        logp = np.mean([self.calculate_logp(mol) for mol in rdmols])
        lipinski = np.mean([self.calculate_lipinski(mol) for mol in rdmols])
        diversity = self.calculate_diversity(rdmols)

        return qed, sa, logp, lipinski, diversity


class StericCompatibility:
    """Official PoseCheck protein-ligand clash counting."""

    def __init__(self, clash_tolerance=0.5):
        self.clash_tolerance = clash_tolerance
        from posecheck import PoseCheck
        from posecheck.utils.chem import remove_radicals

        self.posecheck_class = PoseCheck
        self.remove_radicals = remove_radicals

    def prepare_protein(self, protein_file):
        posecheck = self.posecheck_class(clash_tolerance=self.clash_tolerance)
        python_dir = Path(sys.executable).resolve().parent
        scripts = python_dir / "Scripts" if os.name == "nt" else python_dir
        prefix = [str(scripts), str(python_dir)]
        prefix_keys = {os.path.normcase(os.path.normpath(path)) for path in prefix}
        existing = os.environ.get("PATH", "").split(os.pathsep)
        os.environ["PATH"] = os.pathsep.join(
            prefix + [
                path for path in existing
                if os.path.normcase(os.path.normpath(path)) not in prefix_keys
            ]
        )

        last_error = None
        for attempt in range(3):
            posecheck = self.posecheck_class(clash_tolerance=self.clash_tolerance)
            try:
                with _posecheck_windows_cleanup():
                    posecheck.load_protein_from_pdb(str(protein_file))
                break
            except Exception as error:  # noqa: BLE001
                last_error = error
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))
        if getattr(posecheck, "protein", None) is None:
            raise RuntimeError(f"Could not load protein: {protein_file}") from last_error
        coordinates = posecheck.protein.GetConformer().GetPositions()
        if not np.isfinite(coordinates).all():
            raise ValueError("PoseCheck produced non-finite protein coordinates")
        return posecheck

    def calculate_clash_count(self, posecheck, molecule, verify_official=False):
        input_coordinates = molecule.GetConformer().GetPositions().copy()
        prepared = self.remove_radicals(Chem.Mol(molecule))
        if prepared is None:
            raise ValueError("PoseCheck remove_radicals returned None")
        posecheck.load_ligands_from_mols([prepared], add_hs=True)
        ligand = posecheck.ligands[0]
        prepared_coordinates = ligand.GetConformer().GetPositions()
        if not np.array_equal(
            input_coordinates, prepared_coordinates[: molecule.GetNumAtoms()]
        ):
            raise RuntimeError("PoseCheck preprocessing moved input atoms")

        protein = posecheck.protein
        protein_xyz = protein.GetConformer().GetPositions()
        ligand_xyz = ligand.GetConformer().GetPositions()
        periodic_table = Chem.GetPeriodicTable()
        protein_radii = np.array([
            periodic_table.GetRvdw(atom.GetAtomicNum())
            for atom in protein.GetAtoms()
        ])
        ligand_radii = np.array([
            periodic_table.GetRvdw(atom.GetAtomicNum())
            for atom in ligand.GetAtoms()
        ])
        distances = np.linalg.norm(
            ligand_xyz[:, None, :] - protein_xyz[None, :, :], axis=-1
        )
        count = int((
            distances + self.clash_tolerance
            < ligand_radii[:, None] + protein_radii[None, :]
        ).sum())
        if verify_official and int(posecheck.calculate_clashes()[0]) != count:
            raise RuntimeError("PoseCheck API and vectorized clash counts disagree")
        return count

    @staticmethod
    def summarize(results):
        counts = np.asarray([
            value for value in results
            if value is not None and np.isfinite(value)
        ], dtype=float)
        if not len(counts):
            raise ValueError("No successful PoseCheck clash counts")
        return {
            "mean": float(counts.mean()),
            "p50": float(np.quantile(counts, 0.50, method="linear")),
            "p95": float(np.quantile(counts, 0.95, method="linear")),
            "n_evaluated": int(len(counts)),
            "n_failed": int(len(results) - len(counts)),
        }


class IntramolecularGeometry:
    """The five PoseBusters 0.6.5 Table 1 geometry checks."""

    TESTS = (
        "bond_lengths_within_bounds",
        "bond_angles_within_bounds",
        "no_internal_clash",
        "aromatic_flatness_passes",
        "double_bond_flatness_passes",
    )
    COUNTS = dict(zip(TESTS, (
        "number_bonds",
        "number_angles",
        "number_noncov_pairs",
        "aromatic_num_systems_checked",
        "double_bond_num_systems_checked",
    )))

    def __init__(self):
        import posebusters
        import yaml
        from posebusters.modules.distance_geometry import check_geometry
        from posebusters.modules.flatness import check_flatness

        self.check_geometry = check_geometry
        self.check_flatness = check_flatness
        config_path = (
            Path(posebusters.__file__).resolve().parent / "config" / "mol_fast.yml"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.geometry_parameters = next(
            module["parameters"]
            for module in config["modules"]
            if module["function"] == "distance_geometry"
        )
        self.flatness_parameters = {
            short_name: next(
                module["parameters"]
                for module in config["modules"]
                if module["name"] == config_name
            )
            for short_name, config_name in (
                ("aromatic", "Ring flatness"),
                ("double_bond", "Double bond flatness"),
            )
        }

    def evaluate_molecule(self, molecule):
        if len(Chem.GetMolFrags(molecule)) != 1:
            raise ValueError("Molecule is disconnected")
        if not molecule.GetNumConformers() or not molecule.GetConformer().Is3D():
            raise ValueError("Molecule has no 3D conformer")
        if not np.isfinite(molecule.GetConformer().GetPositions()).all():
            raise ValueError("Molecule has non-finite coordinates")

        results = dict(self.check_geometry(
            molecule, **self.geometry_parameters
        )["results"])
        for name, parameters in self.flatness_parameters.items():
            flatness = self.check_flatness(molecule, **parameters)["results"]
            results.update(
                {f"{name}_{key}": value for key, value in flatness.items()}
            )
        return {
            test: (
                bool(results[test])
                if results.get(self.COUNTS[test], 0) > 0
                and not np.isnan(results.get(test, np.nan))
                else None
            )
            for test in self.TESTS
        }

    @classmethod
    def summarize(cls, results):
        summary = {}
        for test in cls.TESTS:
            applicable = [row[test] for row in results if row.get(test) is not None]
            summary[test] = (
                100.0 * sum(applicable) / len(applicable)
                if applicable else float("nan")
            )
            summary[test + "_applicable"] = len(applicable)
        return summary


def _uff_forcefield(molecule):
    if not AllChem.UFFHasAllMoleculeParams(molecule):
        raise ValueError("UFF parameters are unavailable")
    return AllChem.UFFGetMoleculeForceField(
        molecule, confId=0, ignoreInterfragInteractions=True
    )


def _local_uff_energy(molecule, max_displacement, constraint_force, max_iters):
    candidate = Chem.AddHs(Chem.Mol(molecule), addCoords=True)
    forcefield = _uff_forcefield(candidate)
    for atom_index in range(candidate.GetNumAtoms()):
        forcefield.UFFAddPositionConstraint(
            atom_index, maxDispl=max_displacement,
            forceConstant=constraint_force,
        )
    convergence = int(forcefield.Minimize(maxIts=max_iters))
    energy = float(_uff_forcefield(candidate).CalcEnergy())
    return energy, convergence


def _relaxed_uff_energy(molecule, max_iters):
    forcefield = _uff_forcefield(molecule)
    convergence = int(forcefield.Minimize(maxIts=max_iters))
    return float(forcefield.CalcEnergy()), convergence


def calculate_strain_energy(
    molecule,
    num_confs=50,
    max_displacement=0.1,
    constraint_force=1.0e5,
    max_iters=200,
    seed=42,
):
    """PoseCheck-style UFF strain: constrained local minus global minimum."""
    if molecule is None or not molecule.GetNumConformers():
        raise ValueError("Molecule has no 3D conformer")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Molecule is disconnected")

    local_energy, local_convergence = _local_uff_energy(
        molecule, max_displacement, constraint_force, max_iters
    )
    global_results = []
    for conformer_index in range(num_confs):
        candidate = Chem.AddHs(Chem.Mol(molecule), addCoords=True)
        candidate.RemoveAllConformers()
        conformer_seed = (int(seed) + conformer_index * 104729) % 2147483647
        if AllChem.EmbedMolecule(
            candidate, randomSeed=conformer_seed, clearConfs=True
        ) == 0:
            energy, convergence = _relaxed_uff_energy(candidate, max_iters)
            if math.isfinite(energy):
                global_results.append((energy, convergence))

    raw_candidate = Chem.AddHs(Chem.Mol(molecule), addCoords=True)
    raw_result = _relaxed_uff_energy(raw_candidate, max_iters)
    if math.isfinite(raw_result[0]):
        global_results.append(raw_result)
    if not global_results:
        raise ValueError("No global UFF relaxation succeeded")

    global_energy, global_convergence = min(global_results, key=lambda row: row[0])
    return {
        "strain_energy": float(local_energy - global_energy),
        "local_uff_energy": local_energy,
        "global_min_uff_energy": global_energy,
        "local_converged": local_convergence == 0,
        "global_best_converged": global_convergence == 0,
        "n_global_candidates": len(global_results),
    }


def summarize_strain(values):
    values = np.asarray([
        value for value in values if value is not None and np.isfinite(value)
    ], dtype=float)
    if not len(values):
        raise ValueError("No successful strain-energy values")
    return {
        "p25": float(np.quantile(values, 0.25, method="linear")),
        "p50": float(np.quantile(values, 0.50, method="linear")),
        "p75": float(np.quantile(values, 0.75, method="linear")),
        "n_evaluated": int(len(values)),
    }
