import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _load_fixed_topology(npz_path):
    """Load per-sample bonds and angles from a sibling topology file."""
    from pathlib import Path
    p = Path(npz_path)
    ft_path = p.parent / f'{p.stem}_fixed_topology.npz'
    if not ft_path.exists():
        return None
    with np.load(ft_path, allow_pickle=True) as f:
        num_bonds = f['num_bonds_per_sample']
        bond_i_all = f['bond_i_all']
        bond_j_all = f['bond_j_all']
        bond_r0_all = f['bond_r0_all']
        bond_k_b_all = f['bond_k_b_all']
        num_angles = f['num_angles_per_sample']
        a_i_all = f['angle_a_i_all']
        a_j_all = f['angle_a_j_all']
        a_k_all = f['angle_a_k_all']
        theta0_all = f['angle_theta0_all']
        k_theta_all = f['angle_k_theta_all']
    bo = np.concatenate([[0], np.cumsum(num_bonds)])
    ao = np.concatenate([[0], np.cumsum(num_angles)])
    bond_i = [torch.from_numpy(bond_i_all[bo[i]:bo[i + 1]].copy()) for i in range(len(num_bonds))]
    bond_j = [torch.from_numpy(bond_j_all[bo[i]:bo[i + 1]].copy()) for i in range(len(num_bonds))]
    bond_r0 = [torch.from_numpy(bond_r0_all[bo[i]:bo[i + 1]].copy()).float() for i in range(len(num_bonds))]
    bond_k_b = [torch.from_numpy(bond_k_b_all[bo[i]:bo[i + 1]].copy()).float() for i in range(len(num_bonds))]
    a_i = [torch.from_numpy(a_i_all[ao[i]:ao[i + 1]].copy()) for i in range(len(num_angles))]
    a_j = [torch.from_numpy(a_j_all[ao[i]:ao[i + 1]].copy()) for i in range(len(num_angles))]
    a_k = [torch.from_numpy(a_k_all[ao[i]:ao[i + 1]].copy()) for i in range(len(num_angles))]
    theta0 = [torch.from_numpy(theta0_all[ao[i]:ao[i + 1]].copy()).float() for i in range(len(num_angles))]
    k_theta = [torch.from_numpy(k_theta_all[ao[i]:ao[i + 1]].copy()).float() for i in range(len(num_angles))]
    return {
        'bond_i': bond_i, 'bond_j': bond_j, 'bond_r0': bond_r0, 'bond_k_b': bond_k_b,
        'angle_a_i': a_i, 'angle_a_j': a_j, 'angle_a_k': a_k,
        'angle_theta0': theta0, 'angle_k_theta': k_theta,
    }


class ProcessedLigandPocketDataset(Dataset):
    def __init__(self, npz_path, center=True, transform=None):

        self.transform = transform

        with np.load(npz_path, allow_pickle=True) as f:
            data = {key: val for key, val in f.items()}
        n_samples = len(data['names']) if 'names' in data else None

        self.data = {}
        for (k, v) in data.items():
            if k == 'names' or k == 'receptors':
                self.data[k] = v
                continue

            # Ligand-only pretraining keeps the standard DiffSBDD pocket
            # fields as empty arrays. An empty flat mask has no boundaries,
            # so explicitly create one empty pocket tensor per molecule.
            if (
                n_samples is not None
                and 'pocket' in k
                and 'pocket_mask' in data
                and data['pocket_mask'].size == 0
            ):
                self.data[k] = [torch.from_numpy(v.copy())
                                for _ in range(n_samples)]
                if k == 'pocket_mask':
                    self.data['num_pocket_nodes'] = torch.zeros(
                        n_samples, dtype=torch.long)
                continue

            if (
                n_samples is not None
                and isinstance(v, np.ndarray)
                and len(v.shape) >= 1
                and v.shape[0] == n_samples
                and k not in ('lig_mask', 'pocket_mask')
            ):
                self.data[k] = [torch.as_tensor(x) for x in v]
                continue

            sections = np.where(np.diff(data['lig_mask']))[0] + 1 \
                if 'lig' in k \
                else np.where(np.diff(data['pocket_mask']))[0] + 1
            self.data[k] = [torch.from_numpy(x) for x in np.split(v, sections)]

            if k == 'lig_mask':
                self.data['num_lig_atoms'] = \
                    torch.tensor([len(x) for x in self.data['lig_mask']])
            elif k == 'pocket_mask':
                self.data['num_pocket_nodes'] = \
                    torch.tensor([len(x) for x in self.data['pocket_mask']])

        ft = _load_fixed_topology(npz_path)
        if ft is not None:
            for key, val in ft.items():
                self.data[key] = val

        if center:
            for i in range(len(self.data['lig_coords'])):
                mean = (self.data['lig_coords'][i].sum(0) +
                        self.data['pocket_coords'][i].sum(0)) / \
                       (len(self.data['lig_coords'][i]) + len(self.data['pocket_coords'][i]))
                self.data['lig_coords'][i] = self.data['lig_coords'][i] - mean
                self.data['pocket_coords'][i] = self.data['pocket_coords'][i] - mean

    def __len__(self):
        return len(self.data['names'])

    def __getitem__(self, idx):
        data = {key: val[idx] for key, val in self.data.items()}
        if self.transform is not None:
            data = self.transform(data)
        return data

    @staticmethod
    def collate_fn(batch):
        out = {}
        has_fixed_topology = 'bond_i' in batch[0]
        for prop in batch[0].keys():
            if prop == 'names' or prop == 'receptors':
                out[prop] = [x[prop] for x in batch]
            elif prop == 'num_lig_atoms' or prop == 'num_pocket_nodes' \
                    or prop == 'num_virtual_atoms':
                out[prop] = torch.tensor([x[prop] for x in batch])
            elif 'mask' in prop:
                out[prop] = torch.cat([i * torch.ones(len(x[prop]))
                                       for i, x in enumerate(batch)], dim=0)
            elif isinstance(batch[0][prop], torch.Tensor) and batch[0][prop].ndim == 0:
                out[prop] = torch.stack([x[prop] for x in batch], dim=0)
            elif has_fixed_topology and prop in ('bond_i', 'bond_j', 'bond_r0', 'bond_k_b',
                                                 'angle_a_i', 'angle_a_j', 'angle_a_k',
                                                 'angle_theta0', 'angle_k_theta'):
                continue
            else:
                out[prop] = torch.cat([x[prop] for x in batch], dim=0)

        if has_fixed_topology:
            num_lig = out['num_lig_atoms']
            offset = torch.cat([torch.tensor([0], dtype=num_lig.dtype, device=num_lig.device),
                               torch.cumsum(num_lig, dim=0)[:-1]])
            bond_i_list = []
            bond_j_list = []
            bond_r0_list = []
            bond_k_b_list = []
            bond_batch_idx_list = []
            for i, x in enumerate(batch):
                o = offset[i].item()
                n = x['bond_i'].numel()
                bond_i_list.append(x['bond_i'] + o)
                bond_j_list.append(x['bond_j'] + o)
                bond_r0_list.append(x['bond_r0'])
                bond_k_b_list.append(x['bond_k_b'])
                bond_batch_idx_list.append(torch.full((n,), i, dtype=torch.long, device=x['bond_i'].device))
            out['bond_i'] = torch.cat(bond_i_list, dim=0)
            out['bond_j'] = torch.cat(bond_j_list, dim=0)
            out['bond_r0'] = torch.cat(bond_r0_list, dim=0)
            out['bond_k_b'] = torch.cat(bond_k_b_list, dim=0)
            out['bond_batch_idx'] = torch.cat(bond_batch_idx_list, dim=0)

            angle_a_i_list = []
            angle_a_j_list = []
            angle_a_k_list = []
            angle_theta0_list = []
            angle_k_theta_list = []
            angle_batch_idx_list = []
            for i, x in enumerate(batch):
                o = offset[i].item()
                n = x['angle_a_i'].numel()
                angle_a_i_list.append(x['angle_a_i'] + o)
                angle_a_j_list.append(x['angle_a_j'] + o)
                angle_a_k_list.append(x['angle_a_k'] + o)
                angle_theta0_list.append(x['angle_theta0'])
                angle_k_theta_list.append(x['angle_k_theta'])
                angle_batch_idx_list.append(torch.full((n,), i, dtype=torch.long, device=x['angle_a_i'].device))
            out['angle_a_i'] = torch.cat(angle_a_i_list, dim=0)
            out['angle_a_j'] = torch.cat(angle_a_j_list, dim=0)
            out['angle_a_k'] = torch.cat(angle_a_k_list, dim=0)
            out['angle_theta0'] = torch.cat(angle_theta0_list, dim=0)
            out['angle_k_theta'] = torch.cat(angle_k_theta_list, dim=0)
            out['angle_batch_idx'] = torch.cat(angle_batch_idx_list, dim=0)

        return out


class Molecule3DMemmapDataset(Dataset):
    """Memory-efficient ligand-only Molecule3D dataset.

    The 3M converter stores coordinates and atom-type indices in flat binary
    files and keeps only offsets/split indices in small ``.npy`` arrays.  This
    avoids materialising millions of Python tensors at dataset construction
    time.  Returned samples intentionally match
    :class:`ProcessedLigandPocketDataset`, including empty pocket tensors.
    """

    FORMAT = "molecule3d_ligand_memmap_v1"

    def __init__(self, data_dir, split="train", center=True, transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.center = center
        self.transform = transform

        manifest_path = self.data_dir / "memmap_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != self.FORMAT:
            raise ValueError(
                f"Unsupported Molecule3D memmap format: "
                f"{manifest.get('format')!r}")
        if split not in manifest["splits"]:
            raise KeyError(f"Split {split!r} missing from {manifest_path}")

        self.manifest = manifest
        self.n_atom_types = int(manifest["n_atom_types"])
        self.n_atoms_total = int(manifest["n_atoms"])
        split_info = manifest["splits"][split]
        self.indices = np.load(
            self.data_dir / split_info["indices_file"], mmap_mode="r")
        self.offsets = np.load(
            self.data_dir / manifest["offsets_file"], mmap_mode="r")
        self.cids = np.load(
            self.data_dir / manifest["cids_file"], mmap_mode="r")
        self._coords = None
        self._atom_types = None

        if len(self.indices) != int(split_info["samples"]):
            raise RuntimeError(f"Split-size mismatch for {split}")
        if len(self.offsets) != int(manifest["samples"]) + 1:
            raise RuntimeError("Offset-count mismatch")
        if int(self.offsets[-1]) != self.n_atoms_total:
            raise RuntimeError("Final atom offset does not match manifest")

    def _open_memmaps(self):
        if self._coords is None:
            self._coords = np.memmap(
                self.data_dir / self.manifest["coords_file"], mode="r",
                dtype=np.dtype(self.manifest["coords_dtype"]),
                shape=(self.n_atoms_total, 3))
        if self._atom_types is None:
            self._atom_types = np.memmap(
                self.data_dir / self.manifest["atom_types_file"], mode="r",
                dtype=np.dtype(self.manifest["atom_types_dtype"]),
                shape=(self.n_atoms_total,))

    def __getstate__(self):
        # DataLoader workers reopen their own read-only mappings.
        state = self.__dict__.copy()
        state["_coords"] = None
        state["_atom_types"] = None
        return state

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        self._open_memmaps()
        raw_idx = int(self.indices[idx])
        start = int(self.offsets[raw_idx])
        stop = int(self.offsets[raw_idx + 1])
        n_atoms = stop - start
        if n_atoms < 1:
            raise RuntimeError(f"Empty ligand at raw index {raw_idx}")

        # Copy only one molecule; torch cannot safely own a read-only memmap
        # view and centering must not mutate the on-disk coordinates.
        coords = torch.from_numpy(
            np.asarray(self._coords[start:stop], dtype=np.float32).copy())
        if self.center:
            coords = coords - coords.mean(dim=0, keepdim=True)
        atom_types = torch.from_numpy(
            np.asarray(self._atom_types[start:stop], dtype=np.int64).copy())
        one_hot = F.one_hot(
            atom_types, num_classes=self.n_atom_types).to(torch.float32)

        sample = {
            "names": f"molecule3d_cid_{int(self.cids[raw_idx])}",
            "lig_coords": coords,
            "lig_one_hot": one_hot,
            "lig_mask": torch.zeros(n_atoms, dtype=torch.float32),
            "pocket_coords": torch.empty((0, 3), dtype=torch.float32),
            "pocket_one_hot": torch.empty(
                (0, self.n_atom_types), dtype=torch.float32),
            "pocket_mask": torch.empty((0,), dtype=torch.float32),
            "num_lig_atoms": torch.tensor(n_atoms, dtype=torch.long),
            "num_pocket_nodes": torch.tensor(0, dtype=torch.long),
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    collate_fn = staticmethod(ProcessedLigandPocketDataset.collate_fn)


def load_ligand_pocket_dataset(data_dir, split, transform=None):
    """Load the legacy NPZ dataset or the scalable Molecule3D memmap form."""
    data_dir = Path(data_dir)
    if (data_dir / "memmap_manifest.json").is_file():
        return Molecule3DMemmapDataset(
            data_dir, split=split, transform=transform)
    return ProcessedLigandPocketDataset(
        data_dir / f"{split}.npz", transform=transform)
