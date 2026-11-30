import math
import warnings
from argparse import Namespace
from typing import Optional
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from torch_scatter import scatter_add, scatter_mean
from Bio.PDB import PDBParser

from utils.constants import dataset_params, FLOAT_TYPE, INT_TYPE, vina_atom_radii
from models.diffusion import ConditionalDDPM, EGNNDynamics
from datasets.dataset import load_ligand_pocket_dataset
import utils
from evaluation.metrics import BasicMolecularMetrics, CategoricalDistribution, \
    MoleculeProperties
from utils.chemistry import build_molecule, process_molecule
from evaluation.docking import smina_score


class LigandPocketDDPM(pl.LightningModule):
    def __init__(
            self,
            outdir,
            dataset,
            datadir,
            batch_size,
            lr,
            egnn_params: Namespace,
            diffusion_params,
            num_workers,
            clip_grad,
            loss_params,
            node_histogram,
            eval_epochs=1,
            eval_params=None,
            cfg_training=None,
            cfg_guidance=None,
            gradient_monitor=None,
    ):
        super(LigandPocketDDPM, self).__init__()
        self.save_hyperparameters()
        # Store portable strings in new checkpoints. Existing checkpoints may
        # still contain PosixPath objects and are handled by the shared loader.
        self.hparams['outdir'] = str(outdir)
        self.hparams['datadir'] = str(datadir)

        self.dataset_name = dataset
        self.datadir = datadir
        self.outdir = outdir
        self.batch_size = batch_size
        if eval_params is None:
            eval_params = Namespace(
                n_eval_samples=0,
                eval_batch_size=batch_size,
                smiles_file=None,
            )
        self.eval_batch_size = eval_params.eval_batch_size \
            if 'eval_batch_size' in eval_params else batch_size
        self.lr = lr
        if diffusion_params.diffusion_loss_type != 'l2':
            raise ValueError("I2Diff only supports diffusion_loss_type='l2'")
        self.loss_type = 'l2'
        self.eval_epochs = eval_epochs
        self.eval_params = eval_params
        self.num_workers = num_workers
        self.dataset_info = dataset_params[dataset]
        self.T = diffusion_params.diffusion_steps
        self.clip_grad = clip_grad
        if clip_grad:
            self.gradnorm_queue = utils.Queue()
            self.gradnorm_queue.add(3000)

        self.lig_type_encoder = self.dataset_info['atom_encoder']
        self.lig_type_decoder = self.dataset_info['atom_decoder']
        self.pocket_type_encoder = self.dataset_info['atom_encoder']
        self.pocket_type_decoder = self.dataset_info['atom_decoder']

        smiles_list = None if eval_params.smiles_file is None \
            else np.load(eval_params.smiles_file)
        self.ligand_metrics = BasicMolecularMetrics(self.dataset_info,
                                                    smiles_list)
        self.molecule_properties = MoleculeProperties()
        self.ligand_type_distribution = CategoricalDistribution(
            self.dataset_info['atom_hist'], self.lig_type_encoder)
        self.pocket_type_distribution = None

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        self.data_transform = None
        self.max_num_nodes = len(node_histogram) - 1

        self.atom_nf = len(self.lig_type_decoder)
        self.aa_nf = len(self.pocket_type_decoder)
        self.x_dims = 3

        net_dynamics = EGNNDynamics(
            atom_nf=self.atom_nf,
            residue_nf=self.aa_nf,
            n_dims=self.x_dims,
            joint_nf=egnn_params.joint_nf,
            device=egnn_params.device if torch.cuda.is_available() else 'cpu',
            hidden_nf=egnn_params.hidden_nf,
            act_fn=torch.nn.SiLU(),
            n_layers=egnn_params.n_layers,
            attention=egnn_params.attention,
            tanh=egnn_params.tanh,
            norm_constant=egnn_params.norm_constant,
            inv_sublayers=egnn_params.inv_sublayers,
            sin_embedding=egnn_params.sin_embedding,
            normalization_factor=egnn_params.normalization_factor,
            aggregation_method=egnn_params.aggregation_method,
            edge_cutoff_ligand=egnn_params.__dict__.get('edge_cutoff_ligand'),
            edge_cutoff_pocket=egnn_params.__dict__.get('edge_cutoff_pocket'),
            edge_cutoff_interaction=egnn_params.__dict__.get('edge_cutoff_interaction'),
            update_pocket_coords=False,
            reflection_equivariant=egnn_params.reflection_equivariant,
            edge_embedding_dim=egnn_params.__dict__.get('edge_embedding_dim'),
        )

        self.ddpm = ConditionalDDPM(
                dynamics=net_dynamics,
                atom_nf=self.atom_nf,
                residue_nf=self.aa_nf,
                n_dims=self.x_dims,
                timesteps=diffusion_params.diffusion_steps,
                noise_schedule=diffusion_params.diffusion_noise_schedule,
                noise_precision=diffusion_params.diffusion_noise_precision,
                loss_type='l2',
                norm_values=diffusion_params.normalize_factors,
                size_histogram=node_histogram,
                virtual_node_idx=None
        )

        self.auxiliary_vina = bool(getattr(loss_params, 'auxiliary_vina', True))
        self.clamp_vina = getattr(loss_params, 'clamp_vina', None)
        self.clamp_weighted_vina = getattr(loss_params, 'clamp_weighted_vina', None)
        self.auxiliary_vina_weight_schedule = WeightSchedule(
            T=diffusion_params.diffusion_steps,
            max_weight=getattr(loss_params, 'vina_max_weight', 0.0005),
            mode=getattr(loss_params, 'vina_schedule', 'linear'))
        coord_norm = self.ddpm.norm_values[0]
        vina_cutoff = getattr(loss_params, 'vina_cutoff', 8.0)
        if vina_cutoff is not None and vina_cutoff <= 0:
            raise ValueError('vina_cutoff must be positive or null')
        self._vina_cutoff = None if vina_cutoff is None else (
            float(vina_cutoff) / coord_norm)
        default_radius = vina_atom_radii.get('others', 2.0)
        self._vina_radii = torch.tensor(
            [vina_atom_radii.get(name, default_radius)
             for name in self.lig_type_decoder],
            dtype=torch.float32) / coord_norm

        cfg_training = vars(cfg_training) if isinstance(cfg_training, Namespace) else (cfg_training or {})
        cfg_guidance = vars(cfg_guidance) if isinstance(cfg_guidance, Namespace) else (cfg_guidance or {})
        self.cfg_dropout_prob = float(cfg_training.get('dropout_prob', 0.0))
        self.cfg_guidance_enabled = bool(cfg_guidance.get('enable', False))
        self.cfg_guidance_scale = float(cfg_guidance.get('scale', 1.0))

        gradient_monitor = vars(gradient_monitor) \
            if isinstance(gradient_monitor, Namespace) \
            else (gradient_monitor or {})
        self.gradient_monitor_enabled = bool(
            gradient_monitor.get('enable', False))
        self.gradient_monitor_every_n_steps = int(
            gradient_monitor.get('every_n_steps', 100))
        if self.gradient_monitor_every_n_steps <= 0:
            raise ValueError('gradient_monitor.every_n_steps must be positive')
        self.gradient_monitor_eps = float(
            gradient_monitor.get('eps', 1e-12))
        self._last_gradient_monitor_step = -1

    def _cfg_params(self):
        if not self.cfg_guidance_enabled:
            return None
        return {
            'enabled': True,
            'mode': 'full',
            'scale': self.cfg_guidance_scale,
        }

    def configure_optimizers(self):
        return torch.optim.AdamW(self.ddpm.parameters(), lr=self.lr,
                                 amsgrad=True, weight_decay=1e-12)

    def setup(self, stage: Optional[str] = None):
        if stage == 'fit':
            self.train_dataset = load_ligand_pocket_dataset(
                self.datadir, 'train', transform=self.data_transform)
            self.val_dataset = load_ligand_pocket_dataset(
                self.datadir, 'val', transform=self.data_transform)
        elif stage == 'test':
            self.test_dataset = load_ligand_pocket_dataset(
                self.datadir, 'test', transform=self.data_transform)
        else:
            raise NotImplementedError

    def train_dataloader(self):
        return DataLoader(self.train_dataset, self.batch_size, shuffle=True,
                          num_workers=self.num_workers,
                          collate_fn=self.train_dataset.collate_fn,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, self.batch_size, shuffle=False,
                          num_workers=self.num_workers,
                          collate_fn=self.val_dataset.collate_fn,
                          pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, self.batch_size, shuffle=False,
                          num_workers=self.num_workers,
                          collate_fn=self.test_dataset.collate_fn,
                          pin_memory=True)

    def get_ligand_and_pocket(self, data):
        ligand = {
            'x': data['lig_coords'].to(self.device, FLOAT_TYPE),
            'one_hot': data['lig_one_hot'].to(self.device, FLOAT_TYPE),
            'size': data['num_lig_atoms'].to(self.device, INT_TYPE),
            'mask': data['lig_mask'].to(self.device, INT_TYPE),
        }
        pocket = {
            'x': data['pocket_coords'].to(self.device, FLOAT_TYPE),
            'one_hot': data['pocket_one_hot'].to(self.device, FLOAT_TYPE),
            'size': data['num_pocket_nodes'].to(self.device, INT_TYPE),
            'mask': data['pocket_mask'].to(self.device, INT_TYPE)
        }
        return ligand, pocket

    def forward(self, data):
        ligand, pocket = self.get_ligand_and_pocket(data)

        # Note: \mathcal{L} terms in the paper represent log-likelihoods while
        # our loss terms are a negative(!) log-likelihoods
        batch_size = ligand['size'].size(0)
        cfg_drop_mask = None
        if self.training and self.cfg_dropout_prob > 0:
            cfg_drop_mask = (
                torch.rand(batch_size, device=self.device) <
                self.cfg_dropout_prob
            )

        delta_log_px, error_t_lig, error_t_pocket, SNR_weight, \
        loss_0_x_ligand, loss_0_x_pocket, loss_0_h, neg_log_const_0, \
        kl_prior, log_pN, t_int, xh_lig_hat, info = \
            self.ddpm(
                ligand,
                pocket,
                return_info=True,
                cfg_dropout_prob=self.cfg_dropout_prob if self.training else 0.0,
                cfg_dropout_mask=cfg_drop_mask,
            )

        if self.loss_type == 'l2' and self.training:
            actual_ligand_size = ligand['size']

            denom_lig = self.x_dims * actual_ligand_size + \
                        self.ddpm.atom_nf * ligand['size']
            error_t_lig = error_t_lig / denom_lig
            denom_pocket = ((self.x_dims + self.ddpm.residue_nf) *
                            pocket['size']).clamp_min(1)
            error_t_pocket = error_t_pocket / denom_pocket
            loss_t = 0.5 * (error_t_lig + error_t_pocket)

            loss_0_x_ligand = loss_0_x_ligand / (self.x_dims * actual_ligand_size)
            loss_0_x_pocket = loss_0_x_pocket / \
                (self.x_dims * pocket['size']).clamp_min(1)
            loss_0 = loss_0_x_ligand + loss_0_x_pocket + loss_0_h

        else:
            # Note: SNR_weight should be negative
            loss_t = -self.T * 0.5 * SNR_weight * (error_t_lig + error_t_pocket)
            loss_0 = loss_0_x_ligand + loss_0_x_pocket + loss_0_h
            loss_0 = loss_0 + neg_log_const_0

        nll = loss_t + loss_0 + kl_prior

        if not (self.loss_type == 'l2' and self.training):
            nll = nll - delta_log_px

            nll = nll - log_pN

        if self.auxiliary_vina and self.training:
            info['diffusion_loss'] = nll.mean(0)
            x_lig_hat = xh_lig_hat[:, :self.x_dims]
            h_lig_hat = xh_lig_hat[:, self.x_dims:]
            weighted_vina = (
                self.auxiliary_vina_weight_schedule(t_int.long()) *
                self.vina_potential(
                    x_lig_hat, h_lig_hat, ligand['mask'],
                    pocket['x'], pocket['one_hot'], pocket['mask'],
                    clamp=self.clamp_vina,
                )
            )
            if cfg_drop_mask is not None:
                weighted_vina = weighted_vina * (~cfg_drop_mask).float()
            if self.clamp_weighted_vina is not None:
                weighted_vina = torch.clamp(
                    weighted_vina, max=self.clamp_weighted_vina)
            nll = nll + weighted_vina
            info['weighted_vina'] = weighted_vina.mean(0)

        info['error_t_lig'] = error_t_lig.mean(0)
        info['error_t_pocket'] = error_t_pocket.mean(0)
        info['SNR_weight'] = SNR_weight.mean(0)
        info['loss_0'] = loss_0.mean(0)
        info['kl_prior'] = kl_prior.mean(0)
        info['delta_log_px'] = delta_log_px.mean(0)
        info['neg_log_const_0'] = neg_log_const_0.mean(0)
        info['log_pN'] = log_pN.mean(0)
        return nll, info

    def vina_potential(self, atom_x, atom_one_hot, batch_mask,
                       pocket_x, pocket_one_hot, pocket_mask, clamp=None):
        batch_size = int(batch_mask.max().item()) + 1 \
            if batch_mask.numel() else 0
        out = atom_x.new_zeros(batch_size)
        if batch_size == 0 or atom_x.numel() == 0 or pocket_x.numel() == 0:
            return out

        same_complex = batch_mask[:, None] == pocket_mask[None, :]
        lig_idx, pocket_idx = torch.where(same_complex)
        if lig_idx.numel() == 0:
            return out

        distances = torch.linalg.vector_norm(
            atom_x[lig_idx] - pocket_x[pocket_idx], dim=1)
        if self._vina_cutoff is not None:
            within_cutoff = distances <= self._vina_cutoff
            lig_idx = lig_idx[within_cutoff]
            pocket_idx = pocket_idx[within_cutoff]
            distances = distances[within_cutoff]
            if lig_idx.numel() == 0:
                return out

        radii = self._vina_radii.to(atom_x.device, atom_x.dtype)
        lig_types = atom_one_hot.argmax(dim=1)
        pocket_types = pocket_one_hot.argmax(dim=1)
        surface_distance = distances - (
            radii[lig_types[lig_idx]] + radii[pocket_types[pocket_idx]])

        gauss_1 = torch.exp(-((surface_distance / 0.5) ** 2))
        gauss_2 = torch.exp(-(((surface_distance - 3.0) / 2.0) ** 2))
        repulsion = torch.clamp(-surface_distance, min=0.0) ** 2

        pair_energy = (
            -0.035579 * gauss_1
            - 0.005156 * gauss_2
            + 0.840245 * repulsion
        )
        if clamp is not None:
            pair_energy = torch.clamp(pair_energy, max=clamp)
        return scatter_add(
            pair_energy, batch_mask[lig_idx], dim=0, dim_size=batch_size)

    def log_metrics(self, metrics_dict, split, batch_size=None, **kwargs):
        for m, value in metrics_dict.items():
            self.log(f'{m}/{split}', value, batch_size=batch_size, **kwargs)

    def _gradient_monitor_metrics(self, diffusion_loss, vina_loss):
        parameters = tuple(
            parameter for parameter in self.ddpm.parameters()
            if parameter.requires_grad
        )
        diffusion_grads = torch.autograd.grad(
            diffusion_loss, parameters, retain_graph=True,
            allow_unused=True)
        if vina_loss.requires_grad:
            vina_grads = torch.autograd.grad(
                vina_loss, parameters, retain_graph=True,
                allow_unused=True)
        else:
            vina_grads = (None,) * len(parameters)

        diffusion_sq_norm = diffusion_loss.new_zeros((), dtype=torch.float32)
        vina_sq_norm = diffusion_loss.new_zeros((), dtype=torch.float32)
        dot_product = diffusion_loss.new_zeros((), dtype=torch.float32)
        for diffusion_grad, vina_grad in zip(diffusion_grads, vina_grads):
            if diffusion_grad is not None:
                diffusion_sq_norm += diffusion_grad.detach().float().square().sum()
            if vina_grad is not None:
                vina_sq_norm += vina_grad.detach().float().square().sum()
            if diffusion_grad is not None and vina_grad is not None:
                dot_product += (
                    diffusion_grad.detach().float() *
                    vina_grad.detach().float()
                ).sum()

        diffusion_norm = diffusion_sq_norm.sqrt()
        vina_norm = vina_sq_norm.sqrt()
        eps = self.gradient_monitor_eps
        return {
            'grad_norm_diffusion': diffusion_norm,
            'grad_norm_vina': vina_norm,
            'grad_ratio_vina_diffusion': vina_norm / (diffusion_norm + eps),
            'grad_cosine_vina_diffusion': dot_product / (
                diffusion_norm * vina_norm + eps),
        }

    def training_step(self, data, *args):
        try:
            nll, info = self.forward(data)
        except ValueError as exc:
            if 'Non-finite values detected' not in str(exc):
                raise
            warnings.warn(f'Non-finite forward pass; skipping batch: {exc}')
            self.log('skipped_nonfinite/train', 1.0,
                     batch_size=len(data['num_lig_atoms']),
                     on_step=True, on_epoch=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None
        except RuntimeError as e:
            if self.trainer.num_devices < 2 and 'out of memory' in str(e):
                warnings.warn('CUDA ran out of memory; skipping batch.')
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return None
            else:
                raise e

        if not torch.isfinite(nll).all():
            warnings.warn('Non-finite NLL; skipping batch.')
            self.log('skipped_nonfinite/train', 1.0,
                     batch_size=len(data['num_lig_atoms']),
                     on_step=True, on_epoch=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None

        loss = nll.mean(0)

        if 'weighted_vina' in info:
            vina_loss = info['weighted_vina']
            diffusion_loss = info['diffusion_loss']
            info['abs_weighted_vina'] = vina_loss.detach().abs()

            global_step = int(self.global_step)
            should_monitor = (
                self.gradient_monitor_enabled and
                global_step % self.gradient_monitor_every_n_steps == 0 and
                global_step != self._last_gradient_monitor_step
            )
            if should_monitor:
                info.update(self._gradient_monitor_metrics(
                    diffusion_loss, vina_loss))
                self._last_gradient_monitor_step = global_step

        info['loss'] = loss
        self.log_metrics(info, 'train', batch_size=len(data['num_lig_atoms']))

        return info

    def _shared_eval(self, data, prefix, *args):
        nll, info = self.forward(data)
        loss = nll.mean(0)

        info['loss'] = loss

        self.log_metrics(info, prefix, batch_size=len(data['num_lig_atoms']),
                         sync_dist=True)

        return info

    def validation_step(self, data, *args):
        self._shared_eval(data, 'val', *args)

    def test_step(self, data, *args):
        self._shared_eval(data, 'test', *args)

    def on_validation_epoch_end(self):

        if not self.trainer.is_global_zero:
            return

        if self.eval_params.n_eval_samples <= 0:
            return

        if (self.current_epoch + 1) % self.eval_epochs == 0:
            sampling_results = self.sample_and_analyze_given_pocket(
                self.eval_params.n_eval_samples, self.val_dataset,
                batch_size=self.eval_batch_size)
            self.log_metrics(sampling_results, 'val')

    def analyze_sample(self, molecules, atom_types, aa_types, receptors=None):
        kl_div_atom = self.ligand_type_distribution.kl_divergence(atom_types) \
            if self.ligand_type_distribution is not None else -1
        kl_div_aa = self.pocket_type_distribution.kl_divergence(aa_types) \
            if self.pocket_type_distribution is not None else -1

        rdmols = [build_molecule(*graph, self.dataset_info) for graph in molecules]

        (validity, connectivity, uniqueness, novelty), (_, connected_mols) = \
            self.ligand_metrics.evaluate_rdmols(rdmols)

        qed, sa, logp, lipinski, diversity = \
            self.molecule_properties.evaluate_mean(connected_mols)

        out = {
            'kl_div_atom_types': kl_div_atom,
            'kl_div_residue_types': kl_div_aa,
            'Validity': validity,
            'Connectivity': connectivity,
            'Uniqueness': uniqueness,
            'Novelty': novelty,
            'QED': qed,
            'SA': sa,
            'LogP': logp,
            'Lipinski': lipinski,
            'Diversity': diversity
        }

        if receptors is not None:
            docking_molecules = []
            docking_receptors = []
            for molecule, receptor in zip(rdmols, receptors):
                valid, _ = self.ligand_metrics.compute_validity([molecule])
                connected, _, _ = self.ligand_metrics.compute_connectivity(valid)
                if connected:
                    docking_molecules.append(connected[0])
                    docking_receptors.append(receptor)
            out['smina_score'] = (
                np.mean(smina_score(docking_molecules, docking_receptors))
                if docking_molecules else float('nan')
            )

        return out

    def get_full_path(self, receptor_name):
        pdb, suffix = receptor_name.split('.')
        receptor_name = f'{pdb.upper()}-{suffix}.pdb'
        return Path(self.datadir, 'val', receptor_name)

    @torch.no_grad()
    def sample_and_analyze_given_pocket(self, n_samples, dataset=None,
                                        batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        batch_size = min(batch_size, n_samples)

        molecules = []
        atom_types = []
        aa_types = []
        receptors = []
        for i in range(math.ceil(n_samples / batch_size)):

            n_samples_batch = min(batch_size, n_samples - len(molecules))

            batch = dataset.collate_fn(
                [dataset[(i * batch_size + j) % len(dataset)]
                 for j in range(n_samples_batch)]
            )

            ligand, pocket = self.get_ligand_and_pocket(batch)
            receptors.extend([self.get_full_path(x) for x in batch['receptors']])

            num_nodes_lig = self.ddpm.size_distribution.sample_conditional(
                n1=None, n2=pocket['size'])

            xh_lig, xh_pocket, lig_mask, _ = self.ddpm.sample_given_pocket(
                pocket, num_nodes_lig, cfg_params=self._cfg_params())

            x = xh_lig[:, :self.x_dims].detach().cpu()
            atom_type = xh_lig[:, self.x_dims:].argmax(1).detach().cpu()
            lig_mask = lig_mask.cpu()

            molecules.extend(list(
                zip(utils.batch_to_list(x, lig_mask),
                    utils.batch_to_list(atom_type, lig_mask))
            ))

            atom_types.extend(atom_type.tolist())
            aa_types.extend(
                xh_pocket[:, self.x_dims:].argmax(1).detach().cpu().tolist())

        return self.analyze_sample(molecules, atom_types, aa_types,
                                   receptors=receptors)


    def prepare_pocket(self, biopython_residues, repeats=1):

        pocket_atoms = [
            atom
            for residue in biopython_residues
            for atom in residue.get_atoms()
            if atom.element != 'H'
            and atom.element.capitalize() in self.pocket_type_encoder
        ]
        pocket_coord = torch.tensor(
            np.array([atom.get_coord() for atom in pocket_atoms]),
            device=self.device, dtype=FLOAT_TYPE)
        pocket_types = torch.tensor(
            [self.pocket_type_encoder[atom.element.capitalize()]
             for atom in pocket_atoms], device=self.device)

        pocket_one_hot = F.one_hot(
            pocket_types, num_classes=len(self.pocket_type_encoder)
        )

        pocket_size = torch.tensor([len(pocket_coord)] * repeats,
                                   device=self.device, dtype=INT_TYPE)
        pocket_mask = torch.repeat_interleave(
            torch.arange(repeats, device=self.device, dtype=INT_TYPE),
            len(pocket_coord)
        )

        pocket = {
            'x': pocket_coord.repeat(repeats, 1),
            'one_hot': pocket_one_hot.repeat(repeats, 1),
            'size': pocket_size,
            'mask': pocket_mask
        }

        return pocket

    def generate_ligands(self, pdb_file, n_samples, pocket_ids=None,
                         ref_ligand=None, num_nodes_lig=None, sanitize=False,
                         largest_frag=False, relax_iter=0, timesteps=None,
                         n_nodes_bias=0, n_nodes_min=0, **kwargs):
        """
        Generate ligands given a pocket
        Args:
            pdb_file: PDB filename
            n_samples: number of samples
            pocket_ids: list of pocket residues in <chain>:<resi> format
            ref_ligand: alternative way of defining the pocket based on a
                reference ligand given in <chain>:<resi> format if the ligand is
                contained in the PDB file, or path to an SDF file that
                contains the ligand
            num_nodes_lig: number of ligand nodes for each sample (list of
                integers), sampled randomly if 'None'
            sanitize: whether to sanitize molecules or not
            largest_frag: only return the largest fragment
            relax_iter: number of force field optimization steps
            timesteps: number of denoising steps, use training value if None
            n_nodes_bias: added to the sampled (or provided) number of nodes
            n_nodes_min: lower bound on the number of sampled nodes
        Returns:
            list of molecules
        """

        assert (pocket_ids is None) ^ (ref_ligand is None)

        self.ddpm.eval()

        pdb_struct = PDBParser(QUIET=True).get_structure('', pdb_file)[0]
        if pocket_ids is not None:
            residues = [
                pdb_struct[x.split(':')[0]][(' ', int(x.split(':')[1]), ' ')]
                for x in pocket_ids]

        else:
            residues = utils.get_pocket_from_ligand(pdb_struct, ref_ligand)

        pocket = self.prepare_pocket(residues, repeats=n_samples)

        pocket_com_before = scatter_mean(pocket['x'], pocket['mask'], dim=0)

        if num_nodes_lig is None:
            num_nodes_lig = self.ddpm.size_distribution.sample_conditional(
                n1=None, n2=pocket['size'])

        num_nodes_lig = num_nodes_lig + n_nodes_bias

        num_nodes_lig = torch.clamp(num_nodes_lig, min=n_nodes_min)

        xh_lig, xh_pocket, lig_mask, pocket_mask = \
            self.ddpm.sample_given_pocket(
                pocket, num_nodes_lig, timesteps=timesteps,
                cfg_params=self._cfg_params())

        pocket_com_after = scatter_mean(
            xh_pocket[:, :self.x_dims], pocket_mask, dim=0)

        xh_pocket[:, :self.x_dims] += \
            (pocket_com_before - pocket_com_after)[pocket_mask]
        xh_lig[:, :self.x_dims] += \
            (pocket_com_before - pocket_com_after)[lig_mask]

        x = xh_lig[:, :self.x_dims].detach().cpu()
        atom_type = xh_lig[:, self.x_dims:].argmax(1).detach().cpu()
        lig_mask = lig_mask.cpu()

        molecules = []
        for mol_pc in zip(utils.batch_to_list(x, lig_mask),
                          utils.batch_to_list(atom_type, lig_mask)):

            mol = build_molecule(*mol_pc, self.dataset_info, add_coords=True)
            mol = process_molecule(mol,
                                   add_hydrogens=False,
                                   sanitize=sanitize,
                                   relax_iter=relax_iter,
                                   largest_frag=largest_frag)
            if mol is not None:
                molecules.append(mol)

        return molecules

    def configure_gradient_clipping(self, optimizer, gradient_clip_val,
                                    gradient_clip_algorithm):

        if not self.clip_grad:
            return

        max_grad_norm = 1.5 * self.gradnorm_queue.mean() + \
                        2 * self.gradnorm_queue.std()

        params = [p for g in optimizer.param_groups for p in g['params']]
        grad_norm = utils.get_grad_norm(params)

        self.clip_gradients(optimizer, gradient_clip_val=max_grad_norm,
                            gradient_clip_algorithm='norm')

        if float(grad_norm) > max_grad_norm:
            self.gradnorm_queue.add(float(max_grad_norm))
        else:
            self.gradnorm_queue.add(float(grad_norm))

class WeightSchedule:
    def __init__(self, T, max_weight, mode='linear'):
        if mode == 'linear':
            self.weights = torch.linspace(max_weight, 0, T + 1)
        elif mode == 'constant':
            self.weights = max_weight * torch.ones(T + 1)
        else:
            raise NotImplementedError(f'{mode} weight schedule is not '
                                      f'available.')

    def __call__(self, t_array):
        """ all values in t_array are assumed to be integers in [0, T] """
        weights = self.weights.to(t_array.device)
        return weights[t_array]
