import argparse
import csv
from pathlib import Path
import warnings

import torch
import pytorch_lightning as pl
import yaml
import numpy as np

from models.i2diff import LigandPocketDDPM
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger


def merge_args_and_yaml(args, config_dict, cli_overrides=None):
    """Merge YAML values without hiding explicitly provided CLI arguments."""
    arg_dict = args.__dict__
    cli_overrides = set() if cli_overrides is None else set(cli_overrides)
    for key, value in config_dict.items():
        if key in cli_overrides:
            continue
        if key in arg_dict:
            warnings.warn(
                f"Argument '{key}' (value: {arg_dict[key]}) will be "
                f"overwritten with {value} from the config file.")
        arg_dict[key] = argparse.Namespace(**value) if isinstance(value, dict) else value
    return args


def merge_configs(config, resume_config, protected_keys=None):
    """Merge checkpoint hyperparameters while preserving selected YAML keys."""
    protected_keys = set(protected_keys or ())
    for key, value in resume_config.items():
        if key in protected_keys:
            continue
        if isinstance(value, argparse.Namespace):
            value = vars(value)
        if key in config and config[key] != value:
            warnings.warn(
                f"Config parameter '{key}' (value: {config[key]}) will be "
                f"overwritten with {value} from the checkpoint.")
        config[key] = value
    return config


def initialize_model_weights(model, checkpoint_path):
    """Warm-start ``model`` from a checkpoint without restoring trainer state.

    This is intentionally different from Lightning's ``ckpt_path`` resume:
    only the model state is loaded. Optimizer/scheduler state, epoch,
    global_step, callbacks, and checkpoint hyperparameters are not restored.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path, map_location=torch.device('cpu'))
    if 'state_dict' not in checkpoint:
        raise KeyError(
            f"Initialization checkpoint has no 'state_dict': {checkpoint_path}")

    state_dict = checkpoint['state_dict']
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Strict initialization unexpectedly returned incompatible keys: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}")

    n_tensors = len(state_dict)
    n_values = sum(value.numel() for value in state_dict.values())
    print("[INIT] Warm-started model weights only")
    print(f"[INIT] checkpoint={checkpoint_path.resolve()}")
    print(
        f"[INIT] source_epoch={checkpoint.get('epoch')} "
        f"source_global_step={checkpoint.get('global_step')}")
    print(f"[INIT] state_tensors={n_tensors} state_values={n_values}")
    print("[INIT] missing_keys=[] unexpected_keys=[]")
    print("[INIT] optimizer/epoch/global_step/config were NOT restored")
    if hasattr(model, 'hparams'):
        model.hparams['initialization_checkpoint'] = str(
            checkpoint_path.resolve())
        model.hparams['initialization_source_epoch'] = checkpoint.get('epoch')
        model.hparams['initialization_source_global_step'] = checkpoint.get(
            'global_step')
    return checkpoint


class ClearCUDACacheCallback(pl.Callback):
    """每隔 N 个 step 清理一次 CUDA 缓存，缓解显存碎片化（可选）。"""
    def __init__(self, every_n_steps: int):
        self.every_n_steps = every_n_steps

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.every_n_steps <= 0:
            return
        global_step = trainer.global_step
        if global_step > 0 and global_step % self.every_n_steps == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _csv_logger_version(metrics_csv):
    """Return the numeric CSVLogger version for stable resume merging."""
    name = metrics_csv.parent.name
    if name.startswith('version_'):
        try:
            return int(name.split('_', 1)[1])
        except ValueError:
            pass
    return -1


def load_historical_best_score(csv_root, monitor='loss/val', mode='min',
                               max_epoch=None):
    """Read the best monitored score recorded before a legacy resume.

    Older checkpoints did not persist ``EpochAndBestCheckpointCallback`` state.
    CSVLogger files are therefore used as a compatibility fallback.  Later
    ``version_*`` logs override repeated epochs from earlier resume sessions,
    matching the plotting/evaluation merge convention used in this project.
    """
    if mode not in {'min', 'max'}:
        raise ValueError(f"Unsupported checkpoint mode: {mode}")

    csv_root = Path(csv_root)
    metrics_files = sorted(
        csv_root.glob('version_*/metrics.csv'),
        key=_csv_logger_version,
    )
    direct_metrics = csv_root / 'metrics.csv'
    if not metrics_files and direct_metrics.is_file():
        metrics_files = [direct_metrics]

    values_by_epoch = {}
    for metrics_csv in metrics_files:
        per_epoch = {}
        with metrics_csv.open('r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or monitor not in reader.fieldnames:
                continue
            epoch_key = 'epoch' if 'epoch' in reader.fieldnames else 'Epoch'
            if epoch_key not in reader.fieldnames:
                continue

            for row in reader:
                try:
                    epoch = int(float(row[epoch_key]))
                    score = float(row[monitor])
                except (KeyError, TypeError, ValueError):
                    continue
                if max_epoch is not None and epoch > int(max_epoch):
                    continue
                if not np.isfinite(score):
                    continue
                per_epoch.setdefault(epoch, []).append(score)

        for epoch, scores in per_epoch.items():
            values_by_epoch[epoch] = float(np.mean(scores))

    if not values_by_epoch:
        return None
    selector = min if mode == 'min' else max
    return float(selector(values_by_epoch.values()))


class EpochAndBestCheckpointCallback(pl.Callback):
    """每轮只保存一个 checkpoint；若该轮刷新最优，则文件名使用 best-model 前缀。

    save_every_epoch=True：每轮都保存（最优 -> best-model-epoch{NN}.ckpt，否则 epoch{NN}.ckpt）
    save_every_epoch=False：仅在刷新最优时保存 best-model-epoch{NN}.ckpt
    """
    def __init__(self, dirpath: Path, monitor: str = "loss/val", mode: str = "min",
                 save_every_epoch: bool = True, initial_best_score=None):
        self.dirpath = Path(dirpath)
        self.monitor = monitor
        self.mode = mode
        self.save_every_epoch = save_every_epoch
        self.best_score = (None if initial_best_score is None
                           else float(initial_best_score))

    @property
    def state_key(self):
        return (f"{self.__class__.__qualname__}[monitor={self.monitor},"
                f"mode={self.mode}]")

    def state_dict(self):
        """Persist the global best score in every newly written checkpoint."""
        return {'best_score': self.best_score}

    def load_state_dict(self, state_dict):
        """Restore the global best score when Lightning resumes training."""
        best_score = state_dict.get('best_score')
        self.best_score = (None if best_score is None else float(best_score))

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < self.best_score
        return score > self.best_score

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        if not trainer.is_global_zero:
            return

        self.dirpath.mkdir(parents=True, exist_ok=True)
        epoch_num = trainer.current_epoch + 1
        monitor_value = trainer.callback_metrics.get(self.monitor)

        is_best = False
        if monitor_value is not None:
            score = float(monitor_value.detach().cpu().item() if torch.is_tensor(monitor_value) else monitor_value)
            if self._is_better(score):
                self.best_score = score
                is_best = True

        if is_best:
            filename = f"best-model-epoch{epoch_num:02d}.ckpt"
        elif self.save_every_epoch:
            filename = f"epoch{epoch_num:02d}.ckpt"
        else:
            return
        trainer.save_checkpoint(str(self.dirpath / filename))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    checkpoint_mode = p.add_mutually_exclusive_group()
    checkpoint_mode.add_argument(
        '--resume', type=str, default=None,
        help='Continue the same run, restoring optimizer/trainer/config state.')
    checkpoint_mode.add_argument(
        '--init_from', type=str, default=None,
        help='Warm-start model weights only; start a new optimizer/run at step 0.')
    args = p.parse_args()
    cli_overrides = {
        key for key in ('init_from',)
        if getattr(args, key) is not None
    }

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    assert 'resume' not in config

    ckpt_path = None if args.resume is None else Path(args.resume)
    resume_checkpoint = None
    if args.resume is not None:
        resume_checkpoint = torch.load(
            ckpt_path, map_location=torch.device('cpu'))
        resume_config = resume_checkpoint['hyper_parameters']
        
        protected_keys = [
            'early_stopping', 'early_stopping_patience',
            'n_epochs',
            'batch_size', 'accumulate_grad_batches', 'clear_cuda_cache_every_n_steps',
            'save_every_epoch', 'max_steps',
            'eval_epochs', 'eval_params',
        ]
        config = merge_configs(config, resume_config, protected_keys=protected_keys)

    args = merge_args_and_yaml(args, config, cli_overrides=cli_overrides)

    seed = getattr(args, 'seed', 42)
    pl.seed_everything(seed, workers=True)

    out_dir = Path(args.logdir, args.run_name)
    histogram_file = Path(args.datadir, 'size_distribution.npy')
    histogram = np.load(histogram_file).tolist()
    pl_module = LigandPocketDDPM(
        outdir=out_dir,
        dataset=args.dataset,
        datadir=args.datadir,
        batch_size=args.batch_size,
        lr=args.lr,
        egnn_params=args.egnn_params,
        diffusion_params=args.diffusion_params,
        num_workers=args.num_workers,
        clip_grad=args.clip_grad,
        eval_epochs=getattr(args, 'eval_epochs', 1),
        eval_params=getattr(args, 'eval_params', None),
        loss_params=args.loss_params,
        node_histogram=histogram,
        cfg_training=getattr(args, 'cfg_training', None),
        cfg_guidance=getattr(args, 'cfg_guidance', None),
        gradient_monitor=getattr(args, 'gradient_monitor', None),
    )

    if ckpt_path is None and args.init_from is not None:
        initialize_model_weights(pl_module, args.init_from)

    loggers = []
    if args.wandb_params.mode != 'disabled':
        try:
            wandb_logger = pl.loggers.WandbLogger(
                save_dir=args.logdir,
                project='ligand-pocket-ddpm',
                group=args.wandb_params.group,
                name=args.run_name,
                id=args.run_name,
                resume='must' if args.resume is not None else False,
                entity=args.wandb_params.entity,
                mode=args.wandb_params.mode,
                log_model=False,
            )
            loggers.append(wandb_logger)
        except Exception as e:
            print(f"[WARNING] Failed to initialize WandbLogger: {e}")
            print("[INFO] Continuing without wandb logging...")

    historical_best_score = None
    if resume_checkpoint is not None:
        resume_epoch = resume_checkpoint.get('epoch')
        csv_root = Path(out_dir, 'csv')
        if not csv_root.is_dir() and ckpt_path.parent.name == 'checkpoints':
            csv_root = ckpt_path.parent.parent / 'csv'
        historical_best_score = load_historical_best_score(
            csv_root=csv_root,
            monitor='loss/val',
            mode='min',
            max_epoch=resume_epoch,
        )
        if historical_best_score is None:
            warnings.warn(
                "Could not recover historical loss/val from CSV logs. "
                "A legacy checkpoint without callback state will treat the "
                "first validation after resume as the initial best.")
        else:
            print(
                f"[RESUME] historical best loss/val="
                f"{historical_best_score:.8g} through checkpoint epoch "
                f"{resume_epoch}")

    checkpoint_callback = EpochAndBestCheckpointCallback(
        dirpath=Path(out_dir, 'checkpoints'),
        monitor="loss/val",
        mode="min",
        save_every_epoch=getattr(args, 'save_every_epoch', True),
        initial_best_score=historical_best_score,
    )
    
    callbacks_list = [checkpoint_callback]
    checkpoint_every_n_steps = int(
        getattr(args, 'checkpoint_every_n_steps', 0))
    if checkpoint_every_n_steps > 0:
        callbacks_list.append(pl.callbacks.ModelCheckpoint(
            dirpath=Path(out_dir, 'checkpoints'),
            filename='step-{step:08d}',
            auto_insert_metric_name=False,
            every_n_train_steps=checkpoint_every_n_steps,
            save_on_train_epoch_end=False,
            save_top_k=-1,
            save_last=True,
        ))
    clear_cache_every = getattr(args, 'clear_cuda_cache_every_n_steps', 0)
    if clear_cache_every > 0:
        callbacks_list.append(ClearCUDACacheCallback(every_n_steps=clear_cache_every))
    if getattr(args, 'early_stopping', True):
        early_stopping_patience = getattr(args, 'early_stopping_patience', 100)
        early_stop_callback = pl.callbacks.EarlyStopping(
            monitor="loss/val",
            patience=early_stopping_patience,
            mode="min",
            verbose=True,
            min_delta=0.0,
            strict=False,
        )
        callbacks_list.append(early_stop_callback)
    
    tb_logger = TensorBoardLogger(
        save_dir=str(out_dir),
        name="tb"
    )
    loggers.append(tb_logger)
    csv_logger = CSVLogger(
        save_dir=str(out_dir),
        name="csv"
    )
    loggers.append(csv_logger)
    
    trainer = pl.Trainer(
        max_epochs=args.n_epochs,
        max_steps=getattr(args, 'max_steps', -1),
        logger=loggers,
        callbacks=callbacks_list,
        enable_progress_bar=args.enable_progress_bar,
        num_sanity_val_steps=args.num_sanity_val_steps,
        accelerator='gpu', devices=args.gpus,
        strategy=('ddp' if args.gpus > 1 else 'auto'),
        precision=getattr(args, 'precision', 32),
        accumulate_grad_batches=getattr(args, 'accumulate_grad_batches', 1),
        val_check_interval=getattr(args, 'val_check_interval', 1.0),
        limit_val_batches=getattr(args, 'limit_val_batches', 1.0),
        log_every_n_steps=getattr(args, 'log_every_n_steps', 50),
        deterministic=getattr(args, 'deterministic', False),
    )

    trainer.fit(model=pl_module, ckpt_path=ckpt_path)
