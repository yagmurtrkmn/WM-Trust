"""
Train/val loss curves for NCWM / BISCUIT-NF training.

Wired via ``TrainValLossPlotCallback`` from each model's ``get_callbacks``.
Every run writes:

  <output_dir>/loss_curves.csv
  <output_dir>/loss_curves.png

and prints the path (so wandb runs are easy to find).

Overlay several runs:

  python experiments/ncwm_loss_curves.py \\
    path/to/run_a/loss_curves.csv=512h3L \\
    path/to/run_b/loss_curves.csv=cwm \\
    --out compare_loss.png
"""

from __future__ import annotations

import csv
import os
import traceback
from typing import List, Optional, Sequence, Tuple

# Headless / cluster-safe before pyplot import.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch


def _to_float(x) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return None
        return float(x.detach().cpu().item())
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _log_dir(trainer: pl.Trainer) -> Optional[str]:
    """Resolve a writable directory for loss_curves.* (TB, W&B, or trainer root)."""
    candidates = []

    logger = getattr(trainer, 'logger', None)
    if logger is not None:
        # TensorBoardLogger
        try:
            log_dir = getattr(logger, 'log_dir', None)
            if log_dir:
                candidates.append(log_dir)
        except Exception:
            pass
        # WandbLogger / Experiment-backed loggers
        try:
            experiment = getattr(logger, 'experiment', None)
            if experiment is not None:
                for attr in ('dir', 'log_dir'):
                    d = getattr(experiment, attr, None)
                    if d:
                        candidates.append(d)
        except Exception:
            pass
        try:
            save_dir = getattr(logger, 'save_dir', None)
            name = getattr(logger, 'name', None)
            version = getattr(logger, 'version', None)
            if save_dir and name is not None:
                parts = [save_dir, str(name)]
                if version is not None:
                    parts.append(str(version))
                candidates.append(os.path.join(*parts))
        except Exception:
            pass

    # ModelCheckpoint dir (often under wandb run or checkpoints/<Model>/...)
    try:
        ckpt = getattr(trainer, 'checkpoint_callback', None)
        if ckpt is not None and getattr(ckpt, 'dirpath', None):
            candidates.append(ckpt.dirpath)
    except Exception:
        pass

    default_root = getattr(trainer, 'default_root_dir', None)
    if default_root:
        candidates.append(default_root)

    for path in candidates:
        if not path:
            continue
        try:
            os.makedirs(path, exist_ok=True)
            return path
        except Exception:
            continue
    return None


def plot_loss_curves(
    epochs: Sequence[int],
    train_losses: Sequence[Optional[float]],
    val_losses: Sequence[Optional[float]],
    out_path: str,
    title: str = 'train vs val loss',
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tr = [(e, v) for e, v in zip(epochs, train_losses) if v is not None]
    va = [(e, v) for e, v in zip(epochs, val_losses) if v is not None]
    if tr:
        ax.plot([e for e, _ in tr], [v for _, v in tr], label='train_loss', color='#1f77b4')
    if va:
        ax.plot([e for e, _ in va], [v for _, v in va], label='val_loss', color='#d62728')
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if tr or va:
        ax.legend()
    fig.tight_layout()
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_loss_csv(
    path: str,
    epochs: Sequence[int],
    train_losses: Sequence[Optional[float]],
    val_losses: Sequence[Optional[float]],
) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss'])
        writer.writeheader()
        for e, tr, va in zip(epochs, train_losses, val_losses):
            writer.writerow({
                'epoch': e,
                'train_loss': '' if tr is None else f'{tr:.8g}',
                'val_loss': '' if va is None else f'{va:.8g}',
            })


def read_loss_csv(path: str) -> Tuple[List[int], List[Optional[float]], List[Optional[float]]]:
    epochs, train, val = [], [], []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            epochs.append(int(row['epoch']))
            train.append(float(row['train_loss']) if row.get('train_loss') not in (None, '') else None)
            val.append(float(row['val_loss']) if row.get('val_loss') not in (None, '') else None)
    return epochs, train, val


class TrainValLossPlotCallback(pl.Callback):
    """Record epoch train/val loss and refresh CSV + PNG under the run log dir."""

    def __init__(self, filename_stem: str = 'loss_curves'):
        super().__init__()
        self.filename_stem = filename_stem
        self.epochs: List[int] = []
        self.train_losses: List[Optional[float]] = []
        self.val_losses: List[Optional[float]] = []
        self._batch_train: List[float] = []
        self._epoch_train: Optional[float] = None
        self._last_val: Optional[float] = None
        self._out_dir: Optional[str] = None

    def _title(self, pl_module) -> str:
        hparams = getattr(pl_module, 'hparams', None)
        model_name = type(pl_module).__name__
        title_bits = [f'{model_name} train vs val loss']
        if hparams is not None:
            hd = getattr(hparams, 'hidden_dim', None)
            nl = getattr(hparams, 'num_layers', None)
            uf = getattr(hparams, 'use_flow', None)
            nflows = getattr(hparams, 'num_flows', None)
            c_hid = getattr(hparams, 'c_hid', None)
            if hd is not None and nl is not None:
                title_bits.append(f'hidden_dim={hd}, num_layers={nl}')
            if uf is not None:
                title_bits.append('flow' if uf else 'identity')
            elif nflows is not None:
                title_bits.append(f'num_flows={nflows}')
            if c_hid is not None and hd is None:
                title_bits.append(f'c_hid={c_hid}')
        return ' | '.join(title_bits)

    def _output_dirs(self, trainer: pl.Trainer, pl_module) -> List[str]:
        """Primary log dir + a local checkpoints/ mirror (wandb runs often hide files)."""
        dirs: List[str] = []
        primary = _log_dir(trainer)
        if primary:
            dirs.append(primary)

        # Always also mirror under checkpoints/<ModelName>/ so train_nf plots
        # are findable even when WandB owns the trainer logger.
        model_name = type(pl_module).__name__
        logger = getattr(trainer, 'logger', None)
        run_tag = None
        if logger is not None:
            run_tag = getattr(logger, 'name', None) or getattr(logger, 'version', None)
            try:
                experiment = getattr(logger, 'experiment', None)
                if experiment is not None and getattr(experiment, 'id', None):
                    run_tag = run_tag or experiment.id
            except Exception:
                pass
        mirror = os.path.join('checkpoints', model_name)
        if run_tag:
            # sanitize path separators from long logger names
            safe = str(run_tag).replace(os.sep, '_').replace('/', '_')[:120]
            mirror = os.path.join(mirror, safe)
        dirs.append(mirror)

        # de-dupe while preserving order
        seen = set()
        unique = []
        for d in dirs:
            key = os.path.abspath(d)
            if key not in seen:
                seen.add(key)
                unique.append(d)
        return unique

    def _flush(self, trainer, pl_module, *, announce: bool = False) -> None:
        if not self.epochs:
            return
        out_dirs = self._output_dirs(trainer, pl_module)
        if not out_dirs:
            print('[TrainValLossPlotCallback] WARNING: could not resolve output dir; '
                  'loss_curves not written.')
            return
        self._out_dir = out_dirs[0]
        title = self._title(pl_module)
        written = []
        try:
            for out_dir in out_dirs:
                os.makedirs(out_dir, exist_ok=True)
                csv_path = os.path.join(out_dir, f'{self.filename_stem}.csv')
                png_path = os.path.join(out_dir, f'{self.filename_stem}.png')
                write_loss_csv(csv_path, self.epochs, self.train_losses, self.val_losses)
                plot_loss_curves(
                    self.epochs, self.train_losses, self.val_losses, png_path,
                    title=title,
                )
                written.append(png_path)

            # Surface the plot in WandB UI when that logger is active.
            logger = getattr(trainer, 'logger', None)
            if logger is not None and written:
                try:
                    import wandb
                    if getattr(wandb, 'run', None) is not None:
                        wandb.log({
                            'loss_curves': wandb.Image(written[0], caption=title),
                        }, commit=False)
                except Exception:
                    pass

            if announce:
                for path in written:
                    print(f'[TrainValLossPlotCallback] wrote {path}')
        except Exception as exc:
            print(f'[TrainValLossPlotCallback] FAILED to write loss curves: {exc}')
            traceback.print_exc()

    def _record(self, epoch: int, train: Optional[float], val: Optional[float]) -> None:
        if self.epochs and self.epochs[-1] == epoch:
            self.train_losses[-1] = train if train is not None else self.train_losses[-1]
            self.val_losses[-1] = val if val is not None else self.val_losses[-1]
        else:
            self.epochs.append(epoch)
            self.train_losses.append(train)
            self.val_losses.append(val)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        loss = None
        if isinstance(outputs, dict) and 'loss' in outputs:
            loss = _to_float(outputs['loss'])
        elif isinstance(outputs, torch.Tensor):
            loss = _to_float(outputs)
        if loss is None:
            loss = _to_float(trainer.callback_metrics.get('train_loss_step'))
        if loss is None:
            loss = _to_float(trainer.callback_metrics.get('train_loss'))
        if loss is not None:
            self._batch_train.append(loss)

    def on_train_epoch_end(self, trainer, pl_module):
        if self._batch_train:
            self._epoch_train = float(sum(self._batch_train) / len(self._batch_train))
        else:
            self._epoch_train = _to_float(trainer.callback_metrics.get('train_loss_epoch'))
            if self._epoch_train is None:
                self._epoch_train = _to_float(trainer.callback_metrics.get('train_loss'))
        self._batch_train = []

        # Keep a train-only row so curves update even when val is skipped this epoch.
        epoch = int(trainer.current_epoch)
        self._record(epoch, self._epoch_train, self._last_val)
        self._flush(trainer, pl_module, announce=(epoch == 0))

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = int(trainer.current_epoch)
        train = self._epoch_train
        if train is None:
            train = _to_float(trainer.callback_metrics.get('train_loss_epoch'))
        if train is None:
            train = _to_float(trainer.callback_metrics.get('train_loss'))
        val = _to_float(trainer.callback_metrics.get('val_loss'))
        if val is None:
            val = _to_float(trainer.callback_metrics.get('val_loss_epoch'))
        self._last_val = val
        self._record(epoch, train, val)
        self._flush(trainer, pl_module, announce=True)

    def on_fit_end(self, trainer, pl_module):
        self._flush(trainer, pl_module, announce=True)
        if self._out_dir:
            print(f'[TrainValLossPlotCallback] final curves in: {self._out_dir}')


def overlay_val_curves(
    runs: Sequence[Tuple[str, str]],
    out_path: str,
    metric: str = 'val_loss',
) -> None:
    """Overlay loss curves from several runs. ``runs``: (csv_path, legend_label)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for csv_path, label in runs:
        epochs, train, val = read_loss_csv(csv_path)
        series = val if metric == 'val_loss' else train
        pts = [(e, v) for e, v in zip(epochs, series) if v is not None]
        if not pts:
            print(f'[warn] no {metric} points in {csv_path}')
            continue
        ax.plot([e for e, _ in pts], [v for _, v in pts], label=label)
    ax.set_xlabel('epoch')
    ax.set_ylabel(metric)
    ax.set_title(f'{metric} comparison')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'Saved {out_path}')


def _parse_run_arg(arg: str) -> Tuple[str, str]:
    if '=' in arg:
        path, label = arg.split('=', 1)
        return path, label
    return arg, os.path.basename(os.path.dirname(arg) or arg)
