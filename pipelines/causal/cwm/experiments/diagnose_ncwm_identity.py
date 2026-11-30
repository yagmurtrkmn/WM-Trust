"""
Diagnostic for the NCWM identity transition (``use_flow=False``).

Identity uses ``IdentityFlow``: the log-det Jacobian is 0, and the training
loss is only the Gaussian negative log-likelihood of ``EntangledTransition``.
A falling ``train_loss`` can come from the predicted std growing while the
mean stays at the copy-last-frame initialization (``predict_delta=True``
zeros the residual head, so the model starts at mu = z^t, log std = -2).
This script scores the mean directly.

What to try, in order
---------------------
1. Confirm the checkpoint is identity. Encode-decode error of the flow on
   autoencoder latents must be ~0 and the log-det Jacobian must be 0.
   If either is not, this is not an identity run.

2. On a held-out set of one-step pairs, compare the predicted mean
   mu(z^t, a) to z^{t+1}. Read it against two references computed on the
   same pairs:
   - copy baseline: predict z^{t+1} = z^t
   - action shuffle: same z^t, actions (and text, when used) permuted
   Also record the mean predicted sigma and the per-dimension R^2.

3. Overfit a *fresh* ``EntangledTransition`` (same width as the checkpoint,
   autoencoder frozen, no flow parameters) on a few hundred training pairs
   with the same Gaussian NLL as ``NCWM._get_loss``. Then score the mean
   on those pairs and on held-out pairs.
   - Tiny-set mean stays on the copy baseline: the MLP is not fitting the
     map. Rerun with a larger ``--hidden_dim`` / ``--num_layers``.
   - Tiny-set mean fits and the action shuffle gets worse, but held-out
     pairs stay on the copy baseline: the network can represent these
     transitions and is memorizing the tiny set. The full-data question is
     then optimization and data, and the full run should be judged by mean
     MSE, not by ``train_loss`` alone.
   - Tiny-set mean fits, and shuffling the action leaves MSE unchanged:
     the prediction is driven by z^t. Check that ``--text`` / ``--text_only``
     match the command that trained the checkpoint.

4. If the one-step mean beats the copy baseline and uses the action, read
   the open-loop curve (predicted mean fed back in) against teacher forcing
   (true z^t at every step). Teacher forcing low and open-loop rising means
   the one-step model is accurate and error accumulates over the horizon.

What this script runs
---------------------
- Identity check: ``flow`` then ``flow.reverse`` on real autoencoder latents,
  plus the mean absolute log-det Jacobian.
- One-step mean metrics on clean scaled latents: MSE, per-dimension R^2,
  mean sigma, copy baseline, action-shuffle MSE, clean Gaussian NLL.
- Tiny-set overfit of a newly initialized ``EntangledTransition`` with the
  training NLL (noise on z^t only, target left clean, ``num_samples`` as in
  training). Constant AdamW learning rate, gradient clip 1.0. The text
  encoder stays frozen; the text projection is trained when ``--text`` is set.
- Open-loop mean rollout and teacher-forced one-step MSE for ``--horizon``
  steps.

Later, for an NCWM flow checkpoint (``use_flow=True``)
-------------------------------------------------------
- MSE between latents and ``flow.reverse(flow(latents))``. A large value
  means the flow is not invertible in practice.
- Freeze that flow and overfit only ``EntangledTransition`` on a tiny set,
  with the same mean-MSE readouts as below.

Outside this diagnostic
-----------------------
Dense mapper, rule consistency, HSD, and language planning. Those ask
whether latent predictions line up with causal variables. Run them after
the one-step mean beats the copy baseline.

Examples
--------
# Score a trained identity checkpoint and overfit a fresh transition.
python experiments/diagnose_ncwm_identity.py \\
  --data_dir processed_data/gridworld_dataset \\
  --autoencoder_checkpoint pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --checkpoint checkpoints/NCWM/<run>/last.ckpt \\
  --text \\
  --output_dir diagnostics/ncwm_identity

# Capacity check only (no trained checkpoint yet).
python experiments/diagnose_ncwm_identity.py \\
  --data_dir processed_data/gridworld_dataset \\
  --autoencoder_checkpoint pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --text \\
  --hidden_dim 512 --num_layers 3 \\
  --output_dir diagnostics/ncwm_identity_capacity

# Score an existing checkpoint without the overfit.
python experiments/diagnose_ncwm_identity.py \\
  --data_dir processed_data/gridworld_dataset \\
  --autoencoder_checkpoint pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --checkpoint checkpoints/NCWM/<run>/last.ckpt \\
  --text --eval_only \\
  --output_dir diagnostics/ncwm_identity_eval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from experiments.datasets import GridworldDataset
from models.ae import Autoencoder
from models.ncwm import NCWM
from models.shared import EntangledTransition, IdentityFlow


INIT_LOGSTD = -2.0


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def hp_get(hparams, key, default=None):
    if hparams is None:
        return default
    if key in hparams:
        return hparams[key]
    return default


def count_trainable(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def learned_transition_params(transition: EntangledTransition) -> int:
    n = count_trainable(transition)
    if getattr(transition, 'text', False) and hasattr(transition, 'text_encoder'):
        n -= count_trainable(transition.text_encoder)
    return n


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().numpy())
    return obj


def load_split(args, split: str, return_text: bool) -> GridworldDataset:
    dataset = GridworldDataset(
        data_folder=args.data_dir,
        split=split,
        single_image=False,
        return_robot_state=True,
        return_targets=False,
        return_latents=False,
        triplet=False,
        seq_len=2,
        return_text=return_text,
        subsample_percentage=args.subsample_percentage,
        subsample_chunk=args.subsample_chunk,
        try_encodings=False,
    )
    return dataset


def episode_of(dataset: GridworldDataset, frame_idx: int) -> int:
    return int(frame_idx) // int(dataset.episode_length)


def one_step_starts(dataset: GridworldDataset) -> List[int]:
    limit = int(dataset.imgs.shape[0]) - 1
    return [int(s) for s in dataset.indices if int(s) < limit]


def rollout_starts(dataset: GridworldDataset, horizon: int) -> List[int]:
    length = int(dataset.episode_length)
    limit = int(dataset.imgs.shape[0]) - horizon
    starts = []
    for raw in dataset.indices:
        start = int(raw)
        if start >= limit:
            continue
        if (start % length) + horizon < length:
            starts.append(start)
    return starts


def take(rng: np.random.Generator, starts: Sequence[int], n: int) -> List[int]:
    starts = list(starts)
    if len(starts) <= n:
        return starts
    choice = rng.choice(len(starts), size=n, replace=False)
    return [starts[int(i)] for i in sorted(choice)]


def starts_in_episodes(dataset: GridworldDataset, starts: Sequence[int], episodes: Sequence[int]) -> List[int]:
    chosen = set(int(ep) for ep in episodes)
    return [s for s in starts if episode_of(dataset, s) in chosen]


@torch.no_grad()
def encode_frame_map(dataset, frame_ids: Sequence[int], autoencoder, device, batch_size: int, scale: float):
    unique = sorted(set(int(i) for i in frame_ids))
    frames = [dataset._prepare_imgs(dataset.imgs[i]) for i in unique]
    encoded = []
    autoencoder.eval()
    for start in range(0, len(frames), batch_size):
        batch = torch.stack(frames[start:start + batch_size], dim=0).to(device)
        encoded.append(autoencoder.encoder(batch).detach().cpu())
    latents = torch.cat(encoded, dim=0) * float(scale)
    table = {idx: latents[k] for k, idx in enumerate(unique)}
    return table


def _token_vector(array, index: int) -> torch.Tensor:
    vector = np.squeeze(np.asarray(array[index]))
    return torch.as_tensor(vector).long()


def _tokens_at(dataset, index: int) -> Optional[dict]:
    if not dataset.return_text:
        return None
    return {
        'input_ids': _token_vector(dataset.input_ids, index),
        'token_type_ids': _token_vector(dataset.token_type_ids, index),
        'attention_mask': _token_vector(dataset.attention_mask, index),
    }


def gather_pairs(dataset, starts: Sequence[int], autoencoder, device, batch_size: int, scale: float) -> dict:
    starts = [int(s) for s in starts]
    frames = []
    for start in starts:
        frames.extend([start, start + 1])
    table = encode_frame_map(dataset, frames, autoencoder, device, batch_size, scale)
    z_t = torch.stack([table[s] for s in starts], dim=0)
    z_t1 = torch.stack([table[s + 1] for s in starts], dim=0)
    action = torch.from_numpy(np.stack([np.asarray(dataset.robot_state[s], dtype=np.float32) for s in starts], axis=0))
    tokens = None
    if dataset.return_text:
        keys = ('input_ids', 'token_type_ids', 'attention_mask')
        tokens = {key: torch.stack([_tokens_at(dataset, s)[key] for s in starts], dim=0) for key in keys}
    return {'z_t': z_t, 'z_t1': z_t1, 'action': action, 'tokens': tokens}


def gather_rollouts(dataset, starts: Sequence[int], horizon: int, autoencoder, device, batch_size: int, scale: float) -> dict:
    starts = [int(s) for s in starts]
    frames = []
    for start in starts:
        frames.extend(range(start, start + horizon + 1))
    table = encode_frame_map(dataset, frames, autoencoder, device, batch_size, scale)
    z = torch.stack([
        torch.stack([table[s + t] for t in range(horizon + 1)], dim=0)
        for s in starts
    ], dim=0)
    action = torch.from_numpy(np.stack([
        np.stack([np.asarray(dataset.robot_state[s + t], dtype=np.float32) for t in range(horizon)], axis=0)
        for s in starts
    ], axis=0))
    tokens = None
    if dataset.return_text:
        keys = ('input_ids', 'token_type_ids', 'attention_mask')
        tokens = {
            key: torch.stack([
                torch.stack([_tokens_at(dataset, s + t)[key] for t in range(horizon)], dim=0)
                for s in starts
            ], dim=0)
            for key in keys
        }
    return {'z': z, 'action': action, 'tokens': tokens}


def move_pair(batch: dict, device: torch.device) -> dict:
    tokens = batch['tokens']
    return {
        'z_t': batch['z_t'].to(device),
        'z_t1': batch['z_t1'].to(device),
        'action': batch['action'].to(device),
        'tokens': None if tokens is None else {k: v.to(device) for k, v in tokens.items()},
    }


def move_rollout(batch: dict, device: torch.device) -> dict:
    tokens = batch['tokens']
    return {
        'z': batch['z'].to(device),
        'action': batch['action'].to(device),
        'tokens': None if tokens is None else {k: v.to(device) for k, v in tokens.items()},
    }


def slice_pair(batch: dict, idx: torch.Tensor) -> dict:
    tokens = batch['tokens']
    return {
        'z_t': batch['z_t'][idx],
        'z_t1': batch['z_t1'][idx],
        'action': batch['action'][idx],
        'tokens': None if tokens is None else {k: v[idx] for k, v in tokens.items()},
    }


def slice_tokens_time(tokens: Optional[dict], t: int) -> Optional[dict]:
    if tokens is None:
        return None
    return {k: v[:, t] for k, v in tokens.items()}


def per_dim_r2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    residual = (pred - target).pow(2).sum(dim=0)
    variance = (target - target.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    r2 = 1.0 - residual / variance.clamp_min(1e-8)
    return torch.where(variance > 1e-8, r2, torch.full_like(r2, float('nan')))


def transition_nll(transition, z_t, z_t1, action, tokens, noise_level: float, num_samples: int) -> torch.Tensor:
    """Gaussian NLL used by ``NCWM._get_loss`` for a one-step pair.

    Noise is added to z^t only. The target stays at the encoder mean.
    ``num_samples`` replicates each pair the same way training does.
    """
    batch, dim = z_t.shape
    z_t_s = z_t[:, None, :].expand(batch, num_samples, dim).contiguous()
    if noise_level > 0:
        z_t_s = z_t_s + torch.randn_like(z_t_s) * noise_level
    z_t1_s = z_t1[:, None, :].expand(batch, num_samples, dim).contiguous()
    return transition.sample_based_nll(
        z_t=z_t_s,
        z_t1=z_t1_s,
        action=action,
        tokenized_description=tokens,
    )


@torch.no_grad()
def predict_mean(transition, z_t, action, tokens):
    mean, logstd = transition(z_t, action=action, tokenized_description=tokens)
    return mean, logstd


@torch.no_grad()
def evaluate_pairs(transition, batch: dict, noise_for_objective: float, num_samples: int, seed: int) -> dict:
    transition.eval()
    mean, logstd = predict_mean(transition, batch['z_t'], batch['action'], batch['tokens'])
    model_mse = (mean - batch['z_t1']).pow(2).mean().item()
    copy_mse = (batch['z_t'] - batch['z_t1']).pow(2).mean().item()
    r2 = per_dim_r2(mean, batch['z_t1'])
    finite_r2 = r2[torch.isfinite(r2)]
    sigma = logstd.exp()
    generator = torch.Generator().manual_seed(seed)
    shuffle_mses = []
    for _ in range(5):
        perm = torch.randperm(batch['action'].shape[0], generator=generator).to(batch['action'].device)
        tokens = None if batch['tokens'] is None else {k: v[perm] for k, v in batch['tokens'].items()}
        shuffled_mean, _ = predict_mean(transition, batch['z_t'], batch['action'][perm], tokens)
        shuffle_mses.append((shuffled_mean - batch['z_t1']).pow(2).mean().item())
    clean_nll = transition_nll(
        transition, batch['z_t'], batch['z_t1'], batch['action'], batch['tokens'],
        noise_level=0.0, num_samples=1,
    ).mean().item()
    objective_nll = transition_nll(
        transition, batch['z_t'], batch['z_t1'], batch['action'], batch['tokens'],
        noise_level=noise_for_objective, num_samples=num_samples,
    ).mean().item()
    ratio = model_mse / copy_mse if copy_mse > 0 else float('nan')
    shuffle_mse = float(np.mean(shuffle_mses))
    return {
        'mean_mse': model_mse,
        'copy_mse': copy_mse,
        'mse_ratio_vs_copy': ratio,
        'explained_vs_copy': (1.0 - ratio) if np.isfinite(ratio) else float('nan'),
        'mean_r2': finite_r2.mean().item() if finite_r2.numel() else float('nan'),
        'frac_dims_r2_above_0.5': (finite_r2 > 0.5).float().mean().item() if finite_r2.numel() else float('nan'),
        'per_dim_r2': r2.detach().cpu(),
        'mean_sigma': sigma.mean().item(),
        'median_sigma': sigma.median().item(),
        'shuffle_mse': shuffle_mse,
        'shuffle_ratio_vs_model': shuffle_mse / model_mse if model_mse > 0 else float('nan'),
        'clean_nll': clean_nll,
        'objective_nll': objective_nll,
        'num_pairs': int(batch['z_t'].shape[0]),
    }


@torch.no_grad()
def evaluate_rollout(transition, batch: dict) -> dict:
    transition.eval()
    z = batch['z']
    horizon = batch['action'].shape[1]
    teacher, opened, persist_step, persist_open = [], [], [], []
    z_hat = z[:, 0]
    for t in range(horizon):
        tokens_t = slice_tokens_time(batch['tokens'], t)
        action_t = batch['action'][:, t]
        mean_tf, _ = predict_mean(transition, z[:, t], action_t, tokens_t)
        mean_ol, _ = predict_mean(transition, z_hat, action_t, tokens_t)
        target = z[:, t + 1]
        teacher.append((mean_tf - target).pow(2).mean().item())
        opened.append((mean_ol - target).pow(2).mean().item())
        persist_step.append((z[:, t] - target).pow(2).mean().item())
        persist_open.append((z[:, 0] - target).pow(2).mean().item())
        z_hat = mean_ol
    return {
        'teacher_forced_mse': teacher,
        'open_loop_mse': opened,
        'one_step_persistence_mse': persist_step,
        'open_loop_persistence_mse': persist_open,
        'horizon': horizon,
        'num_sequences': int(z.shape[0]),
    }


def make_optimizer(transition: EntangledTransition, lr: float, lr_text: float):
    if getattr(transition, 'text', False) and hasattr(transition, 'text_MLP'):
        text_params = list(transition.text_MLP.parameters())
        text_ids = {id(p) for p in text_params}
        rest = [p for p in transition.parameters() if p.requires_grad and id(p) not in text_ids]
        return AdamW([
            {'params': text_params, 'lr': lr_text, 'weight_decay': 0.01},
            {'params': rest, 'lr': lr, 'weight_decay': 0.0},
        ])
    params = [p for p in transition.parameters() if p.requires_grad]
    return AdamW(params, lr=lr, weight_decay=0.0)


def overfit_transition(transition, train_batch, heldout_batch, args, noise_level: float, num_samples: int) -> dict:
    optimizer = make_optimizer(transition, args.lr, args.lr_text)
    trainable = [p for p in transition.parameters() if p.requires_grad]
    history = []
    print(f'Overfit: {train_batch["z_t"].shape[0]} train pairs, '
          f'{heldout_batch["z_t"].shape[0]} held-out pairs, '
          f'{learned_transition_params(transition):,} trainable transition params '
          f'(text encoder excluded).')
    for epoch in range(args.epochs):
        transition.train()
        perm = torch.randperm(train_batch['z_t'].shape[0], device=train_batch['z_t'].device)
        losses = []
        for start in range(0, perm.numel(), args.batch_size):
            idx = perm[start:start + args.batch_size]
            mini = slice_pair(train_batch, idx)
            optimizer.zero_grad(set_to_none=True)
            loss = transition_nll(
                transition, mini['z_t'], mini['z_t1'], mini['action'], mini['tokens'],
                noise_level=noise_level, num_samples=num_samples,
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(loss.item())
        train_metrics = evaluate_pairs(transition, train_batch, noise_level, num_samples, seed=args.seed + epoch)
        held_metrics = evaluate_pairs(transition, heldout_batch, noise_level, num_samples, seed=args.seed + 1000 + epoch)
        row = {
            'epoch': epoch,
            'train_objective_nll': float(np.mean(losses)) if losses else float('nan'),
            'train_mean_mse': train_metrics['mean_mse'],
            'train_copy_mse': train_metrics['copy_mse'],
            'train_mean_sigma': train_metrics['mean_sigma'],
            'heldout_mean_mse': held_metrics['mean_mse'],
            'heldout_objective_nll': held_metrics['objective_nll'],
        }
        history.append(row)
        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            print(f'  epoch {epoch:4d}  nll {row["train_objective_nll"]:.4f}  '
                  f'train MSE {row["train_mean_mse"]:.6f}  '
                  f'held-out MSE {row["heldout_mean_mse"]:.6f}  '
                  f'copy MSE {row["train_copy_mse"]:.6f}  '
                  f'sigma {row["train_mean_sigma"]:.4f}')
    final_train = evaluate_pairs(transition, train_batch, noise_level, num_samples, seed=args.seed)
    final_held = evaluate_pairs(transition, heldout_batch, noise_level, num_samples, seed=args.seed + 1)
    return {'history': history, 'train': final_train, 'heldout': final_held}


@torch.no_grad()
def identity_check(flow, latents: torch.Tensor) -> dict:
    out, ldj = flow(latents)
    recon = flow.reverse(out)
    return {
        'encode_decode_mse': (recon - latents).pow(2).mean().item(),
        'max_abs_error': (recon - latents).abs().max().item(),
        'mean_abs_ldj': ldj.abs().mean().item(),
        'num_latents': int(latents.shape[-1]),
        'num_points': int(latents.shape[0]),
    }


def build_transition(args, hparams, num_latents: int, action_size: int, img_width: int) -> EntangledTransition:
    text = bool(hp_get(hparams, 'text', args.text))
    text_only = bool(hp_get(hparams, 'text_only', args.text_only))
    text_encoder = hp_get(hparams, 'text_encoder', args.text_encoder)
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else int(hp_get(hparams, 'hidden_dim', 512))
    num_layers = args.num_layers if args.num_layers is not None else int(hp_get(hparams, 'num_layers', 3))
    c_hid = args.c_hid if args.c_hid is not None else int(hp_get(hparams, 'c_hid', 64))
    predict_delta = bool(hp_get(hparams, 'predict_delta', not args.no_predict_delta))
    return EntangledTransition(
        num_latents=num_latents,
        c_hid=c_hid,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        action_size=action_size,
        img_width=img_width,
        predict_delta=predict_delta,
        text=text,
        text_only=text_only,
        text_encoder=text_encoder,
    )


def latent_scale_stats(z: torch.Tensor) -> dict:
    std = z.std(dim=0)
    std_min = std.min().item()
    std_max = std.max().item()
    return {
        'per_dim_std_min': std_min,
        'per_dim_std_max': std_max,
        'per_dim_std_median': std.median().item(),
        'std_max_over_min': std_max / std_min if std_min > 0 else float('inf'),
    }


def plot_overfit(history: List[dict], path: str):
    epochs = [row['epoch'] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row['train_objective_nll'] for row in history], label='train NLL')
    axes[0].plot(epochs, [row['heldout_objective_nll'] for row in history], label='held-out NLL')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('Gaussian NLL')
    axes[0].legend()
    axes[0].set_title('Objective')
    axes[1].plot(epochs, [row['train_mean_mse'] for row in history], label='train mean MSE')
    axes[1].plot(epochs, [row['heldout_mean_mse'] for row in history], label='held-out mean MSE')
    axes[1].plot(epochs, [row['train_copy_mse'] for row in history], label='copy z^t', linestyle='--')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('MSE of the predicted mean')
    axes[1].legend()
    axes[1].set_title('Mean prediction')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_r2(named_metrics: Dict[str, dict], path: str):
    panels = [(name, metrics['per_dim_r2']) for name, metrics in named_metrics.items() if metrics is not None]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.5), squeeze=False)
    for ax, (name, r2) in zip(axes[0], panels):
        values = r2.numpy() if isinstance(r2, torch.Tensor) else np.asarray(r2)
        ax.bar(np.arange(len(values)), values, color='steelblue')
        ax.axhline(0.0, color='black', linewidth=0.6)
        ax.set_ylim(-0.2, 1.05)
        ax.set_xlabel('latent dim')
        ax.set_ylabel('R² of predicted mean')
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rollouts(named_curves: Dict[str, dict], path: str):
    panels = [(name, curve) for name, curve in named_curves.items() if curve is not None]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), squeeze=False)
    for ax, (name, curve) in zip(axes[0], panels):
        steps = np.arange(1, curve['horizon'] + 1)
        ax.plot(steps, curve['teacher_forced_mse'], label='teacher-forced mean')
        ax.plot(steps, curve['open_loop_mse'], label='open-loop mean')
        ax.plot(steps, curve['one_step_persistence_mse'], label='copy previous true z', linestyle='--')
        ax.plot(steps, curve['open_loop_persistence_mse'], label='copy z^0', linestyle=':')
        ax.set_xlabel('step')
        ax.set_ylabel('MSE')
        ax.set_title(name)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _ratio(metrics: Optional[dict]) -> float:
    if metrics is None:
        return float('nan')
    return float(metrics['mse_ratio_vs_copy'])


def next_steps(overfit: Optional[dict], checkpoint_metrics: Optional[dict], checkpoint_rollout: Optional[dict]) -> List[str]:
    """Turn the metrics into the next experiment to run."""
    lines = []
    init_sigma = float(np.exp(INIT_LOGSTD))
    if overfit is not None:
        train = overfit['train']
        held = overfit['heldout']
        train_ratio = _ratio(train)
        held_ratio = _ratio(held)
        shuffle_ratio = float(train['shuffle_ratio_vs_model'])
        if train['copy_mse'] <= 1e-8:
            lines.append(
                'On the tiny training set, z^{t+1} matches z^t. Mean MSE cannot show '
                'whether the action is being used. Pick pairs where the latent actually moves.'
            )
        elif train_ratio > 0.85:
            lines.append(
                f'Tiny-set mean MSE is {train["mean_mse"]:.6f} against a copy baseline of '
                f'{train["copy_mse"]:.6f} (ratio {train_ratio:.2f}). The predicted mean stays '
                f'near z^t.'
            )
            if train['mean_sigma'] > 2.0 * init_sigma:
                lines.append(
                    f'Mean sigma is {train["mean_sigma"]:.4f}, above the initialization value '
                    f'{init_sigma:.4f}. The Gaussian NLL can fall while the mean stays put. '
                    'Judge this run by mean MSE.'
                )
            lines.append(
                'Next: rerun this script with a larger --hidden_dim and --num_layers. '
                'If the tiny-set mean is still on the copy baseline, the joint MLP is not '
                'fitting this latent map at that width.'
            )
        elif train_ratio < 0.5 and held_ratio > 0.85:
            lines.append(
                f'The fresh transition fits its {train["num_pairs"]} training pairs '
                f'(MSE ratio vs copy {train_ratio:.2f}) and stays near the copy baseline '
                f'on held-out pairs (ratio {held_ratio:.2f}). This width can represent '
                'transitions on a tiny set and is memorizing them.'
            )
            lines.append(
                'Next: train on the full set and score that checkpoint with --eval_only. '
                'Use mean MSE, sigma, and the action shuffle, alongside train_loss.'
            )
        elif train_ratio < 0.5 and shuffle_ratio < 1.1:
            lines.append(
                f'Tiny-set mean MSE beats the copy baseline (ratio {train_ratio:.2f}), and '
                f'shuffling the action changes MSE by a factor of {shuffle_ratio:.2f}. '
                'The fit is driven by z^t.'
            )
            lines.append(
                'Next: confirm --text / --text_only / --text_encoder match the training '
                'command, then rerun. A coordinate model fed only text, or the reverse, '
                'produces this pattern.'
            )
        elif train_ratio < 0.5 and shuffle_ratio >= 1.2:
            lines.append(
                f'Tiny-set one-step mean beats the copy baseline (ratio {train_ratio:.2f}) '
                f'and uses the action (shuffle ratio {shuffle_ratio:.2f}).'
            )
            lines.append(
                'Next: read rollout_mse.png. Teacher-forced MSE below the copy curve and '
                'open-loop MSE rising toward the copy-z^0 curve means the one-step model '
                'is accurate and error accumulates over the horizon.'
            )
        else:
            lines.append(
                f'Tiny-set MSE ratio vs copy is {train_ratio:.2f}; held-out ratio is '
                f'{held_ratio:.2f}; action-shuffle ratio is {shuffle_ratio:.2f}. '
                'The mean moved part of the way. Compare train and held-out curves in '
                'overfit_curves.png before changing the architecture.'
            )
    if checkpoint_metrics is not None:
        ratio = _ratio(checkpoint_metrics)
        lines.append(
            f'Checkpoint one-step mean MSE is {checkpoint_metrics["mean_mse"]:.6f} '
            f'(copy {checkpoint_metrics["copy_mse"]:.6f}, ratio {ratio:.2f}), '
            f'mean sigma {checkpoint_metrics["mean_sigma"]:.4f}, '
            f'action-shuffle ratio {checkpoint_metrics["shuffle_ratio_vs_model"]:.2f}.'
        )
        if overfit is not None and _ratio(overfit['train']) < 0.5 and ratio > 0.85:
            lines.append(
                'The fresh transition fits the tiny set while this checkpoint\'s mean stays '
                'near the copy baseline. The architecture can represent a transition; this '
                'checkpoint\'s mean did not get there. Compare its sigma with the overfit sigma.'
            )
    if checkpoint_rollout is not None and checkpoint_metrics is not None and _ratio(checkpoint_metrics) < 0.5:
        teacher = checkpoint_rollout['teacher_forced_mse'][-1]
        opened = checkpoint_rollout['open_loop_mse'][-1]
        persist = checkpoint_rollout['open_loop_persistence_mse'][-1]
        lines.append(
            f'At horizon {checkpoint_rollout["horizon"]}, checkpoint teacher-forced MSE is '
            f'{teacher:.6f}, open-loop MSE is {opened:.6f}, and copying z^0 gives {persist:.6f}.'
        )
    if not lines:
        lines.append('No metrics were produced. Pass --checkpoint, or drop --eval_only to run the overfit.')
    return lines


def metrics_row(name: str, metrics: dict) -> dict:
    row = {'name': name}
    for key, value in metrics.items():
        if key == 'per_dim_r2':
            row[key] = value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
        else:
            row[key] = value
    return row


def write_report(path: str, summary: dict, lines: List[str]):
    with open(path, 'w') as handle:
        handle.write('NCWM identity transition diagnostic\n')
        handle.write('===================================\n\n')
        handle.write('This run covered:\n')
        for item in summary['covered']:
            handle.write(f'- {item}\n')
        handle.write('\nNumbers are in summary.json. Plots: overfit_curves.png, per_dim_r2.png, rollout_mse.png.\n')
        handle.write('\nWhat to try next\n')
        handle.write('-----------------\n')
        for line in lines:
            handle.write(line + '\n\n')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--autoencoder_checkpoint', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Trained NCWM identity checkpoint. Evaluated as-is, and its '
                             'hyperparameters size the fresh overfit.')
    parser.add_argument('--output_dir', type=str, default='diagnostics/ncwm_identity')
    parser.add_argument('--split', type=str, default='val', help='Split used to score a checkpoint and rollouts.')
    parser.add_argument('--overfit_split', type=str, default='train')
    parser.add_argument('--subsample_percentage', type=float, default=1.0)
    parser.add_argument('--subsample_chunk', type=int, default=0)
    parser.add_argument('--num_pairs', type=int, default=256, help='One-step pairs in the tiny overfit set.')
    parser.add_argument('--num_eval', type=int, default=256, help='Held-out one-step pairs.')
    parser.add_argument('--overfit_episodes', type=int, default=8,
                        help='How many training episodes the tiny set is drawn from. '
                             'Held-out overfit pairs come from the other episodes.')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--lr_text', type=float, default=1e-4)
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Noisy input samples in the overfit NLL. Default: checkpoint value, else 2.')
    parser.add_argument('--hidden_dim', type=int, default=None)
    parser.add_argument('--num_layers', type=int, default=None)
    parser.add_argument('--c_hid', type=int, default=None)
    parser.add_argument('--text', action='store_true')
    parser.add_argument('--text_only', action='store_true')
    parser.add_argument('--text_encoder', type=str, default='sentence_transformer')
    parser.add_argument('--no_predict_delta', action='store_true')
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--num_rollouts', type=int, default=64)
    parser.add_argument('--encode_batch_size', type=int, default=64)
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--eval_only', action='store_true',
                        help='Score --checkpoint only. Skip the fresh overfit.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='auto')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.eval_only and args.checkpoint is None:
        raise SystemExit('--eval_only requires --checkpoint')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    hparams = None
    model = None
    if args.checkpoint is not None:
        raw = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        hparams = raw.get('hyper_parameters', {})
        if bool(hp_get(hparams, 'use_flow', False)):
            raise SystemExit(
                'This script is for NCWM identity (use_flow=False). '
                'The checkpoint was trained with use_flow=True. '
                'Flow invertibility and a frozen-flow overfit are a separate run.'
            )
        model = NCWM.load_from_checkpoint(
            args.checkpoint,
            autoencoder_checkpoint=args.autoencoder_checkpoint,
            map_location=device,
        ).to(device).eval()
        autoencoder = model.autoencoder
        num_latents = int(model.hparams.num_latents)
        action_size = int(hp_get(model.hparams, 'action_size', 2))
        img_width = int(hp_get(model.hparams, 'img_width', 32))
        hparams = model.hparams
    else:
        autoencoder = Autoencoder.load_from_checkpoint(
            args.autoencoder_checkpoint, map_location=device
        ).to(device).eval()
        num_latents = int(autoencoder.hparams.num_latents)
        action_size = 2
        img_width = None

    for parameter in autoencoder.parameters():
        parameter.requires_grad_(False)
    autoencoder.eval()

    text = bool(hp_get(hparams, 'text', args.text))
    noise_level = float(hp_get(hparams, 'noise_level', autoencoder.hparams.noise_level))
    if noise_level < 0:
        noise_level = float(autoencoder.hparams.noise_level)
    scale = float(hp_get(hparams, 'scale_latents', 1.0))
    num_samples = args.num_samples if args.num_samples is not None else int(hp_get(hparams, 'num_samples', 2))

    print(f'Device {device} | latents {num_latents} | noise {noise_level} | '
          f'scale {scale} | num_samples {num_samples} | text {text}')

    eval_dataset = load_split(args, args.split, return_text=text)
    if img_width is None:
        img_width = int(eval_dataset.get_img_width())
    eval_starts = take(rng, one_step_starts(eval_dataset), args.num_eval)
    print(f'Encoding {len(eval_starts)} one-step pairs from {args.split}...')
    eval_pairs = move_pair(
        gather_pairs(eval_dataset, eval_starts, autoencoder, device, args.encode_batch_size, scale),
        device,
    )
    if int(eval_pairs['z_t'].shape[-1]) != num_latents:
        raise RuntimeError(
            f'Autoencoder produced {eval_pairs["z_t"].shape[-1]} dims, checkpoint/AE expects {num_latents}.'
        )

    flow = model.flow if model is not None else IdentityFlow()
    identity = identity_check(flow, eval_pairs['z_t'])
    print(f'Identity check: encode-decode MSE {identity["encode_decode_mse"]:.3e}, '
          f'mean |ldj| {identity["mean_abs_ldj"]:.3e}')
    if identity['encode_decode_mse'] > 1e-6 or identity['mean_abs_ldj'] > 1e-6:
        raise SystemExit('Flow is not an identity map. This script stops here so a flow bug is not read as a transition bug.')

    scale_stats = latent_scale_stats(eval_pairs['z_t'])
    print(f'Latent std min/median/max '
          f'{scale_stats["per_dim_std_min"]:.4f} / {scale_stats["per_dim_std_median"]:.4f} / '
          f'{scale_stats["per_dim_std_max"]:.4f}')

    checkpoint_metrics = None
    if model is not None:
        print(f'Scoring checkpoint mean on {args.split}...')
        checkpoint_metrics = evaluate_pairs(model.prior_t1, eval_pairs, noise_level, num_samples, seed=args.seed)
        print(f'  mean MSE {checkpoint_metrics["mean_mse"]:.6f}  '
              f'copy {checkpoint_metrics["copy_mse"]:.6f}  '
              f'ratio {checkpoint_metrics["mse_ratio_vs_copy"]:.3f}  '
              f'sigma {checkpoint_metrics["mean_sigma"]:.4f}  '
              f'shuffle ratio {checkpoint_metrics["shuffle_ratio_vs_model"]:.3f}')

    rollout_pool = take(rng, rollout_starts(eval_dataset, args.horizon), args.num_rollouts)
    print(f'Encoding {len(rollout_pool)} rollouts of horizon {args.horizon} from {args.split}...')
    eval_rollouts = move_rollout(
        gather_rollouts(eval_dataset, rollout_pool, args.horizon, autoencoder, device, args.encode_batch_size, scale),
        device,
    )

    checkpoint_rollout = None
    overfit = None
    overfit_rollout_train = None
    overfit_rollout_held = None
    fresh = None
    if model is not None:
        checkpoint_rollout = evaluate_rollout(model.prior_t1, eval_rollouts)

    if not args.eval_only:
        train_dataset = load_split(args, args.overfit_split, return_text=text)
        pool = one_step_starts(train_dataset)
        episodes = sorted(set(episode_of(train_dataset, s) for s in pool))
        rng.shuffle(episodes)
        fit_episodes = episodes[:args.overfit_episodes]
        rest_episodes = episodes[args.overfit_episodes:]
        if len(rest_episodes) == 0:
            raise SystemExit(
                'Every episode was used for the tiny training set, so there is no held-out episode. '
                'Lower --overfit_episodes or raise --subsample_percentage.'
            )
        fit_starts = take(rng, starts_in_episodes(train_dataset, pool, fit_episodes), args.num_pairs)
        held_starts = take(rng, starts_in_episodes(train_dataset, pool, rest_episodes), args.num_eval)
        print(f'Encoding overfit pairs from {len(fit_episodes)} episodes ({len(fit_starts)} pairs) '
              f'and {len(held_starts)} held-out pairs...')
        train_pairs = move_pair(
            gather_pairs(train_dataset, fit_starts, autoencoder, device, args.encode_batch_size, scale),
            device,
        )
        held_pairs = move_pair(
            gather_pairs(train_dataset, held_starts, autoencoder, device, args.encode_batch_size, scale),
            device,
        )
        fresh = build_transition(args, hparams, num_latents, action_size, img_width).to(device)
        init_metrics = evaluate_pairs(fresh, train_pairs, noise_level, num_samples, seed=args.seed)
        print(f'Init mean MSE {init_metrics["mean_mse"]:.6f}  copy MSE {init_metrics["copy_mse"]:.6f}  '
              f'sigma {init_metrics["mean_sigma"]:.4f}')
        overfit = overfit_transition(fresh, train_pairs, held_pairs, args, noise_level, num_samples)
        overfit['init'] = init_metrics

        train_roll_starts = take(
            rng,
            starts_in_episodes(train_dataset, rollout_starts(train_dataset, args.horizon), fit_episodes),
            args.num_rollouts,
        )
        if train_roll_starts:
            train_rollouts = move_rollout(
                gather_rollouts(train_dataset, train_roll_starts, args.horizon, autoencoder, device, args.encode_batch_size, scale),
                device,
            )
            overfit_rollout_train = evaluate_rollout(fresh, train_rollouts)
        overfit_rollout_held = evaluate_rollout(fresh, eval_rollouts)

    r2_panels = {}
    if checkpoint_metrics is not None:
        r2_panels['checkpoint held-out'] = checkpoint_metrics
    if overfit is not None:
        r2_panels['overfit on its training pairs'] = overfit['train']
        r2_panels['overfit on held-out pairs'] = overfit['heldout']
    plot_r2(r2_panels, os.path.join(args.output_dir, 'per_dim_r2.png'))

    rollout_panels = {}
    if checkpoint_rollout is not None:
        rollout_panels[f'checkpoint on {args.split}'] = checkpoint_rollout
    if overfit_rollout_train is not None:
        rollout_panels['overfit on its training episodes'] = overfit_rollout_train
    if overfit_rollout_held is not None:
        rollout_panels[f'overfit on {args.split}'] = overfit_rollout_held
    plot_rollouts(rollout_panels, os.path.join(args.output_dir, 'rollout_mse.png'))
    if overfit is not None:
        plot_overfit(overfit['history'], os.path.join(args.output_dir, 'overfit_curves.png'))

    covered = [
        'Identity encode-decode MSE and log-det Jacobian on autoencoder latents.',
        'One-step predicted-mean MSE, per-dimension R^2, mean sigma, copy-last-frame baseline, and action shuffle.',
        'Gaussian NLL on clean pairs and with the training noise, so NLL can be compared with mean MSE.',
        'Open-loop mean rollout versus teacher-forced one-step prediction.',
    ]
    if overfit is not None:
        covered.insert(2, 'Fresh EntangledTransition overfit on a few hundred pairs with the NCWM Gaussian NLL (autoencoder frozen, no flow parameters).')
    else:
        covered.insert(2, 'Checkpoint scoring only (--eval_only). The fresh overfit was not run.')

    rows = []
    if checkpoint_metrics is not None:
        rows.append(metrics_row('checkpoint', checkpoint_metrics))
    if overfit is not None:
        rows.append(metrics_row('overfit_init', overfit['init']))
        rows.append(metrics_row('overfit_train', overfit['train']))
        rows.append(metrics_row('overfit_heldout', overfit['heldout']))

    advice = next_steps(overfit, checkpoint_metrics, checkpoint_rollout)
    summary = {
        'covered': covered,
        'later_for_flow': [
            'MSE between latents and flow.reverse(flow(latents)) on a use_flow=True checkpoint.',
            'Freeze that flow and overfit only the transition, then read mean MSE the same way.',
        ],
        'outside_this_diagnostic': [
            'Dense mapper, rule consistency, HSD, and language planning.',
        ],
        'settings': {
            'checkpoint': args.checkpoint,
            'noise_level': noise_level,
            'scale_latents': scale,
            'num_samples': num_samples,
            'num_latents': num_latents,
            'text': text,
            'text_only': bool(hp_get(hparams, 'text_only', args.text_only)),
            'predict_delta': bool(hp_get(hparams, 'predict_delta', not args.no_predict_delta)),
            'hidden_dim': None if fresh is None else int(fresh.net[0].out_features),
            'num_layers': None if fresh is None else int(sum(isinstance(layer, torch.nn.Linear) for layer in fresh.net)),
            'checkpoint_hidden_dim': None if hparams is None else hp_get(hparams, 'hidden_dim', None),
            'checkpoint_num_layers': None if hparams is None else hp_get(hparams, 'num_layers', None),
            'fresh_transition_params_excluding_text_encoder': None if fresh is None else learned_transition_params(fresh),
            'checkpoint_transition_params_excluding_text_encoder': None if model is None else learned_transition_params(model.prior_t1),
        },
        'identity_check': identity,
        'latent_scale': scale_stats,
        'checkpoint_eval': None if checkpoint_metrics is None else metrics_row('checkpoint', checkpoint_metrics),
        'checkpoint_rollout': checkpoint_rollout,
        'overfit_history': None if overfit is None else overfit['history'],
        'overfit_train': None if overfit is None else metrics_row('overfit_train', overfit['train']),
        'overfit_heldout': None if overfit is None else metrics_row('overfit_heldout', overfit['heldout']),
        'overfit_rollout_train': overfit_rollout_train,
        'overfit_rollout_heldout': overfit_rollout_held,
        'next_steps': advice,
        'metric_rows': rows,
    }
    # per_dim_r2 tensors are stripped by metrics_row; drop any leftover tensors in nested rollout dicts.
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as handle:
        json.dump(to_jsonable(summary), handle, indent=2)
    write_report(os.path.join(args.output_dir, 'report.txt'), summary, advice)

    print('\nWhat to try next')
    print('----------------')
    for line in advice:
        print(line)
        print()
    print(f'Wrote {args.output_dir}/summary.json and report.txt')


if __name__ == '__main__':
    main()
