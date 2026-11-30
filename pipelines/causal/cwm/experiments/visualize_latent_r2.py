"""
Visualize latent ↔ causal R² matrices (same method as
``PermutationCorrelationMetricsLogCallback`` in models/shared/callbacks.py).

Supports GridWorld and iTHOR (auto-detected from --data_dir / --model_path,
or set explicitly with --environment).

Stage 1 — all latents:
  Train a probe that, for each latent dim independently, predicts every causal
  variable. Rows = latent dims, columns = causal variables.

Stage 2 — grouped latents:
  Assign each latent to the causal variable it predicts best, optionally merge
  multi-dimensional variables (e.g. obstacle x/y), then re-evaluate. Rows =
  latent groups, columns = causal variables.

A strong diagonal (after grouping columns the same way) means disentanglement.

Examples
--------
python experiments/visualize_latent_r2.py \\
  --model_path pretrained_models/gridworld_biscuit.ckpt \\
  --autoencoder_path pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --data_dir data/gridworld_dataset \\
  --split val \\
  --output_dir viz_r2_gridworld

python experiments/visualize_latent_r2.py \\
  --model_path pretrained_models/ithor_biscuit.ckpt \\
  --autoencoder_path pretrained_models/AE_iTHOR/AE_40l_64hid.ckpt \\
  --data_dir processed_data/ithor_dataset \\
  --split test \\
  --output_dir viz_r2_ithor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
import torch.utils.data as data
from tqdm.auto import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from experiments.datasets import GridworldDataset, iTHORDataset
from models.biscuit_nf import BISCUITNF
from models.shared import CausalEncoder


# --------------------------------------------------------------------------- #
# Grouping (mirrors PermutationCorrelationMetricsLogCallback / causal_mappers)
# --------------------------------------------------------------------------- #

def group_target_assignment(
    ta: torch.Tensor,
    causal_names: Sequence[str],
    mode: str = 'callback',
    environment: str = 'gridworld',
) -> Tuple[torch.Tensor, List[str]]:
    """
    Collapse per-variable assignment columns into object-level groups.

    ``mode='callback'`` matches models/shared/callbacks.py / causal_mappers_all.
    ``mode='natural'`` groups only (x,y) position pairs for GridWorld; for
    iTHOR it uses the same mapper grouping as ``callback`` (18-var layout).
    """
    n = ta.shape[1]
    if environment == 'ithor':
        return _group_ithor(ta, causal_names)
    if mode == 'natural':
        return _group_natural(ta, causal_names)
    return _group_callback(ta, causal_names, n)


def _group_ithor(ta: torch.Tensor, names: Sequence[str]) -> Tuple[torch.Tensor, List[str]]:
    """Same column merges as causal_mappers_all.construct_target_assignment(ithor)."""
    n = ta.shape[1]
    if n < 14:
        # Unexpected layout — fall back to pairwise x/y merges.
        return _group_natural(ta, names)
    grouped = torch.cat([
        ta[:, :1],
        ta[:, 1:7].sum(dim=-1, keepdim=True),
        ta[:, 7:9],
        ta[:, 9:13].sum(dim=-1, keepdim=True),
        ta[:, 13:],
    ], dim=-1)
    group_names = [
        names[0],
        'vars_1_6',
        names[7],
        names[8],
        'vars_9_12',
        *list(names[13:]),
    ]
    return grouped, group_names


def _group_callback(ta: torch.Tensor, names: Sequence[str], n: int) -> Tuple[torch.Tensor, List[str]]:
    if n == 5:
        grouped = torch.cat([ta[:, :2].sum(dim=-1, keepdim=True), ta[:, 2:]], dim=-1)
        group_names = ['pos_01', *names[2:]]
    elif n == 8:
        grouped = torch.cat([
            ta[:, :2].sum(dim=-1, keepdim=True),
            ta[:, 2:4].sum(dim=-1, keepdim=True),
            ta[:, 4:6],
            ta[:, 6:7],
            ta[:, 7:8],
        ], dim=-1)
        group_names = ['obstacle_position', 'trafficlights_0+1', names[4], names[5], names[6], names[7]]
    elif n == 10:
        grouped = torch.cat([
            ta[:, :2].sum(dim=-1, keepdim=True),
            ta[:, 2:4],
            ta[:, 4:5],
            ta[:, 5:7].sum(dim=-1, keepdim=True),
            ta[:, 7:8],
            ta[:, 8:10].sum(dim=-1, keepdim=True),
        ], dim=-1)
        group_names = ['group0', names[2], names[3], names[4], 'group4', names[7], 'group6']
    else:
        # Default 18-ish layout from callbacks.py
        grouped = torch.cat([
            ta[:, :2].sum(dim=-1, keepdim=True),
            ta[:, 2:4].sum(dim=-1, keepdim=True),
            ta[:, 4:6].sum(dim=-1, keepdim=True),
            ta[:, 6:9],
            ta[:, 9:10],
            ta[:, 10:12].sum(dim=-1, keepdim=True),
            ta[:, 12:13],
            ta[:, 13:15].sum(dim=-1, keepdim=True),
            ta[:, 15:16],
            ta[:, 16:18].sum(dim=-1, keepdim=True),
        ], dim=-1)
        group_names = [f'group{i}' for i in range(grouped.shape[1])]
    return grouped, group_names


def _group_natural(ta: torch.Tensor, names: Sequence[str]) -> Tuple[torch.Tensor, List[str]]:
    """Merge consecutive *_x/*_y (or position_x/position_y) pairs; keep others."""
    parts: List[torch.Tensor] = []
    group_names: List[str] = []
    i = 0
    while i < len(names):
        name = names[i]
        if i + 1 < len(names) and (
            (name.endswith('_x') and names[i + 1].endswith('_y') and name[:-2] == names[i + 1][:-2])
            or ('position_x' in name and 'position_y' in names[i + 1])
        ):
            parts.append(ta[:, i:i + 2].sum(dim=-1, keepdim=True))
            group_names.append(name.rsplit('_', 1)[0])
            i += 2
        else:
            parts.append(ta[:, i:i + 1])
            group_names.append(name)
            i += 1
    return torch.cat(parts, dim=-1), group_names


def group_columns(
    matrix: np.ndarray,
    causal_names: Sequence[str],
    mode: str,
    environment: str = 'gridworld',
) -> Tuple[np.ndarray, List[str]]:
    """Apply the same grouping used for assignment rows to the R² columns."""
    n = matrix.shape[1]
    dummy = torch.eye(n)
    grouped_ta, group_names = group_target_assignment(
        dummy, causal_names, mode=mode, environment=environment
    )
    # grouped_ta[i, g] = 1 if variable i belongs to group g (for identity rows).
    # For identity, row i is variable i, so grouped_ta[i, g] > 0 means var i → group g.
    col_groups: List[List[int]] = [[] for _ in range(grouped_ta.shape[1])]
    membership = (grouped_ta > 0).cpu().numpy()
    for var_idx in range(n):
        gs = np.where(membership[var_idx])[0]
        if len(gs) == 0:
            continue
        col_groups[int(gs[0])].append(var_idx)
    out = np.stack([matrix[:, idxs].mean(axis=-1) for idxs in col_groups], axis=-1)
    return out, group_names


# --------------------------------------------------------------------------- #
# Core R² evaluation (same math as CorrelationMetricsLogCallback)
# --------------------------------------------------------------------------- #

def prepare_input(inps, target_assignment, latents, flatten_inp=True):
    ta = target_assignment.detach()[None, :, :].expand(inps.shape[0], -1, -1)
    inps = torch.cat([inps[:, :, None] * ta, ta], dim=-2).permute(0, 2, 1)
    latents = latents[:, None].expand(-1, inps.shape[1], -1)
    if flatten_inp:
        inps = inps.flatten(0, 1)
        latents = latents.flatten(0, 1)
    return inps, latents


def train_probe(
    train_dataset,
    target_assignment: torch.Tensor,
    causal_var_info: OrderedDict,
    num_latents: int,
    device: torch.device,
    num_epochs: int = 100,
    c_hid: int = 128,
    lr: float = 4e-3,
) -> CausalEncoder:
    encoder = CausalEncoder(
        c_hid=c_hid,
        lr=lr,
        causal_var_info=causal_var_info,
        single_linear=True,
        c_in=num_latents * 2,
        warmup=0,
    ).float().to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)
    loader = data.DataLoader(train_dataset, shuffle=True, drop_last=False, batch_size=512)
    ta = target_assignment.to(device)
    encoder.train()
    for _ in tqdm(range(num_epochs), desc='Training R² probe', leave=False):
        for inps, latents in loader:
            inps = inps.to(device).float()
            latents = latents.to(device).float()
            inps, latents = prepare_input(inps, ta, latents)
            loss = encoder._get_loss([inps, latents], mode=None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return encoder.eval()


@torch.no_grad()
def compute_r2_matrix(
    encoder: CausalEncoder,
    test_encs: torch.Tensor,
    test_labels: torch.Tensor,
    target_assignment: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    ta = target_assignment.to(device)
    test_encs = test_encs.to(device)
    test_labels = test_labels.to(device)
    exp_inps, exp_labels = prepare_input(test_encs, ta, test_labels, flatten_inp=False)
    pred_dict = encoder.forward(exp_inps)
    for k in pred_dict:
        pred_dict[k] = pred_dict[k].cpu()
    _, _, norm_dists = encoder.calculate_loss_distance(pred_dict, exp_labels.cpu())

    causal_var_info = encoder.hparams.causal_var_info
    avg_pred_dict = OrderedDict()
    for i, var_key in enumerate(causal_var_info):
        var_info = causal_var_info[var_key]
        gt_vals = test_labels.cpu()[..., i]
        if var_info.startswith('continuous'):
            avg_pred_dict[var_key] = gt_vals.mean(dim=0, keepdim=True).expand(gt_vals.shape[0])
        elif var_info.startswith('angle'):
            avg_angle = torch.atan2(
                torch.sin(gt_vals).mean(dim=0, keepdim=True),
                torch.cos(gt_vals).mean(dim=0, keepdim=True),
            ).expand(gt_vals.shape[0])
            avg_angle = torch.where(avg_angle < 0.0, avg_angle + 2 * np.pi, avg_angle)
            avg_pred_dict[var_key] = torch.stack([torch.sin(avg_angle), torch.cos(avg_angle)], dim=-1)
        elif var_info.startswith('categ'):
            mode = torch.mode(gt_vals.long(), dim=0, keepdim=True).values
            avg_pred_dict[var_key] = F.one_hot(
                mode, int(var_info.split('_')[-1])
            ).float().expand(gt_vals.shape[0], -1)
        else:
            raise ValueError(f'Unknown var type for {var_key}: {var_info}')

    _, _, avg_norm_dists = encoder.calculate_loss_distance(
        avg_pred_dict, test_labels.cpu(), keep_sign=True
    )

    cols = []
    for var_key in causal_var_info:
        ss_res = (norm_dists[var_key] ** 2).mean(dim=0)
        ss_tot = (avg_norm_dists[var_key] ** 2).mean(dim=0, keepdim=True)
        degenerate = ss_tot <= 1e-8
        r2 = 1 - ss_res / torch.where(degenerate, torch.ones_like(ss_tot), ss_tot)
        r2 = torch.where(degenerate, torch.zeros_like(r2), r2)
        cols.append(r2)
    return torch.stack(cols, dim=-1).cpu().numpy()


def short_name(name: str, max_len: int = 28) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + '…'


def save_heatmap(
    matrix: np.ndarray,
    path: str,
    title: str,
    xticks: Sequence[str],
    yticks: Sequence[str],
    ylabel: str = 'Target dimension',
) -> Dict[str, float]:
    fig_w = min(14, max(5, matrix.shape[1] / 1.1))
    fig_h = min(16, max(4, matrix.shape[0] / 1.5))
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    sns.heatmap(
        matrix,
        annot=min(matrix.shape) <= 12,
        fmt='.2f',
        yticklabels=[short_name(y, max_len=48) for y in yticks],
        xticklabels=[short_name(x) for x in xticks],
        vmin=0.0,
        vmax=1.0,
        cmap='rocket',
    )
    plt.xlabel('True causal variable')
    plt.ylabel(ylabel)
    plt.title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)

    metrics: Dict[str, float] = {}
    if matrix.shape[0] == matrix.shape[1]:
        metrics['diag_mean'] = float(np.diag(matrix).mean())
        off = matrix.copy()
        np.fill_diagonal(off, -np.inf)
        metrics['max_off_diag_mean'] = float(off.max(axis=-1).mean())
    return metrics


# --------------------------------------------------------------------------- #
# Data / model
# --------------------------------------------------------------------------- #

def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def load_nf_model(model_path: str, autoencoder_path: Optional[str], device: torch.device) -> BISCUITNF:
    kwargs = {'map_location': device}
    if autoencoder_path is not None:
        kwargs['autoencoder_checkpoint'] = autoencoder_path
    model = BISCUITNF.load_from_checkpoint(model_path, **kwargs)
    model = model.to(device).eval()
    return model


def detect_environment(data_dir: str, model_path: str = '', explicit: str = 'auto') -> str:
    if explicit in ('ithor', 'gridworld'):
        return explicit
    blob = f'{data_dir} {model_path}'.lower()
    if 'ithor' in blob:
        return 'ithor'
    if 'gridworld' in blob:
        return 'gridworld'
    raise ValueError(
        f'Could not infer environment from data_dir={data_dir!r} / model_path={model_path!r}. '
        'Pass --environment ithor|gridworld.'
    )


def build_dataset(environment: str, data_dir: str, split: str, subsample_percentage: float):
    common = dict(
        data_folder=data_dir,
        split=split,
        single_image=True,
        seq_len=1,
        return_robot_state=False,
        return_targets=False,
        return_latents=True,
        return_text=False,
        subsample_percentage=subsample_percentage,
    )
    if environment == 'ithor':
        return iTHORDataset(**common)
    if environment == 'gridworld':
        return GridworldDataset(**common)
    raise ValueError(f'Unknown environment: {environment}')


@torch.no_grad()
def encode_dataset(model: BISCUITNF, dataset, device: torch.device, batch_size: int = 128,
                   deterministic: bool = False) -> data.TensorDataset:
    loader = data.DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    all_encs, all_latents = [], []
    for batch in tqdm(loader, desc='Encoding dataset'):
        inps, *_, latents = batch
        ae = model.autoencoder.encoder(inps.to(device))
        z = model.encode(ae, random=not deterministic)
        all_encs.append(z.cpu())
        all_latents.append(latents if torch.is_tensor(latents) else torch.as_tensor(latents))
    encs = torch.cat(all_encs, dim=0)
    latents = torch.cat(all_latents, dim=0).float()
    encs = (encs - encs.mean(dim=0, keepdim=True)) / encs.std(dim=0, keepdim=True).clamp(min=1e-2)
    return data.TensorDataset(encs, latents)


def assign_latents(r2_matrix: np.ndarray) -> torch.Tensor:
    """Each latent → causal var with highest relative R² (callback logic)."""
    r2 = torch.from_numpy(r2_matrix).float()
    r2 = r2 / r2.abs().max(dim=0, keepdim=True).values.clamp(min=0.1)
    max_r2 = r2.argmax(dim=-1)
    return F.one_hot(max_r2, num_classes=r2.shape[-1]).float()


def latent_indices_per_group(ta_grouped: torch.Tensor) -> List[List[int]]:
    """1-based latent dim indices assigned to each group column."""
    out: List[List[int]] = []
    for g in range(ta_grouped.shape[1]):
        idxs = (ta_grouped[:, g] > 0).nonzero(as_tuple=False).view(-1).tolist()
        out.append([int(i) + 1 for i in idxs])  # Dim 1..N
    return out


def format_group_yticks(
    group_names: Sequence[str],
    dim_lists: Sequence[Sequence[int]],
    style: str,
) -> List[str]:
    """
    Y-axis labels for grouped heatmaps.

    style:
      - names: semantic group names (old behavior)
      - dims:  latent indices only, e.g. 'Dim 35' or 'dims 3,15,22'
      - both:  'dims 3,15 | Egg…'
    """
    labels: List[str] = []
    for name, dims in zip(group_names, dim_lists):
        if not dims:
            dim_str = 'dims —'
        elif len(dims) == 1:
            dim_str = f'Dim {dims[0]}'
        else:
            dim_str = 'dims ' + ','.join(str(d) for d in dims)
        if style == 'names':
            labels.append(str(name))
        elif style == 'dims':
            labels.append(dim_str)
        elif style == 'both':
            labels.append(f'{dim_str} | {short_name(str(name), 22)}')
        else:
            raise ValueError(f'Unknown group_row_labels style: {style}')
    return labels


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description='Latent↔causal R² visualization (GridWorld / iTHOR)')
    parser.add_argument('--model_path', type=str, required=True,
                        help='BISCUIT-NF / CWM checkpoint')
    parser.add_argument('--autoencoder_path', type=str, default=None,
                        help='Override AE path stored in the NF checkpoint')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--split', type=str, default='val')
    parser.add_argument('--environment', type=str, default='auto',
                        choices=['auto', 'ithor', 'gridworld'],
                        help='Dataset type. Default: infer from --data_dir / --model_path.')
    parser.add_argument('--subsample_percentage', type=float, default=1.0)
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Probe training epochs (callback default: 100)')
    parser.add_argument('--grouping', type=str, default='natural',
                        choices=['callback', 'natural'],
                        help="'callback' = exact callbacks.py / mapper groups; "
                             "'natural' = merge (x,y) for GridWorld; iTHOR uses mapper groups.")
    parser.add_argument('--group_row_labels', type=str, default='dims',
                        choices=['dims', 'names', 'both'],
                        help="Y-axis for grouped plots: latent indices ('dims'), "
                             "semantic group names ('names'), or both.")
    parser.add_argument('--deterministic_encode', action='store_true',
                        help='Disable AE/NF latent noise while encoding.')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output_dir', type=str, default='viz_r2')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = resolve_device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    environment = detect_environment(args.data_dir, args.model_path, args.environment)
    print(f'Environment: {environment}')

    print(f'Loading model from {args.model_path}')
    model = load_nf_model(args.model_path, args.autoencoder_path, device)
    causal_var_info = OrderedDict(model.hparams.causal_var_info)
    causal_names = list(causal_var_info.keys())
    num_latents = int(model.hparams.num_latents)
    print(f'num_latents={num_latents}  causal_vars={len(causal_names)}')
    print('Causal vars:', causal_names)

    dataset = build_dataset(
        environment, args.data_dir, args.split, args.subsample_percentage
    )
    # Prefer dataset names if they match the checkpoint; otherwise use checkpoint order.
    if list(dataset.target_names()) != causal_names:
        print('[warn] Dataset causal names differ from checkpoint causal_var_info.')
        print('  dataset:', dataset.target_names())
        print('  model:  ', causal_names)
        print('  Using model causal_var_info order (latents must align with training).')

    encoded = encode_dataset(
        model, dataset, device, deterministic=args.deterministic_encode
    )
    encs, latents = encoded.tensors
    print(f'Encoded {encs.shape[0]} states, latent dim {encs.shape[1]}, '
          f'causal dim {latents.shape[1]}')
    if latents.shape[1] != len(causal_names):
        raise ValueError(
            f'Causal dim mismatch: dataset latents have {latents.shape[1]} dims but '
            f'model causal_var_info has {len(causal_names)}. '
            f'Check that --data_dir matches the NF checkpoint environment ({environment}).'
        )

    train_size = int(0.5 * len(encoded))
    test_size = len(encoded) - train_size
    train_set, test_set = data.random_split(
        encoded,
        lengths=[train_size, test_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_encs = encs[test_set.indices]
    test_labels = latents[test_set.indices]

    # ----- Stage 1: every latent alone -----
    print('\n=== Stage 1: all latents (identity assignment) ===')
    ta_all = torch.eye(num_latents)
    probe = train_probe(
        train_set, ta_all, causal_var_info, num_latents, device, num_epochs=args.num_epochs
    )
    r2_all = compute_r2_matrix(probe, test_encs, test_labels, ta_all, device)
    np.save(os.path.join(args.output_dir, 'r2_all_latents.npy'), r2_all)
    metrics_all = save_heatmap(
        r2_all,
        os.path.join(args.output_dir, 'r2_all_latents.png'),
        title='R² Matrix — all latents',
        xticks=causal_names,
        yticks=[f'Dim {i+1}' for i in range(r2_all.shape[0])],
    )
    print(f'Saved r2_all_latents.png  shape={r2_all.shape}  metrics={metrics_all}')

    # Assignment
    ta_var = assign_latents(r2_all)
    counts = ta_var.sum(dim=0).tolist()
    print('Latents assigned per causal var:')
    for name, c in zip(causal_names, counts):
        print(f'  {c:4.0f}  {name}')

    ta_grouped, group_names = group_target_assignment(
        ta_var, causal_names, mode=args.grouping, environment=environment
    )
    dim_lists = latent_indices_per_group(ta_grouped)
    group_yticks = format_group_yticks(group_names, dim_lists, args.group_row_labels)
    print(f'\nGrouping mode={args.grouping!r} env={environment!r} → {len(group_names)} groups:')
    for g, name in enumerate(group_names):
        print(f'  [{g}] {name}  ← latent {dim_lists[g]}  (ytick: {group_yticks[g]})')

    # ----- Stage 2: grouped -----
    print('\n=== Stage 2: grouped latents ===')
    probe_g = train_probe(
        train_set, ta_grouped, causal_var_info, num_latents, device, num_epochs=args.num_epochs
    )
    r2_grouped = compute_r2_matrix(probe_g, test_encs, test_labels, ta_grouped, device)
    np.save(os.path.join(args.output_dir, 'r2_grouped_latents.npy'), r2_grouped)
    metrics_g = save_heatmap(
        r2_grouped,
        os.path.join(args.output_dir, 'r2_grouped_latents.png'),
        title='R² Matrix — grouped latents',
        xticks=causal_names,
        yticks=group_yticks,
        ylabel='Latent dims in group',
    )
    print(f'Saved r2_grouped_latents.png  shape={r2_grouped.shape}  metrics={metrics_g}')

    # Square view: same grouping on columns → this is the "strong diagonal" figure
    r2_square, square_names = group_columns(
        r2_grouped, causal_names, mode=args.grouping, environment=environment
    )
    # Columns = semantic GT groups; rows = latent dim indices (or names/both).
    metrics_sq = save_heatmap(
        r2_square,
        os.path.join(args.output_dir, 'r2_grouped_square.png'),
        title='R² Matrix — grouped (rows & cols)',
        xticks=square_names,
        yticks=group_yticks,
        ylabel='Latent dims in group',
    )
    print(f'Saved r2_grouped_square.png  shape={r2_square.shape}')
    if metrics_sq:
        print(f"  diag_mean={metrics_sq['diag_mean']:.3f}  "
              f"max_off_diag_mean={metrics_sq['max_off_diag_mean']:.3f}")

    # Bookkeeping
    summary = {
        'environment': environment,
        'num_latents': num_latents,
        'causal_names': causal_names,
        'group_names': group_names,
        'group_latent_dims_1based': dim_lists,
        'group_row_labels': args.group_row_labels,
        'grouping': args.grouping,
        'assignment_counts': {n: float(c) for n, c in zip(causal_names, counts)},
        'metrics_square': metrics_sq,
        'r2_all_shape': list(r2_all.shape),
        'r2_grouped_shape': list(r2_grouped.shape),
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    torch.save(
        {'target_assignment_per_var': ta_var, 'target_assignment_grouped': ta_grouped},
        os.path.join(args.output_dir, 'target_assignment.pt'),
    )
    print(f'\nDone. Outputs in {args.output_dir}/')
    print('  r2_all_latents.png      — partner stage 1 (one row per latent)')
    print('  r2_grouped_latents.png  — partner stage 2 (rows=groups, cols=all vars)')
    print('  r2_grouped_square.png   — same groups on both axes (read the diagonal here)')


if __name__ == '__main__':
    main()
