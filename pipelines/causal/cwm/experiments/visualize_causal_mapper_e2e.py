"""
End-to-end check: image → AE → NF → causal mapper → predicted causals vs GT.

This is the perception half of planning init_state (same path as
``CausalWorldModel.init_state`` / first encode), for static frames only.

What this tests
---------------
- Whether AE + NF + your causal_mapper.pt form a consistent chain on real
  GridWorld frames.
- Per-sample, readable errors (not just average MAE bars).
- Optional: the templated language string the planner would see from the mapper.

What this does NOT test
-----------------------
- Transition / prior (action → next latent)
- Multi-step rollout or planning search
- The LLM / RAP planner itself

Examples
--------
python experiments/visualize_causal_mapper_e2e.py \\
  --model_path pretrained_models/gridworld_biscuit.ckpt \\
  --autoencoder_path pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --causal_mapper_path causal_mappers_outputs_gridworld/causal_encoders_gridworld.pt \\
  --data_dir processed_data/gridworld_dataset \\
  --split test \\
  --num_samples 6 \\
  --output_dir viz_mapper_e2e
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import textwrap
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from experiments.datasets import GridworldDataset
from models.biscuit_nf import BISCUITNF

# Reuse the same MLP / CausalMappers classes that planning loads.
_REPO = os.path.join(os.path.dirname(__file__), '..')
_GW = os.path.join(_REPO, 'llm-reasoners', 'examples', 'gridworld')
if _GW not in sys.path:
    sys.path.insert(0, _GW)
from causal_mappers import CausalMappers, MLP  # noqa: E402


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def short_name(name: str, max_len: int = 34) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + '…'


def closest_color(rgb: Tuple[int, int, int]) -> str:
    palette = {
        'red': (255, 0, 0),
        'blue': (0, 0, 255),
        'orange': (255, 165, 0),
        'cyan': (0, 255, 255),
        'olive': (100, 100, 0),
        'silver': (192, 192, 192),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
    }
    best, best_d = 'unknown', 1e18
    for name, (r, g, b) in palette.items():
        d = (rgb[0] - r) ** 2 + (rgb[1] - g) ** 2 + (rgb[2] - b) ** 2
        if d < best_d:
            best, best_d = name, d
    return best


def describe_causals(values: Sequence[float], keys: Sequence[str]) -> str:
    """Same style as gw_utils.describe_latent (planner-facing template)."""
    parts = []
    for value, key in zip(values, keys):
        match = re.search(r'([a-zA-Z]+)_\((\d+,\s*\d+,\s*\d+)\)(.*)', key)
        if match:
            entity = match.group(1)
            color = closest_color(tuple(map(int, match.group(2).split(','))))
            attr = match.group(3).replace('_', ' ').strip()
            parts.append(f'{color} {entity} {attr} is {float(value):.2f}')
        else:
            parts.append(f'{key}={float(value):.2f}')
    return ', '.join(parts)


def load_crl_and_mapper(
    model_path: str,
    autoencoder_path: Optional[str],
    causal_mapper_path: str,
    device: torch.device,
):
    # Allow pickles saved as __main__.MLP from causal_mappers_all.py
    main_mod = sys.modules.get('__main__')
    if main_mod is not None and not hasattr(main_mod, 'MLP'):
        main_mod.MLP = MLP

    ckpt_kwargs = {'map_location': device}
    if autoencoder_path is not None:
        ckpt_kwargs['autoencoder_checkpoint'] = autoencoder_path
    crl = BISCUITNF.load_from_checkpoint(model_path, **ckpt_kwargs)
    crl = crl.to(device).eval()

    params = torch.load(causal_mapper_path, map_location=device, weights_only=False)
    mapper = CausalMappers(
        params['causal_encoders'],
        params['target_assignment'],
        params['all_encs_mean'],
        params['all_encs_std'],
        device=device,
    )
    causal_names = list(params['causal_var_info'].keys())
    return crl, mapper, causal_names


@torch.no_grad()
def predict_causals(crl, mapper, images: torch.Tensor) -> List[List[float]]:
    """Mirror CausalWorldModel: AE encode → flow → mapper (no latent noise)."""
    ae_z = crl.autoencoder.encoder(images)
    z, _ = crl.flow.forward(ae_z)
    return mapper(z)


def to_display(img: torch.Tensor) -> np.ndarray:
    x = img.detach().float().cpu()
    if x.ndim == 3 and x.shape[0] in (1, 3, 4):
        x = x.permute(1, 2, 0)
    x = ((x + 1.0) * 0.5).clamp(0, 1).numpy()
    return (x * 255).astype(np.uint8)


def is_categorical(name: str, var_info_hint: Optional[str] = None) -> bool:
    if var_info_hint is not None:
        return 'categ' in var_info_hint
    return 'state' in name and 'position' not in name


def format_row(name: str, gt: float, pred: float, grid_size: int = 8) -> Tuple[str, str, str, str]:
    """Return (variable, gt, pred, err) strings for the table."""
    if is_categorical(name):
        gti, predi = int(round(gt)), int(round(pred))
        err = abs(gti - predi)
        return short_name(name), str(gti), str(predi), f'{err}'
    # continuous in [0,1] → also show ≈ cell error
    err = abs(gt - pred)
    cells = err * (grid_size - 1)
    return (
        short_name(name),
        f'{gt:.2f}',
        f'{pred:.2f}',
        f'{err:.2f} (~{cells:.1f} cell)',
    )


def save_figure(
    images: torch.Tensor,
    gt: torch.Tensor,
    preds: Sequence[Sequence[float]],
    labels: Sequence[str],
    causal_names: Sequence[str],
    output_path: str,
    grid_size: int = 8,
) -> None:
    n = images.shape[0]
    fig, axes = plt.subplots(n, 2, figsize=(12, 3.4 * n), gridspec_kw={'width_ratios': [1.0, 1.55]})
    if n == 1:
        axes = np.asarray([axes])

    for i in range(n):
        ax_img, ax_txt = axes[i]
        ax_img.imshow(to_display(images[i]))
        ax_img.set_title(labels[i])
        ax_img.axis('off')

        rows = [
            format_row(name, float(gt[i, j]), float(preds[i][j]), grid_size=grid_size)
            for j, name in enumerate(causal_names)
        ]
        col_labels = ['variable', 'GT', 'pred', 'abs err']
        table = ax_txt.table(
            cellText=rows,
            colLabels=col_labels,
            loc='center',
            cellLoc='left',
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.35)
        # Highlight mismatches for categoricals / large continuous errors
        for r, (name, _, _, _) in enumerate(rows, start=1):
            gtv, prv = float(gt[i, r - 1]), float(preds[i][r - 1])
            bad = (is_categorical(name) and int(round(gtv)) != int(round(prv))) or (
                not is_categorical(name) and abs(gtv - prv) > 0.15
            )
            if bad:
                for c in range(4):
                    table[(r, c)].set_facecolor('#ffe0e0')

        ax_txt.axis('off')
        gt_desc = describe_causals(gt[i].tolist(), causal_names)
        pred_desc = describe_causals(preds[i], causal_names)
        ax_txt.set_title(
            'GT vs mapper pred  |  red row = large error\n'
            + textwrap.fill('GT: ' + gt_desc, width=70)
            + '\n'
            + textwrap.fill('Pred: ' + pred_desc, width=70),
            fontsize=7,
            loc='left',
        )

    fig.suptitle(
        'E2E perception: image → AE → NF → causal mapper  (static frames only)',
        fontsize=11,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='E2E visualize causal mapper on GridWorld frames')
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--autoencoder_path', type=str, default=None)
    parser.add_argument('--causal_mapper_path', type=str, required=True)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--num_samples', type=int, default=6)
    parser.add_argument('--indices', type=str, default=None,
                        help='Comma-separated dataset indices (optional)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output_dir', type=str, default='viz_mapper_e2e')
    parser.add_argument('--output_name', type=str, default='mapper_e2e.png')
    args = parser.parse_args()

    device = resolve_device(args.device)
    print('Loading CRL + causal mapper...')
    crl, mapper, causal_names = load_crl_and_mapper(
        args.model_path, args.autoencoder_path, args.causal_mapper_path, device
    )
    print(f'Causal vars ({len(causal_names)}): {causal_names}')

    dataset = GridworldDataset(
        data_folder=args.data_dir,
        split=args.split,
        single_image=True,
        seq_len=1,
        return_robot_state=False,
        return_targets=False,
        return_latents=True,
        return_text=False,
        subsample_percentage=1.0,
    )
    grid_size = int(getattr(dataset, 'grid_x', 8))

    rng = np.random.RandomState(args.seed)
    if args.indices:
        chosen = [int(x) for x in args.indices.split(',') if x.strip()][: args.num_samples]
    else:
        chosen = sorted(
            int(i) for i in rng.choice(len(dataset), size=min(args.num_samples, len(dataset)), replace=False)
        )

    imgs, gts, labels = [], [], []
    for idx in chosen:
        img, lat = dataset[idx]
        imgs.append(img)
        gts.append(lat if torch.is_tensor(lat) else torch.as_tensor(lat))
        labels.append(f'{args.split}[{idx}]')
    images = torch.stack(imgs, dim=0).to(device)
    gt = torch.stack(gts, dim=0).float()
    if gt.shape[-1] != len(causal_names):
        raise RuntimeError(
            f'GT causal dim {gt.shape[-1]} != mapper vars {len(causal_names)}. '
            'Check data_dir matches the mapper training set.'
        )

    preds = predict_causals(crl, mapper, images)
    # Print summary MAE in [0,1] and ≈cells for continuous
    pred_t = torch.tensor(preds, dtype=torch.float32)
    abs_err = (pred_t - gt).abs()
    print('\nPer-variable mean |err| on these samples:')
    for j, name in enumerate(causal_names):
        mae = float(abs_err[:, j].mean())
        if is_categorical(name):
            print(f'  {mae:.3f}  {name}')
        else:
            print(f'  {mae:.3f}  (~{mae * (grid_size - 1):.2f} cells)  {name}')

    out = os.path.join(args.output_dir, args.output_name)
    save_figure(images.cpu(), gt, preds, labels, causal_names, out, grid_size=grid_size)
    print(f'\nSaved {out}')
    print(
        'Interpretation: each panel is one frame through the full perception stack '
        'used at planning init. Red rows flag categorical mismatches or continuous '
        '|err|>0.15 (~>1 cell on an 8×8 grid).'
    )


if __name__ == '__main__':
    main()
