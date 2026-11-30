"""
Visualize one-step transition predictions for GridWorld BISCUIT-NF / CWM.

For each example shows:
  current frame | action | predicted next | GT next | |pred − GT|

Prediction path (same as NextStepCallback / planning step):
  image_t → AE.encode → NF.flow → prior.sample(action/text) → NF.reverse → AE.decode

What this tests
---------------
- Whether the transition prior + flow invert + AE decoder produce a sensible
  next-frame prediction for a given action (text and/or coordinate).

What this does NOT test
-----------------------
- Causal mapper / language state text
- Multi-step planning / LLM

Examples
--------
# Text-conditioned NF (paper / planning setup)
python experiments/visualize_transition.py \\
  --model_path pretrained_models/gridworld_biscuit.ckpt \\
  --autoencoder_path pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --data_dir processed_data/gridworld_dataset \\
  --split test \\
  --num_samples 6 \\
  --output_dir viz_transition

# Coordinate-only actions (if the checkpoint was trained without --text)
python experiments/visualize_transition.py \\
  --model_path path/to/nf.ckpt \\
  --autoencoder_path path/to/AE.ckpt \\
  --data_dir processed_data/gridworld_dataset \\
  --no_text \\
  --num_samples 6
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from experiments.datasets import GridworldDataset
from models.biscuit_nf import BISCUITNF


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def to_display(img: torch.Tensor) -> np.ndarray:
    """CHW in [-1,1] or [0,1] → HWC uint8."""
    x = img.detach().float().cpu()
    if x.ndim == 3 and x.shape[0] in (1, 3, 4):
        x = x.permute(1, 2, 0)
    if float(x.min()) < -0.05:
        x = (x + 1.0) * 0.5
    x = x.clamp(0, 1).numpy()
    return (x * 255).astype(np.uint8)


def abs_diff_display(a: torch.Tensor, b: torch.Tensor, amplify: float = 4.0) -> np.ndarray:
    """|a-b| in display space, amplified."""
    aa = a.detach().float().cpu()
    bb = b.detach().float().cpu()
    if float(aa.min()) < -0.05:
        aa = (aa + 1.0) * 0.5
        bb = (bb + 1.0) * 0.5
    if aa.ndim == 3 and aa.shape[0] in (1, 3, 4):
        diff = (aa - bb).abs().mean(dim=0)
    else:
        diff = (aa - bb).abs().mean(dim=-1)
    diff = (diff * amplify).clamp(0, 1).numpy()
    return (diff * 255).astype(np.uint8)


def load_model(model_path: str, autoencoder_path: Optional[str], device: torch.device) -> BISCUITNF:
    kwargs = {'map_location': device}
    if autoencoder_path is not None:
        kwargs['autoencoder_checkpoint'] = autoencoder_path
    model = BISCUITNF.load_from_checkpoint(model_path, **kwargs)
    return model.to(device).eval()


def as_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    return torch.as_tensor(x)


def try_decode_tokens(input_ids, attention_mask=None) -> str:
    input_ids = as_tensor(input_ids)
    attention_mask = as_tensor(attention_mask) if attention_mask is not None else None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        ids = input_ids.detach().cpu().tolist()
        if attention_mask is not None:
            mask = attention_mask.detach().cpu().tolist()
            ids = [t for t, m in zip(ids, mask) if m]
        return tok.decode(ids, skip_special_tokens=True)
    except Exception:
        return '(could not decode tokens)'


@torch.no_grad()
def predict_next(
    model: BISCUITNF,
    image_t: torch.Tensor,
    action: torch.Tensor,
    tokenized_description: Optional[dict] = None,
    num_samples: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    image_t: CHW in [-1, 1]
    returns pred image CHW in [-1, 1], and next latents z_{t+1}
    """
    device = next(model.parameters()).device
    x = image_t[None].to(device)
    ae_z = model.autoencoder.encoder(x)
    z_t, _ = model.flow.forward(ae_z)

    if tokenized_description is not None:
        tok = {k: v.to(device) for k, v in tokenized_description.items()}
        # Match planning: text prior with empty coordinate action placeholder
        act = action.to(device)
        if act.numel() == 0 or act.dim() == 0:
            act = torch.empty(1, device=device)
        elif act.dim() == 1:
            act = act[None]
        z_t1, _ = model.prior_t1.sample(
            z_t, action=act, num_samples=num_samples, tokenized_description=tok
        )
    else:
        act = action.to(device)
        if act.dim() == 1:
            act = act[None]
        z_t1, _ = model.prior_t1.sample(z_t, action=act, num_samples=num_samples)

    z_t1 = z_t1[:, 0]  # first sample
    ae_next = model.flow.reverse(z_t1)
    img_next = model.autoencoder.decoder(ae_next)[0]
    return img_next.cpu(), z_t1.cpu()


def action_caption(
    action: torch.Tensor,
    text: Optional[str],
    width: int = 28,
) -> str:
    lines = []
    if text:
        lines.append(textwrap.fill(text, width=width))
    a = action.detach().float().cpu().view(-1)
    if a.numel() >= 2 and float(a.min()) > -50:  # not the dummy -100 pad
        lines.append(f'coords=({float(a[0]):.2f}, {float(a[1]):.2f})')
    elif a.numel() >= 2:
        lines.append('coords=(none / noop)')
    return '\n'.join(lines) if lines else '(no action)'


def save_figure(
    currents: Sequence[torch.Tensor],
    preds: Sequence[torch.Tensor],
    gts: Sequence[torch.Tensor],
    captions: Sequence[str],
    labels: Sequence[str],
    mses: Sequence[float],
    output_path: str,
    diff_amplify: float = 4.0,
) -> None:
    n = len(currents)
    col_titles = ['Current t', 'Action', 'Predicted t+1', 'GT t+1', f'|pred−GT|×{diff_amplify:g}']
    fig, axes = plt.subplots(n, 5, figsize=(14, 2.8 * n))
    if n == 1:
        axes = np.asarray([axes])

    for i in range(n):
        panels = [
            to_display(currents[i]),
            None,  # action text
            to_display(preds[i]),
            to_display(gts[i]),
            abs_diff_display(preds[i], gts[i], amplify=diff_amplify),
        ]
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            if j == 1:
                ax.axis('off')
                ax.text(
                    0.5, 0.5, captions[i],
                    ha='center', va='center', wrap=True, fontsize=8,
                    transform=ax.transAxes,
                )
            elif j == 4:
                ax.imshow(panel, cmap='magma', vmin=0, vmax=255)
                ax.axis('off')
            else:
                ax.imshow(panel)
                ax.axis('off')

            if i == 0 and j == 0:
                ax.set_title(f'{col_titles[j]}\n{labels[i]}', fontsize=8)
            elif i == 0 and j == 2:
                ax.set_title(f'{col_titles[j]}\nMSE={mses[i]:.4f}', fontsize=8)
            elif i == 0:
                ax.set_title(col_titles[j], fontsize=9)
            elif j == 0:
                ax.set_title(labels[i], fontsize=8)
            elif j == 2:
                ax.set_title(f'MSE={mses[i]:.4f}', fontsize=8)

    fig.suptitle(
        'Transition model: current → action → predicted next vs GT next',
        fontsize=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Visualize NF/CWM one-step transitions')
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--autoencoder_path', type=str, default=None)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--num_samples', type=int, default=6)
    parser.add_argument('--indices', type=str, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--no_text', action='store_true',
                        help='Force coordinate-only actions even if the checkpoint has text=True')
    parser.add_argument('--force_text', action='store_true',
                        help='Require text tokens from the dataset')
    parser.add_argument('--diff_amplify', type=float, default=4.0)
    parser.add_argument('--output_dir', type=str, default='viz_transition')
    parser.add_argument('--output_name', type=str, default='transition_predictions.png')
    args = parser.parse_args()

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f'Loading model from {args.model_path}')
    model = load_model(args.model_path, args.autoencoder_path, device)
    use_text = bool(getattr(model, 'text', False) or getattr(model.hparams, 'text', False))
    if args.no_text:
        use_text = False
    if args.force_text:
        use_text = True
    print(f'Model text conditioning: {use_text}')

    dataset = GridworldDataset(
        data_folder=args.data_dir,
        split=args.split,
        single_image=False,
        seq_len=2,
        return_robot_state=True,
        return_targets=False,
        return_latents=False,
        return_text=use_text,
        subsample_percentage=1.0,
    )

    rng = np.random.RandomState(args.seed)
    if args.indices:
        chosen = [int(x) for x in args.indices.split(',') if x.strip()][: args.num_samples]
    else:
        chosen = sorted(
            int(i) for i in rng.choice(len(dataset), size=min(args.num_samples, len(dataset)), replace=False)
        )

    currents, preds, gts, captions, labels, mses = [], [], [], [], [], []

    for idx in chosen:
        sample = dataset[idx]
        # (imgs[2,C,H,W], action, [input_ids, token_type_ids, attention_mask])
        imgs = as_tensor(sample[0])
        action = as_tensor(sample[1])
        if imgs.dim() == 4:
            img_t, img_t1 = imgs[0], imgs[1]
        else:
            raise RuntimeError(f'Expected image pair, got shape {tuple(imgs.shape)}')

        tokenized = None
        text = None
        if use_text:
            if len(sample) < 5:
                raise RuntimeError(
                    'Checkpoint expects text actions but dataset has no tokens. '
                    'Use processed data (process_toy_descriptions.py) or pass --no_text.'
                )
            input_ids = as_tensor(sample[2])
            token_type_ids = as_tensor(sample[3])
            attention_mask = as_tensor(sample[4])
            # Dataset returns tokens for the transition; squeeze if needed
            if input_ids.dim() > 1:
                input_ids = input_ids[0]
                token_type_ids = token_type_ids[0]
                attention_mask = attention_mask[0]
            if action.dim() > 1:
                action = action[0]
            tokenized = {
                'input_ids': input_ids[None],
                'token_type_ids': token_type_ids[None],
                'attention_mask': attention_mask[None],
            }
            text = try_decode_tokens(input_ids, attention_mask)
        else:
            if action.dim() > 1:
                action = action[0]

        pred, _ = predict_next(model, img_t, action, tokenized_description=tokenized)
        # MSE in [-1,1] image space
        mse = float(((pred - img_t1) ** 2).mean())
        currents.append(img_t)
        preds.append(pred)
        gts.append(img_t1)
        captions.append(action_caption(action, text))
        labels.append(f'{args.split}[{idx}]')
        mses.append(mse)
        print(f'{labels[-1]}  MSE={mse:.4f}  action={captions[-1].replace(chr(10), " | ")}')

    out = os.path.join(args.output_dir, args.output_name)
    save_figure(currents, preds, gts, captions, labels, mses, out, diff_amplify=args.diff_amplify)
    print(f'\nMean MSE over samples: {float(np.mean(mses)):.4f}')
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
