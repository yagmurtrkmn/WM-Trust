"""
Visualize pretrained autoencoder reconstructions.

Loads state images, runs encode→decode, and saves original vs reconstruction
side by side so you can sanity-check the AE before inspecting later pipeline stages.

Examples
--------
# Dataset layout used by train_ae.py (data_dir/{split}/*.npz + metadata)
python experiments/visualize_ae.py \\
  --checkpoint pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --data_dir data/gridworld_dataset \\
  --split val \\
  --num_images 8 \\
  --output_dir viz_ae

# Same for iTHOR
python experiments/visualize_ae.py \\
  --checkpoint pretrained_models/AE_iTHOR/AE_40l_64hid.ckpt \\
  --data_dir processed_data/ithor_dataset \\
  --split val \\
  --num_images 8

# Raw episode npz files (no Dataset / metadata required)
python experiments/visualize_ae.py \\
  --checkpoint path/to/AE.ckpt \\
  --npz_glob 'val/gridworld_episode_*.npz' \\
  --num_images 8 \\
  --output_dir viz_ae
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.ae import Autoencoder
from experiments.datasets import (
    CausalWorldDataset,
    GridworldDataset,
    VoronoiDataset,
    iTHORDataset,
)


def resolve_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def detect_dataset_class(data_dir: str):
    path = data_dir.lower()
    if 'voronoi' in path:
        return VoronoiDataset
    if 'causal_world' in path:
        return CausalWorldDataset
    if 'ithor' in path:
        return iTHORDataset
    if 'gridworld' in path:
        return GridworldDataset
    raise ValueError(
        f'Could not infer dataset type from --data_dir={data_dir!r}. '
        'Path should contain one of: voronoi, causal_world, ithor, gridworld. '
        'Or use --npz_glob instead.'
    )


def to_display(img: torch.Tensor) -> np.ndarray:
    """CHW float in [-1, 1] -> HWC uint8 in [0, 255]."""
    x = img.detach().float().cpu()
    if x.ndim == 3 and x.shape[0] in (1, 3, 4):
        x = x.permute(1, 2, 0)
    x = ((x + 1.0) * 0.5).clamp(0.0, 1.0).numpy()
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return (x * 255.0).astype(np.uint8)


@torch.no_grad()
def reconstruct(
    model: Autoencoder,
    images: torch.Tensor,
    actions: Optional[torch.Tensor] = None,
    deterministic: bool = True,
) -> torch.Tensor:
    """
    Reconstruct images. Deterministic mode skips latent noise so the figure
    reflects the AE mapping rather than a noisy training-time sample.
    """
    if not deterministic:
        return model(images, actions=actions)

    z = model.encoder(images)
    if actions is not None and getattr(model.hparams, 'action_size', -1) > 0:
        z = torch.cat([z, actions], dim=-1)
    return model.decoder(z)


def prepare_raw_frame(frame: np.ndarray) -> torch.Tensor:
    """
    Convert a raw uint8 frame to model input CHW in [-1, 1].
    Accepts HWC or CHW.
    """
    x = torch.from_numpy(np.asarray(frame)).float()
    if x.ndim != 3:
        raise ValueError(f'Expected 3D frame, got shape {tuple(x.shape)}')
    # HWC if last dim looks like channels
    if x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
        x = x.permute(2, 0, 1)
    elif x.shape[0] not in (1, 3, 4):
        # Ambiguous; assume HWC
        x = x.permute(2, 0, 1)
    x = x / 255.0
    return x * 2.0 - 1.0


def load_images_from_npz(
    patterns: Sequence[str],
    num_images: int,
    frame_indices: Optional[Sequence[int]] = None,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[str]]:
    files: List[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f'No npz files matched: {patterns}')

    rng = np.random.RandomState(seed)
    labels: List[str] = []
    images: List[torch.Tensor] = []

    # Round-robin over episodes so we don't take everything from one sequence.
    file_order = list(files)
    rng.shuffle(file_order)
    fi = 0
    while len(images) < num_images:
        path = file_order[fi % len(file_order)]
        fi += 1
        with np.load(path, allow_pickle=True) as z:
            if 'frames' not in z.files:
                raise KeyError(f'{path} has no "frames" key (keys={z.files})')
            frames = z['frames']
        t = int(rng.randint(0, frames.shape[0])) if frame_indices is None else int(
            frame_indices[len(images) % len(frame_indices)]
        )
        t = min(max(t, 0), frames.shape[0] - 1)
        images.append(prepare_raw_frame(frames[t]))
        labels.append(f'{os.path.basename(path)} t={t}')
        if fi > num_images * max(1, len(file_order)) * 2:
            break

    if not images:
        raise RuntimeError('Failed to sample any frames from npz files.')
    return torch.stack(images[:num_images], dim=0), labels[:num_images]


def load_images_from_dataset(
    data_dir: str,
    split: str,
    num_images: int,
    seed: int = 0,
    indices: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[str]]:
    DataClass = detect_dataset_class(data_dir)
    needs_actions = DataClass is CausalWorldDataset
    dataset = DataClass(
        data_folder=data_dir,
        split=split,
        single_image=True,
        seq_len=1,
        return_robot_state=needs_actions,
        return_targets=False,
        return_latents=False,
        return_text=False,
        subsample_percentage=1.0,
    )

    rng = np.random.RandomState(seed)
    if indices is None:
        chosen = rng.choice(len(dataset), size=min(num_images, len(dataset)), replace=False)
        chosen = sorted(int(i) for i in chosen)
    else:
        chosen = [int(i) for i in indices][:num_images]

    imgs = []
    actions = []
    labels = []
    for idx in chosen:
        sample = dataset[idx]
        if isinstance(sample, (tuple, list)):
            img = sample[0]
            act = sample[1] if needs_actions and len(sample) > 1 else None
        else:
            img, act = sample, None
        imgs.append(img)
        if act is not None:
            actions.append(act)
        labels.append(f'{split}[{idx}]')

    images = torch.stack(imgs, dim=0)
    action_tensor = torch.stack(actions, dim=0) if actions else None
    return images, action_tensor, labels


def abs_diff_display(original: torch.Tensor, recon: torch.Tensor, amplify: float = 25.0) -> np.ndarray:
    """Amplified |orig - recon| as a grayscale image for spotting tiny residuals."""
    diff = (original.detach().float().cpu() - recon.detach().float().cpu()).abs()
    if diff.ndim == 3 and diff.shape[0] in (1, 3, 4):
        diff = diff.mean(dim=0)  # average over channels -> HW
    diff = (diff * amplify).clamp(0.0, 1.0).numpy()
    return (diff * 255.0).astype(np.uint8)


def save_side_by_side(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    labels: Sequence[str],
    output_path: str,
    mses: Sequence[float],
    max_abs: Sequence[float],
    diff_amplify: float = 25.0,
) -> None:
    n = originals.shape[0]
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = np.asarray([axes])

    for i in range(n):
        axes[i, 0].imshow(to_display(originals[i]))
        axes[i, 0].set_title(f'Original\n{labels[i]}')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(to_display(reconstructions[i]))
        axes[i, 1].set_title(f'Recon\nMSE={mses[i]:.3e}')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(abs_diff_display(originals[i], reconstructions[i], amplify=diff_amplify),
                          cmap='magma', vmin=0, vmax=255)
        axes[i, 2].set_title(f'|diff|×{diff_amplify:g}\nmax|e|={max_abs[i]:.3e}')
        axes[i, 2].axis('off')

    fig.suptitle('Autoencoder: original vs reconstruction vs amplified error', fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def parse_int_list(text: Optional[str]) -> Optional[List[int]]:
    if text is None or text.strip() == '':
        return None
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def main():
    parser = argparse.ArgumentParser(description='Visualize AE original vs reconstruction.')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to Autoencoder Lightning .ckpt')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Dataset root with {split}/ subdirs (as in train_ae.py).')
    parser.add_argument('--split', type=str, default='val',
                        help='Dataset split folder name.')
    parser.add_argument('--npz_glob', type=str, nargs='+', default=None,
                        help='Optional: load frames from raw episode npz files instead of Dataset.')
    parser.add_argument('--num_images', type=int, default=8)
    parser.add_argument('--indices', type=str, default=None,
                        help='Comma-separated dataset indices (Dataset mode).')
    parser.add_argument('--frame_indices', type=str, default=None,
                        help='Comma-separated frame indices within each episode (npz mode).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--stochastic', action='store_true',
                        help='Use training-time latent noise instead of deterministic encode→decode.')
    parser.add_argument('--output_dir', type=str, default='viz_ae')
    parser.add_argument('--output_name', type=str, default='ae_reconstructions.png')
    parser.add_argument('--diff_amplify', type=float, default=25.0,
                        help='Multiply |orig-recon| in the error panel so tiny residuals are visible.')
    args = parser.parse_args()

    if args.data_dir is None and args.npz_glob is None:
        parser.error('Provide either --data_dir or --npz_glob.')

    device = resolve_device(args.device)
    print(f'Loading AE from {args.checkpoint} on {device}...')
    model = Autoencoder.load_from_checkpoint(args.checkpoint, map_location=device)
    model.eval()
    model.to(device)
    print(
        f'AE hparams: num_latents={model.hparams.num_latents} '
        f'c_hid={model.hparams.c_hid} img_width={model.hparams.img_width} '
        f'noise_level={model.hparams.noise_level} action_size={model.hparams.action_size}'
    )

    actions = None
    if args.npz_glob is not None:
        images, labels = load_images_from_npz(
            args.npz_glob,
            num_images=args.num_images,
            frame_indices=parse_int_list(args.frame_indices),
            seed=args.seed,
        )
    else:
        images, actions, labels = load_images_from_dataset(
            args.data_dir,
            split=args.split,
            num_images=args.num_images,
            seed=args.seed,
            indices=parse_int_list(args.indices),
        )

    images = images.to(device)
    if actions is not None:
        actions = actions.to(device)

    print(f'Images: {tuple(images.shape)}  range=[{float(images.min()):.3f}, {float(images.max()):.3f}]')
    print(f'labels={labels}')
    recons = reconstruct(model, images, actions=actions, deterministic=not args.stochastic)

    # Sanity checks: confirm we did not accidentally reuse the input tensor.
    print(f'same_object(images, recons)={images is recons}')
    print(f'same_storage={images.data_ptr() == recons.data_ptr()}')
    with torch.no_grad():
        z = model.encoder(images)
        print(f'latent z: shape={tuple(z.shape)} mean={float(z.mean()):.4f} std={float(z.std()):.4f}')

    # Per-image metrics in normalized [-1, 1] space (same units as AE training loss).
    err = recons - images
    per_mse = (err ** 2).reshape(images.shape[0], -1).mean(dim=-1)
    per_max = err.abs().reshape(images.shape[0], -1).max(dim=-1).values
    mses = [float(x) for x in per_mse.cpu()]
    max_abs = [float(x) for x in per_max.cpu()]
    print('Per-image MSE:', ', '.join(f'{m:.6e}' for m in mses))
    print('Per-image max|err|:', ', '.join(f'{m:.6e}' for m in max_abs))
    print(f'Mean MSE: {float(per_mse.mean()):.6e}  Mean max|err|: {float(per_max.mean()):.6e}')

    out_path = os.path.join(args.output_dir, args.output_name)
    save_side_by_side(
        images, recons, labels, out_path, mses, max_abs, diff_amplify=args.diff_amplify
    )
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
