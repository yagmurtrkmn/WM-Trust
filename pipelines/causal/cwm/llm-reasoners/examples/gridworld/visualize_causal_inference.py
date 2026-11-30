"""
Visualize CausalWorldModel rollouts from causal_inference_experiments.py (GridWorld).

For each sample shows:
  - GT frames with the action sequence between them
  - Predicted frames decoded from CWM latents (AE ← NF.reverse ← prior)
  - |pred − GT| difference strip
  - Predicted vs GT natural-language state descriptions
  - n-step success (same epsilon compare as the eval script)

Prediction path (matches CausalWorldModel.step + AE decode):
  image_0 → encode → flow → prior.sample(action) → … → flow.reverse → AE.decode

Examples
--------
# Visualize first 8 samples for N=2 (default ckpt paths match experiments.py)
python examples/gridworld/visualize_causal_inference.py \\
  --N 2 --num_samples 8 --out_dir viz_causal_inference

# Specific indices, CPU
python examples/gridworld/visualize_causal_inference.py \\
  --N 4 --indices 0,3,7 --device cpu --out_dir viz_ci_n4

# Custom data / checkpoints
python examples/gridworld/visualize_causal_inference.py \\
  --N 1 --data_dir /path/to/step_pth_dir \\
  --crl_model_path /path/to/gridworld_biscuit.ckpt \\
  --autoencoder_path /path/to/AE_40l_64hid.ckpt \\
  --causal_mapper_path /path/to/causal_encoders_gridworld.pt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

# Reuse path setup + loaders from the eval script.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from causal_inference_experiments import (  # noqa: E402
    REPO_ROOT,
    compare_gridworld_states,
    load_gridworld_with_causals,
    resolve_step_data_path,
)
import utils  # noqa: E402
from causal_mappers import MLP  # noqa: F401,E402
from world_model import CausalWorldModel, GWState, NonCausalWorldModel  # noqa: E402


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #

def as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_unit01(img: np.ndarray) -> np.ndarray:
    """CHW or HWC float → HWC float in [0, 1]."""
    x = np.asarray(img, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] in (1, 3, 4):
        x = np.transpose(x, (1, 2, 0))
    if float(x.min()) < -0.05:
        x = (x + 1.0) * 0.5
    return np.clip(x, 0.0, 1.0)


def to_uint8_hwc(img: np.ndarray) -> np.ndarray:
    x = to_unit01(img)
    if x.shape[-1] == 1:
        x = np.repeat(x, 3, axis=-1)
    return (x * 255.0).astype(np.uint8)


def abs_diff_uint8(a: np.ndarray, b: np.ndarray, amplify: float = 4.0) -> np.ndarray:
    aa = to_unit01(a)
    bb = to_unit01(b)
    if aa.shape != bb.shape:
        from PIL import Image
        bb = np.asarray(
            Image.fromarray((bb * 255).astype(np.uint8)).resize(
                (aa.shape[1], aa.shape[0]), Image.BILINEAR
            )
        ).astype(np.float32) / 255.0
    diff = np.abs(aa - bb).mean(axis=-1, keepdims=True)
    diff = np.clip(diff * amplify, 0.0, 1.0)
    diff = np.repeat(diff, 3, axis=-1)
    return (diff * 255.0).astype(np.uint8)


def save_image(arr: np.ndarray, path: str) -> None:
    from PIL import Image
    Image.fromarray(arr).save(path)


def _maybe_to_minus1_1(image: torch.Tensor) -> torch.Tensor:
    """GridWorld AE expects [-1, 1]; plan tensors are often in [0, 1]."""
    if image.min().item() >= -0.5:
        return (image * 2.0) - 1.0
    return image


# --------------------------------------------------------------------------- #
# Decode / rollout
# --------------------------------------------------------------------------- #

@torch.no_grad()
def decode_latents_to_image(crl_model, latents: torch.Tensor) -> np.ndarray:
    """Disentangled latents → CHW float (decoder range, typically [-1, 1])."""
    if latents.dim() == 1:
        latents = latents[None]
    ae_z = crl_model.flow.reverse(latents)
    img = crl_model.autoencoder.decoder(ae_z)[0]
    return as_numpy(img).astype(np.float32)


@torch.no_grad()
def encode_init_latents(world_model: CausalWorldModel, image: torch.Tensor) -> torch.Tensor:
    image = _maybe_to_minus1_1(image)
    latents = world_model.crl_model.autoencoder.encoder(image[None].to(world_model.device))
    latents, _ = world_model.crl_model.flow.forward(latents)
    return latents


@torch.no_grad()
def rollout_sample(
    world_model: CausalWorldModel,
    sample: dict,
    epsilon: float = 0.07,
    ignore_obstacles: bool = True,
) -> Dict[str, Any]:
    """
    Open-loop GT-action rollout (same loop as evaluate_n_step).

    Returns GT/pred images, descriptions, actions, and n-step success.
    """
    images = sample['images']
    states = sample['states']
    actions = sample.get('actions') or [
        a for a in sample['plan'].split('\n') if a and a != '[PLAN END]'
    ]

    if isinstance(images, torch.Tensor):
        img0 = images[0]
    else:
        img0 = torch.as_tensor(images[0], dtype=torch.float32)

    world_model.example = sample
    current = GWState(step_idx=0, image=img0, description=states[0], latents=None)

    # t=0: AE recon of init (so pred strip is fully decoded, apples-to-apples).
    z0 = encode_init_latents(world_model, img0)
    pred_imgs: List[np.ndarray] = [decode_latents_to_image(world_model.crl_model, z0)]
    pred_descs: List[str] = [states[0]]
    gt_imgs: List[np.ndarray] = [as_numpy(images[t]).astype(np.float32) for t in range(len(images))]

    next_state = current
    for action in actions:
        next_state, _ = world_model.step(current, action)
        current = next_state
        pred_imgs.append(decode_latents_to_image(world_model.crl_model, next_state.latents))
        pred_descs.append(next_state.description)

    T = len(pred_imgs)
    while len(gt_imgs) < T:
        gt_imgs.append(gt_imgs[-1])
    gt_imgs = gt_imgs[:T]
    gt_descs = list(states[:T])
    while len(gt_descs) < T:
        gt_descs.append(gt_descs[-1])

    try:
        success = bool(compare_gridworld_states(
            states[-1],
            next_state.description,
            epsilon=epsilon,
            ignore_obstacles=ignore_obstacles,
        ))
    except Exception:
        success = False

    return {
        'gt_images': gt_imgs,
        'pred_images': pred_imgs,
        'gt_descriptions': gt_descs,
        'pred_descriptions': pred_descs,
        'actions': list(actions),
        'n_step_success': success,
        'final_pred_description': next_state.description,
        'final_gt_description': states[-1],
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _font(size: int = 12):
    from PIL import ImageFont
    for path in (
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/Library/Fonts/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def short_action(action: str, width: int = 36) -> str:
    a = re.sub(r'\s+', ' ', str(action).strip())
    return a if len(a) <= width else a[: width - 1] + '…'


def render_frame_row(
    frames: Sequence[np.ndarray],
    actions: Sequence[str],
    title: str,
    scale: int = 2,
    row_label: str = '',
) -> np.ndarray:
    """Horizontal strip: frame0 | action0 | frame1 | …"""
    from PIL import Image, ImageDraw

    uints = [to_uint8_hwc(f) for f in frames]
    if scale != 1:
        uints = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
                )
            )
            for f in uints
        ]

    fh, fw = uints[0].shape[:2]
    gap = max(8, 4 * scale)
    action_w = max(140, int(fw * 1.25))
    top_h = 40
    bottom_h = 22
    n = len(uints)
    n_act = min(len(actions), max(0, n - 1))
    width = n * fw + n_act * action_w + (n + n_act + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    font_sm = _font(10)
    label = f'{row_label}  {title}'.strip()
    draw.text((gap, 10), label, fill=(20, 20, 20), font=font)

    x = gap
    y = top_h
    for t, frame in enumerate(uints):
        canvas.paste(Image.fromarray(frame), (x, y))
        draw.text((x, y + fh + 4), f't={t}', fill=(60, 60, 60), font=font_sm)
        x += fw + gap
        if t < n_act:
            box = (x, y, x + action_w - gap, y + fh)
            draw.rectangle(box, fill=(235, 240, 248), outline=(160, 175, 200))
            wrapped = textwrap.wrap(short_action(actions[t], 48), width=max(14, action_w // 7))
            ty = y + 12
            for line in wrapped[:5]:
                draw.text((x + 6, ty), line, fill=(25, 40, 70), font=font_sm)
                ty += 14
            draw.text((x + 6, y + fh - 18), f'a{t}→a{t+1}', fill=(90, 90, 120), font=font_sm)
            x += action_w
    return np.asarray(canvas)


def render_diff_row(
    gt_frames: Sequence[np.ndarray],
    pred_frames: Sequence[np.ndarray],
    title: str,
    scale: int = 2,
    amplify: float = 4.0,
) -> np.ndarray:
    diffs = [
        abs_diff_uint8(p, g, amplify=amplify)
        for p, g in zip(pred_frames, gt_frames)
    ]
    from PIL import Image, ImageDraw

    if scale != 1:
        diffs = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
                )
            )
            for f in diffs
        ]
    fh, fw = diffs[0].shape[:2]
    gap = max(8, 4 * scale)
    top_h = 36
    bottom_h = 20
    width = len(diffs) * fw + (len(diffs) + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 8), title, fill=(20, 20, 20), font=_font(12))
    x = gap
    y = top_h
    for t, frame in enumerate(diffs):
        canvas.paste(Image.fromarray(frame), (x, y))
        draw.text((x, y + fh + 2), f't={t}', fill=(60, 60, 60), font=_font(10))
        x += fw + gap
    return np.asarray(canvas)


def render_text_card(title: str, lines: Sequence[str], width: Optional[int] = None) -> np.ndarray:
    from PIL import Image, ImageDraw

    font = _font(12)
    font_sm = _font(11)
    wrapped: List[str] = [title, '']
    for line in lines:
        wrapped.extend(textwrap.wrap(str(line), width=110) or [''])
        wrapped.append('')
    line_h = 16
    w = width or 1000
    h = 24 + line_h * len(wrapped) + 16
    canvas = Image.new('RGB', (w, h), color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    y = 12
    for i, line in enumerate(wrapped):
        draw.text(
            (12, y),
            line,
            fill=(20, 20, 20) if i == 0 else (40, 40, 50),
            font=font if i == 0 else font_sm,
        )
        y += line_h
    return np.asarray(canvas)


def stack_vertical(panels: Sequence[np.ndarray], pad: int = 12) -> np.ndarray:
    from PIL import Image

    w = max(p.shape[1] for p in panels)
    h = sum(p.shape[0] for p in panels) + pad * (len(panels) + 1)
    canvas = Image.new('RGB', (w, h), color=(236, 236, 238))
    y = pad
    for p in panels:
        canvas.paste(Image.fromarray(p), ((w - p.shape[1]) // 2, y))
        y += p.shape[0] + pad
    return np.asarray(canvas)


def write_html(out_dir: str, cases: Sequence[Dict[str, Any]], n_value: int, mode_tag: str) -> None:
    rows = []
    for c in cases:
        badge = 'PASS' if c['success'] else 'FAIL'
        color = '#1a7f37' if c['success'] else '#cf222e'
        acts = '<br/>'.join(f'{i+1}. {a}' for i, a in enumerate(c['actions']))
        rows.append(
            f'<div class="card">'
            f'<h3>sample {c["sample_idx"]} '
            f'<span style="color:{color}">{badge}</span></h3>'
            f'<p><b>uid</b>: {c.get("uid", "")}</p>'
            f'<p><b>actions</b>:<br/>{acts}</p>'
            f'<img src="{os.path.basename(c["path"])}" style="max-width:100%"/>'
            f'</div>'
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>GridWorld causal inference viz (N={n_value}, {mode_tag})</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#f6f8fa; margin:24px; }}
.card {{ background:white; padding:16px; margin-bottom:20px; border-radius:8px;
         box-shadow:0 1px 3px rgba(0,0,0,.08); }}
img {{ border:1px solid #ddd; }}
</style></head><body>
<h1>GridWorld {mode_tag.upper()} rollouts (N={n_value})</h1>
<p>GT frames vs AE-decoded predicted frames after open-loop GT actions.</p>
{''.join(rows)}
</body></html>
"""
    with open(os.path.join(out_dir, 'index.html'), 'w') as f:
        f.write(html)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description='Visualize predicted states (images) and action sequences '
                    'from gridworld causal_inference_experiments.py rollouts.'
    )
    p.add_argument('--N', type=int, default=2, help='Horizon N (step_N*.pth).')
    p.add_argument('--num_samples', type=int, default=8)
    p.add_argument('--indices', type=str, default=None,
                   help='Comma-separated sample indices, e.g. 0,3,7.')
    p.add_argument('--scale', type=int, default=2)
    p.add_argument('--diff_amplify', type=float, default=4.0)
    p.add_argument('--epsilon', type=float, default=0.07,
                   help='Tolerance for n-step success (same as eval script).')
    p.add_argument(
        '--ignore_obstacles',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Ignore obstacle position in n-step success (default: True, same as RAP).',
    )
    p.add_argument('--out_dir', type=str, default=None,
                   help='Output directory (default: viz_causal_inference_N{N}).')
    p.add_argument('--world_model', type=str, choices=['cwm', 'ncwm'], default='cwm',
                   help="CWM (default) or NCWM ablation — same as experiments.py.")
    p.add_argument('--crl_model_path', type=str,
                   default=os.path.join(REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt'))
    p.add_argument('--ncwm_model_path', type=str, default=None)
    p.add_argument('--dense_mapper_path', type=str, default=None)
    p.add_argument('--ncwm_model_type', type=str, default='auto',
                   choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'],
                   help='NCWM second stage: identity | flow | vae | auto.')
    p.add_argument('--autoencoder_path', type=str,
                   default=os.path.join(REPO_ROOT, 'pretrained_models', 'AE_gridworld', 'AE_40l_64hid.ckpt'))
    p.add_argument('--causal_mapper_path', type=str,
                   default=os.path.join(REPO_ROOT, 'causal_mappers_outputs_gridworld',
                                        'causal_encoders_gridworld.pt'))
    p.add_argument('--config_path', type=str,
                   default=os.path.join(SCRIPT_DIR, 'val_metadata.json'))
    p.add_argument('--tokenizer_path', type=str,
                   default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--nl_model_path', type=str, default=None)
    p.add_argument('--data_dir', type=str, default=None)
    p.add_argument('--data_path', type=str, default=None,
                   help='Explicit path to step_N*.pth (overrides --data_dir / N search).')
    p.add_argument('--device', type=str, default='cuda')
    return p.parse_args()


def main():
    args = parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA not available; falling back to CPU.')
        args.device = 'cpu'

    mode_tag = args.world_model
    out_dir = args.out_dir or os.path.join(
        SCRIPT_DIR, f'viz_causal_inference_N{args.N}_{mode_tag}'
    )
    os.makedirs(out_dir, exist_ok=True)

    if args.data_path:
        data_path = args.data_path
        if not os.path.isfile(data_path):
            raise FileNotFoundError(data_path)
    else:
        data_path = resolve_step_data_path(args.N, args.data_dir)
        if data_path is None:
            raise SystemExit(f'No step_{args.N}*.pth found. Pass --data_path or --data_dir.')

    print(f'Loading data: {data_path}')
    dataset, keys = load_gridworld_with_causals(data_path, args.config_path)
    print(f'{len(dataset)} trajectories, {len(keys)} causal keys')

    if args.indices:
        indices = [int(x) for x in args.indices.split(',') if x.strip()]
    else:
        indices = list(range(min(args.num_samples, len(dataset))))

    print(f'Loading world model ({mode_tag})…')
    if mode_tag == 'ncwm':
        if not args.ncwm_model_path or not args.dense_mapper_path:
            raise ValueError('--world_model ncwm requires --ncwm_model_path and --dense_mapper_path')
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_ncwm_models(
            args.ncwm_model_path,
            args.autoencoder_path,
            args.dense_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
            ncwm_model_type=args.ncwm_model_type,
        )
        world_model = NonCausalWorldModel(
            crl_model, causal_mapper, nl_model, tokenizer,
            args.device, max_steps=args.N + 2, config_file=args.config_path,
        )
        pred_label = 'PRED (AE←NCWM)'
    else:
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
            args.crl_model_path,
            args.autoencoder_path,
            args.causal_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
        )
        world_model = CausalWorldModel(
            crl_model, causal_mapper, nl_model, tokenizer,
            args.device, max_steps=args.N + 2, config_file=args.config_path,
        )
        pred_label = 'PRED (AE←NF←prior)'

    cases = []
    for idx in indices:
        if idx < 0 or idx >= len(dataset):
            print(f'[warn] skip index {idx} (out of range)')
            continue
        sample = dataset[idx]
        print(f'Rolling out sample {idx} (uid={sample.get("uid")})…')
        result = rollout_sample(
            world_model,
            sample,
            epsilon=args.epsilon,
            ignore_obstacles=args.ignore_obstacles,
        )

        badge = 'PASS' if result['n_step_success'] else 'FAIL'
        title = f'sample {idx}  uid={sample.get("uid")}  {badge}'

        gt_strip = render_frame_row(
            result['gt_images'],
            result['actions'],
            title=title,
            scale=args.scale,
            row_label='GT',
        )
        pred_strip = render_frame_row(
            result['pred_images'],
            result['actions'],
            title=title,
            scale=args.scale,
            row_label=pred_label,
        )
        diff_strip = render_diff_row(
            result['gt_images'],
            result['pred_images'],
            title=f'|PRED − GT| ×{args.diff_amplify:g}',
            scale=args.scale,
            amplify=args.diff_amplify,
        )

        action_lines = [
            f'ACTIONS ({len(result["actions"])}):',
            *[f'  {i+1}. {a}' for i, a in enumerate(result['actions'])],
            '',
            'STATE DESCRIPTIONS (GT vs PRED):',
        ]
        for t, (g, p) in enumerate(zip(result['gt_descriptions'], result['pred_descriptions'])):
            action_lines.append(f'  t={t} GT:   {g}')
            action_lines.append(f'  t={t} PRED: {p}')
            action_lines.append('')

        card = render_text_card(
            f'{title}  |  n_step_success={result["n_step_success"]}',
            action_lines,
            width=max(gt_strip.shape[1], 1000),
        )

        page = stack_vertical([gt_strip, pred_strip, diff_strip, card])
        out_path = os.path.join(out_dir, f'sample_{idx:04d}.png')
        save_image(page, out_path)
        uid_str = str(sample.get('uid')) if sample.get('uid') is not None else None
        cases.append({
            'sample_idx': idx,
            'uid': uid_str,
            'success': bool(result['n_step_success']),
            'actions': [str(a) for a in result['actions']],
            'path': out_path,
        })
        print(f'  saved {out_path}  success={result["n_step_success"]}')

        frame_dir = os.path.join(out_dir, f'sample_{idx:04d}_frames')
        os.makedirs(frame_dir, exist_ok=True)
        for t, (g, p) in enumerate(zip(result['gt_images'], result['pred_images'])):
            save_image(to_uint8_hwc(g), os.path.join(frame_dir, f'gt_t{t}.png'))
            save_image(to_uint8_hwc(p), os.path.join(frame_dir, f'pred_t{t}.png'))
        with open(os.path.join(frame_dir, 'actions.json'), 'w') as f:
            json.dump(
                {
                    'sample_idx': idx,
                    'uid': uid_str,
                    'n_step_success': bool(result['n_step_success']),
                    'actions': [str(a) for a in result['actions']],
                    'gt_descriptions': [str(d) for d in result['gt_descriptions']],
                    'pred_descriptions': [str(d) for d in result['pred_descriptions']],
                },
                f,
                indent=2,
            )

    write_html(out_dir, cases, args.N, mode_tag)
    n_ok = sum(1 for c in cases if c['success'])
    print(f'\nDone: {n_ok}/{len(cases)} n-step PASS. Open {out_dir}/index.html')


if __name__ == '__main__':
    main()
