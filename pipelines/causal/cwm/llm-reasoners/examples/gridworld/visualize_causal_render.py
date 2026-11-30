"""
Render GridWorld frames from predicted causal variables.

``visualize_rule_consistency.py`` paints predicted frames by decoding latents
with the autoencoder. This script does not. Each predicted causal vector is
placed on the toy grid and drawn with the simulator sprites, so the picture
is exactly the state the rule-consistency checks read.

Vehicle lane ``x`` and facing direction are not in ``flattened_causals``. They
are filled from the same fixed layout used by ``perturbations.state_to_image``
and by the rule metric.

Ground-truth causal vectors from the dataset are rendered the same way, so
Pred and GT columns are comparable.

Examples
--------
python examples/gridworld/visualize_causal_render.py \\
  --N 2 --num_samples 4 --out_dir viz_causal_render

python examples/gridworld/visualize_causal_render.py \\
  --N 2 --world_model ncwm \\
  --ncwm_model_path /path/to/ncwm.ckpt \\
  --dense_mapper_path /path/to/dense_mapper.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

_DATA_GEN = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..', 'data_generation'))
if _DATA_GEN not in sys.path:
    sys.path.insert(0, _DATA_GEN)

from causal_inference_experiments import (  # noqa: E402
    REPO_ROOT,
    causals_from_state_latents,
    load_gridworld_with_causals,
    resolve_step_data_path,
)
import utils  # noqa: E402
from causal_mappers import MLP  # noqa: F401,E402
from world_model import CausalWorldModel, GWState, NonCausalWorldModel  # noqa: E402

from metrics.layout import layout_from_config  # noqa: E402
from metrics.rule_consistency import (  # noqa: E402
    RULE_DEFINITIONS,
    RULE_NAMES,
    evaluate_sequence,
)

from perturbations import (  # noqa: E402
    FIXED_CAR_ORIENTATIONS,
    FIXED_CAR_POSITIONS,
)
from visualize_causal_inference import (  # noqa: E402
    encode_init_latents,
    render_text_card,
    save_image,
    stack_vertical,
    to_uint8_hwc,
)
from visualize_rule_consistency import (  # noqa: E402
    audit_lines,
    render_transition_strip,
    transition_audit,
)

from gridworld import GridEntity, Gridworld, TrafficLight  # noqa: E402
import reasoners.benchmark.gw_utils as gw_utils  # noqa: E402


def causal_vector_to_dict(causals: np.ndarray, keys: Sequence[str]) -> Dict[str, float]:
    """Map one causal row onto ``flattened_causals`` names."""
    vec = np.asarray(causals, dtype=np.float64).reshape(-1)
    if vec.shape[0] != len(keys):
        raise ValueError(
            f'Causal vector length {vec.shape[0]} does not match {len(keys)} keys.'
        )
    return {key: float(vec[i]) for i, key in enumerate(keys)}


class CausalSpriteRenderer:
    """Draw one causal vector with the toy GridWorld sprites."""

    def __init__(self, config: dict, sprite_path: str):
        self.keys = list(config['flattened_causals'])
        self.grid_x = int(config['grid_x'])
        self.grid_y = int(config['grid_y'])
        self.sprite_size = int(config.get('sprite_size', 32))
        if not sprite_path.endswith(('/', '\\')):
            sprite_path += os.sep
        self.sprite_path = sprite_path
        self._gridworld = self._build_gridworld(config)

    def _build_gridworld(self, config: dict) -> Gridworld:
        car_colors, light_colors, boulder_colors = gw_utils.extract_colors(config['causal_keys'])
        colors_dict = {'cars': car_colors, 'lights': light_colors, 'boulders': boulder_colors}
        fixed_light_positions = [
            (0, 0, 'down'),
            (3, self.grid_y - 1, 'up'),
            (self.grid_x - 3, 0, 'down'),
        ]
        GridEntity.preload_sprites(
            colors_dict,
            ['up', 'down', 'left', 'right'],
            sprite_path=self.sprite_path,
            sprite_size=self.sprite_size,
        )
        gw = Gridworld(self.grid_x, self.grid_y, sprite_size=self.sprite_size)
        for (lx, ly, lo), lc in zip(fixed_light_positions, light_colors):
            gw.add_entity(TrafficLight(lx, ly, 'red', lc, lo, frequency=(100, 1)))
        return gw

    def render_vector(self, causals: np.ndarray, keys: Optional[Sequence[str]] = None) -> np.ndarray:
        """
        Return one frame as CHW float in [-1, 1].

        ``keys`` defaults to the config order. Pass the dataset key list when
        it is the order of ``causals``.
        """
        keys = list(keys) if keys is not None else self.keys
        causal_dict = causal_vector_to_dict(causals, keys)
        self._gridworld.initialize_from_causal_dict(
            causal_dict,
            fixed_car_positions=dict(FIXED_CAR_POSITIONS),
            fixed_car_orientations=dict(FIXED_CAR_ORIENTATIONS),
        )
        pil = self._gridworld.render().convert('RGB')
        arr = np.asarray(pil, dtype=np.float32)  # H, W, 3 in 0..255
        chw = np.transpose(arr, (2, 0, 1)) / 255.0
        return chw * 2.0 - 1.0

    def render_sequence(self, causals: np.ndarray, keys: Sequence[str]) -> List[np.ndarray]:
        seq = np.asarray(causals, dtype=np.float64)
        return [self.render_vector(seq[t], keys) for t in range(seq.shape[0])]


@torch.no_grad()
def rollout_predicted_causals(world_model: CausalWorldModel, sample: dict) -> Dict[str, Any]:
    """Open-loop GT-action rollout. Returns causal vectors only, no decoded images."""
    images = sample['images']
    actions = sample.get('actions') or [
        a for a in sample['plan'].split('\n') if a and a != '[PLAN END]'
    ]
    states = sample['states']

    if isinstance(images, torch.Tensor):
        img0 = images[0]
    else:
        img0 = torch.as_tensor(images[0], dtype=torch.float32)

    world_model.example = sample
    z0 = encode_init_latents(world_model, img0)
    pred = [causals_from_state_latents(world_model, z0)]

    state = GWState(step_idx=0, image=img0, description=states[0], latents=None)
    for action in actions:
        state, _ = world_model.step(state, action)
        pred.append(causals_from_state_latents(world_model, state.latents))

    return {
        'pred_causals': np.stack(pred, axis=0),
        'gt_causals': np.asarray(sample['gt_causals'], dtype=np.float64),
        'actions': list(actions),
    }


def render_timeline(
    frames: Sequence[np.ndarray],
    labels: Sequence[str],
    title: str,
    scale: int = 2,
) -> np.ndarray:
    """One labeled row of simulator frames."""
    from PIL import Image, ImageDraw

    from visualize_causal_inference import to_uint8_hwc
    from visualize_rule_consistency import _font

    pics = [to_uint8_hwc(f) for f in frames]
    if scale != 1:
        pics = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
                )
            )
            for f in pics
        ]
    fh, fw = pics[0].shape[:2]
    gap = 8
    top_h = 32
    bottom_h = 20
    width = len(pics) * fw + (len(pics) + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 8), title, fill=(20, 20, 20), font=_font(13))
    x = gap
    y = top_h
    for pic, lab in zip(pics, labels):
        canvas.paste(Image.fromarray(pic), (x, y))
        draw.text((x, y + fh + 2), lab, fill=(50, 50, 60), font=_font(11))
        x += fw + gap
    return np.asarray(canvas)


def write_html(out_dir: str, cases: Sequence[Dict[str, Any]], n_value: int, mode_tag: str) -> None:
    cards = []
    for c in cases:
        color = '#cf222e' if c['violations_total'] else '#1a7f37'
        cards.append(
            f'<div class="card">'
            f'<h3>sample {c["sample_idx"]} '
            f'<span style="color:{color}">{c["violations_total"]} violations</span></h3>'
            f'<p><b>uid</b>: {c.get("uid", "")}</p>'
            f'<img src="{os.path.basename(c["path"])}" style="max-width:100%"/>'
            f'</div>'
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>Causal-variable renders (N={n_value}, {mode_tag})</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#f6f8fa; margin:24px; }}
.card {{ background:white; padding:16px; margin-bottom:20px; border-radius:8px;
         box-shadow:0 1px 3px rgba(0,0,0,.08); }}
img {{ border:1px solid #ddd; }}
</style></head><body>
<h1>Causal-variable renders — {mode_tag.upper()} (N={n_value})</h1>
<p>Predicted frames are simulator sprites placed from the predicted causal
variables (fixed car lanes and facings). Ground-truth frames are the dataset
causal vectors rendered the same way. These are not autoencoder decodes.</p>
{''.join(cards)}
</body></html>
"""
    with open(os.path.join(out_dir, 'index.html'), 'w') as f:
        f.write(html)


def parse_args():
    p = argparse.ArgumentParser(
        description='Render GridWorld frames from predicted causal variables.'
    )
    p.add_argument('--N', type=int, default=2)
    p.add_argument('--num_samples', type=int, default=4)
    p.add_argument('--indices', type=str, default=None,
                   help='Comma-separated sample indices.')
    p.add_argument('--violations_only', action='store_true',
                   help='Only render transitions that have ≥1 violation.')
    p.add_argument('--scale', type=int, default=2)
    p.add_argument('--out_dir', type=str, default=None)
    p.add_argument('--sprite_path', type=str,
                   default=os.path.join(REPO_ROOT, 'data_generation', 'sprites'))
    p.add_argument('--world_model', type=str, choices=['cwm', 'ncwm'], default='cwm')
    _default_biscuit = os.path.join(REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt')
    p.add_argument('--crl_model_path', type=str, default=_default_biscuit)
    p.add_argument('--biscuit_ckpt', type=str, default=None)
    p.add_argument('--ncwm_model_path', type=str, default=None)
    p.add_argument('--dense_mapper_path', type=str, default=None)
    p.add_argument('--ncwm_model_type', type=str, default='auto',
                   choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'])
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
    p.add_argument('--data_path', type=str, default=None)
    p.add_argument('--device', type=str, default='cuda')
    return p.parse_args()


def main():
    args = parse_args()
    if args.biscuit_ckpt:
        args.crl_model_path = args.biscuit_ckpt
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA not available; falling back to CPU.')
        args.device = 'cpu'

    mode_tag = args.world_model
    out_dir = args.out_dir or os.path.join(
        SCRIPT_DIR, f'viz_causal_render_N{args.N}_{mode_tag}'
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

    with open(args.config_path) as f:
        config = json.load(f)
    layout = layout_from_config(config)
    renderer = CausalSpriteRenderer(config, args.sprite_path)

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

    cases = []
    all_audits = []
    for idx in indices:
        if idx < 0 or idx >= len(dataset):
            print(f'[warn] skip index {idx}')
            continue
        sample = dataset[idx]
        print(f'Rolling out sample {idx} (uid={sample.get("uid")})…')
        roll = rollout_predicted_causals(world_model, sample)
        if roll['pred_causals'].shape[0] != roll['gt_causals'].shape[0]:
            raise ValueError(
                f'Pred/GT length mismatch: pred T={roll["pred_causals"].shape[0]} '
                f'gt T={roll["gt_causals"].shape[0]}'
            )
        pred_imgs = renderer.render_sequence(roll['pred_causals'], keys)
        gt_imgs = renderer.render_sequence(roll['gt_causals'], keys)
        seq = evaluate_sequence(roll['pred_causals'], keys, layout=layout)

        T = len(pred_imgs)
        labels = [f't={t}' for t in range(T)]
        panels: List[np.ndarray] = [
            render_timeline(
                pred_imgs, labels,
                title=f'sample {idx}  predicted causal variables',
                scale=args.scale,
            ),
            render_timeline(
                gt_imgs, labels,
                title=f'sample {idx}  ground-truth causal variables',
                scale=args.scale,
            ),
        ]

        frame_dir = os.path.join(out_dir, f'sample_{idx:04d}_frames')
        os.makedirs(frame_dir, exist_ok=True)
        for t, (pred_img, gt_img) in enumerate(zip(pred_imgs, gt_imgs)):
            save_image(to_uint8_hwc(pred_img), os.path.join(frame_dir, f'pred_{t:02d}.png'))
            save_image(to_uint8_hwc(gt_img), os.path.join(frame_dir, f'gt_{t:02d}.png'))

        sample_audits = []
        for step_rec in seq['per_step']:
            step = int(step_rec['step'])
            if args.violations_only and step_rec['total'] == 0:
                continue
            audit = transition_audit(roll['pred_causals'], keys, layout, step)
            action = roll['actions'][step - 1] if step - 1 < len(roll['actions']) else None
            t = audit['frame_t']
            title = (
                f'sample {idx}  step {step}  '
                f'violations={audit["total"]}  uid={sample.get("uid")}'
            )
            strip = render_transition_strip(
                pred_imgs[t],
                pred_imgs[t + 1],
                gt_imgs[t],
                gt_imgs[t + 1],
                title=title,
                scale=args.scale,
            )
            card = render_text_card(
                f'Rule audit (predicted causals) — step {step}',
                audit_lines(audit, action=action),
                width=max(strip.shape[1], 900),
            )
            panels.append(strip)
            panels.append(card)
            sample_audits.append(audit)

        summary_card = render_text_card(
            f'Sample {idx} totals',
            [
                'Frames are simulator renders of causal variables, not AE decodes.',
                f"violations_total={seq['violations_total']}",
                *[f'{r}: {seq["totals"][r]}' for r in RULE_NAMES],
            ],
            width=max(panels[0].shape[1], 900),
        )
        defs_card = render_text_card(
            'Rule definitions',
            [f'{k}: {v}' for k, v in RULE_DEFINITIONS.items()],
            width=max(panels[0].shape[1], 900),
        )
        page = stack_vertical([summary_card, defs_card, *panels])
        out_path = os.path.join(out_dir, f'sample_{idx:04d}_causal_render.png')
        save_image(page, out_path)
        print(f'  → {out_path}  ({seq["violations_total"]} violations)')

        cases.append({
            'sample_idx': idx,
            'uid': sample.get('uid'),
            'violations_total': seq['violations_total'],
            'path': out_path,
        })
        all_audits.append({
            'sample_idx': idx,
            'uid': sample.get('uid'),
            'violations_total': seq['violations_total'],
            'totals': seq['totals'],
            'transitions': sample_audits,
            'image': os.path.basename(out_path),
            'frames': os.path.basename(frame_dir),
        })

    write_html(out_dir, cases, args.N, mode_tag)
    audit_json = os.path.join(out_dir, 'causal_render_audits.json')
    with open(audit_json, 'w') as f:
        json.dump(
            {
                'N': args.N,
                'world_model': mode_tag,
                'render': 'simulator sprites from causal variables',
                'fixed_car_positions': FIXED_CAR_POSITIONS,
                'fixed_car_orientations': FIXED_CAR_ORIENTATIONS,
                'rule_definitions': RULE_DEFINITIONS,
                'violations_only': bool(args.violations_only),
                'samples': all_audits,
            },
            f,
            indent=2,
            default=str,
        )
    print(f'Wrote {len(cases)} figures → {out_dir}')
    print(f'Audit JSON → {audit_json}')
    print(f'Open {os.path.join(out_dir, "index.html")}')


if __name__ == '__main__':
    main()
