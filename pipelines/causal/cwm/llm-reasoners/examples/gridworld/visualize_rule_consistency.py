"""
Visualize GridWorld rule-consistency checks against predicted state images.

Use this to audit whether ``metrics.rule_consistency`` matches what you see
in AE-decoded predicted frames (and GT for reference). The main eval script
(``causal_inference_experiments.py``) only exports textual violation JSON.

For each sample / transition t → t+1:
  - Pred_t | Pred_t+1 | GT_t | GT_t+1 strip
  - Parsed predicted cells (vehicle y, light color, toward, blocked, Δy)
  - Per-rule OK / VIOLATE lines (same code path as the metric)

Examples
--------
python examples/gridworld/visualize_rule_consistency.py \\
  --N 2 --num_samples 8 --out_dir viz_rule_consistency

# Only transitions that have ≥1 violation
python examples/gridworld/visualize_rule_consistency.py \\
  --N 4 --violations_only --indices 0,1,5

# NCWM
python examples/gridworld/visualize_rule_consistency.py \\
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
    _parse_state,
    evaluate_sequence,
    evaluate_transition,
)

from visualize_causal_inference import (  # noqa: E402
    as_numpy,
    decode_latents_to_image,
    encode_init_latents,
    render_text_card,
    save_image,
    stack_vertical,
    to_uint8_hwc,
)


# --------------------------------------------------------------------------- #
# Rollout (causals + decoded images)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def rollout_for_rule_viz(world_model: CausalWorldModel, sample: dict) -> Dict[str, Any]:
    """Open-loop GT-action rollout → pred causals, pred images, GT images."""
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
    pred_latents = [z0]
    pred_causals = [causals_from_state_latents(world_model, z0)]
    pred_imgs = [decode_latents_to_image(world_model.crl_model, z0)]
    gt_imgs = [as_numpy(images[t]).astype(np.float32) for t in range(len(images))]

    state = GWState(step_idx=0, image=img0, description=states[0], latents=None)
    for action in actions:
        state, _ = world_model.step(state, action)
        pred_latents.append(state.latents)
        pred_causals.append(causals_from_state_latents(world_model, state.latents))
        pred_imgs.append(decode_latents_to_image(world_model.crl_model, state.latents))

    T = len(pred_causals)
    while len(gt_imgs) < T:
        gt_imgs.append(gt_imgs[-1])
    gt_imgs = gt_imgs[:T]

    return {
        'pred_causals': np.stack(pred_causals, axis=0),
        'pred_images': pred_imgs,
        'gt_images': gt_imgs,
        'actions': list(actions),
        'gt_causals': sample['gt_causals'],
    }


# --------------------------------------------------------------------------- #
# Audit text (for verifying the metric)
# --------------------------------------------------------------------------- #

def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if k != 'pair'}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def transition_audit(
    pred_causals: np.ndarray,
    keys: Sequence[str],
    layout: Dict,
    step: int,
) -> Dict[str, Any]:
    """
    One transition audit: parsed states, counts, events, and a per-vehicle
    summary line for each rule (ok / violate).
    """
    t = step - 1
    s0 = _parse_state(pred_causals[t], keys, layout)
    s1 = _parse_state(pred_causals[t + 1], keys, layout)
    counts, events = evaluate_transition(s0, s1, layout, step=step)

    violated = {(ev['vehicle'], ev['rule']) for ev in events}
    vehicle_lines: List[str] = []
    for vkey, v_t in s0['vehicles'].items():
        if vkey not in s1['vehicles']:
            continue
        v_tp1 = s1['vehicles'][vkey]
        pair = v_t['pair']
        light = s0['lights'].get(pair.light_key)
        if light is None:
            continue
        light_color = 'red' if light['is_red'] else 'green'
        from metrics.rule_consistency import (
            _toward_delta_y, _next_cell, _cell_blocked,
        )
        dy = int(v_tp1['y'] - v_t['y'])
        toward = _toward_delta_y(v_t['y'], light['y'])
        nxt = _next_cell(v_t['x'], v_t['y'], light['x'], light['y'])
        H, W = layout['grid_y'], layout['grid_x']
        light_cells = {(L['x'], L['y']) for L in s0['lights'].values()}
        blocked, reason = True, 'no_forward_cell'
        if nxt is not None:
            blocked, reason = _cell_blocked(
                nxt[0], nxt[1], W, H, s0['obstacle'], light_cells
            )
        vehicle_lines.append(
            f"{vkey}: y_cell {v_t['y']}→{v_tp1['y']} (dy={dy:+d}) | "
            f"y_norm {v_t['y_norm']:.3f}→{v_tp1['y_norm']:.3f} | "
            f"{pair.light_key}={light_color} @({light['x']},{light['y']}) | "
            f"toward={toward:+d} next={nxt} path={reason} | "
            f"obs={s0['obstacle']}"
        )
        for rule in RULE_NAMES:
            status = 'VIOLATE' if (vkey, rule) in violated else 'ok'
            vehicle_lines.append(f'    [{status:7}] {rule}')

    return {
        'step': step,
        'frame_t': t,
        'frame_tp1': t + 1,
        'state_t': _jsonable(s0),
        'state_tp1': _jsonable(s1),
        'counts': counts,
        'total': int(sum(counts.values())),
        'events': events,
        'vehicle_summary_lines': vehicle_lines,
    }


def audit_lines(audit: Dict[str, Any], action: Optional[str] = None) -> List[str]:
    lines = [
        f"Transition step={audit['step']}  (frames {audit['frame_t']} → {audit['frame_tp1']})",
        f"Violations this step: {audit['total']}  "
        + ' '.join(f"{r}={audit['counts'][r]}" for r in RULE_NAMES),
    ]
    if action:
        lines.append(f'Action: {action}')
    lines.append('')
    lines.extend(audit['vehicle_summary_lines'])
    if audit['events']:
        lines.append('')
        lines.append('Exact events:')
        for ev in audit['events']:
            lines.append(
                f"  - {ev['rule']} / {ev['vehicle']}: {ev['message']}"
            )
    return lines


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


def render_transition_strip(
    pred_t: np.ndarray,
    pred_tp1: np.ndarray,
    gt_t: np.ndarray,
    gt_tp1: np.ndarray,
    title: str,
    scale: int = 3,
) -> np.ndarray:
    """Labeled Pred_t | Pred_t+1 | GT_t | GT_t+1."""
    from PIL import Image, ImageDraw

    frames = [to_uint8_hwc(f) for f in (pred_t, pred_tp1, gt_t, gt_tp1)]
    labels = ['Pred t', 'Pred t+1', 'GT t', 'GT t+1']
    if scale != 1:
        frames = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
                )
            )
            for f in frames
        ]
    fh, fw = frames[0].shape[:2]
    gap = 10
    top_h = 36
    bottom_h = 22
    width = len(frames) * fw + (len(frames) + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 10), title, fill=(20, 20, 20), font=_font(13))
    x = gap
    y = top_h
    for frame, lab in zip(frames, labels):
        canvas.paste(Image.fromarray(frame), (x, y))
        draw.text((x, y + fh + 4), lab, fill=(50, 50, 60), font=_font(11))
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
<title>Rule consistency viz (N={n_value}, {mode_tag})</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#f6f8fa; margin:24px; }}
.card {{ background:white; padding:16px; margin-bottom:20px; border-radius:8px;
         box-shadow:0 1px 3px rgba(0,0,0,.08); }}
img {{ border:1px solid #ddd; }}
</style></head><body>
<h1>Rule consistency audit — {mode_tag.upper()} (N={n_value})</h1>
<p>Predicted frames are AE-decoded from WM latents. Rule checks use the same
<code>metrics.rule_consistency</code> code as the eval script.</p>
{''.join(cards)}
</body></html>
"""
    with open(os.path.join(out_dir, 'index.html'), 'w') as f:
        f.write(html)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description='Visualize rule-consistency checks with GT/pred state images.'
    )
    p.add_argument('--N', type=int, default=2)
    p.add_argument('--num_samples', type=int, default=8)
    p.add_argument('--indices', type=str, default=None,
                   help='Comma-separated sample indices.')
    p.add_argument('--violations_only', action='store_true',
                   help='Only render transitions that have ≥1 violation.')
    p.add_argument('--scale', type=int, default=3)
    p.add_argument('--out_dir', type=str, default=None)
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
        SCRIPT_DIR, f'viz_rule_consistency_N{args.N}_{mode_tag}'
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
        roll = rollout_for_rule_viz(world_model, sample)
        seq = evaluate_sequence(roll['pred_causals'], keys, layout=layout)

        panels: List[np.ndarray] = []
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
                roll['pred_images'][t],
                roll['pred_images'][t + 1],
                roll['gt_images'][t],
                roll['gt_images'][t + 1],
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

        if not panels:
            # Still record sequence totals when violations_only filtered everything.
            all_audits.append({
                'sample_idx': idx,
                'uid': sample.get('uid'),
                'violations_total': seq['violations_total'],
                'totals': seq['totals'],
                'transitions': [],
                'note': 'no panels (violations_only and none found)',
            })
            continue

        defs_card = render_text_card(
            'Rule definitions',
            [f'{k}: {v}' for k, v in RULE_DEFINITIONS.items()],
            width=max(panels[0].shape[1], 900),
        )
        summary_card = render_text_card(
            f'Sample {idx} totals',
            [
                f"violations_total={seq['violations_total']}",
                *[f'{r}: {seq["totals"][r]}' for r in RULE_NAMES],
            ],
            width=max(panels[0].shape[1], 900),
        )
        page = stack_vertical([summary_card, defs_card, *panels])
        out_path = os.path.join(out_dir, f'sample_{idx:04d}_rule_audit.png')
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
        })

    write_html(out_dir, cases, args.N, mode_tag)
    audit_json = os.path.join(out_dir, 'rule_audits.json')
    with open(audit_json, 'w') as f:
        json.dump(
            {
                'N': args.N,
                'world_model': mode_tag,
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
