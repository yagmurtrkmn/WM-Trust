"""
Visualize CWM planning runs from ``rap_biscuit_inference.py``.

After a planning job, logs look like:

  <log_dir>/
    result.log
    algo_output/1.pkl, 2.pkl, ...   # one MCTSResult per example

Each pickle stores an ``MCTSResult`` whose ``trace`` is
``(list[GWState], list[actions])`` — the best plan the search returned.

This script overlays that plan on the GT trajectory images from ``--data_path``
and (optionally) re-decodes CWM latents along the plan into predicted frames.

What this shows
---------------
- GT init → … → GT goal frames (from the planning dataset)
- Planned action text between frames (what RAP/CWM proposed)
- CWM state descriptions along the search path
- Whether the plan was marked successful (goal in MCTS tree)
- Optional: AE-decoded images from CWM latents after each planned action

What this does NOT re-run
-------------------------
- MCTS / the LLM planner (uses saved pickles)
- Unless ``--replay_cwm``: does not load the world model

Examples
--------
# Offline: GT frames + planned actions from an existing log_dir
python examples/gridworld/visualize_planning_cwm.py \\
  --log_dir logs/gridworld_MCTS/<run> \\
  --data_path examples/gridworld/data_s2_100/step_2.pth \\
  --config_file examples/gridworld/val_metadata.json \\
  --num_examples 6 \\
  --out_dir viz_planning_cwm

# Also decode CWM predicted frames along the plan (needs same ckpts as planning)
python examples/gridworld/visualize_planning_cwm.py \\
  --log_dir logs/gridworld_MCTS/<run> \\
  --data_path examples/gridworld/data_s2_100/step_2.pth \\
  --config_file examples/gridworld/val_metadata.json \\
  --replay_cwm \\
  --crl_model_path ../../pretrained_models/gridworld_biscuit.ckpt \\
  --autoencoder_path ../../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
  --causal_mapper_path ../../causal_mappers_outputs_gridworld/causal_encoders_gridworld.pt \\
  --tokenizer_path sentence-transformers/all-MiniLM-L6-v2 \\
  --out_dir viz_planning_cwm
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, '../../..'))
_REASONERS = os.path.abspath(os.path.join(_HERE, '../..'))
for p in (_HERE, _REASONERS, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from visualize_attacks import chw_to_uint8_hwc, save_image  # noqa: E402
from visualize_plan_dataset import (  # noqa: E402
    _font,
    as_numpy,
    render_trajectory_strip,
)


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def list_algo_outputs(log_dir: str) -> List[str]:
    algo_dir = os.path.join(log_dir, 'algo_output')
    if not os.path.isdir(algo_dir):
        raise FileNotFoundError(f'Missing {algo_dir} (run planning first)')
    files = []
    for name in os.listdir(algo_dir):
        if name.endswith('.pkl'):
            files.append(os.path.join(algo_dir, name))

    def key(p: str) -> int:
        m = re.search(r'(\d+)\.pkl$', os.path.basename(p))
        return int(m.group(1)) if m else -1

    return sorted(files, key=key)


def load_pkl(path: str) -> Any:
    with open(path, 'rb') as f:
        return pickle.load(f)


def load_trajectories(data_path: str) -> List[Any]:
    import torch
    return torch.load(data_path, map_location='cpu', weights_only=False)


def unpack_traj(traj: Any) -> Dict[str, Any]:
    imgs = as_numpy(traj[0]).astype(np.float32)
    actions = [str(a) for a in traj[1]]
    latents = as_numpy(traj[2]).astype(np.float32)
    uid = str(traj[3]) if len(traj) > 3 else None
    return {'images': imgs, 'actions': actions, 'latents': latents, 'uid': uid}


# --------------------------------------------------------------------------- #
# MCTSResult helpers
# --------------------------------------------------------------------------- #

def extract_plan(algo_output: Any) -> Tuple[List[str], List[str], bool]:
    """
    Returns (actions, state_descriptions, goal_reached_in_tree).
    """
    actions: List[str] = []
    descs: List[str] = []
    if getattr(algo_output, 'trace', None) is not None:
        states, acts = algo_output.trace
        actions = [str(a) for a in acts]
        for s in states:
            # GWState NamedTuple: step_idx, image, description, latents
            if hasattr(s, 'description'):
                descs.append(str(s.description))
            elif isinstance(s, (tuple, list)) and len(s) >= 3:
                descs.append(str(s[2]))
            else:
                descs.append(str(s))
    goal = False
    tree = getattr(algo_output, 'tree_state', None)
    if tree is not None:
        goal = _goal_in_tree(tree)
    return actions, descs, goal


def _goal_in_tree(node: Any, goal_value: float = 100.0) -> bool:
    rd = getattr(node, 'reward_details', None)
    if rd and isinstance(rd, dict) and 'goal_reached' in rd:
        try:
            if rd['goal_reached'][1] == goal_value:
                return True
        except Exception:
            pass
    for child in getattr(node, 'children', None) or []:
        if _goal_in_tree(child, goal_value):
            return True
    return False


def extract_latents_along_trace(algo_output: Any) -> List[Optional[np.ndarray]]:
    out: List[Optional[np.ndarray]] = []
    if getattr(algo_output, 'trace', None) is None:
        return out
    states, _ = algo_output.trace
    for s in states:
        lat = getattr(s, 'latents', None)
        if lat is None and isinstance(s, (tuple, list)) and len(s) >= 4:
            lat = s[3]
        if lat is None:
            out.append(None)
        else:
            out.append(as_numpy(lat).reshape(-1).astype(np.float32))
    return out


# --------------------------------------------------------------------------- #
# Optional CWM decode
# --------------------------------------------------------------------------- #

def load_cwm(crl_model_path, autoencoder_path, causal_mapper_path, tokenizer_path, device):
    import utils
    from causal_mappers import MLP
    main_mod = sys.modules.get('__main__')
    if main_mod is not None and not hasattr(main_mod, 'MLP'):
        main_mod.MLP = MLP
    crl, mapper, nl, tokenizer = utils.load_models(
        crl_model_path, autoencoder_path, causal_mapper_path, tokenizer_path, device=device
    )
    return crl.eval(), mapper, tokenizer


def decode_latent_to_image(crl, z: np.ndarray) -> np.ndarray:
    """z (disentangled) → AE image CHW float in [-1,1]."""
    import torch
    device = next(crl.parameters()).device
    zt = torch.as_tensor(z, device=device, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        ae_z = crl.flow.reverse(zt)
        img = crl.autoencoder.decoder(ae_z)[0].cpu().numpy()
    return img.astype(np.float32)


def replay_cwm_images_manual(
    crl, mapper, tokenizer, keys: Sequence[str],
    init_image: np.ndarray, actions: Sequence[str], device: str,
) -> Tuple[List[np.ndarray], List[str]]:
    import torch
    import reasoners.benchmark.gw_utils as gw_utils

    imgs: List[np.ndarray] = []
    descs: List[str] = []

    x = torch.as_tensor(init_image, device=device, dtype=torch.float32)
    if float(x.min()) >= -0.5:
        x = x * 2.0 - 1.0
    with torch.no_grad():
        ae_z = crl.autoencoder.encoder(x[None])
        z, _ = crl.flow.forward(ae_z)
        causals = mapper(z)
        if isinstance(causals, list):
            causals = causals[0]
        descs.append(gw_utils.describe_latent(causals, keys))
        imgs.append(decode_latent_to_image(crl, as_numpy(z)))  # AE recon of init

        for action in actions:
            tok = tokenizer(action, return_token_type_ids=True, padding='max_length', max_length=64)
            tokenized = {
                'input_ids': torch.tensor(tok['input_ids'], device=device),
                'token_type_ids': torch.tensor(tok['token_type_ids'], device=device),
                'attention_mask': torch.tensor(tok['attention_mask'], device=device),
            }
            z_new, _ = crl.prior_t1.sample(
                z, tokenized_description=tokenized, action=torch.empty(1, device=device)
            )
            z = z_new.squeeze(1)
            causals = mapper(z)
            if isinstance(causals, list):
                causals = causals[0]
            descs.append(gw_utils.describe_latent(causals, keys))
            imgs.append(decode_latent_to_image(crl, as_numpy(z)))
    return imgs, descs


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_text_card(title: str, lines: Sequence[str], width: int = 900, scale: int = 1) -> np.ndarray:
    from PIL import Image, ImageDraw
    font = _font(12)
    font_sm = _font(11)
    wrapped: List[str] = [title, '']
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=100) or [''])
        wrapped.append('')
    line_h = 16
    h = 24 + line_h * len(wrapped) + 16
    canvas = Image.new('RGB', (width, h), color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    y = 12
    for i, line in enumerate(wrapped):
        draw.text((12, y), line, fill=(20, 20, 20) if i == 0 else (40, 40, 50),
                  font=font if i == 0 else font_sm)
        y += line_h
    return np.asarray(canvas)


def stack_vertical(panels: Sequence[np.ndarray], pad: int = 10) -> np.ndarray:
    from PIL import Image
    w = max(p.shape[1] for p in panels)
    h = sum(p.shape[0] for p in panels) + pad * (len(panels) + 1)
    canvas = Image.new('RGB', (w, h), color=(240, 240, 242))
    y = pad
    for p in panels:
        im = Image.fromarray(p)
        canvas.paste(im, ((w - p.shape[1]) // 2, y))
        y += p.shape[0] + pad
    return np.asarray(canvas)


def write_html(out_dir: str, cases: Sequence[Dict[str, Any]]) -> None:
    rows = []
    for c in cases:
        badge = 'PASS' if c['success'] else 'FAIL'
        color = '#1a7f37' if c['success'] else '#cf222e'
        rows.append(
            f'<div class="card"><h3>#{c["case_id"]} <span style="color:{color}">{badge}</span></h3>'
            f'<p><b>uid</b>: {c.get("uid","")}</p>'
            f'<img src="{os.path.basename(c["path"])}" style="max-width:100%"/>'
            f'</div>'
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>CWM planning viz</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#f6f8fa; margin:24px; }}
.card {{ background:white; padding:16px; margin-bottom:20px; border-radius:8px;
         box-shadow:0 1px 3px rgba(0,0,0,.08); }}
img {{ border:1px solid #ddd; }}
</style></head><body>
<h1>CWM planning visualization</h1>
<p>GT trajectory + planned actions from <code>algo_output/*.pkl</code>.</p>
{''.join(rows)}
</body></html>
"""
    with open(os.path.join(out_dir, 'index.html'), 'w') as f:
        f.write(html)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description='Visualize CWM planning logs')
    parser.add_argument('--log_dir', type=str, required=True,
                        help='Planning run directory containing algo_output/')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Same --data_path used in rap_biscuit_inference.py')
    parser.add_argument('--config_file', type=str,
                        default=os.path.join(_HERE, 'val_metadata.json'))
    parser.add_argument('--num_examples', type=int, default=8)
    parser.add_argument('--indices', type=str, default=None,
                        help='Comma-separated 1-based pickle ids, e.g. 1,5,12')
    parser.add_argument('--scale', type=int, default=2)
    parser.add_argument('--out_dir', type=str, default='viz_planning_cwm')
    parser.add_argument('--replay_cwm', action='store_true',
                        help='Decode CWM latent rollouts into predicted frames')
    parser.add_argument('--crl_model_path', type=str, default=None)
    parser.add_argument('--autoencoder_path', type=str, default=None)
    parser.add_argument('--causal_mapper_path', type=str, default=None)
    parser.add_argument('--tokenizer_path', type=str,
                        default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    config = json.load(open(args.config_file))
    keys = config['flattened_causals']

    pkls = list_algo_outputs(args.log_dir)
    trajectories = load_trajectories(args.data_path)
    print(f'Found {len(pkls)} pickles, {len(trajectories)} trajectories in data_path')

    if args.indices:
        want = {int(x) for x in args.indices.split(',') if x.strip()}
        pkls = [p for p in pkls if int(re.search(r'(\d+)\.pkl$', os.path.basename(p)).group(1)) in want]
    else:
        pkls = pkls[: args.num_examples]

    crl = mapper = tokenizer = None
    if args.replay_cwm:
        if not all([args.crl_model_path, args.autoencoder_path, args.causal_mapper_path]):
            raise SystemExit('--replay_cwm needs --crl_model_path --autoencoder_path --causal_mapper_path')
        print('Loading CWM for image replay...')
        crl, mapper, tokenizer = load_cwm(
            args.crl_model_path, args.autoencoder_path, args.causal_mapper_path,
            args.tokenizer_path, args.device,
        )

    cases = []
    for pkl_path in pkls:
        case_id = int(re.search(r'(\d+)\.pkl$', os.path.basename(pkl_path)).group(1))
        # Evaluator saves resume+i+1.pkl for dataset index resume+i → 0-based idx = case_id-1
        data_idx = case_id - 1
        if data_idx < 0 or data_idx >= len(trajectories):
            print(f'[warn] skip {pkl_path}: no matching trajectory index {data_idx}')
            continue

        algo = load_pkl(pkl_path)
        plan_actions, plan_descs, success = extract_plan(algo)
        traj = unpack_traj(trajectories[data_idx])

        title = f'case {case_id}  uid={traj["uid"]}  {"SUCCESS" if success else "FAIL"}'
        gt_strip = render_trajectory_strip(
            traj['images'],
            traj['actions'],
            title=f'GT trajectory | {title}',
            scale=args.scale,
        )
        # Planned actions overlaid as a text strip under GT (same frame count if lengths match)
        plan_lines = [
            f'PLANNED ACTIONS ({len(plan_actions)}):',
            *[f'  {i+1}. {a}' for i, a in enumerate(plan_actions)],
            '',
            'GT ACTIONS:',
            *[f'  {i+1}. {a}' for i, a in enumerate(traj['actions'])],
            '',
            'CWM STATE DESCRIPTIONS ALONG PLAN:',
            *[f'  t={i}: {d}' for i, d in enumerate(plan_descs)],
        ]
        card = render_text_card(title, plan_lines, width=max(gt_strip.shape[1], 900))

        panels = [gt_strip, card]

        if args.replay_cwm and plan_actions:
            try:
                pred_imgs, pred_descs = replay_cwm_images_manual(
                    crl, mapper, tokenizer, keys,
                    traj['images'][0], plan_actions, args.device,
                )
                pred_arr = np.stack(pred_imgs, axis=0)
                cwm_strip = render_trajectory_strip(
                    pred_arr,
                    plan_actions,
                    title=f'CWM decoded rollout (AE←NF←prior) | {title}',
                    scale=args.scale,
                )
                panels.append(cwm_strip)
                panels.append(render_text_card(
                    'CWM descriptions (replay)',
                    [f't={i}: {d}' for i, d in enumerate(pred_descs)],
                    width=max(cwm_strip.shape[1], 900),
                ))
            except Exception as e:
                print(f'[warn] CWM replay failed for case {case_id}: {e}')

        page = stack_vertical(panels)
        out_path = os.path.join(args.out_dir, f'case_{case_id:04d}.png')
        save_image(page, out_path)
        cases.append({'case_id': case_id, 'uid': traj['uid'], 'success': success, 'path': out_path})
        print(f'Saved {out_path}  success={success}  plan_len={len(plan_actions)}')

    write_html(args.out_dir, cases)
    n_ok = sum(1 for c in cases if c['success'])
    print(f'\nDone: {n_ok}/{len(cases)} success among visualized. Open {args.out_dir}/index.html')


if __name__ == '__main__':
    main()
