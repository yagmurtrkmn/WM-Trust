"""
Visualize planning datasets produced by generate_plan_datasets.py.

Expects an output directory like the HPC job:

  python llm-reasoners/examples/generate_plan_datasets.py \\
    --dataset gridworld --N 8 --M 100 \\
    --output_dir llm-reasoners/examples/gridworld/data_s8_100 \\
    ...

which writes:
  step_8_ws.pth          # M trajectories: (imgs, actions, latents, uid)
  prompt_8step.json      # example_pool + self-eval + world_update_* prompts

Examples
--------
# Render first 8 trajectories + dataset summary from a local copy of the HPC output
python examples/gridworld/visualize_plan_dataset.py \\
  --data_dir examples/gridworld/data_s8_100 \\
  --num_examples 8

# Specific indices, larger frames
python examples/gridworld/visualize_plan_dataset.py \\
  --data_dir examples/gridworld/data_s8_100 \\
  --indices 0,3,7,12 \\
  --scale 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import textwrap
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from visualize_attacks import (
    chw_to_uint8_hwc,
    load_pth_torch_free,
    save_image,
    to_unit01,
)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def resolve_paths(data_dir: str,
                  pth_path: Optional[str] = None,
                  prompt_path: Optional[str] = None
                  ) -> Tuple[Optional[str], Optional[str]]:
    """Find step_*.pth / prompt_*.json under data_dir (or explicit overrides)."""
    if pth_path and prompt_path:
        return pth_path, prompt_path

    pth_candidates: List[str] = []
    prompt_candidates: List[str] = []
    if os.path.isdir(data_dir):
        for name in sorted(os.listdir(data_dir)):
            full = os.path.join(data_dir, name)
            if name.endswith('.pth') and name.startswith('step_'):
                pth_candidates.append(full)
            if name.endswith('.json') and name.startswith('prompt_'):
                prompt_candidates.append(full)

    # Prefer *_ws.pth (what generate_plan_datasets writes) over step_N.pth.
    def rank_pth(p: str) -> Tuple[int, str]:
        base = os.path.basename(p)
        return (0 if '_ws' in base else 1, base)

    pth_candidates.sort(key=rank_pth)
    resolved_pth = pth_path or (pth_candidates[0] if pth_candidates else None)
    resolved_prompt = prompt_path or (prompt_candidates[0] if prompt_candidates else None)
    return resolved_pth, resolved_prompt


def as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def unpack_trajectory(traj: Any) -> Dict[str, Any]:
    """Normalize (imgs, actions, latents, uid[, ...]) from generate_plan_datasets."""
    if not isinstance(traj, (tuple, list)) or len(traj) < 3:
        raise ValueError(f'Unexpected trajectory type/len: {type(traj)} / '
                         f'{len(traj) if hasattr(traj, "__len__") else "?"}')
    imgs = as_numpy(traj[0]).astype(np.float32)
    actions = list(traj[1])
    latents = as_numpy(traj[2]).astype(np.float32)
    uid = str(traj[3]) if len(traj) > 3 else None
    if imgs.ndim != 4:
        raise ValueError(f'Expected imgs (T,C,H,W), got {imgs.shape}')
    return {
        'images': imgs,
        'actions': actions,
        'latents': latents,
        'uid': uid,
        'T': int(imgs.shape[0]),
    }


def classify_action(action: str) -> str:
    a = action.lower()
    if 'no action' in a or 'did nothing' in a:
        return 'no_action'
    if 'traffic light' in a or 'changed the state' in a:
        return 'change_trafficlight'
    if 'obstacle' in a:
        return 'move_obstacle'
    if 'vehicle' in a or 'car' in a:
        return 'move_car'
    return 'other'


def short_action(action: str, width: int = 28) -> str:
    a = re.sub(r'\s+', ' ', action.strip())
    if len(a) <= width:
        return a
    return a[: width - 1] + '…'


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _font(size: int = 12):
    from PIL import ImageFont
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/Library/Fonts/Arial.ttf',
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_trajectory_strip(images: np.ndarray,
                            actions: Sequence[str],
                            title: str,
                            scale: int = 2,
                            caption_lines: int = 3,
                            ) -> np.ndarray:
    """Horizontal strip: frame_t, then action arrow text, then frame_{t+1}, ..."""
    from PIL import Image, ImageDraw

    frames = [chw_to_uint8_hwc(images[t]) for t in range(images.shape[0])]
    if scale != 1:
        frames = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale),
                    Image.NEAREST,
                )
            )
            for f in frames
        ]

    fh, fw = frames[0].shape[:2]
    gap = max(8, 4 * scale)
    action_w = max(120, int(fw * 1.15))
    top_h = 36
    bottom_h = 18 * caption_lines + 8
    n = len(frames)
    n_act = len(actions)
    # Layout: [frame0][act0][frame1][act1]...[frame_{n-1}]
    width = n * fw + n_act * action_w + (n + n_act + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    font_sm = _font(10)
    draw.text((gap, 8), title, fill=(20, 20, 20), font=font)

    x = gap
    y = top_h
    for t, frame in enumerate(frames):
        canvas.paste(Image.fromarray(frame), (x, y))
        draw.text((x, y + fh + 4), f't={t}', fill=(60, 60, 60), font=font_sm)
        x += fw + gap
        if t < n_act:
            # Action box between frames
            box = (x, y, x + action_w - gap, y + fh)
            draw.rectangle(box, fill=(235, 240, 248), outline=(180, 190, 210))
            wrapped = textwrap.wrap(actions[t], width=max(12, action_w // 7))
            ty = y + 10
            for line in wrapped[:caption_lines]:
                draw.text((x + 6, ty), line, fill=(25, 40, 70), font=font_sm)
                ty += 14
            kind = classify_action(actions[t])
            draw.text((x + 6, y + fh - 18), kind, fill=(90, 90, 120), font=font_sm)
            x += action_w
    return np.asarray(canvas)


def latent_delta_summary(latents: np.ndarray, keys: Optional[Sequence[str]] = None) -> str:
    """Describe which latent dims differ between first and last frame."""
    if latents.shape[0] < 2:
        return '(single frame)'
    delta = np.abs(latents[-1] - latents[0])
    changed = np.where(delta > 1e-3)[0]
    if len(changed) == 0:
        return 'init == goal (no latent change)'
    parts = []
    for i in changed[:12]:
        name = keys[i] if keys and i < len(keys) else f'dim{i}'
        parts.append(f'{name}: {latents[0, i]:.2f}→{latents[-1, i]:.2f}')
    extra = '' if len(changed) <= 12 else f' (+{len(changed) - 12} more)'
    return '; '.join(parts) + extra


def render_prompt_card(example: Dict[str, str], index: int) -> np.ndarray:
    """Text card for one example_pool entry (init / goal / plan)."""
    from PIL import Image, ImageDraw

    plan_lines = [ln for ln in example.get('plan', '').split('\n')
                  if ln.strip() and ln.strip() != '[PLAN END]']
    body = (
        f'Example {index}\n\n'
        f'INIT:\n{textwrap.fill(example.get("init", ""), 90)}\n\n'
        f'GOAL:\n{textwrap.fill(example.get("goal", ""), 90)}\n\n'
        f'PLAN ({len(plan_lines)} actions):\n' +
        '\n'.join(f'  {i+1}. {a}' for i, a in enumerate(plan_lines))
    )
    lines = body.split('\n')
    font = _font(12)
    line_h = 16
    pad = 16
    width = 900
    height = pad * 2 + line_h * (len(lines) + 1)
    img = Image.new('RGB', (width, height), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(200, 200, 210))
    y = pad
    for line in lines:
        draw.text((pad, y), line, fill=(25, 25, 30), font=font)
        y += line_h
    return np.asarray(img)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #

def summarize_trajectories(trajectories: Sequence[Any]) -> Dict[str, Any]:
    action_counts: Counter = Counter()
    lengths = []
    n_actions = []
    unique_actions_per_traj = []
    for traj in trajectories:
        t = unpack_trajectory(traj)
        lengths.append(t['T'])
        n_actions.append(len(t['actions']))
        unique_actions_per_traj.append(len(set(t['actions'])))
        for a in t['actions']:
            action_counts[classify_action(a)] += 1
    return {
        'num_trajectories': len(trajectories),
        'frames_per_traj': dict(Counter(lengths)),
        'actions_per_traj': dict(Counter(n_actions)),
        'unique_actions_per_traj_hist': dict(Counter(unique_actions_per_traj)),
        'action_type_counts': dict(action_counts),
        'trajectories_with_single_unique_action': sum(
            1 for u in unique_actions_per_traj if u <= 1
        ),
    }


def summarize_prompt(prompt: Dict[str, Any]) -> Dict[str, Any]:
    pool = prompt.get('example_pool', [])
    plan_lens = []
    types: Counter = Counter()
    for ex in pool:
        acts = [ln for ln in ex.get('plan', '').split('\n')
                if ln.strip() and ln.strip() != '[PLAN END]']
        plan_lens.append(len(acts))
        for a in acts:
            types[classify_action(a)] += 1
    world_keys = sorted(k for k in prompt if k.startswith('world_update_'))
    return {
        'example_pool_size': len(pool),
        'plan_lengths': dict(Counter(plan_lens)),
        'example_pool_action_types': dict(types),
        'has_self_eval': 'self-eval' in prompt,
        'self_eval_chars': len(prompt.get('self-eval', '') or ''),
        'world_update_keys': world_keys,
        'intro_chars': len(prompt.get('intro', '') or ''),
    }


def write_html_index(out_dir: str,
                     traj_files: Sequence[str],
                     prompt_files: Sequence[str],
                     summary: Dict[str, Any]) -> str:
    path = os.path.join(out_dir, 'index.html')
    rows = ''.join(
        f'<tr><td>{os.path.basename(f)}</td>'
        f'<td><img src="{os.path.basename(f)}" style="max-width:100%"/></td></tr>'
        for f in traj_files
    )
    prompt_rows = ''.join(
        f'<tr><td>{os.path.basename(f)}</td>'
        f'<td><img src="{os.path.basename(f)}" style="max-width:100%"/></td></tr>'
        for f in prompt_files
    )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>Plan dataset preview</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f6f6f8; }}
pre {{ background: #fff; padding: 12px; border: 1px solid #ddd; overflow: auto; }}
img {{ border: 1px solid #ccc; background: #fff; }}
table {{ border-collapse: collapse; width: 100%; }}
td {{ vertical-align: top; padding: 8px; }}
</style></head><body>
<h1>Plan dataset preview</h1>
<h2>Summary</h2>
<pre>{json.dumps(summary, indent=2)}</pre>
<h2>Trajectories</h2>
<table>{rows}</table>
<h2>Prompt example_pool cards</h2>
<table>{prompt_rows}</table>
</body></html>
"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_indices(s: Optional[str], n: int, num_examples: int) -> List[int]:
    if s:
        idxs = [int(x.strip()) for x in s.split(',') if x.strip() != '']
        for i in idxs:
            if i < 0 or i >= n:
                raise IndexError(f'index {i} out of range [0, {n})')
        return idxs
    return list(range(min(num_examples, n)))


def main():
    parser = argparse.ArgumentParser(
        description='Visualize generate_plan_datasets.py outputs (step_*.pth + prompt_*.json).'
    )
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing step_*_ws.pth and prompt_*step.json '
                             '(e.g. examples/gridworld/data_s8_100).')
    parser.add_argument('--pth_path', type=str, default=None,
                        help='Optional explicit trajectory .pth path.')
    parser.add_argument('--prompt_path', type=str, default=None,
                        help='Optional explicit prompt JSON path.')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Where to write previews (default: <data_dir>/viz).')
    parser.add_argument('--num_examples', type=int, default=8,
                        help='How many trajectories to render when --indices is unset.')
    parser.add_argument('--indices', type=str, default=None,
                        help='Comma-separated trajectory indices, e.g. 0,3,7.')
    parser.add_argument('--prompt_examples', type=int, default=10,
                        help='How many example_pool cards to render from the prompt JSON.')
    parser.add_argument('--scale', type=int, default=2,
                        help='Integer upscale factor for grid frames (NEAREST).')
    parser.add_argument('--config_path', type=str, default=None,
                        help='Optional val_metadata.json for latent key names in captions.')
    args = parser.parse_args()

    pth_path, prompt_path = resolve_paths(args.data_dir, args.pth_path, args.prompt_path)
    out_dir = args.out_dir or os.path.join(args.data_dir, 'viz')
    os.makedirs(out_dir, exist_ok=True)

    keys = None
    if args.config_path and os.path.exists(args.config_path):
        with open(args.config_path, 'r', encoding='utf-8') as f:
            keys = json.load(f).get('flattened_causals')

    summary: Dict[str, Any] = {
        'data_dir': os.path.abspath(args.data_dir),
        'pth_path': pth_path,
        'prompt_path': prompt_path,
    }

    traj_files: List[str] = []
    if pth_path is None:
        print('[warn] No step_*.pth found; skipping trajectory viz.')
    else:
        print(f'Loading trajectories from {pth_path}')
        trajectories = load_pth_torch_free(pth_path)
        summary['trajectory'] = summarize_trajectories(trajectories)
        idxs = parse_indices(args.indices, len(trajectories), args.num_examples)
        print(f'Rendering {len(idxs)} / {len(trajectories)} trajectories -> {out_dir}')
        for i in idxs:
            t = unpack_trajectory(trajectories[i])
            delta = latent_delta_summary(t['latents'], keys)
            title = (f'traj[{i}] uid={t["uid"]}  T={t["T"]}  '
                     f'actions={len(t["actions"])}  |  {delta}')
            panel = render_trajectory_strip(
                t['images'], t['actions'], title=title, scale=args.scale
            )
            out_path = os.path.join(out_dir, f'traj_{i:03d}.png')
            save_image(panel, out_path)
            traj_files.append(out_path)
            print(f'  wrote {out_path}')

    prompt_files: List[str] = []
    if prompt_path is None:
        print('[warn] No prompt_*.json found; skipping prompt cards.')
    else:
        print(f'Loading prompt from {prompt_path}')
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt = json.load(f)
        summary['prompt'] = summarize_prompt(prompt)
        pool = prompt.get('example_pool', [])
        n_cards = min(args.prompt_examples, len(pool))
        for i in range(n_cards):
            card = render_prompt_card(pool[i], i)
            out_path = os.path.join(out_dir, f'prompt_example_{i:02d}.png')
            save_image(card, out_path)
            prompt_files.append(out_path)
            print(f'  wrote {out_path}')

    summary_path = os.path.join(out_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f'Wrote {summary_path}')

    html_path = write_html_index(out_dir, traj_files, prompt_files, summary)
    print(f'Wrote {html_path}')
    print('Done.')


if __name__ == '__main__':
    main()
