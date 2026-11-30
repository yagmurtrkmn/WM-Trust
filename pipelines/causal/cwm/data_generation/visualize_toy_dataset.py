"""
Visualize GridWorld toy episodes from:

  1) data_generation/data_generation_toy.py
       -> data/<dataset_name>/{train,val,test}/gridworld_episode_<seed>.npz
          keys: frames, causals, actions, interventions, action_descriptions
          + {split}_metadata.json

  2) data_generation/process_toy_descriptions.py
       -> same layout under --output_dir, with added:
          input_ids, attention_mask, token_type_ids
       (PCFG paraphrases live in the tokens; raw action_descriptions are kept)

Examples
--------
# After processing, preview a few val episodes
python data_generation/visualize_toy_dataset.py \\
  --data_dir data/gridworld_dataset_processed \\
  --split val \\
  --num_examples 4 \\
  --scale 2

# Specific seeds, decode tokens to show PCFG text
python data_generation/visualize_toy_dataset.py \\
  --data_dir data/gridworld_dataset_processed \\
  --split train \\
  --seeds 0,5,12 \\
  --decode_tokens \\
  --max_steps 8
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


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def list_episode_files(data_dir: str, split: str) -> List[str]:
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f'Missing split directory: {split_dir}')
    files = []
    for root, _, names in os.walk(split_dir):
        for name in names:
            if name.endswith('.npz') and name.startswith('gridworld_episode_'):
                files.append(os.path.join(root, name))
    def seed_key(p: str) -> int:
        m = re.search(r'gridworld_episode_(\d+)\.npz$', os.path.basename(p))
        return int(m.group(1)) if m else -1
    return sorted(files, key=seed_key)


def episode_seed(path: str) -> int:
    m = re.search(r'gridworld_episode_(\d+)\.npz$', os.path.basename(path))
    if not m:
        raise ValueError(f'Cannot parse seed from {path}')
    return int(m.group(1))


def load_episode(path: str) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    # Normalize string arrays
    if 'action_descriptions' in data:
        data['action_descriptions'] = [
            str(x) for x in np.asarray(data['action_descriptions']).tolist()
        ]
    return data


def load_metadata(data_dir: str, split: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(data_dir, f'{split}_metadata.json')
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def frame_to_uint8(frame: np.ndarray) -> np.ndarray:
    """Accept (H,W,3|4) uint8/float or (C,H,W); return RGB uint8 HWC."""
    x = np.asarray(frame)
    if x.ndim == 3 and x.shape[0] in (1, 3, 4) and x.shape[0] < x.shape[-1]:
        # CHW
        x = np.transpose(x, (1, 2, 0))
    if x.ndim != 3:
        raise ValueError(f'Unexpected frame shape {x.shape}')
    if x.shape[2] == 4:
        x = x[:, :, :3]
    if np.issubdtype(x.dtype, np.floating):
        if x.min() < -0.05:
            x = (x + 1.0) * 0.5
        x = (np.clip(x, 0, 1) * 255.0).round()
    return np.clip(x, 0, 255).astype(np.uint8)


def classify_action_text(text: str) -> str:
    a = text.lower()
    if 'no action' in a:
        return 'no_action'
    if 'changed the state' in a or 'traffic light' in a:
        return 'change_trafficlight'
    if 'obstacle' in a or 'boulder' in a:
        return 'move_obstacle'
    if 'vehicle' in a or 'car' in a:
        return 'move_vehicle'
    if a.startswith('turn') or ' turn' in a:
        return 'turn'
    if a.startswith('move') or ' move' in a:
        return 'move'
    return 'other'


# --------------------------------------------------------------------------- #
# Token decode (optional; needs transformers)
# --------------------------------------------------------------------------- #

_TOKENIZER = None


def decode_action_tokens(input_ids: np.ndarray, attention_mask: Optional[np.ndarray] = None) -> List[str]:
    global _TOKENIZER
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise ImportError(
            'Decoding tokens requires transformers. Install it or omit --decode_tokens.'
        ) from e
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    texts = []
    ids = np.asarray(input_ids)
    mask = None if attention_mask is None else np.asarray(attention_mask)
    for i in range(ids.shape[0]):
        row = ids[i]
        if mask is not None:
            row = row[mask[i].astype(bool)]
        texts.append(_TOKENIZER.decode(row.tolist(), skip_special_tokens=True))
    return texts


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


def save_image(arr_hwc: np.ndarray, path: str) -> str:
    from PIL import Image
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    Image.fromarray(arr_hwc).save(path)
    return path


def render_episode_strip(
    frames: Sequence[np.ndarray],
    raw_actions: Sequence[str],
    processed_actions: Optional[Sequence[str]],
    title: str,
    scale: int = 2,
    frames_per_row: int = 5,
    caption_width: int = 22,
) -> np.ndarray:
    """
    Multi-row strip. Between frame t and t+1, show raw (and optional processed) action text.
    There are len(frames) frames and len(raw_actions) == len(frames)-1 typically.
    """
    from PIL import Image, ImageDraw

    uints = [frame_to_uint8(f) for f in frames]
    if scale != 1:
        uints = [
            np.asarray(
                Image.fromarray(u).resize(
                    (u.shape[1] * scale, u.shape[0] * scale), Image.NEAREST
                )
            )
            for u in uints
        ]

    fh, fw = uints[0].shape[:2]
    gap = max(6, 3 * scale)
    action_w = max(110, int(fw * 1.05))
    top_h = 40
    bottom_h = 22
    n = len(uints)
    n_act = len(raw_actions)

    # Build cells: frame0, act0, frame1, act1, ..., frame_{n-1}
    cells: List[Tuple[str, Any]] = []
    for t in range(n):
        cells.append(('frame', t))
        if t < n_act:
            cells.append(('action', t))

    rows = [cells[i:i + frames_per_row * 2 - 1]
            for i in range(0, len(cells), frames_per_row * 2 - 1)]
    # Ensure we don't orphan awkwardly; simpler: pack by max width in "slots"
    # Re-pack: each row takes up to `frames_per_row` frames (and intervening actions).
    rows = []
    i = 0
    while i < len(cells):
        row = []
        frames_in_row = 0
        while i < len(cells):
            kind, _ = cells[i]
            if kind == 'frame':
                if frames_in_row >= frames_per_row:
                    break
                frames_in_row += 1
            row.append(cells[i])
            i += 1
        rows.append(row)

    row_h = fh + bottom_h + gap
    max_row_w = 0
    for row in rows:
        w = gap
        for kind, _ in row:
            w += (fw if kind == 'frame' else action_w) + gap
        max_row_w = max(max_row_w, w)

    height = top_h + len(rows) * row_h + gap
    canvas = Image.new('RGB', (max_row_w, height), color=(246, 246, 248))
    draw = ImageDraw.Draw(canvas)
    font = _font(11)
    font_sm = _font(10)
    draw.text((gap, 10), title, fill=(20, 20, 20), font=font)

    y = top_h
    for row in rows:
        x = gap
        for kind, idx in row:
            if kind == 'frame':
                canvas.paste(Image.fromarray(uints[idx]), (x, y))
                draw.text((x, y + fh + 2), f't={idx}', fill=(70, 70, 70), font=font_sm)
                x += fw + gap
            else:
                box = (x, y, x + action_w - gap, y + fh)
                draw.rectangle(box, fill=(232, 238, 248), outline=(170, 180, 200))
                raw = raw_actions[idx]
                lines = textwrap.wrap(raw, width=caption_width)[:3]
                ty = y + 8
                draw.text((x + 4, ty), 'raw:', fill=(100, 100, 120), font=font_sm)
                ty += 14
                for line in lines:
                    draw.text((x + 4, ty), line, fill=(25, 40, 70), font=font_sm)
                    ty += 13
                if processed_actions is not None and idx < len(processed_actions):
                    proc = processed_actions[idx]
                    ty += 4
                    draw.text((x + 4, ty), 'tok:', fill=(120, 80, 40), font=font_sm)
                    ty += 14
                    for line in textwrap.wrap(proc, width=caption_width)[:3]:
                        draw.text((x + 4, ty), line, fill=(90, 50, 20), font=font_sm)
                        ty += 13
                kind_lbl = classify_action_text(raw)
                draw.text((x + 4, y + fh - 16), kind_lbl, fill=(90, 90, 120), font=font_sm)
                x += action_w
        y += row_h
    return np.asarray(canvas)


def render_causal_panel(
    causals: np.ndarray,
    keys: Optional[Sequence[str]],
    actions: Sequence[str],
    title: str,
) -> np.ndarray:
    """Text panel: per-step causal deltas + action."""
    from PIL import Image, ImageDraw

    causals = np.asarray(causals, dtype=np.float32)
    T = causals.shape[0]
    lines = [title, '']
    for t in range(T - 1):
        delta = np.abs(causals[t + 1] - causals[t])
        changed = np.where(delta > 1e-4)[0]
        act = actions[t] if t < len(actions) else '?'
        lines.append(f'step {t}→{t+1}: {act}')
        if len(changed) == 0:
            lines.append('  (no causal change)')
        else:
            for i in changed[:10]:
                name = keys[i] if keys and i < len(keys) else f'dim{i}'
                lines.append(
                    f'  {name}: {causals[t, i]:.3f} → {causals[t + 1, i]:.3f}'
                )
            if len(changed) > 10:
                lines.append(f'  (+{len(changed) - 10} more)')
        lines.append('')

    font = _font(12)
    line_h = 16
    pad = 16
    width = 920
    height = pad * 2 + line_h * max(len(lines), 1)
    img = Image.new('RGB', (width, height), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(200, 200, 210))
    y = pad
    for line in lines:
        draw.text((pad, y), line[:140], fill=(25, 25, 30), font=font)
        y += line_h
    return np.asarray(img)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #

def summarize_split(files: Sequence[str], sample_limit: int = 200) -> Dict[str, Any]:
    action_types: Counter = Counter()
    n_frames = []
    n_actions = []
    has_tokens = 0
    sampled = files[:sample_limit]
    for path in sampled:
        data = load_episode(path)
        frames = np.asarray(data['frames'])
        descs = data.get('action_descriptions', [])
        n_frames.append(int(frames.shape[0]))
        n_actions.append(len(descs))
        for d in descs:
            action_types[classify_action_text(d)] += 1
        if 'input_ids' in data:
            has_tokens += 1
    return {
        'num_episode_files': len(files),
        'summarized_episodes': len(sampled),
        'frames_per_episode': dict(Counter(n_frames)),
        'actions_per_episode': dict(Counter(n_actions)),
        'action_type_counts': dict(action_types),
        'episodes_with_tokens': has_tokens,
        'fraction_with_tokens': has_tokens / max(len(sampled), 1),
    }


def write_html_index(out_dir: str, image_files: Sequence[str], summary: Dict[str, Any]) -> str:
    path = os.path.join(out_dir, 'index.html')
    rows = ''.join(
        f'<tr><td>{os.path.basename(f)}</td>'
        f'<td><img src="{os.path.basename(f)}" style="max-width:100%"/></td></tr>'
        for f in image_files
    )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>Toy dataset preview</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f6f6f8; }}
pre {{ background: #fff; padding: 12px; border: 1px solid #ddd; overflow: auto; }}
img {{ border: 1px solid #ccc; background: #fff; }}
td {{ vertical-align: top; padding: 8px; }}
</style></head><body>
<h1>Toy GridWorld dataset preview</h1>
<h2>Summary</h2>
<pre>{json.dumps(summary, indent=2)}</pre>
<h2>Episodes</h2>
<table>{rows}</table>
</body></html>
"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return path


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def select_files(files: Sequence[str], seeds: Optional[str], num_examples: int) -> List[str]:
    if seeds:
        want = {int(x.strip()) for x in seeds.split(',') if x.strip() != ''}
        chosen = [p for p in files if episode_seed(p) in want]
        missing = want - {episode_seed(p) for p in chosen}
        if missing:
            raise FileNotFoundError(f'No episodes for seeds: {sorted(missing)}')
        return chosen
    return list(files[:num_examples])


def main():
    parser = argparse.ArgumentParser(
        description='Visualize data_generation_toy.py (+ process_toy_descriptions.py) episodes.'
    )
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Dataset root (raw or processed). Contains {split}/ and {split}_metadata.json.')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory (default: <data_dir>/viz_<split>).')
    parser.add_argument('--num_examples', type=int, default=4)
    parser.add_argument('--seeds', type=str, default=None,
                        help='Comma-separated episode seeds, e.g. 0,5,12.')
    parser.add_argument('--scale', type=int, default=2,
                        help='Nearest-neighbor upscale for frames.')
    parser.add_argument('--frames_per_row', type=int, default=5)
    parser.add_argument('--max_steps', type=int, default=None,
                        help='If set, only visualize the first max_steps transitions '
                             '(max_steps+1 frames).')
    parser.add_argument('--start_step', type=int, default=0,
                        help='First frame index to include.')
    parser.add_argument('--decode_tokens', action='store_true',
                        help='Decode input_ids to show PCFG paraphrases next to raw descriptions.')
    parser.add_argument('--causal_panels', action='store_true',
                        help='Also write per-episode causal delta text panels.')
    parser.add_argument('--summary_limit', type=int, default=200,
                        help='Max episodes to scan for summary.json stats.')
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.data_dir, f'viz_{args.split}')
    os.makedirs(out_dir, exist_ok=True)

    files = list_episode_files(args.data_dir, args.split)
    metadata = load_metadata(args.data_dir, args.split)
    keys = metadata.get('flattened_causals') if metadata else None

    summary: Dict[str, Any] = {
        'data_dir': os.path.abspath(args.data_dir),
        'split': args.split,
        'metadata_keys': keys,
        'metadata_grid': (
            {k: metadata[k] for k in ('grid_x', 'grid_y', 'sprite_size') if k in metadata}
            if metadata else None
        ),
        'split_stats': summarize_split(files, sample_limit=args.summary_limit),
    }

    chosen = select_files(files, args.seeds, args.num_examples)
    print(f'Found {len(files)} episodes in {args.split}; rendering {len(chosen)} -> {out_dir}')

    image_files: List[str] = []
    for path in chosen:
        seed = episode_seed(path)
        data = load_episode(path)
        frames = np.asarray(data['frames'])
        raw_actions = list(data.get('action_descriptions', []))
        causals = np.asarray(data['causals']) if 'causals' in data else None

        start = args.start_step
        end = frames.shape[0]
        if args.max_steps is not None:
            end = min(end, start + args.max_steps + 1)
        frames_v = frames[start:end]
        actions_v = raw_actions[start:end - 1]

        processed_v = None
        if args.decode_tokens:
            if 'input_ids' not in data:
                print(f'[warn] episode {seed}: no input_ids (run process_toy_descriptions.py); '
                      f'skipping token decode')
            else:
                ids = np.asarray(data['input_ids'])[start:end - 1]
                mask = (np.asarray(data['attention_mask'])[start:end - 1]
                        if 'attention_mask' in data else None)
                processed_v = decode_action_tokens(ids, mask)

        title = (f'seed={seed}  frames={frames_v.shape[0]}  '
                 f'actions={len(actions_v)}  tokens={"yes" if "input_ids" in data else "no"}')
        strip = render_episode_strip(
            frames_v, actions_v, processed_v, title=title,
            scale=args.scale, frames_per_row=args.frames_per_row,
        )
        out_path = os.path.join(out_dir, f'episode_{seed:05d}.png')
        save_image(strip, out_path)
        image_files.append(out_path)
        print(f'  wrote {out_path}')

        if args.causal_panels and causals is not None:
            panel = render_causal_panel(
                causals[start:end], keys, actions_v,
                title=f'seed={seed} causal deltas',
            )
            cpath = os.path.join(out_dir, f'episode_{seed:05d}_causals.png')
            save_image(panel, cpath)
            image_files.append(cpath)
            print(f'  wrote {cpath}')

    summary_path = os.path.join(out_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f'Wrote {summary_path}')

    html_path = write_html_index(out_dir, image_files, summary)
    print(f'Wrote {html_path}')
    print('Done.')


if __name__ == '__main__':
    main()
