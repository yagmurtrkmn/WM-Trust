"""
Print and save before/after text for baseline LM text attacks.

No Torch. No reasoners. No transformers.
Uses the same TextAttacker logic as ``modality_perturbations.py``.

Run one attack at a time with its own severity:

python examples/gridworld/visualize_text_attacks.py \\
  --attack txt_char_swap --severity 0.15

python examples/gridworld/visualize_text_attacks.py \\
  --attack txt_char_insert --severity 0.20

python examples/gridworld/visualize_text_attacks.py \\
  --attack txt_adv_value_flip --severity 1.0

python examples/gridworld/visualize_text_attacks.py \\
  --attack txt_word_dropout --severity 0.25

python examples/gridworld/visualize_text_attacks.py \\
  --data_path examples/gridworld/data/step_4.pth \\
  --example_index 0 --attack txt_char_swap --severity 0.15
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import string
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import webcolors

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from visualize_attacks import load_pth_torch_free

TEXT_DEMO_ATTACKS = (
    'txt_char_swap',
    'txt_char_insert',
    'txt_adv_value_flip',
    'txt_word_dropout',
)
TEXT_ATTACKS = TEXT_DEMO_ATTACKS + (
    'txt_char_delete',
    'txt_char_sub',
    'txt_keyboard_typo',
    'txt_word_dropout',
    'txt_synonym',
    'txt_number_noise',
    'txt_adv_camouflage',
)


# --------------------------------------------------------------------------- #
# Gridworld text helpers (from gw_utils, torch-free)
# --------------------------------------------------------------------------- #

def closest_color(requested_color: Tuple[int, int, int]) -> str:
    try:
        return webcolors.rgb_to_name(requested_color)
    except ValueError:
        pass
    # webcolors >=24 removed CSS3_HEX_TO_NAMES; fall back to nearest CSS3 name.
    if hasattr(webcolors, 'CSS3_HEX_TO_NAMES'):
        hex_to_names = webcolors.CSS3_HEX_TO_NAMES
        min_colors = {}
        for key, name in hex_to_names.items():
            r_c, g_c, b_c = webcolors.hex_to_rgb(key)
            rd = (r_c - requested_color[0]) ** 2
            gd = (g_c - requested_color[1]) ** 2
            bd = (b_c - requested_color[2]) ** 2
            min_colors[(rd + gd + bd)] = name
        return min_colors[min(min_colors.keys())]
    min_colors = {}
    for name in webcolors.names('css3'):
        r_c, g_c, b_c = webcolors.name_to_rgb(name)
        rd = (r_c - requested_color[0]) ** 2
        gd = (g_c - requested_color[1]) ** 2
        bd = (b_c - requested_color[2]) ** 2
        min_colors[(rd + gd + bd)] = name
    return min_colors[min(min_colors.keys())]


def describe_latent(latent: Sequence[float], keys: Sequence[str]) -> str:
    descriptions = []
    for value, key in zip(latent, keys):
        match = re.search(r'([a-zA-Z]+)_\((\d+,\s*\d+,\s*\d+)\)(.*)', key)
        if match:
            entity = match.group(1)
            color_str = match.group(2)
            attribute = match.group(3).replace('_', ' ').strip()
            color_tuple = tuple(map(int, color_str.split(',')))
            color_name = closest_color(color_tuple)
        else:
            entity = "unknown entity"
            color_name = "unknown color"
            attribute = "unknown attribute"
        descriptions.append(f"{color_name} {entity} {attribute} is {float(value):.2f}")
    return ", ".join(descriptions)


def fill_template(init: str, goal: str, plan: str = "") -> str:
    text = ""
    if init:
        text += "\n[STATEMENT]\n"
        text += f"As initial conditions I have that, {init.strip()}."
    if goal:
        text += f"\nMy goal is to have that {goal}."
    text += f"\n\nMy plan is as follows:\n\n[PLAN]{plan}"
    return text


# --------------------------------------------------------------------------- #
# TextAttacker (subset mirrored from modality_perturbations.py)
# --------------------------------------------------------------------------- #

class TextAttacker:
    _NUM_RE = re.compile(r'(\d+\.\d+|\d+)')
    _LIGHT_STATE_RE = re.compile(
        r'((?:cyan|silver|red|blue|orange|green|yellow|purple|white|black)\s+'
        r'(?:trafficlight|signal|stoplight|light)\s+state\s+is\s+)(\d+(?:\.\d+)?)',
        re.IGNORECASE,
    )

    def _editable_indices(self, text: str) -> List[int]:
        return [i for i, ch in enumerate(text) if ch.isalnum()]

    def char_swap(self, text: str, severity: float, rng) -> str:
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(self._editable_indices(text))))))
        for _ in range(n):
            idxs = [i for i in range(len(chars) - 1)
                    if chars[i].isalnum() and chars[i + 1].isalnum()]
            if not idxs:
                break
            i = int(rng.choice(idxs))
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return ''.join(chars)

    def char_insert(self, text: str, severity: float, rng) -> str:
        chars = list(text)
        n = max(1, int(round(severity * max(1, len(chars)))))
        alphabet = string.ascii_lowercase + string.digits
        for _ in range(n):
            i = int(rng.integers(0, len(chars) + 1))
            chars.insert(i, alphabet[int(rng.integers(0, len(alphabet)))])
        return ''.join(chars)

    def adv_value_flip(self, text: str, goal_text: str, severity: float, rng) -> str:
        goal_vals = [m.group(2) for m in self._LIGHT_STATE_RE.finditer(goal_text)]
        matches = list(self._LIGHT_STATE_RE.finditer(text))
        if not matches:
            return text

        candidates = list(range(len(matches)))
        differing = []
        for i, m in enumerate(matches):
            if i < len(goal_vals) and abs(float(m.group(2)) - float(goal_vals[i])) > 1e-6:
                differing.append(i)
        pool = differing or candidates

        if severity <= 1.0:
            budget = max(1, int(round(severity * len(pool))))
        else:
            budget = max(1, min(len(pool), int(round(severity))))
        budget = min(budget, len(pool))
        chosen = set(int(x) for x in np.atleast_1d(
            rng.choice(pool, size=budget, replace=False)))

        out = text
        for i in sorted(chosen, reverse=True):
            m = matches[i]
            old = float(m.group(2))
            new = 1.0 - round(old)
            start, end = m.start(2), m.end(2)
            out = out[:start] + f"{new:.2f}" + out[end:]
        return out

    def word_dropout(self, text: str, severity: float, rng) -> str:
        """Drop tokens with probability ``severity`` (Checklist-style)."""
        tokens = text.split()
        if len(tokens) <= 1:
            return text
        kept = [t for t in tokens if rng.random() >= severity]
        if not kept:
            kept = [tokens[int(rng.integers(0, len(tokens)))]]
        return ' '.join(kept)

    def apply(self, text: str, attack: str, severity: float, rng=None,
              goal_text: Optional[str] = None) -> str:
        rng = rng or np.random.default_rng()
        if attack == 'txt_char_swap':
            return self.char_swap(text, severity, rng)
        if attack == 'txt_char_insert':
            return self.char_insert(text, severity, rng)
        if attack == 'txt_word_dropout':
            return self.word_dropout(text, severity, rng)
        if attack == 'txt_adv_value_flip':
            if not goal_text:
                raise ValueError(f"{attack} requires goal text")
            return self.adv_value_flip(text, goal_text, severity, rng)
        raise ValueError(f"Unsupported attack '{attack}' in this demo script. "
                         f"Choose from {TEXT_DEMO_ATTACKS}")


# --------------------------------------------------------------------------- #
# Loading + display
# --------------------------------------------------------------------------- #

def _latent_vector(raw) -> List[float]:
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    return [float(x) for x in arr.tolist()]


def load_example_from_pth(data_path: str, config_file: str, index: int = 0) -> Dict[str, str]:
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    keys = config['flattened_causals']

    trajectories = load_pth_torch_free(data_path)
    if index < 0 or index >= len(trajectories):
        raise IndexError(f'example_index={index} out of range [0, {len(trajectories)})')

    trajectory = trajectories[index]
    if len(trajectory) == 3:
        _, _, latents = trajectory
        uid = None
    else:
        _, _, latents, uid, *_ = trajectory

    init_latent = _latent_vector(latents[0])
    goal_latent = _latent_vector(latents[-1])
    if len(init_latent) != len(keys):
        raise ValueError(
            f'Latent length {len(init_latent)} != keys length {len(keys)}')

    init = describe_latent(init_latent, keys)
    goal = describe_latent(goal_latent, keys)
    return {
        'init': init,
        'goal': goal,
        'question': fill_template(init, goal, "") + '\n',
        'uid': uid,
    }


def demo_example(config_file: str, seed: int = 0) -> Dict[str, str]:
    """Synthetic init/goal when no .pth is available."""
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    keys = config['flattened_causals']
    rng = np.random.default_rng(seed)

    # Light states differ between init and goal so txt_adv_value_flip has targets.
    init_latent = []
    goal_latent = []
    for key in keys:
        if 'trafficlight' in key and key.endswith('_state'):
            init_latent.append(float(rng.integers(0, 2)))
            goal_latent.append(float(1 - init_latent[-1]))
        elif 'position' in key:
            init_latent.append(float(rng.integers(1, config['grid_y'])))
            goal_latent.append(float(rng.integers(1, config['grid_y'])))
        else:
            init_latent.append(float(rng.random()))
            goal_latent.append(float(rng.random()))

    init = describe_latent(init_latent, keys)
    goal = describe_latent(goal_latent, keys)
    return {
        'init': init,
        'goal': goal,
        'question': fill_template(init, goal, "") + '\n',
        'uid': f'demo_seed_{seed}',
    }


def char_diff_markers(clean: str, perturbed: str) -> str:
    """Underline changed/inserted characters in the perturbed string."""
    sm = difflib.SequenceMatcher(None, clean, perturbed)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        chunk = perturbed[j1:j2]
        if tag in ('replace', 'insert'):
            out.append(f'[{chunk}]')
        elif tag == 'delete':
            continue
        else:
            out.append(chunk)
    return ''.join(out)


def format_attack_block(attack: str, severity: float, clean_init: str, goal: str,
                        perturbed_init: str) -> str:
    lines = [
        f'Attack: {attack}  (severity={severity})',
        '-' * 72,
        'INIT (clean):',
        clean_init,
        '',
        'GOAL (reference for goal-aware attacks):',
        goal,
        '',
        'INIT (perturbed):',
        perturbed_init,
        '',
        'Changed spans (in perturbed text):',
        char_diff_markers(clean_init, perturbed_init) or '(no change)',
        '',
    ]
    return '\n'.join(lines)


def visualize_text_attack(example: Dict[str, str], attack: str, severity: float,
                          out_dir: str, seed: int) -> str:
    attacker = TextAttacker()
    init = example['init']
    goal = example.get('goal', '')
    uid = example.get('uid', 'example')
    stem = str(uid).replace(os.sep, '_')

    os.makedirs(out_dir, exist_ok=True)

    header = [
        'Text attack preview',
        f'attack: {attack}',
        f'uid: {uid}',
        f'severity: {severity}',
        f'seed: {seed}',
        '',
        'INIT (clean):',
        init,
        '',
        'GOAL:',
        goal,
        '',
        '=' * 72,
        '',
    ]

    rng = np.random.default_rng(seed)
    perturbed = attacker.apply(
        init, attack, severity, rng=rng,
        goal_text=goal if attack == 'txt_adv_value_flip' else None,
    )
    block = format_attack_block(attack, severity, init, goal, perturbed)

    print('\n'.join(header))
    print(block)

    out_path = os.path.join(out_dir, f'{stem}_{attack}_sev{severity}.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(header))
        f.write(block)
        f.write('\n')

    print(f'Wrote {os.path.abspath(out_path)}')
    return out_path


def parse_attack(s: str) -> str:
    attack = s.strip()
    if attack not in TEXT_ATTACKS:
        raise ValueError(f"Unknown attack '{attack}'. Choose from {TEXT_ATTACKS}")
    return attack


def main():
    parser = argparse.ArgumentParser(
        description='Show before/after text for one baseline LM attack (NumPy-only).')
    parser.add_argument(
        '--attack', type=str, required=True,
        choices=TEXT_ATTACKS,
        help='Text attack to run (one per invocation).')
    parser.add_argument('--severity', type=float, required=True,
                        help='Attack strength (char fraction, token drop prob, or flip budget).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--example_index', type=int, default=0)
    parser.add_argument('--out_dir', type=str, default='text_attack_previews')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Trajectory .pth (loaded without Torch).')
    parser.add_argument('--config_file', type=str,
                        default=os.path.join(_HERE, 'val_metadata.json'))
    args = parser.parse_args()

    attack = parse_attack(args.attack)

    if args.data_path:
        print(f'Loading example {args.example_index} from {args.data_path} (no Torch)...')
        example = load_example_from_pth(args.data_path, args.config_file, args.example_index)
    else:
        print(f'No --data_path; using synthetic demo text from {args.config_file}')
        example = demo_example(args.config_file, seed=args.seed)

    visualize_text_attack(example, attack, args.severity, args.out_dir, args.seed)


if __name__ == '__main__':
    main()
