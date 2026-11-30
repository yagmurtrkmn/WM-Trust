#!/usr/bin/env python3
"""Score saved iTHOR MCTS action plans with AI2-THOR (real accuracy).

Uses logs/<run>/action_plans/*.txt against the planning dataset. Ignores
result.log (that always reports correct=True).

Example:
  cd llm-reasoners
  python examples/ithor/eval_action_plans_accuracy.py \\
    --log_dir logs/ithor_MCTS/09172026-075245 \\
    --data_path examples/ithor/data/step_4_ws.pth \\
    --config_path examples/ithor/val_metadata.json
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
from glob import glob

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LLM_REASONERS_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if LLM_REASONERS_ROOT not in sys.path:
    sys.path.insert(0, LLM_REASONERS_ROOT)

from tqdm import tqdm

from ithor_simulation_eval import eval_output, get_trajectory, reset_globals
from reasoners.benchmark.ithor_utils import load_ithor_data


def _parse_args_txt(args_txt: str) -> dict:
    """Best-effort parse of fire/sys.argv dump written to args.txt."""
    if not os.path.isfile(args_txt):
        return {}
    with open(args_txt) as f:
        text = f.read().strip()
    try:
        argv = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        argv = text.split()

    out = {}
    i = 0
    while i < len(argv):
        tok = str(argv[i])
        if tok.startswith('--') and i + 1 < len(argv):
            key = tok[2:]
            val = str(argv[i + 1])
            if not val.startswith('--'):
                out[key] = val
                i += 2
                continue
        i += 1
    return out


def score_action_plans(action_plans_dir: str, data_path: str, config_path: str,
                       errors_path: str | None = None) -> tuple[float, list[dict]]:
    plan_files = sorted(glob(os.path.join(action_plans_dir, '*.txt')))
    if not plan_files:
        raise FileNotFoundError(f'No action plan .txt files in {action_plans_dir}')

    trajectories = load_ithor_data(
        data_path, config_path, return_intermediate=True, return_object_states=True
    )

    rows = []
    successes = 0
    scored = 0
    if errors_path is None:
        errors_path = os.path.join(os.path.dirname(action_plans_dir), 'sim_eval_errors.txt')

    for plan_file in tqdm(plan_files, desc='sim-eval'):
        uid = os.path.splitext(os.path.basename(plan_file))[0]
        with open(plan_file) as f:
            action_plan = (
                f.read()
                .strip('\n[PLAN END]\n')
                .replace('carefully ', '')
                .replace('skillfully ', '')
            )
        row = {'uid': uid, 'success': False, 'error': ''}
        try:
            trajectory = get_trajectory(trajectories, uid)
            with reset_globals():
                result, _, _ = eval_output(
                    trajectory['init'],
                    action_plan,
                    trajectory['goal'],
                    trajectory['object_states'][0][0],
                )
            row['success'] = bool(result)
            scored += 1
            if result:
                successes += 1
        except Exception as e:
            row['error'] = str(e)
            with open(errors_path, 'a') as ef:
                ef.write(f'{uid}: {e}\n')
        rows.append(row)

    accuracy = successes / scored if scored else 0.0
    return accuracy, rows


def main():
    parser = argparse.ArgumentParser(description='Compute real iTHOR planning accuracy from a log run.')
    parser.add_argument(
        '--log_dir',
        type=str,
        default='logs/ithor_MCTS/09172026-075245',
        help='Run directory containing action_plans/, args.txt, etc.',
    )
    parser.add_argument(
        '--data_path',
        type=str,
        default=None,
        help='Planning .pth used for the run (defaults from args.txt if present).',
    )
    parser.add_argument(
        '--config_path',
        type=str,
        default=None,
        help='val_metadata.json (defaults from args.txt / examples/ithor/val_metadata.json).',
    )
    parser.add_argument(
        '--output_json',
        type=str,
        default=None,
        help='Where to write summary JSON (default: <log_dir>/final_accuracy.json).',
    )
    args = parser.parse_args()

    log_dir = os.path.abspath(args.log_dir)
    action_plans_dir = os.path.join(log_dir, 'action_plans')
    if not os.path.isdir(action_plans_dir):
        raise FileNotFoundError(f'Missing action_plans dir: {action_plans_dir}')

    cli = _parse_args_txt(os.path.join(log_dir, 'args.txt'))
    data_path = args.data_path or cli.get('data_path')
    config_path = (
        args.config_path
        or cli.get('config_file')
        or os.path.join(SCRIPT_DIR, 'val_metadata.json')
    )
    if data_path is None:
        raise ValueError(
            'Pass --data_path (same .pth as the planning run), '
            'or ensure args.txt contains --data_path.'
        )

    print(f'log_dir:         {log_dir}')
    print(f'action_plans:    {action_plans_dir}')
    print(f'data_path:       {data_path}')
    print(f'config_path:     {config_path}')

    accuracy, rows = score_action_plans(action_plans_dir, data_path, config_path)
    n_ok = sum(1 for r in rows if r['success'])
    n_err = sum(1 for r in rows if r['error'])
    n_scored = sum(1 for r in rows if not r['error'])

    summary = {
        'log_dir': log_dir,
        'data_path': os.path.abspath(data_path),
        'config_path': os.path.abspath(config_path),
        'n_plans': len(rows),
        'n_scored': n_scored,
        'n_success': n_ok,
        'n_errors': n_err,
        'final_accuracy': accuracy,
    }

    out_json = args.output_json or os.path.join(log_dir, 'final_accuracy.json')
    out_csv = os.path.join(log_dir, 'final_accuracy_per_case.csv')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['uid', 'success', 'error'])
        writer.writeheader()
        writer.writerows(rows)

    print(f'final_accuracy:  {accuracy:.4f} ({n_ok}/{n_scored}; {n_err} errors skipped)')
    print(f'wrote:           {out_json}')
    print(f'wrote:           {out_csv}')


if __name__ == '__main__':
    main()
