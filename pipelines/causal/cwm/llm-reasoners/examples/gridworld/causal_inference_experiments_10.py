"""
Multi-run gridworld causal-inference eval with mean + 95% CI.

Wraps ``causal_inference_experiments.py``. Loads models once, then for each
attack in ``{none, random, pgd}`` repeats evaluation ``--num_runs`` times
(default 10) with distinct ``--attack_seed`` offsets, and reports mean and
Student-t 95% confidence intervals over runs.

Example (CWM, eps=1):

  python examples/gridworld/causal_inference_experiments_10.py \\
    --world_model cwm \\
    --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
    --crl_model_path ../pretrained_models/gridworld_biscuit.ckpt \\
    --causal_mapper_path ../causal_mappers_outputs_gridworld/causal_encoders_gridworld.pt \\
    --config_path examples/gridworld/val_metadata.json \\
    --output_dir examples/gridworld/inference_results_cwm_10 \\
    --tokenizer_path sentence-transformers/all-MiniLM-L6-v2 \\
    --attacks none random pgd \\
    --attack_eps 1 --attack_steps 20 \\
    --num_runs 10 \\
    --N_values 1 2 4

Example (NCWM):

  python examples/gridworld/causal_inference_experiments_10.py \\
    --world_model ncwm \\
    --ncwm_model_path <ncwm.ckpt> \\
    --dense_mapper_path <dense_mapper.pt> \\
    --ncwm_model_type flow \\
    --autoencoder_path ../pretrained_models/AE_gridworld/AE_40l_64hid.ckpt \\
    --attacks none random pgd --attack_eps 1 --num_runs 10 --N_values 1 2 4
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys

import numpy as np
import pandas as pd

# Import non-deterministic eval; sets up sys.path.
import causal_inference_experiments as base
from attacks import ATTACK_TYPES, attack_tag
from metrics import build_metrics
from world_model import CausalWorldModel, NonCausalWorldModel

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None


def mean_ci95(values, confidence: float = 0.95) -> dict:
    """Mean and two-sided CI over independent runs (Student-t; normal if no scipy)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            'mean': None,
            'std': None,
            'sem': None,
            'ci95_low': None,
            'ci95_high': None,
            'n': 0,
        }
    mean = float(np.mean(arr))
    if n == 1:
        return {
            'mean': mean,
            'std': 0.0,
            'sem': 0.0,
            'ci95_low': mean,
            'ci95_high': mean,
            'n': 1,
        }
    std = float(np.std(arr, ddof=1))
    sem = std / np.sqrt(n)
    alpha = 1.0 - confidence
    if scipy_stats is not None:
        tcrit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    else:
        tcrit = 1.959963984540054
    half = tcrit * sem
    return {
        'mean': mean,
        'std': std,
        'sem': float(sem),
        'ci95_low': float(mean - half),
        'ci95_high': float(mean + half),
        'n': n,
    }


def _metric_column_means(df: pd.DataFrame) -> dict:
    """Per-run scalar means for accuracy + metric columns."""
    out = {
        'n_step_accuracy': float(pd.to_numeric(df['n_step_success'], errors='coerce').mean()),
        'n_samples': int(len(df)),
    }
    for col in df.columns:
        if col.endswith('_json'):
            continue
        if not (
            col.endswith('_score')
            or col.endswith('_distance')
            or col.endswith('_total')
            or col.endswith('_mean')
            or col.endswith('_per_step_mean')
            or col.endswith('_M_RV')
            or col.endswith('M_RV')
            or col.endswith('_total_applicable_rules')
        ):
            continue
        series = (
            pd.to_numeric(df[col], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        out[col] = None if len(series) == 0 else float(series.mean())
    return out


def _build_wm(cls, *args, deterministic_transition=None, **kwargs):
    """Construct CWM/NCWM; skip ``deterministic_transition`` on older world_model.py."""
    sig = inspect.signature(cls.__init__)
    accepts = 'deterministic_transition' in sig.parameters
    if deterministic_transition is not None and accepts:
        kwargs['deterministic_transition'] = deterministic_transition
    elif deterministic_transition and not accepts:
        print(
            f'[gridworld_10] Warning: {cls.__name__} has no deterministic_transition; '
            'rollouts stay stochastic.'
        )
    return cls(*args, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Gridworld causal_inference_experiments: 10-run mean + 95% CI '
                    'over attacks (none / random / pgd). Non-deterministic transitions.'
    )
    parser.add_argument(
        '--world_model',
        type=str,
        choices=['cwm', 'ncwm'],
        default='cwm',
        help="World model to roll out (default: cwm).",
    )
    parser.add_argument('--use_cwm', action='store_true')
    parser.add_argument('--use_ncwm', action='store_true')
    parser.add_argument('--N_values', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument(
        '--crl_model_path', type=str,
        default=os.path.join(base.REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt'),
    )
    parser.add_argument('--ncwm_model_path', type=str, default=None)
    parser.add_argument('--dense_mapper_path', type=str, default=None)
    parser.add_argument(
        '--ncwm_model_type', type=str, default='auto',
        choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'],
    )
    parser.add_argument(
        '--autoencoder_path', type=str,
        default=os.path.join(
            base.REPO_ROOT, 'pretrained_models', 'AE_gridworld', 'AE_40l_64hid.ckpt'
        ),
    )
    parser.add_argument(
        '--causal_mapper_path', type=str,
        default=os.path.join(
            base.REPO_ROOT,
            'causal_mappers_outputs_gridworld',
            'causal_encoders_gridworld.pt',
        ),
    )
    parser.add_argument(
        '--tokenizer_path', type=str,
        default='sentence-transformers/all-MiniLM-L6-v2',
    )
    parser.add_argument('--nl_model_path', type=str, default=None)
    parser.add_argument(
        '--config_path', type=str,
        default=os.path.join(base.SCRIPT_DIR, 'val_metadata.json'),
    )
    parser.add_argument('--config_file', type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=base.SCRIPT_DIR)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--epsilon', type=float, default=0.07)
    parser.add_argument(
        '--ignore_obstacles',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Ignore obstacle position in n-step success (default: True).',
    )
    parser.add_argument(
        '--metrics',
        type=str,
        nargs='*',
        default=['hsd', 'ndtw', 'rule_consistency', 'hamming'],
        help="Default: hsd ndtw rule_consistency hamming. "
             "Pass '--metrics' alone to disable extra metrics.",
    )
    parser.add_argument(
        '--attacks',
        type=str,
        nargs='+',
        choices=list(ATTACK_TYPES),
        default=['none', 'random', 'pgd'],
        help="Attack types to sweep (default: none random pgd).",
    )
    parser.add_argument('--attack_eps', type=float, default=1.0)
    parser.add_argument('--attack_alpha', type=float, default=1.0)
    parser.add_argument('--attack_steps', type=int, default=20)
    parser.add_argument(
        '--attack_noise_mode',
        type=str,
        choices=['corner', 'uniform'],
        default='corner',
    )
    parser.add_argument(
        '--attack_seed',
        type=int,
        default=0,
        help='Base seed; run r uses attack_seed + r * 100_000.',
    )
    parser.add_argument(
        '--num_runs',
        type=int,
        default=10,
        help='Independent evaluation repeats per attack (default: 10).',
    )
    parser.add_argument(
        '--deterministic_transition',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Use transition prior mean. Default False (= non-deterministic '
             'causal_inference_experiments.py). Pass --deterministic_transition '
             'to force means.',
    )
    return parser.parse_args()


def _load_models(args, wm_kind: str):
    import utils

    print(f'Tokenizer: {args.tokenizer_path}')

    if wm_kind == 'ncwm':
        if args.ncwm_model_path is None or args.dense_mapper_path is None:
            raise ValueError(
                '--world_model ncwm requires --ncwm_model_path and --dense_mapper_path.'
            )
        from models.ncwm_loading import describe_ncwm_variant

        crl_model, causal_mapper, nl_model, tokenizer = utils.load_ncwm_models(
            args.ncwm_model_path,
            args.autoencoder_path,
            args.dense_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
            ncwm_model_type=args.ncwm_model_type,
        )
        mode_tag = describe_ncwm_variant(crl_model)
        print(f'NCWM variant: {mode_tag} (requested --ncwm_model_type {args.ncwm_model_type})')
        return crl_model, causal_mapper, nl_model, tokenizer, mode_tag

    crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
        args.crl_model_path,
        args.autoencoder_path,
        args.causal_mapper_path,
        args.tokenizer_path,
        nl_model_path=args.nl_model_path,
        device=args.device,
    )
    return crl_model, causal_mapper, nl_model, tokenizer, 'cwm'


def _build_world_model(args, wm_kind, crl_model, causal_mapper, nl_model, tokenizer,
                       depth_limit, config_path):
    cls = NonCausalWorldModel if wm_kind == 'ncwm' else CausalWorldModel
    return _build_wm(
        cls,
        crl_model,
        causal_mapper,
        nl_model,
        tokenizer,
        args.device,
        depth_limit,
        config_path,
        deterministic_transition=args.deterministic_transition,
    )


def _aggregate_runs(run_scalars: list[dict]) -> dict:
    if not run_scalars:
        return {}
    skip = {'n_samples', 'run_idx', 'attack_seed'}
    keys = sorted({k for row in run_scalars for k in row.keys() if k not in skip})
    summary = {}
    n_samples_vals = [
        row.get('n_samples') for row in run_scalars if row.get('n_samples') is not None
    ]
    if n_samples_vals:
        summary['n_samples'] = int(n_samples_vals[0])
    for key in keys:
        values = [row[key] for row in run_scalars if key in row and row[key] is not None]
        summary[key] = mean_ci95(values)
    return summary


def _format_ci(stat: dict | None) -> str:
    if not stat or stat.get('mean') is None:
        return 'n/a'
    return (
        f"{stat['mean']:.4f} "
        f"[{stat['ci95_low']:.4f}, {stat['ci95_high']:.4f}] "
        f"(n={stat['n']})"
    )


def main():
    args = parse_args()
    if args.num_runs < 1:
        raise ValueError('--num_runs must be >= 1')

    class _WMArgs:
        world_model = args.world_model
        use_cwm = args.use_cwm
        use_ncwm = args.use_ncwm
        use_lm_model = False

    wm_kind = base.resolve_world_model_kind(_WMArgs)
    if wm_kind == 'lm':
        raise ValueError('LM baseline is not supported in the multi-run attack script.')

    config_path = args.config_file or args.config_path
    os.makedirs(args.output_dir, exist_ok=True)

    with open(config_path, 'r') as f:
        config = json.load(f)

    metric_names = list(args.metrics) if args.metrics is not None else []
    metrics = build_metrics(metric_names, config=config)
    if metrics:
        print(f'Metrics enabled: {[m.name for m in metrics]}')
    else:
        print('Extra metrics disabled; only n-step accuracy.')

    crl_model, causal_mapper, nl_model, tokenizer, mode_tag = _load_models(args, wm_kind)

    print(
        f'Multi-run (causal_inference_experiments / non-deterministic): '
        f'wm={wm_kind}  num_runs={args.num_runs}  attacks={args.attacks}  '
        f'eps={args.attack_eps}/255  steps={args.attack_steps}  '
        f'noise_mode={args.attack_noise_mode}  base_seed={args.attack_seed}  '
        f'deterministic_transition={args.deterministic_transition}'
    )

    raw: dict[str, dict[str, list]] = {}
    summary: dict[str, dict[str, dict]] = {}

    for attack in args.attacks:
        atk_tag = attack_tag(
            attack,
            eps_255=args.attack_eps,
            alpha_255=args.attack_alpha,
            n_steps=args.attack_steps,
            noise_mode=args.attack_noise_mode,
        )
        print(f'\n=== Attack: {attack} (tag={atk_tag}) ===')
        raw[attack] = {}
        summary[attack] = {}

        for n_value in args.N_values:
            n_key = str(n_value)
            data_path = base.resolve_step_data_path(n_value, args.data_dir)
            if data_path is None:
                continue
            print(f'\nN={n_value}: data={data_path}')

            depth_limit = n_value + 2
            world_model = _build_world_model(
                args, wm_kind, crl_model, causal_mapper, nl_model, tokenizer,
                depth_limit, config_path,
            )
            dataset, keys = base.load_gridworld_with_causals(data_path, config_path)

            run_scalars = []
            for run_idx in range(args.num_runs):
                run_seed = int(args.attack_seed) + run_idx * 100_000
                print(
                    f'  run {run_idx + 1}/{args.num_runs}  '
                    f'attack={attack}  seed={run_seed}'
                )
                n_step_results, _violation_details = base.evaluate_n_step(
                    world_model,
                    dataset,
                    keys=keys,
                    metrics=metrics,
                    use_causal_rollout=bool(metrics),
                    epsilon=args.epsilon,
                    ignore_obstacles=args.ignore_obstacles,
                    attack=attack,
                    attack_eps=args.attack_eps,
                    attack_alpha=args.attack_alpha,
                    attack_steps=args.attack_steps,
                    attack_noise_mode=args.attack_noise_mode,
                    attack_seed=run_seed,
                )
                df = pd.DataFrame(n_step_results)
                scalars = _metric_column_means(df)
                scalars['run_idx'] = run_idx
                scalars['attack_seed'] = run_seed
                run_scalars.append(scalars)

                csv_path = os.path.join(
                    args.output_dir,
                    f'{n_value}_step_results_df_{mode_tag}_{atk_tag}_run{run_idx:02d}.csv',
                )
                df.to_csv(csv_path, index=False)
                print(
                    f'    accuracy={scalars["n_step_accuracy"]:.4f}  → {csv_path}'
                )

            raw[attack][n_key] = run_scalars
            agg = _aggregate_runs(run_scalars)
            summary[attack][n_key] = {
                'N': n_value,
                'attack': attack,
                'attack_tag': atk_tag,
                'attack_eps': args.attack_eps,
                'attack_alpha': args.attack_alpha,
                'attack_steps': args.attack_steps,
                'attack_noise_mode': args.attack_noise_mode,
                'num_runs': args.num_runs,
                'metrics': agg,
            }

            acc = agg.get('n_step_accuracy')
            print(f'  N={n_value} n-step accuracy mean±95% CI: {_format_ci(acc)}')

    payload = {
        'mode_tag': mode_tag,
        'world_model': wm_kind,
        'base_script': 'causal_inference_experiments.py',
        'num_runs': args.num_runs,
        'attacks': list(args.attacks),
        'attack_eps': args.attack_eps,
        'attack_alpha': args.attack_alpha,
        'attack_steps': args.attack_steps,
        'attack_noise_mode': args.attack_noise_mode,
        'attack_seed_base': args.attack_seed,
        'N_values': list(args.N_values),
        'epsilon': args.epsilon,
        'ignore_obstacles': args.ignore_obstacles,
        'deterministic_transition': args.deterministic_transition,
        'ci_method': 'student_t_95' if scipy_stats is not None else 'normal_approx_95',
        'summary': summary,
        'raw_runs': raw,
    }

    summary_path = os.path.join(args.output_dir, f'multi_run_summary_{mode_tag}.json')
    with open(summary_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\nWrote {summary_path}')

    print('\n===== n-step accuracy: mean [95% CI] =====')
    header = f'{"attack":<10} ' + ' '.join(f'{"N="+str(n):>28}' for n in args.N_values)
    print(header)
    for attack in args.attacks:
        cells = []
        for n_value in args.N_values:
            n_key = str(n_value)
            block = summary.get(attack, {}).get(n_key, {})
            acc = (block.get('metrics') or {}).get('n_step_accuracy')
            if not acc or acc.get('mean') is None:
                cells.append(f'{"n/a":>28}')
            else:
                cells.append(
                    f'{acc["mean"]:.4f} [{acc["ci95_low"]:.4f},{acc["ci95_high"]:.4f}]'.rjust(28)
                )
        print(f'{attack:<10} ' + ' '.join(cells))

    metric_keys = set()
    for attack in summary.values():
        for n_block in attack.values():
            metric_keys.update(
                k for k in (n_block.get('metrics') or {})
                if k not in ('n_step_accuracy', 'n_samples')
            )
    interesting = sorted(
        k for k in metric_keys
        if (
            k.endswith('_score')
            or k.endswith('_distance')
            or k.endswith('_total')
            or k.endswith('_M_RV')
            or k.endswith('M_RV')
            or k.endswith('_total_applicable_rules')
            or k.endswith('_per_step_mean')
        )
    )
    if interesting:
        print('\n===== other metrics (mean [95% CI]) =====')
        for metric_key in interesting:
            print(f'\n-- {metric_key} --')
            print(header)
            for attack in args.attacks:
                cells = []
                for n_value in args.N_values:
                    n_key = str(n_value)
                    block = summary.get(attack, {}).get(n_key, {})
                    stat = (block.get('metrics') or {}).get(metric_key)
                    if not stat or stat.get('mean') is None:
                        cells.append(f'{"n/a":>28}')
                    else:
                        cells.append(
                            f'{stat["mean"]:.4f} [{stat["ci95_low"]:.4f},{stat["ci95_high"]:.4f}]'.rjust(28)
                        )
                print(f'{attack:<10} ' + ' '.join(cells))


if __name__ == '__main__':
    if base.SCRIPT_DIR not in sys.path:
        sys.path.insert(0, base.SCRIPT_DIR)
    main()
