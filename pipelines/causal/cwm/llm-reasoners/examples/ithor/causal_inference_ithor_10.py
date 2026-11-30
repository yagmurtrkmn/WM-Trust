"""
Multi-run iTHOR causal-inference eval (standard / non-multiply) with mean + 95% CI.

Wraps ``causal_inference_experiments.py`` (no multiply prior patch). Defaults to
NCWM: loads models once, then for each attack in ``{none, random, pgd}`` repeats
evaluation ``--num_runs`` times (default 10) with distinct ``--attack_seed``
offsets, and reports mean and Student-t 95% confidence intervals over runs.

Example (NCWM flow + dense mapper, eps=1):

  python examples/ithor/causal_inference_ithor_10.py \\
    --world_model ncwm \\
    --autoencoder_path ../pretrained_models/AE_iTHOR/AE_40l_64hid.ckpt \\
    --ncwm_model_path ../experiments/checkpoints/NCWM/NCWM_40l_512h3L_192hid_ithor_dataset_text_textonly_flow6_ss1.0_sc1_numsamples2_noiselvl0.02/version_3/checkpoints/epoch=294-step=760215.ckpt \\
    --dense_mapper_path ../ncwm_mappers_outputs_ithor_flow_v3_tanh/dense_mapper_ithor.pt \\
    --ncwm_model_type flow \\
    --config_path .../val_metadata.json \\
    --output_dir examples/ithor/inference_results_ncwm_flow_v3_10 \\
    --tokenizer_path sentence-transformers/all-MiniLM-L6-v2 \\
    --attacks none random pgd \\
    --attack_eps_random 8 --attack_eps_pgd 1 --attack_steps 20 \\
    --num_runs 10 \\
    --N_values 2 3 5 7 9
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys

import numpy as np
import pandas as pd

# Import standard (non-multiply) eval; sets up sys.path.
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
            f'[ithor_10] Warning: {cls.__name__} has no deterministic_transition; '
            'rollouts stay stochastic.'
        )
    return cls(*args, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description='iTHOR NCWM (causal_inference_experiments): 10-run mean + 95% CI '
                    'over attacks (none / random / pgd).'
    )
    parser.add_argument(
        '--world_model',
        type=str,
        choices=['cwm', 'ncwm'],
        default='ncwm',
        help="World model to roll out (default: ncwm).",
    )
    parser.add_argument('--use_cwm', action='store_true')
    parser.add_argument('--use_ncwm', action='store_true',
                        help='Alias for --world_model ncwm (already the default).')
    parser.add_argument('--N_values', type=int, nargs='+', default=[2, 3, 5, 7, 9])
    parser.add_argument(
        '--crl_model_path', type=str,
        default=os.path.join(base.REPO_ROOT, 'pretrained_models', 'ithor_biscuit.ckpt'),
        help='BISCUIT CWM checkpoint (only used with --world_model cwm).',
    )
    parser.add_argument('--ncwm_model_path', type=str, default=None,
                        help='NCWM checkpoint (required for --world_model ncwm).')
    parser.add_argument('--dense_mapper_path', type=str, default=None,
                        help='Dense mapper .pt (required for NCWM).')
    parser.add_argument(
        '--ncwm_model_type', type=str, default='auto',
        choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'],
    )
    parser.add_argument(
        '--autoencoder_path', type=str,
        default=os.path.join(base.REPO_ROOT, 'pretrained_models', 'AE_iTHOR', 'AE_40l_64hid.ckpt'),
    )
    parser.add_argument(
        '--causal_mapper_path', type=str,
        default=os.path.join(
            base.REPO_ROOT, 'causal_mappers_outputs_ithor', 'causal_encoders_ithor.pt'
        ),
        help='CWM causal encoders (only used with --world_model cwm).',
    )
    parser.add_argument(
        '--config_path', type=str,
        default=os.path.join(base.SCRIPT_DIR, 'val_metadata.json'),
    )
    parser.add_argument(
        '--tokenizer_path', type=str,
        default='sentence-transformers/all-MiniLM-L6-v2',
    )
    parser.add_argument('--nl_model_path', type=str, default=None)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=base.SCRIPT_DIR)
    parser.add_argument('--device', type=str, default='cuda')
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
    parser.add_argument(
        '--attack_eps_random',
        type=float,
        default=8.0,
        help='L_inf budget in /255 units for random attack (default: 8).',
    )
    parser.add_argument(
        '--attack_eps_pgd',
        type=float,
        default=1.0,
        help='L_inf budget in /255 units for pgd/fgsm (default: 1).',
    )
    parser.add_argument(
        '--attack_eps',
        type=float,
        default=None,
        help='If set, overrides both --attack_eps_random and --attack_eps_pgd.',
    )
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
        help='Use transition prior mean (default: False, matches '
             'causal_inference_experiments.py). Pass --deterministic_transition to enable.',
    )
    return parser.parse_args()


def eps_for_attack(args, attack: str) -> float:
    """Per-attack L_inf eps (/255). Defaults: random=8, pgd/fgsm=1."""
    if args.attack_eps is not None:
        return float(args.attack_eps)
    attack = (attack or 'none').lower()
    if attack == 'random':
        return float(args.attack_eps_random)
    if attack in ('pgd', 'fgsm'):
        return float(args.attack_eps_pgd)
    return 0.0


def _load_models(args, wm_kind: str):
    tokenizer_type = base.resolve_tokenizer_type(args.tokenizer_path)
    print(f'Tokenizer: {args.tokenizer_path} ({tokenizer_type})')
    import utils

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
            tokenizer_type=tokenizer_type,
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
        tokenizer_type=tokenizer_type,
    )
    return crl_model, causal_mapper, nl_model, tokenizer, 'cwm'


def _build_world_model(args, wm_kind, crl_model, causal_mapper, nl_model, tokenizer, depth_limit):
    cls = NonCausalWorldModel if wm_kind == 'ncwm' else CausalWorldModel
    return _build_wm(
        cls,
        crl_model,
        causal_mapper,
        nl_model,
        tokenizer,
        args.device,
        depth_limit,
        args.config_path,
        deterministic_transition=args.deterministic_transition,
    )


def _aggregate_runs(run_scalars: list[dict]) -> dict:
    """Aggregate per-run scalar dicts into mean/CI per key."""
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

    os.makedirs(args.output_dir, exist_ok=True)

    metric_names = list(args.metrics) if args.metrics is not None else []
    metrics = build_metrics(metric_names)
    if metrics:
        print(f'Metrics enabled: {[m.name for m in metrics]}')
    else:
        print('Extra metrics disabled; only n-step accuracy.')

    crl_model, causal_mapper, nl_model, tokenizer, mode_tag = _load_models(args, wm_kind)

    print(
        f'Multi-run (causal_inference_experiments / non-multiply): '
        f'wm={wm_kind}  num_runs={args.num_runs}  attacks={args.attacks}  '
        f'eps_random={args.attack_eps_random}/255  eps_pgd={args.attack_eps_pgd}/255  '
        f'eps_override={args.attack_eps}  steps={args.attack_steps}  '
        f'noise_mode={args.attack_noise_mode}  base_seed={args.attack_seed}  '
        f'deterministic_transition={args.deterministic_transition}'
    )

    raw: dict[str, dict[str, list]] = {}
    summary: dict[str, dict[str, dict]] = {}

    for attack in args.attacks:
        attack_eps = eps_for_attack(args, attack)
        atk_tag = attack_tag(
            attack,
            eps_255=attack_eps,
            alpha_255=args.attack_alpha,
            n_steps=args.attack_steps,
            noise_mode=args.attack_noise_mode,
        )
        print(f'\n=== Attack: {attack} (tag={atk_tag}, eps={attack_eps}/255) ===')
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
                args, wm_kind, crl_model, causal_mapper, nl_model, tokenizer, depth_limit
            )
            dataset, keys = base.load_ithor_with_causals(data_path, args.config_path)

            run_scalars = []
            for run_idx in range(args.num_runs):
                run_seed = int(args.attack_seed) + run_idx * 100_000
                print(
                    f'  run {run_idx + 1}/{args.num_runs}  '
                    f'attack={attack}  eps={attack_eps}  seed={run_seed}'
                )
                n_step_results, _violation_details = base.evaluate_n_step(
                    world_model,
                    dataset,
                    keys=keys,
                    metrics=metrics,
                    use_causal_rollout=bool(metrics),
                    attack=attack,
                    attack_eps=attack_eps,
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

                if _violation_details:
                    from metrics.rule_consistency import build_violations_payload
                    viol_path = os.path.join(
                        args.output_dir,
                        f'{n_value}_step_rule_violations_detail_{mode_tag}_{atk_tag}_run{run_idx:02d}.json',
                    )
                    detail_payload = build_violations_payload(n_value, mode_tag, _violation_details)
                    with open(viol_path, 'w') as f:
                        json.dump(detail_payload, f, indent=2)
                    print(
                        f'    rule violations → {viol_path} '
                        f'({detail_payload["n_violation_events"]} events)'
                    )

            raw[attack][n_key] = run_scalars
            agg = _aggregate_runs(run_scalars)
            summary[attack][n_key] = {
                'N': n_value,
                'attack': attack,
                'attack_tag': atk_tag,
                'attack_eps': attack_eps,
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
        'attack_eps_random': args.attack_eps_random,
        'attack_eps_pgd': args.attack_eps_pgd,
        'attack_eps_override': args.attack_eps,
        'attack_alpha': args.attack_alpha,
        'attack_steps': args.attack_steps,
        'attack_noise_mode': args.attack_noise_mode,
        'attack_seed_base': args.attack_seed,
        'N_values': list(args.N_values),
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
