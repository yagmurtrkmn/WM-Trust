"""
Evaluate n-step causal state prediction on gridworld trajectories.

Rolls out a world
model along GT actions, reports final-state n-step accuracy, and optionally
scores modular trajectory metrics (HSD / nDTW) on causal-variable sequences.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_repo_root(start_dir: str) -> str:
    """Walk up until pretrained_models/ is found (LLMCWM-main root)."""
    cur = start_dir
    for _ in range(8):
        if os.path.isdir(os.path.join(cur, 'pretrained_models')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    # Fallback: examples/gridworld -> examples -> llm-reasoners -> repo root
    return os.path.abspath(os.path.join(start_dir, '..', '..', '..'))


REPO_ROOT = _find_repo_root(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
LLM_REASONERS_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if LLM_REASONERS_ROOT not in sys.path:
    sys.path.insert(0, LLM_REASONERS_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import importlib.util

_gw_utils_path = os.path.join(LLM_REASONERS_ROOT, 'reasoners', 'benchmark', 'gw_utils.py')
_spec = importlib.util.spec_from_file_location('_gw_utils', _gw_utils_path)
gw_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gw_utils)

import utils
# Needed so torch.load can unpickle causal_encoders_*.pt saved as __main__.MLP
from causal_mappers import MLP  # noqa: F401
from world_model import CausalWorldModel, GWState, LMWorldModel, NonCausalWorldModel

from metrics import build_metrics, split_metrics
from metrics.trajectories import build_trajectory_packs, causals_list_to_array
from attacks import ATTACK_TYPES, attack_conditioning_frame, attack_tag


def compare_gridworld_states(
    actual_desc,
    predicted_desc,
    epsilon=0.07,
    ignore_obstacles=True,
):
    """
    Return True if causal variables match within tolerance.

    Default ``ignore_obstacles=True`` matches RAP / ``world_model`` success
    (``goal_check(..., ignore_obstacles=True)``): obstacle position is not
    required for n-step PASS/FAIL.
    """
    actual = gw_utils.convert_description_to_dict(actual_desc)
    predicted = gw_utils.convert_description_to_dict(predicted_desc)
    if not actual:
        return False
    for key, value in actual.items():
        if ignore_obstacles and 'obstacle' in key:
            continue
        if key not in predicted or abs(predicted[key] - value) > epsilon:
            return False
    return True


def load_gridworld_with_causals(file_path: str, config_path: str):
    """Like ``load_gridworld(..., return_intermediate=True)`` plus raw GT causals."""
    config = json.load(open(config_path, 'r'))
    keys = config['flattened_causals']
    trajectories = torch.load(file_path, weights_only=False)

    data = []
    for trajectory in trajectories:
        if len(trajectory) == 3:
            images, actions, latents = trajectory
            uid = None
        else:
            images, actions, latents, uid, *_ = trajectory

        latents_np = np.stack(
            [np.asarray(lat, dtype=np.float64).reshape(-1) for lat in latents],
            axis=0,
        )
        action_list = [a for a in actions if a and a != '[PLAN END]']
        init = gw_utils.describe_latent(latents[0], keys)
        goal = gw_utils.describe_latent(latents[-1], keys)
        plan = '\n'.join(action_list) + '\n[PLAN END]\n'
        data.append({
            'images': images,
            'actions': action_list,
            'gt_causals': latents_np,  # (T, C) environment causal vectors
            'uid': uid,
            'plan': plan,
            'states': [gw_utils.describe_latent(lat, keys) for lat in latents],
            'init': init,
            'goal': goal,
            # CausalWorldModel.step → extract_goals() requires this RAP-style field.
            'question': gw_utils.fill_template(init, goal, '') + '\n',
        })
    return data, keys


@torch.no_grad()
def encode_init_causals(world_model: CausalWorldModel, image: torch.Tensor) -> np.ndarray:
    # GridWorld AE expects images in [-1, 1]; plan tensors are often in [0, 1].
    if image.min().item() >= -0.5:
        image = (image * 2.0) - 1.0
    latents = world_model.crl_model.autoencoder.encoder(image[None].to(world_model.device))
    latents, _ = world_model.crl_model.flow.forward(latents)
    causals = world_model.causal_mapper(latents)
    return causals_list_to_array(causals)


@torch.no_grad()
def causals_from_state_latents(world_model: CausalWorldModel, latents: torch.Tensor) -> np.ndarray:
    causals = world_model.causal_mapper(latents)
    return causals_list_to_array(causals)


@torch.no_grad()
def rollout_predicted_causals(world_model: CausalWorldModel, sample: dict) -> np.ndarray:
    """
    Open-loop GT-action rollout → predicted causal sequence (T, C).

    Index 0: encode image₀ → mapper. Later indices: transition + mapper.
    """
    images = sample['images']
    actions = sample['actions']
    T = sample['gt_causals'].shape[0]
    if len(actions) != T - 1:
        raise ValueError(
            f'Expected T-1 actions for T causal frames; got T={T}, n_actions={len(actions)}'
        )

    pred = [encode_init_causals(world_model, images[0])]
    state = GWState(step_idx=0, image=images[0], description=sample['states'][0], latents=None)
    for action in actions:
        state, _ = world_model.step(state, action)
        pred.append(causals_from_state_latents(world_model, state.latents))
    return np.stack(pred, axis=0)


def score_trajectory_metrics(pred_causals, gt_causals, keys, metrics):
    """Run trajectory metrics (HSD/nDTW) on continuous and categorical packs."""
    packs = build_trajectory_packs(pred_causals, gt_causals, keys)
    flat = {}
    for group_name, pack in packs.items():
        for metric in metrics:
            if not pack['gt']:
                flat[f'{metric.name}_{group_name}_distance'] = float('nan')
                flat[f'{metric.name}_{group_name}_score'] = float('nan')
                flat[f'{metric.name}_{group_name}_selected_entity'] = None
                continue
            result = metric.score(
                pack['pred'], pack['gt'], pack['names'], group=group_name
            )
            flat.update(result.as_flat_dict())
    return flat


def score_sequence_metrics(pred_causals, keys, metrics, sample_meta=None):
    """
    Run sequence metrics (rule_consistency) on the predicted causal sequence.

    Returns (flat_csv_row, detail_records) where detail_records is a list of
    per-metric payloads that should be written to a separate JSON file
    (exact rule violations, not just counts).
    """
    flat = {}
    details = []
    for metric in metrics:
        flat.update(metric.score_causal_sequence(pred_causals, keys))
        if getattr(metric, 'last_result', None) is not None:
            details.append({
                'metric': metric.name,
                'sample': sample_meta or {},
                'totals': metric.last_result.get('totals', {}),
                'violations_total': metric.last_result.get('violations_total', 0),
                'violations': metric.last_result.get('violations', []),
                'per_step': [
                    {k: s[k] for k in s if k != 'events'}
                    for s in metric.last_result.get('per_step', [])
                ],
            })
    return flat, details


def _json_safe(obj):
    """Convert numpy / tuples so json.dump never silently loses structure."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def build_rule_violations_payload(n_value, mode_tag, violation_details):
    """
    Human-first violation report.

    Primary field is ``events``: one flat list of every exact violation with
    sample_idx / step / rule / message / positions. Samples with zero
    violations are omitted from the nested section.
    """
    from metrics.rule_consistency import RULE_DEFINITIONS, RULE_NAMES

    events = []
    samples_with = []
    counts_by_rule = {r: 0 for r in RULE_NAMES}

    for rec in violation_details:
        sample = dict(rec.get('sample') or {})
        # Drop null uid noise; sample_idx is the join key.
        if sample.get('uid') is None:
            sample.pop('uid', None)
        viols = list(rec.get('violations') or [])
        for ev in viols:
            rule = ev.get('rule')
            if rule in counts_by_rule:
                counts_by_rule[rule] += 1
            events.append(_json_safe({
                **sample,
                'rule': ev.get('rule'),
                'message': ev.get('message'),
                'step': ev.get('step'),
                'vehicle': ev.get('vehicle'),
                'light': ev.get('light'),
                'observed_dy': ev.get('observed_dy', ev.get('dy_cells')),
                'expected': ev.get('expected', ev.get('expected_dy', ev.get('expected_toward_delta_y'))),
                'vehicle_xy_t': ev.get('vehicle_xy_t'),
                'vehicle_xy_tp1': ev.get('vehicle_xy_tp1'),
                'light_xy': ev.get('light_xy'),
                'light_state': ev.get('light_state'),
                'toward_delta_y': ev.get('toward_delta_y'),
                'next_cell': ev.get('next_cell'),
                'path_status': ev.get('path_status'),
                'obstacle_xy': ev.get('obstacle_xy'),
                'rule_definition': ev.get('rule_definition'),
            }))
        if int(rec.get('violations_total') or 0) > 0 or viols:
            samples_with.append(_json_safe({
                'sample': sample,
                'totals': rec.get('totals', {}),
                'violations_total': rec.get('violations_total', len(viols)),
                'violations': viols,
                'per_step': rec.get('per_step', []),
            }))

    return {
        'N': n_value,
        'world_model': mode_tag,
        'n_samples_scored': len(violation_details),
        'n_samples_with_violations': len(samples_with),
        'n_violation_events': len(events),
        'counts_by_rule': counts_by_rule,
        'rule_definitions': RULE_DEFINITIONS,
        # Read this first — one row per exact violation.
        'events': events,
        'samples_with_violations': samples_with,
    }


def evaluate_n_step(
    world_model,
    dataset,
    keys=None,
    metrics=None,
    use_causal_rollout=False,
    epsilon=0.07,
    ignore_obstacles=True,
    attack='none',
    attack_eps=8.0,
    attack_alpha=1.0,
    attack_steps=20,
    attack_noise_mode='corner',
    attack_seed=None,
):
    """
    N-step final-state accuracy, optionally plus modular trajectory metrics.

    Trajectory metrics (e.g. HSD) require ``use_causal_rollout=True`` (CWM/NCWM)
    so predictions come from causal-mapper outputs, not language parsing.
    When enabled, predicted causals are collected in the **same** open-loop
    rollout used for n-step accuracy (no second pass).

    ``ignore_obstacles`` defaults to True so n-step PASS/FAIL matches RAP
    planning success (obstacle position not scored).

    Image attacks corrupt only the conditioning frame ``images[0]`` before
    rollout. GT targets stay clean.
    """
    metrics = metrics or []
    successful, total = 0, 0
    n_step_results = []
    violation_details = []  # exact rule events, written to a separate JSON
    attack = (attack or 'none').lower()
    pbar = tqdm(enumerate(dataset), total=len(dataset), desc='Evaluating samples')
    for idx, sample in pbar:
        images = sample['images']
        states = sample['states']
        plan = sample['plan'].split('\n')
        plan = [action for action in plan if action and action != '[PLAN END]']
        # Prefer explicit action list from loader when present (same content).
        actions = sample.get('actions') or plan
        first_action = actions[0] if actions else ''

        init_image = images[0]
        if attack != 'none':
            # Per-sample seed so re-runs are comparable.
            seed = None if attack_seed is None else int(attack_seed) + int(idx)
            init_image = attack_conditioning_frame(
                init_image,
                attack,
                world_model=world_model,
                eps_255=attack_eps,
                alpha_255=attack_alpha,
                n_steps=attack_steps,
                noise_mode=attack_noise_mode,
                seed=seed,
                device=getattr(world_model, 'device', None),
            )

        world_model.example = sample
        current_state = GWState(step_idx=0, image=init_image, description=states[0], latents=None)
        percentage = None
        next_state = current_state

        collect_causals = (
            use_causal_rollout and bool(metrics) and keys is not None and 'gt_causals' in sample
            and isinstance(world_model, CausalWorldModel)
        )
        pred_causals_list = None
        if collect_causals:
            pred_causals_list = [encode_init_causals(world_model, init_image)]

        for step_idx, action in enumerate(actions):
            next_state, info = world_model.step(current_state, action)
            percentage = info['goal_reached'][1]
            current_state = next_state
            if collect_causals:
                pred_causals_list.append(
                    causals_from_state_latents(world_model, next_state.latents)
                )

        actual_causals = states[-1]
        predicted_causals = next_state.description
        try:
            n_step_success = compare_gridworld_states(
                actual_causals,
                predicted_causals,
                epsilon=epsilon,
                ignore_obstacles=ignore_obstacles,
            )
        except Exception:
            n_step_success = False

        total, successful = total + 1, successful + int(n_step_success)
        row = {
            'sample_idx': idx,
            'n_step_success': n_step_success,
            'action': first_action,
            'percentage': percentage,
            'attack': attack,
        }

        if collect_causals:
            try:
                pred_seq = np.stack(pred_causals_list, axis=0)
                gt_seq = sample['gt_causals']
                if pred_seq.shape[0] != gt_seq.shape[0]:
                    raise ValueError(
                        f'Pred/GT length mismatch: pred T={pred_seq.shape[0]} '
                        f'gt T={gt_seq.shape[0]} (n_actions={len(actions)})'
                    )
                traj_metrics, seq_metrics = split_metrics(metrics)
                if traj_metrics:
                    row.update(
                        score_trajectory_metrics(pred_seq, gt_seq, keys, traj_metrics)
                    )
                if seq_metrics:
                    flat, details = score_sequence_metrics(
                        pred_seq,
                        keys,
                        seq_metrics,
                        sample_meta={
                            'sample_idx': idx,
                            'uid': sample.get('uid'),
                            'n_actions': len(actions),
                        },
                    )
                    row.update(flat)
                    violation_details.extend(details)
            except Exception as exc:
                row['metric_error'] = str(exc)

        n_step_results.append(row)
        pbar.set_postfix({'n_step_success': n_step_success, 'percentage': successful / total})

    return n_step_results, violation_details



def parse_args():
    parser = argparse.ArgumentParser(
        description='Gridworld n-step causal inference evaluation.'
    )
    parser.add_argument('--world_model', type=str, choices=['cwm', 'ncwm', 'lm'], default=None,
                        help="Which world model to roll out: 'cwm', 'ncwm', or 'lm'.")
    parser.add_argument('--use_cwm', action='store_true',
                        help='Alias for --world_model cwm.')
    parser.add_argument('--use_ncwm', action='store_true',
                        help='Alias for --world_model ncwm.')
    parser.add_argument('--use_lm_model', action='store_true',
                        help='Alias for --world_model lm.')
    parser.add_argument('--N_values', type=int, nargs='+', default=[1, 2, 4],
                        help='Trajectory lengths to evaluate.')
    parser.add_argument('--crl_model_path', type=str,
                        default=os.path.join(REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt'),
                        help='Path to gridworld BISCUIT checkpoint.')
    parser.add_argument('--ncwm_model_path', type=str, default=None,
                        help='NCWM checkpoint, required for --world_model ncwm / --use_ncwm.')
    parser.add_argument('--dense_mapper_path', type=str, default=None,
                        help='Dense readout from ncwm_mappers.py, required for NCWM.')
    parser.add_argument(
        '--ncwm_model_type', type=str, default='auto',
        choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'],
        help="NCWM second stage: identity (IdentityFlow), flow (NF), vae (NCWM-VAE), "
             "or auto (read from checkpoint). Aliases: ncwm=identity/flow class, ncwm_vae=vae.",
    )
    parser.add_argument('--autoencoder_path', type=str,
                        default=os.path.join(REPO_ROOT, 'pretrained_models', 'AE_gridworld', 'AE_40l_64hid.ckpt'),
                        help='Path to AE_40l_64hid.ckpt (or equivalent AE checkpoint).')
    parser.add_argument('--causal_mapper_path', type=str,
                        default=os.path.join(REPO_ROOT, 'causal_mappers_outputs_gridworld',
                                             'causal_encoders_gridworld.pt'),
                        help='Path to causal_encoders_gridworld.pt')
    parser.add_argument('--tokenizer_path', type=str,
                        default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--nl_model_path', type=str, default=None)
    parser.add_argument('--config_path', type=str,
                        default=os.path.join(SCRIPT_DIR, 'val_metadata.json'),
                        help='Path to val_metadata.json')
    # Alias kept for older scripts / docs.
    parser.add_argument('--config_file', type=str, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory with step_N*.pth files. If omitted, tries '
                             'examples/gridworld/data_s{N}_100/ then examples/gridworld/data/.')
    parser.add_argument('--prompt_dir', type=str, default=os.path.join(SCRIPT_DIR, 'prompts'))
    parser.add_argument('--output_dir', type=str, default=SCRIPT_DIR)
    parser.add_argument('--exllamav2_model_dir', type=str, default=None,
                        help='Required when --world_model lm / --use_lm_model is set.')
    parser.add_argument('--exllamav2_lora_dir', type=str, default=None)
    parser.add_argument('--exllamav2_mem_map', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--epsilon', type=float, default=0.07,
                        help='Tolerance for numeric causal variable comparison.')
    parser.add_argument(
        '--ignore_obstacles',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Ignore obstacle position in n-step success (default: True, '
             'same as RAP / goal_check). Use --no-ignore_obstacles to score them.',
    )
    parser.add_argument(
        '--metrics',
        type=str,
        nargs='*',
        default=['hsd', 'ndtw', 'rule_consistency', 'hamming'],
        help="Causal-variable metrics (modular). "
             "Default: hsd ndtw rule_consistency hamming. "
             "Use '--metrics' with no names to disable. "
             "n-step accuracy is always computed. "
             "Available: hsd, ndtw, rule_consistency, hamming.",
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Re-run even if n_step_accuracies / trajectory_metrics JSON '
             'already contain this N (overwrite).',
    )
    # --- image attacks (see attacks.py; FGSM = 1-step PGD) ---
    parser.add_argument(
        '--attack',
        type=str,
        choices=list(ATTACK_TYPES),
        default='none',
        help="Conditioning-frame attack: 'none', 'random' (random_control), "
             "'pgd' (_pgd_loop), 'fgsm' (_pgd_loop with n_steps=1).",
    )
    parser.add_argument(
        '--attack_eps',
        type=float,
        default=8.0,
        help='L_inf budget in /255 units (converted to [-1,1] as eps/255*2).',
    )
    parser.add_argument(
        '--attack_alpha',
        type=float,
        default=1.0,
        help='PGD step size in /255 units (ignored for fgsm, which uses alpha=eps).',
    )
    parser.add_argument(
        '--attack_steps',
        type=int,
        default=20,
        help='PGD iterations (fgsm forces 1).',
    )
    parser.add_argument(
        '--attack_noise_mode',
        type=str,
        choices=['corner', 'uniform'],
        default='corner',
        help="random_control mode: 'corner' (driving) or 'uniform' (surgical).",
    )
    parser.add_argument(
        '--attack_seed',
        type=int,
        default=0,
        help='Base seed for attack RNG (per-sample seed = attack_seed + sample_idx).',
    )
    return parser.parse_args()


def resolve_world_model_kind(args) -> str:
    """Return 'cwm' | 'ncwm' | 'lm' from --world_model / --use_* flags."""
    selected = []
    if args.world_model:
        selected.append(args.world_model)
    if args.use_cwm:
        selected.append('cwm')
    if args.use_ncwm:
        selected.append('ncwm')
    if args.use_lm_model:
        selected.append('lm')
    unique = list(dict.fromkeys(selected))
    if len(unique) > 1:
        raise ValueError(
            f'Conflicting world-model flags: {unique}. '
            'Use one of --world_model / --use_cwm / --use_ncwm / --use_lm_model.'
        )
    return unique[0] if unique else 'cwm'


def resolve_step_data_path(n_value: int, data_dir: str | None) -> str | None:
    """Find step_N trajectory file under data_dir or data_s{N}_100/."""
    names = [
        f'step_{n_value}_CIeval.pth',
        f'step_{n_value}.pth',
        f'step_{n_value}_ws.pth',
    ]
    dirs = []
    if data_dir:
        dirs.append(data_dir)
    dirs.append(os.path.join(SCRIPT_DIR, f'data_s{n_value}_100'))
    dirs.append(os.path.join(SCRIPT_DIR, 'data'))

    tried = []
    for d in dirs:
        for name in names:
            path = os.path.join(d, name)
            tried.append(path)
            if os.path.isfile(path):
                return path
    print(f'Skipping N={n_value}: no data file found. Tried:')
    for path in tried:
        print(f'  - {path}')
    return None


def _summarize_metric_columns(df: pd.DataFrame) -> dict:
    summary = {}
    for col in df.columns:
        if col.endswith('_json'):
            continue
        if not (
            col.endswith('_score')
            or col.endswith('_distance')
            or col.endswith('_total')
            or col.endswith('_mean')
            or col.endswith('_per_step_mean')
        ):
            continue
        series = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) == 0:
            summary[col] = None
        else:
            summary[col] = {
                'mean': float(series.mean()),
                'median': float(series.median()),
                'n': int(len(series)),
            }
    return summary


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    config_path = args.config_file or args.config_path
    wm_kind = resolve_world_model_kind(args)

    with open(config_path, 'r') as f:
        config = json.load(f)

    metric_names = list(args.metrics) if args.metrics is not None else []
    metrics = build_metrics(metric_names, config=config)
    if wm_kind == 'lm' and metrics:
        print(
            'Warning: trajectory / rule metrics need causal-mapper rollouts; '
            'disabled for --world_model lm. n-step accuracy still runs.'
        )
        metrics = []

    if metrics:
        print(f'Metrics enabled: {[m.name for m in metrics]} '
              f'(see metrics/ADAPTATIONS_*.md; rule_consistency uses fixed layout priors)')
    else:
        print('Extra metrics disabled; only n-step accuracy.')

    base_model = None
    crl_model = causal_mapper = nl_model = tokenizer = None
    mode_tag = wm_kind

    if wm_kind == 'lm':
        if args.exllamav2_model_dir is None:
            raise ValueError('--exllamav2_model_dir is required for --world_model lm.')
        from reasoners.lm import ExLlamaV2Model
        base_model = ExLlamaV2Model(
            args.exllamav2_model_dir,
            args.exllamav2_lora_dir,
            mem_map=args.exllamav2_mem_map,
            max_batch_size=1,
            max_new_tokens=200,
            max_seq_length=3072,
        )
    elif wm_kind == 'ncwm':
        if args.ncwm_model_path is None or args.dense_mapper_path is None:
            raise ValueError('--use_ncwm / --world_model ncwm requires --ncwm_model_path and --dense_mapper_path.')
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
    else:
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
            args.crl_model_path,
            args.autoencoder_path,
            args.causal_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
        )

    atk_tag = attack_tag(
        args.attack,
        eps_255=args.attack_eps,
        alpha_255=args.attack_alpha,
        n_steps=args.attack_steps,
        noise_mode=args.attack_noise_mode,
    )
    result_stem = mode_tag if args.attack == 'none' else f'{mode_tag}_{atk_tag}'
    results_json = os.path.join(args.output_dir, f'n_step_accuracies_{result_stem}.json')
    metrics_summary_json = os.path.join(args.output_dir, f'trajectory_metrics_{result_stem}.json')
    print(f'Output dir: {os.path.abspath(args.output_dir)}')
    print(f'Attack: {args.attack} (tag={atk_tag})')
    if args.attack != 'none':
        print(
            f'  eps={args.attack_eps}/255  alpha={args.attack_alpha}/255  '
            f'steps={args.attack_steps}  noise_mode={args.attack_noise_mode}  '
            f'seed={args.attack_seed}'
        )
        if args.attack == 'fgsm':
            print(
                '  NOTE: fgsm uses _pgd_loop with n_steps=1, alpha=eps '
                '(random start inside the L_inf ball).'
            )
    print(f'Will write: {os.path.abspath(results_json)}')
    print(f'Will write: {os.path.abspath(metrics_summary_json)}')
    print(f'Will also write alias: '
          f'{os.path.abspath(os.path.join(args.output_dir, "trajectory_metrics.json"))}')

    n_step_accuracies = {}
    if os.path.exists(results_json):
        with open(results_json, 'r') as f:
            n_step_accuracies = json.load(f)

    metrics_summary = {}
    if os.path.exists(metrics_summary_json):
        with open(metrics_summary_json, 'r') as f:
            metrics_summary = json.load(f)

    for n_value in args.N_values:
        n_key = str(n_value)
        # Re-run if metrics were requested and summary missing for this N,
        # even if n-step accuracy was already cached.
        need_n_step = args.force or (n_key not in n_step_accuracies)
        need_metrics = bool(metrics) and (args.force or n_key not in metrics_summary)
        if not need_n_step and not need_metrics:
            print(f"Skipping N={n_value} (already in {results_json}"
                  + (f" / {metrics_summary_json}" if metrics else '') + '). '
                  'Pass --force to recompute.')
            continue

        data_path = resolve_step_data_path(n_value, args.data_dir)
        if data_path is None:
            continue
        print(f'N={n_value}: using data {data_path}')

        prompt_path = os.path.join(args.prompt_dir, f'prompt_{n_value}step.json')
        depth_limit = n_value + 2
        keys = None
        if wm_kind == 'lm':
            if not os.path.isfile(prompt_path):
                raise FileNotFoundError(f"Prompt file required for LM baseline: {prompt_path}")
            with open(prompt_path) as f:
                prompt = json.load(f)
            world_model = LMWorldModel(
                lm_model=base_model,
                prompt=prompt,
                device=args.device,
                max_steps=depth_limit,
            )
            dataset = gw_utils.load_gridworld(
                data_path, config_path, return_intermediate=True
            )
        elif wm_kind == 'ncwm':
            world_model = NonCausalWorldModel(
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, config_path,
            )
            dataset, keys = load_gridworld_with_causals(data_path, config_path)
        else:
            world_model = CausalWorldModel(
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, config_path,
            )
            dataset, keys = load_gridworld_with_causals(data_path, config_path)

        if args.attack != 'none' and wm_kind == 'lm':
            raise ValueError(
                f"--attack {args.attack} needs CWM/NCWM (image encoder). "
                "LM baseline has no image conditioning surface for these attacks."
            )

        n_step_results, violation_details = evaluate_n_step(
            world_model,
            dataset,
            keys=keys,
            metrics=metrics,
            use_causal_rollout=(wm_kind != 'lm' and bool(metrics)),
            epsilon=args.epsilon,
            ignore_obstacles=args.ignore_obstacles,
            attack=args.attack,
            attack_eps=args.attack_eps,
            attack_alpha=args.attack_alpha,
            attack_steps=args.attack_steps,
            attack_noise_mode=args.attack_noise_mode,
            attack_seed=args.attack_seed,
        )
        n_step_results_df = pd.DataFrame(n_step_results)
        n_step_accuracy = float(n_step_results_df['n_step_success'].mean())
        n_step_accuracies[n_key] = n_step_accuracy

        with open(results_json, 'w') as f:
            json.dump(n_step_accuracies, f, indent=2)

        csv_path = os.path.join(args.output_dir, f'{n_value}_step_results_df_{result_stem}.csv')
        n_step_results_df.to_csv(csv_path, index=False)
        print(f"N={n_value}: accuracy={n_step_accuracy:.4f}  (saved to {csv_path})")

        violations_path = None
        if violation_details:
            violations_path = os.path.join(
                args.output_dir,
                f'{n_value}_step_rule_violations_detail_{result_stem}.json',
            )
            try:
                detail_payload = build_rule_violations_payload(
                    n_value, mode_tag, violation_details
                )
                with open(violations_path, 'w') as f:
                    json.dump(detail_payload, f, indent=2)
                print(
                    f"N={n_value}: rule violations → {os.path.abspath(violations_path)} "
                    f"({detail_payload['n_violation_events']} events; "
                    f"open the top-level 'events' list)"
                )
            except Exception as exc:
                print(
                    f"N={n_value}: WARNING failed to write rule violations JSON "
                    f"({exc}); continuing with trajectory metrics summary."
                )
                violations_path = None

        if metrics:
            metrics_summary[n_key] = {
                'N': n_value,
                'n_samples': int(len(n_step_results_df)),
                'n_step_accuracy': n_step_accuracy,
                'world_model': mode_tag,
                'attack': args.attack,
                'attack_tag': atk_tag,
                'attack_eps': args.attack_eps,
                'attack_alpha': args.attack_alpha,
                'attack_steps': args.attack_steps,
                'attack_noise_mode': args.attack_noise_mode,
                'columns': _summarize_metric_columns(n_step_results_df),
                'csv': os.path.abspath(csv_path),
                'rule_violations_detail_json': (
                    os.path.abspath(violations_path) if violations_path else None
                ),
                'note': 'HSD/nDTW/rule counts summarized in columns; '
                        'exact rule events in rule_violations_detail_json '
                        "(see top-level 'events'). "
                        'See metrics/ADAPTATIONS_RULE_CONSISTENCY.md',
            }
            # Primary name includes mode/attack tag; also write a stable alias.
            for out_name in (
                f'trajectory_metrics_{result_stem}.json',
                'trajectory_metrics.json',
            ):
                out_path = os.path.join(args.output_dir, out_name)
                with open(out_path, 'w') as f:
                    json.dump(metrics_summary, f, indent=2)
            print(
                f"N={n_value}: trajectory metrics → "
                f"{os.path.abspath(metrics_summary_json)} "
                f"(alias: {os.path.abspath(os.path.join(args.output_dir, 'trajectory_metrics.json'))})"
            )

    print(f"Results summary ({mode_tag}): {n_step_accuracies}")
    if metrics:
        print(f"Trajectory metrics file: {os.path.abspath(metrics_summary_json)}")
        print(
            f"Trajectory metrics summary: "
            f"{json.dumps(metrics_summary, indent=2, default=str)}"
        )


if __name__ == '__main__':
    main()
