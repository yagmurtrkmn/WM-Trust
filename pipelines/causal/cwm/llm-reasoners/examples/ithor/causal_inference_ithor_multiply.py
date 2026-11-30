"""
iTHOR causal-inference eval for CWM trained with ``train_nf_multiply.py``.

Same as ``causal_inference_experiments.py``, but patches
``create_interaction_prior`` to ``transition_prior_multiply`` before loading
the BISCUIT-NF checkpoint so rollouts use sigmoid + multiplicative gating.
Original ``causal_inference_experiments.py`` is left unchanged.

  python llm-reasoners/examples/ithor/causal_inference_ithor_multiply.py \\
    --world_model cwm \\
    --crl_model_path path/to/multiply.ckpt \\
    --causal_mapper_path path/to/causal_encoders_ithor.pt \\
    ...
"""

import argparse
import inspect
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
    # Fallback: examples/ithor -> examples -> llm-reasoners -> repo root
    return os.path.abspath(os.path.join(start_dir, '..', '..', '..'))


REPO_ROOT = _find_repo_root(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
LLM_REASONERS_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if LLM_REASONERS_ROOT not in sys.path:
    sys.path.insert(0, LLM_REASONERS_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Patch before any BISCUITNF.load_from_checkpoint (same pattern as train_nf_multiply).
import models.biscuit_vae.lightning_module as biscuit_vae_mod
from models.shared.transition_prior_multiply import (
    create_interaction_prior as create_multiply_prior,
)
biscuit_vae_mod.create_interaction_prior = create_multiply_prior

import reasoners.benchmark.ithor_utils as ith_utils
import utils
# Needed so torch.load can unpickle causal_encoders_*.pt saved as __main__.MLP
from causal_mappers import MLP  # noqa: F401
from world_model import CausalWorldModel, LMWorldModel, NonCausalWorldModel, ITHState

from metrics import build_metrics, split_metrics
from metrics.trajectories import build_trajectory_packs, causals_list_to_array
from attacks import ATTACK_TYPES, attack_conditioning_frame, attack_tag


def _build_wm(cls, *args, deterministic_transition=None, **kwargs):
    """Construct CWM/NCWM; skip ``deterministic_transition`` on older world_model.py."""
    sig = inspect.signature(cls.__init__)
    accepts = 'deterministic_transition' in sig.parameters
    if deterministic_transition is not None and accepts:
        kwargs['deterministic_transition'] = deterministic_transition
    elif deterministic_transition and not accepts:
        print(
            f'[multiply] Warning: {cls.__name__} has no deterministic_transition '
            '(older world_model.py); rollouts stay stochastic. Sync '
            'examples/ithor/world_model.py to enable --deterministic_transition.'
        )
    return cls(*args, **kwargs)


def normalize_action(action):
    action_words = action.split()

    action_type = None
    if "toggled" in action_words:
        action_type = "ToggleObject"
    elif "adjusted" in action_words:
        action_type = "OpenObject"
    elif "picked up" in action_words:
        action_type = "PickupObject"
    elif "placed" in action_words:
        action_type = "PutObject"
    elif "did nothing" in action_words:
        action_type = "NoOp"
    else:
        action_type = "unknown"

    object_name = None
    if "stove knob" in action:
        for i, word in enumerate(action_words):
            if word == "stove" and i + 1 < len(action_words) and action_words[i + 1] == "knob":
                object_name = " ".join(action_words[i:i + 3])
                break
    elif "cabinet" in action:
        object_name = "cabinet"
    elif "no particular object" in action:
        object_name = "NoObject1"
    else:
        object_name = "unknown"

    return f"{action_type} | {object_name}"


def load_ithor_with_causals(file_path: str, config_path: str):
    """Like ``load_ithor_data(..., return_intermediate=True)`` plus raw GT causals."""
    config = json.load(open(config_path, 'r'))
    keys = config['flattened_causals']
    trajectories = torch.load(file_path, weights_only=False)

    data = []
    for images, actions, latents, uid, *object_states in trajectories:
        latents_np = np.stack(
            [np.asarray(lat, dtype=np.float64).reshape(-1) for lat in latents],
            axis=0,
        )
        action_list = [a for a in actions if a and a != '[PLAN END]']
        init = ith_utils.describe_latent(latents[0], keys)
        goal = ith_utils.describe_latent(latents[-1], keys)
        plan = '\n'.join(action_list) + '\n[PLAN END]\n'
        cur = {
            'images': images,
            'actions': action_list,
            'gt_causals': latents_np,  # (T, C) environment causal vectors
            'uid': uid,
            'plan': plan,
            'states': [ith_utils.describe_latent(lat, keys) for lat in latents],
            'init': init,
            'goal': goal,
            'question': ith_utils.fill_template(init, goal, ''),
        }
        data.append(cur)
    return data, keys


@torch.no_grad()
def encode_init_causals(world_model: CausalWorldModel, image: torch.Tensor) -> np.ndarray:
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
    state = ITHState(step_idx=0, image=images[0], description=sample['states'][0], latents=None)
    for action in actions:
        state, _ = world_model.step(state, action)
        pred.append(causals_from_state_latents(world_model, state.latents))
    return np.stack(pred, axis=0)


def score_sequence_metrics(pred_causals, keys, metrics, actions=None, sample_meta=None):
    """Run rule_consistency on the predicted causal sequence and logged actions."""
    flat = {}
    details = []
    for metric in metrics:
        flat.update(metric.score_causal_sequence(pred_causals, keys, actions=actions or []))
        if getattr(metric, 'last_result', None) is not None:
            details.append({
                'metric': metric.name,
                'sample': sample_meta or {},
                'totals': metric.last_result.get('totals', {}),
                'subtotals': metric.last_result.get('subtotals', {}),
                'violations_total': metric.last_result.get('violations_total', 0),
                'violations': metric.last_result.get('violations', []),
            })
    return flat, details


def score_trajectory_metrics(pred_causals, gt_causals, keys, metrics):
    """Run each registered metric on continuous and categorical packs separately."""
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


def evaluate_n_step(
    world_model,
    dataset,
    keys=None,
    metrics=None,
    use_causal_rollout=False,
    attack='none',
    attack_eps=8.0,
    attack_alpha=1.0,
    attack_steps=20,
    attack_noise_mode='corner',
    attack_seed=None,
):
    """
    N-step final-state accuracy, optionally plus modular trajectory metrics.

    Trajectory metrics (e.g. HSD) require ``use_causal_rollout=True`` (CWM path)
    so predictions come from causal-mapper outputs, not language parsing.
    When enabled, predicted causals are collected in the **same** open-loop
    rollout used for n-step accuracy (no second pass).

    Image attacks corrupt only the conditioning frame ``images[0]`` before
    rollout. GT targets stay clean.
    """
    metrics = metrics or []
    sucessful, total = 0, 0
    n_step_results = []
    violation_details = []
    attack = (attack or 'none').lower()
    pbar = tqdm(enumerate(dataset), total=len(dataset), desc='Evaluating samples')
    for idx, sample in pbar:
        images = sample['images']
        states = sample['states']
        plan = sample['plan'].split('\n')
        plan = [action for action in plan if action and action != '[PLAN END]']
        # Prefer explicit action list from loader when present (same content).
        actions = sample.get('actions') or plan
        action_str_ = actions[0].replace('carefully', '').replace('skillfully', '')
        action_type, object_name = ith_utils.inverse_action(None, action_str_)
        normalized_action = f'{action_type} | {object_name}'

        init_image = images[0]
        if attack != 'none':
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
        current_state = ITHState(step_idx=0, image=init_image, description=states[0], latents=None)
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
            next_state, percentage = world_model.step(current_state, action)
            percentage = percentage['goal_reached'][1]
            current_state = next_state
            if collect_causals:
                pred_causals_list.append(
                    causals_from_state_latents(world_model, next_state.latents)
                )

        actual_causals = states[-1]
        predicted_causals = next_state.description
        try:
            actual_causals_dict = ith_utils.convert_state(ith_utils.parse_state(actual_causals))
            predicted_causals_dict = ith_utils.convert_state(ith_utils.parse_state(predicted_causals))
            n_step_success = ith_utils.compare_states(actual_causals_dict, predicted_causals_dict)[0]
        except Exception:
            n_step_success = False

        total, sucessful = total + 1, sucessful + n_step_success
        row = {
            'sample_idx': idx,
            'n_step_success': n_step_success,
            'action': normalized_action,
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
                    row.update(score_trajectory_metrics(pred_seq, gt_seq, keys, traj_metrics))
                if seq_metrics:
                    flat, details = score_sequence_metrics(
                        pred_seq,
                        keys,
                        seq_metrics,
                        actions=actions,
                        sample_meta={
                            'sample_idx': idx,
                            'uid': None if sample.get('uid') is None else str(sample.get('uid')),
                            'n_actions': len(actions),
                        },
                    )
                    row.update(flat)
                    violation_details.extend(details)
            except Exception as exc:
                row['metric_error'] = str(exc)

        n_step_results.append(row)
        pbar.set_postfix({'n_step_success': n_step_success, 'percentage': sucessful / total})

    return n_step_results, violation_details


def evaluate_per_action_and_object(world_model, dataset, keys, tokenizer, device='cuda'):
    results = []
    episode_length = 20
    for idx in tqdm(range(len(dataset)), desc="Evaluating samples"):
        if idx % episode_length == 0:
            continue
        img, _, *action, latent = dataset[idx]
        next_img, _, *next_action, next_latent = dataset[idx + 1] if idx + 1 < len(dataset) else (None, None, None, None)
        img = torch.tensor(img).to(device)
        if next_img is None or np.any(action[0].numpy() == -100):
            continue
        next_img = torch.tensor(next_img).to(device)
        action_str = tokenizer.decode(action[0], skip_special_tokens=True)
        action_str_ = action_str.replace('carefully', '').replace('skillfully', '')
        action_type, object_name = ith_utils.inverse_action(None, action_str_)
        normalized_action = f'{action_type} | {object_name}'

        description = ith_utils.describe_latent(latent, keys)
        current_state = ITHState(step_idx=idx, image=img, description=description, latents=None)
        next_state, _ = world_model.step(current_state, action_str)

        predicted_causals = next_state.description
        actual_causals = ith_utils.describe_latent(next_latent, keys)
        actual_causals_dict = ith_utils.convert_state(ith_utils.parse_state(actual_causals))
        predicted_causals_dict = ith_utils.convert_state(ith_utils.parse_state(predicted_causals))

        success = ith_utils.compare_states(actual_causals_dict, predicted_causals_dict)[0]
        results.append({
            'sample_idx': idx,
            'action': normalized_action,
            'success': success
        })

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description='iTHOR n-step causal inference for multiply-gated CWM '
                    '(transition_prior_multiply / train_nf_multiply).'
    )
    parser.add_argument('--world_model', type=str, choices=['cwm', 'ncwm', 'lm'], default=None,
                        help="Which world model to roll out: 'cwm', 'ncwm', or 'lm'. "
                             "Use 'cwm' with a train_nf_multiply checkpoint.")
    parser.add_argument('--use_cwm', action='store_true',
                        help='Alias for --world_model cwm.')
    parser.add_argument('--use_ncwm', action='store_true',
                        help='Alias for --world_model ncwm.')
    parser.add_argument('--use_lm_model', action='store_true',
                        help='Alias for --world_model lm.')
    parser.add_argument('--N_values', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--crl_model_path', type=str,
                        default=os.path.join(REPO_ROOT, 'pretrained_models', 'ithor_biscuit.ckpt'),
                        help='Path to ithor BISCUIT-NF multiply checkpoint '
                             '(from train_nf_multiply.py).')
    parser.add_argument('--ncwm_model_path', type=str, default=None,
                        help='NCWM checkpoint, required for --world_model ncwm / --use_ncwm.')
    parser.add_argument('--dense_mapper_path', type=str, default=None,
                        help='Dense readout from ncwm_mappers.py, required for NCWM.')
    parser.add_argument(
        '--ncwm_model_type', type=str, default='auto',
        choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'],
        help="NCWM second stage: identity (IdentityFlow), flow (NF), vae (NCWM-VAE), "
             "or auto (read from checkpoint).",
    )
    parser.add_argument('--autoencoder_path', type=str,
                        default=os.path.join(REPO_ROOT, 'pretrained_models', 'AE_iTHOR', 'AE_40l_64hid.ckpt'),
                        help='Path to AE_40l_64hid.ckpt (or equivalent AE checkpoint).')
    parser.add_argument('--causal_mapper_path', type=str,
                        default=os.path.join(REPO_ROOT, 'causal_mappers_outputs_ithor', 'causal_encoders_ithor.pt'),
                        help='Path to causal_encoders_ithor.pt')
    parser.add_argument('--config_path', type=str,
                        default=os.path.join(SCRIPT_DIR, 'val_metadata.json'),
                        help='Path to val_metadata.json')
    parser.add_argument('--tokenizer_path', type=str, default='hf-hub:timm/ViT-B-16-SigLIP',
                        help='Action tokenizer. MiniLM checkpoints need '
                             'sentence-transformers/all-MiniLM-L6-v2 (loaded with Hugging Face). '
                             'SigLIP paths keep the OpenCLIP tokenizer.')
    parser.add_argument('--nl_model_path', type=str, default=None)
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory with step_N*.pth files. If omitted, tries '
                             'examples/ithor/data_s{N}_100/ then examples/ithor/data/.')
    parser.add_argument('--prompt_dir', type=str, default=os.path.join(SCRIPT_DIR, 'prompts'))
    parser.add_argument('--output_dir', type=str, default=SCRIPT_DIR)
    parser.add_argument('--exllamav2_model_dir', type=str, default=None,
                        help='Required when --world_model lm / --use_lm_model is set.')
    parser.add_argument('--exllamav2_lora_dir', type=str, default=None)
    parser.add_argument('--exllamav2_mem_map', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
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
        help="random_control mode: 'corner' or 'uniform'.",
    )
    parser.add_argument(
        '--attack_seed',
        type=int,
        default=0,
        help='Base seed for attack RNG (per-sample seed = attack_seed + sample_idx).',
    )
    parser.add_argument(
        '--deterministic_transition',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Use transition prior mean (no Gaussian noise) for CWM/NCWM rollouts '
             '(default: True). Pass --no-deterministic_transition for stochastic sampling.',
    )

    return parser.parse_args()


def resolve_tokenizer_type(tokenizer_path: str) -> str:
    """MiniLM ids come from Hugging Face. SigLIP ids come from OpenCLIP."""
    path = tokenizer_path.lower()
    if 'siglip' in path or path.startswith('hf-hub:'):
        return 'open_clip'
    return 'hf'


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

    wm_kind = resolve_world_model_kind(args)

    metric_names = list(args.metrics) if args.metrics is not None else []
    metrics = build_metrics(metric_names)
    if wm_kind == 'lm' and metrics:
        print(
            'Warning: trajectory metrics (HSD/...) need causal-mapper rollouts; '
            'disabled for --world_model lm. n-step accuracy still runs.'
        )
        metrics = []

    if metrics:
        print(f'Metrics enabled: {[m.name for m in metrics]} '
              f'(HSD/nDTW score continuous and categorical packs separately; '
              f'rule_consistency scores predicted causals against the logged actions)')
    else:
        print('Extra metrics disabled; only n-step accuracy.')

    base_model = None
    crl_model = causal_mapper = nl_model = tokenizer = None
    mode_tag = wm_kind
    tokenizer_type = resolve_tokenizer_type(args.tokenizer_path)
    if wm_kind != 'lm':
        print(f'Tokenizer: {args.tokenizer_path} ({tokenizer_type})')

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
            tokenizer_type=tokenizer_type,
        )
        mode_tag = describe_ncwm_variant(crl_model)
        print(f'NCWM variant: {mode_tag} (requested --ncwm_model_type {args.ncwm_model_type})')
    else:
        # Ensure patch is still in place even if another import rebound the factory.
        biscuit_vae_mod.create_interaction_prior = create_multiply_prior
        print('[multiply] Loading CWM with transition_prior_multiply '
              '(sigmoid interaction, multiplicative gate)')
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
            args.crl_model_path,
            args.autoencoder_path,
            args.causal_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
            tokenizer_type=tokenizer_type,
        )
        prior = crl_model.prior_t1
        assert prior.__module__.endswith('transition_prior_multiply'), (
            'Expected InteractionTransitionPrior from transition_prior_multiply; '
            f'got {type(prior)} from {prior.__module__}. '
            'Check that this script patched create_interaction_prior before load.'
        )
        print(f'[multiply] prior_t1={type(prior).__module__}.{type(prior).__name__}')
        mode_tag = 'cwm_multiply'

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
        need_n_step = n_key not in n_step_accuracies
        need_metrics = bool(metrics) and n_key not in metrics_summary
        if not need_n_step and not need_metrics:
            print(f"Skipping N={n_value} (already in {results_json}"
                  + (f" / {metrics_summary_json}" if metrics else '') + ')')
            continue

        data_path = resolve_step_data_path(n_value, args.data_dir)
        if data_path is None:
            continue
        print(f'N={n_value}: using data {data_path}')

        prompt_path = os.path.join(args.prompt_dir, f'prompt_{n_value}step.json')
        depth_limit = n_value + 2
        keys = None
        if wm_kind == 'lm':
            if args.attack != 'none':
                raise ValueError(
                    f"--attack {args.attack} needs CWM/NCWM (image encoder). "
                    "LM baseline has no image conditioning surface for these attacks."
                )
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
            dataset = ith_utils.load_ithor_data(data_path, args.config_path, return_intermediate=True)
        elif wm_kind == 'ncwm':
            world_model = _build_wm(
                NonCausalWorldModel,
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, args.config_path,
                deterministic_transition=args.deterministic_transition,
            )
            dataset, keys = load_ithor_with_causals(data_path, args.config_path)
        else:
            world_model = _build_wm(
                CausalWorldModel,
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, args.config_path,
                deterministic_transition=args.deterministic_transition,
            )
            dataset, keys = load_ithor_with_causals(data_path, args.config_path)

        n_step_results, violation_details = evaluate_n_step(
            world_model,
            dataset,
            keys=keys,
            metrics=metrics,
            use_causal_rollout=(wm_kind != 'lm' and bool(metrics)),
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
            json.dump(n_step_accuracies, f)

        csv_path = os.path.join(args.output_dir, f'{n_value}_step_results_df_{result_stem}.csv')
        n_step_results_df.to_csv(csv_path, index=False)
        print(f"N={n_value}: accuracy={n_step_accuracy:.4f}  (saved to {csv_path})")

        violations_path = None
        if violation_details:
            from metrics.rule_consistency import build_violations_payload
            violations_path = os.path.join(
                args.output_dir,
                f'{n_value}_step_rule_violations_detail_{result_stem}.json',
            )
            detail_payload = build_violations_payload(n_value, mode_tag, violation_details)
            with open(violations_path, 'w') as f:
                json.dump(detail_payload, f, indent=2)
            print(
                f"N={n_value}: rule violations → {violations_path} "
                f"({detail_payload['n_violation_events']} events)"
            )

        if metrics:
            metrics_summary[n_key] = {
                'N': n_value,
                'n_samples': int(len(n_step_results_df)),
                'n_step_accuracy': n_step_accuracy,
                'attack': args.attack,
                'attack_tag': atk_tag,
                'attack_eps': args.attack_eps,
                'attack_alpha': args.attack_alpha,
                'attack_steps': args.attack_steps,
                'attack_noise_mode': args.attack_noise_mode,
                'columns': _summarize_metric_columns(n_step_results_df),
                'csv': csv_path,
                'rule_violations_detail_json': violations_path,
                'note': 'hsd_continuous_* and hsd_categorical_* are independent. '
                        'rule_consistency_*_total are violation counts '
                        '(binary_flip, held_bit, heating_while_open, single_held).',
            }
            with open(metrics_summary_json, 'w') as f:
                json.dump(metrics_summary, f, indent=2)
            print(f"N={n_value}: trajectory metrics → {metrics_summary_json}")

    print(f"Results summary ({mode_tag}): {n_step_accuracies}")
    if metrics:
        print(f"Trajectory metrics summary: {json.dumps(metrics_summary, indent=2)}")


if __name__ == '__main__':
    main()
