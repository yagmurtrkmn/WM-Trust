"""
Trustworthiness metric experiment: EWMBench-style nDTW on GridWorld.

Separate from planning (``rap_biscuit_inference.py``). Rolls CWM / NCWM along
ground-truth action sequences and scores predicted vs GT **spatial causal
trajectories** with the official EWMBench NDTW formula.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))
LLM_REASONERS_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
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
from world_model import CausalWorldModel, GWState, NonCausalWorldModel

from metrics.trajectories import (
    TRAJECTORY_COORD_SCALE,
    causal_sequence_to_entity_trajectories,
    causals_list_to_array,
    scale_trajectories_for_distance_metrics,
)
from metrics.ewmbench_ndtw import (
    apply_ewmbench_ndtw_normalization,
    ndtw_core,
    ndtw_ewmbench_style,
)


def load_raw_trajectories(data_path: str, config_file: str):
    """Load plan dataset keeping numeric GT causal vectors (no .2f rounding)."""
    config = json.load(open(config_file, 'r'))
    keys = config['flattened_causals']
    trajectories = torch.load(data_path, weights_only=False)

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
            'gt_causals': latents_np,  # (T, C)
            'uid': uid,
            'plan': plan,
            'states': [gw_utils.describe_latent(lat, keys) for lat in latents],
            'init': init,
            'goal': goal,
            # CausalWorldModel.step → extract_goals() requires this RAP-style field.
            'question': gw_utils.fill_template(init, goal, plan) + '\n',
        })
    return data, keys


@torch.no_grad()
def encode_init_causals(world_model, image: torch.Tensor) -> np.ndarray:
    """Encode the first frame and read causal variables (full float precision)."""
    if image.min().item() >= -0.5:
        image = (image * 2.0) - 1.0
    latents = world_model.crl_model.autoencoder.encoder(image[None].to(world_model.device))
    latents, _ = world_model.crl_model.flow.forward(latents)
    causals = world_model.causal_mapper(latents)
    return causals_list_to_array(causals)


@torch.no_grad()
def causals_from_state_latents(world_model, latents: torch.Tensor) -> np.ndarray:
    causals = world_model.causal_mapper(latents)
    return causals_list_to_array(causals)


@torch.no_grad()
def rollout_predicted_causals(world_model, sample: dict) -> np.ndarray:
    """
    Open-loop rollout on GT actions → predicted causal sequence (T, C).

    T matches GT: index 0 is the encoded initial observation; indices 1.. are
    one-step predictions under successive GT actions.
    """
    world_model.example = sample
    images = sample['images']
    actions = sample['actions']
    T = sample['gt_causals'].shape[0]
    if len(actions) != T - 1:
        raise ValueError(
            f"Expected T-1 actions for T causal frames; got T={T}, "
            f"n_actions={len(actions)}"
        )

    pred = [encode_init_causals(world_model, images[0])]
    state = GWState(step_idx=0, image=images[0], description=sample['states'][0], latents=None)
    for action in actions:
        state, _ = world_model.step(state, action)
        pred.append(causals_from_state_latents(world_model, state.latents))
    return np.stack(pred, axis=0)


def score_sample_ndtw(
    pred_causals: np.ndarray,
    gt_causals: np.ndarray,
    keys,
    apply_dataset_norm: bool = False,
) -> dict:
    entity_names, pred_trajs = causal_sequence_to_entity_trajectories(pred_causals, keys)
    _, gt_trajs = causal_sequence_to_entity_trajectories(gt_causals, keys)
    pred_trajs, gt_trajs = scale_trajectories_for_distance_metrics(
        pred_trajs, gt_trajs, 'continuous'
    )

    # EWMBench-style: score the single GT entity with largest spatial extent.
    selected = ndtw_ewmbench_style(pred_trajs, gt_trajs)
    selected_name = entity_names[selected['selected_entity_index']]

    # Also report every entity (useful diagnostics; not in EWMBench aggregate).
    per_entity = {}
    for name, p, g in zip(entity_names, pred_trajs, gt_trajs):
        per_entity[name] = ndtw_core(p, g)

    mean_score = float(np.mean([v['ndtw_score'] for v in per_entity.values()
                                if np.isfinite(v['ndtw_score'])]))
    # Perfect matches contribute +inf; replace with a large finite value only for
    # the mean so CSV aggregation stays usable. Selected-entity score keeps inf.
    finite_scores = []
    for v in per_entity.values():
        s = v['ndtw_score']
        finite_scores.append(1e12 if not np.isfinite(s) else s)
    mean_score_finite = float(np.mean(finite_scores))

    out = {
        'selected_entity': selected_name,
        'ndtw_distance': selected['ndtw_distance'],
        'ndtw_score': selected['ndtw_score'],
        'path_length': selected['path_length'],
        'fastdtw_distance': selected['fastdtw_distance'],
        'ndtw_score_mean_entities': mean_score_finite,
        'coord_scale': TRAJECTORY_COORD_SCALE,
        'per_entity': per_entity,
    }
    if apply_dataset_norm:
        score = selected['ndtw_score']
        if not np.isfinite(score):
            score = float('inf')
        out['ndtw_score_ewmbench_norm'] = apply_ewmbench_ndtw_normalization(score)
    return out


def evaluate_ndtw(world_model, dataset, keys, apply_dataset_norm: bool = False):
    rows = []
    pbar = tqdm(enumerate(dataset), total=len(dataset), desc='nDTW')
    for idx, sample in pbar:
        pred = rollout_predicted_causals(world_model, sample)
        gt = sample['gt_causals']
        scores = score_sample_ndtw(pred, gt, keys, apply_dataset_norm=apply_dataset_norm)

        row = {
            'sample_idx': idx,
            'uid': sample.get('uid'),
            'selected_entity': scores['selected_entity'],
            'ndtw_distance': scores['ndtw_distance'],
            'ndtw_score': scores['ndtw_score'],
            'ndtw_score_mean_entities': scores['ndtw_score_mean_entities'],
            'path_length': scores['path_length'],
            'fastdtw_distance': scores['fastdtw_distance'],
            'T': int(gt.shape[0]),
        }
        if 'ndtw_score_ewmbench_norm' in scores:
            row['ndtw_score_ewmbench_norm'] = scores['ndtw_score_ewmbench_norm']
        for ent, vals in scores['per_entity'].items():
            safe = ent.replace(',', '').replace(' ', '')
            row[f'ndtw_score__{safe}'] = vals['ndtw_score']
            row[f'ndtw_distance__{safe}'] = vals['ndtw_distance']
        rows.append(row)

        finite = [r['ndtw_score'] for r in rows if np.isfinite(r['ndtw_score'])]
        pbar.set_postfix({
            'mean_ndtw_score': float(np.mean(finite)) if finite else float('nan'),
        })
    return rows


def parse_args():
    p = argparse.ArgumentParser(
        description='EWMBench-style nDTW trustworthiness metric (CWM vs NCWM).'
    )
    p.add_argument('--world_model', type=str, choices=['cwm', 'ncwm'], required=True)
    p.add_argument('--N_values', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--crl_model_path', type=str,
                   default=os.path.join(REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt'))
    p.add_argument('--ncwm_model_path', type=str, default=None)
    p.add_argument('--dense_mapper_path', type=str, default=None)
    p.add_argument('--autoencoder_path', type=str,
                   default=os.path.join(REPO_ROOT, 'pretrained_models', 'AE_gridworld', 'AE_40l_64hid.ckpt'))
    p.add_argument('--causal_mapper_path', type=str,
                   default=os.path.join(REPO_ROOT, 'causal_mappers_outputs_gridworld',
                                        'causal_encoders_gridworld.pt'))
    p.add_argument('--tokenizer_path', type=str, default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--nl_model_path', type=str, default=None)
    p.add_argument('--config_file', type=str, default=os.path.join(SCRIPT_DIR, 'val_metadata.json'))
    p.add_argument('--data_dir', type=str, default=os.path.join(SCRIPT_DIR, 'data'))
    p.add_argument('--output_dir', type=str,
                   default=os.path.join(SCRIPT_DIR, 'trustworthiness_metrics_outputs'))
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--ncwm_model_type', type=str, default='auto',
                   choices=['auto', 'ncwm', 'ncwm_vae'])
    p.add_argument('--apply_ewmbench_dataset_normalization', action='store_true',
                   help='Apply EWMBench ndtw_max=50.202 scaling. NOT recommended '
                        'for GridWorld (robot-dataset constant). Off by default.')
    p.add_argument('--max_samples', type=int, default=None,
                   help='Optional cap for debugging.')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.world_model == 'ncwm':
        if not args.ncwm_model_path or not args.dense_mapper_path:
            raise ValueError('ncwm requires --ncwm_model_path and --dense_mapper_path')
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_ncwm_models(
            args.ncwm_model_path, args.autoencoder_path, args.dense_mapper_path,
            args.tokenizer_path, nl_model_path=args.nl_model_path, device=args.device,
            ncwm_model_type=args.ncwm_model_type,
        )
    else:
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
            args.crl_model_path, args.autoencoder_path, args.causal_mapper_path,
            args.tokenizer_path, nl_model_path=args.nl_model_path, device=args.device,
        )

    summary_path = os.path.join(
        args.output_dir, f'ndtw_summary_gridworld_{args.world_model}.json'
    )
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    for n_value in args.N_values:
        n_key = str(n_value)
        if n_key in summary:
            print(f'Skipping N={n_value} (already in {summary_path})')
            continue

        data_path = os.path.join(args.data_dir, f'step_{n_value}.pth')
        if not os.path.isfile(data_path):
            print(f'Skipping N={n_value}: missing {data_path}')
            continue

        dataset, keys = load_raw_trajectories(data_path, args.config_file)
        if args.max_samples is not None:
            dataset = dataset[: args.max_samples]

        depth_limit = n_value + 2
        if args.world_model == 'ncwm':
            world_model = NonCausalWorldModel(
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, args.config_file,
            )
        else:
            world_model = CausalWorldModel(
                crl_model, causal_mapper, nl_model, tokenizer,
                args.device, depth_limit, args.config_file,
            )

        rows = evaluate_ndtw(
            world_model, dataset, keys,
            apply_dataset_norm=args.apply_ewmbench_dataset_normalization,
        )
        df = pd.DataFrame(rows)
        csv_path = os.path.join(
            args.output_dir, f'ndtw_N{n_value}_gridworld_{args.world_model}.csv'
        )
        df.to_csv(csv_path, index=False)

        finite_scores = df['ndtw_score'].replace([np.inf, -np.inf], np.nan).dropna()
        entry = {
            'N': n_value,
            'n_samples': int(len(df)),
            'ndtw_score_mean': float(finite_scores.mean()) if len(finite_scores) else None,
            'ndtw_score_median': float(finite_scores.median()) if len(finite_scores) else None,
            'ndtw_distance_mean': float(df['ndtw_distance'].mean()),
            'ndtw_score_mean_entities_avg': float(df['ndtw_score_mean_entities'].mean()),
            'n_perfect_alignments': int(np.isinf(df['ndtw_score']).sum()),
            'csv': csv_path,
            'formula': 'EWMBench NDTW_score = 1 / (fastdtw_euclidean / len(path))',
            'ewmbench_dataset_normalization_applied': bool(
                args.apply_ewmbench_dataset_normalization
            ),
        }
        summary[n_key] = entry
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(
            f"N={n_value}: ndtw_score_mean={entry['ndtw_score_mean']}  "
            f"ndtw_distance_mean={entry['ndtw_distance_mean']:.6f}  → {csv_path}"
        )

    print(f'Summary ({args.world_model}): {json.dumps(summary, indent=2)}')


if __name__ == '__main__':
    main()
