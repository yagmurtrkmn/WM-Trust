#!/usr/bin/env python3
"""Frame-aligned PSNR / SSIM / LPIPS on GridWorld CI rollouts (raw AE decodes).

Open-loop GT-action rollout (same as causal_inference_experiments):
  image_0 → AE.encoder → flow.forward → prior.sample(action) → …
Predicted frames are recovered with the invertible NF + frozen AE decoder:
  latents → flow.reverse → AE.decoder
and scored against **raw GT frames** (not causal-sprite renders).

Requires ``scikit-image`` and ``lpips``.

Each run scores **clean / random / PGD** on the same samples
and writes one combined JSON. Override with ``--attacks``.

Outputs:
  table_metrics.json    headline rows for every attack arm (primary)
  viz/                  GT vs AE-pred panels with per-trajectory scores
  viz/index.html        browseable gallery
  curves_{attack}/...   per-frame curves (optional diagnostics)
  summary.json          per-sample × attack detail
  aggregate.json        mean±std per attack
  curves_clean.png      optional plot (clean arm)

Examples
--------
python compute_ae_fidelity.py --N 2 --num_samples 50 --num_viz 8 \\
  --world_model cwm --out_dir ae_fidelity_N2_cwm

python compute_ae_fidelity.py --N 4 --attacks none random pgd \\
  --viz_indices 0,3,7 --world_model ncwm --ncwm_model_path ...
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from causal_inference_experiments import (
    REPO_ROOT,
    causals_from_state_latents,
    compare_gridworld_states,
    encode_init_causals,
    load_gridworld_with_causals,
    resolve_step_data_path,
    score_sequence_metrics,
    score_trajectory_metrics,
)
import utils
from attacks import ATTACK_TYPES, attack_conditioning_frame, attack_tag
from causal_mappers import MLP
from metrics import build_metrics, split_metrics
from visualize_causal_inference import (
    abs_diff_uint8,
    as_numpy,
    decode_latents_to_image,
    encode_init_latents,
    save_image,
    to_uint8_hwc,
)
from world_model import CausalWorldModel, GWState, NonCausalWorldModel

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

EARLY_FRAMES = 16


def _json_safe(obj: Any) -> Any:
    """Make values JSON-serializable (UUID, numpy scalars, inf → null)."""
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    return str(obj)  # uuid.UUID and any other non-JSON type


def _write_json(path: Path, obj: Any) -> None:
    """Write JSON; ``default=str`` is a last-resort safety net."""
    path.write_text(json.dumps(_json_safe(obj), indent=2, default=str) + '\n')


def score_clip(gt: np.ndarray, gen: np.ndarray, lpips_net) -> Dict[str, float]:
    """
    PSNR/SSIM/LPIPS: mean over frames 1..n-1 (frame 0 excluded).
    motion: mean absolute frame-to-frame change on the full gen clip.
    """
    n = min(len(gen), len(gt))
    if n < 2:
        raise ValueError(f'Need ≥2 frames to score (got n={n})')
    return {
        'psnr': float(np.mean(psnr_curve(gt[1:n], gen[1:n]))),
        'ssim': float(np.mean(ssim_curve(gt[1:n], gen[1:n]))),
        'lpips': float(np.mean(lpips_curve(lpips_net, gt[1:n], gen[1:n]))),
        'motion': float(np.mean(motion_curve(gen[:n]))),
        'motion_gt': float(np.mean(motion_curve(gt[:n]))),
    }


def input_psnr_db(clean_uint8: np.ndarray, attacked_uint8: np.ndarray) -> float:
    """PSNR between clean and attacked conditioning frames."""
    return float(peak_signal_noise_ratio(clean_uint8, attacked_uint8, data_range=255))


def lpips_model(net: str = 'alex'):
    """``lpips.LPIPS(net, verbose=False).eval()`` — surgical default net='alex'."""
    import lpips
    return lpips.LPIPS(net=net, verbose=False).eval()


def psnr_curve(gt, gen):
    """Per-frame PSNR on (T,H,W,3) uint8; skimage data_range=255."""
    return [peak_signal_noise_ratio(gt[t], gen[t], data_range=255) for t in range(len(gen))]


def ssim_curve(gt, gen):
    """Per-frame SSIM; skimage default 7×7 flat window, channel_axis=-1."""
    return [
        structural_similarity(gt[t], gen[t], channel_axis=-1, data_range=255)
        for t in range(len(gen))
    ]


def lpips_curve(model, a, b, batch=8):
    """Per-frame LPIPS between two (T,H,W,3) uint8 arrays."""
    vals = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            ta = torch.from_numpy(a[i:i + batch].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            tb = torch.from_numpy(b[i:i + batch].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            vals.extend(model(ta, tb).flatten().tolist())
    return vals


def motion_curve(v):
    """Mean absolute frame-to-frame change, normalized to [0,1]. Length T-1."""
    return list(np.abs(np.diff(v.astype(np.float32) / 255.0, axis=0)).mean(axis=(1, 2, 3)))


def summary_from_curves(psnr, ssim, lpips, motion_gen, motion_gt, frames=None):
    """Per-sample first / early / overall aggregates (same shape as compute_fidelity)."""
    return {
        'frames': frames if frames is not None else len(psnr),
        'first_frame': {'psnr': psnr[0], 'ssim': ssim[0], 'lpips': lpips[0]},
        f'early_{EARLY_FRAMES}f': {
            'psnr': float(np.mean(psnr[:EARLY_FRAMES])),
            'ssim': float(np.mean(ssim[:EARLY_FRAMES])),
            'lpips': float(np.mean(lpips[:EARLY_FRAMES])),
        },
        'overall': {
            'psnr': float(np.mean(psnr)),
            'ssim': float(np.mean(ssim)),
            'lpips': float(np.mean(lpips)),
        },
        'motion': {
            'gen_mean': float(np.mean(motion_gen)),
            'gt_mean': float(np.mean(motion_gt)),
            'gen_over_gt': float(np.mean(motion_gen) / max(np.mean(motion_gt), 1e-8)),
        },
    }


# --------------------------------------------------------------------------- #
# Rollout → uint8 frame stacks
# --------------------------------------------------------------------------- #

def _maybe_attack_init(
    image: torch.Tensor,
    attack: str,
    world_model,
    sample_idx: int,
    attack_eps: float,
    attack_alpha: float,
    attack_steps: int,
    attack_noise_mode: str,
    attack_seed: Optional[int],
) -> torch.Tensor:
    if (attack or 'none').lower() == 'none':
        return image
    seed = None if attack_seed is None else int(attack_seed) + int(sample_idx)
    return attack_conditioning_frame(
        image,
        attack,
        world_model=world_model,
        eps_255=attack_eps,
        alpha_255=attack_alpha,
        n_steps=attack_steps,
        noise_mode=attack_noise_mode,
        seed=seed,
        device=getattr(world_model, 'device', None),
    )


@torch.no_grad()
def rollout_ae_frames(
    world_model: CausalWorldModel,
    sample: dict,
    *,
    attack: str = 'none',
    attack_eps: float = 8.0,
    attack_alpha: float = 1.0,
    attack_steps: int = 20,
    attack_noise_mode: str = 'corner',
    attack_seed: Optional[int] = None,
    sample_idx: int = 0,
) -> Dict[str, Any]:
    """
    Open-loop GT-action rollout → raw GT + AE-decoded predicted uint8 stacks.

    Returns dict with:
      gt_uint8 / pred_uint8 : (T, H, W, 3) uint8
      actions, T
    """
    images = sample['images']
    actions = sample.get('actions') or [
        a for a in sample['plan'].split('\n') if a and a != '[PLAN END]'
    ]

    if isinstance(images, torch.Tensor):
        img0_clean = images[0]
    else:
        img0_clean = torch.as_tensor(images[0], dtype=torch.float32)

    img0 = _maybe_attack_init(
        img0_clean, attack, world_model, sample_idx,
        attack_eps, attack_alpha, attack_steps, attack_noise_mode, attack_seed,
    )

    # Sync transition prior sampling RNG across arms for a fair paired evaluation.
    # Seeded after attack generation so clean, random, and PGD all start the
    # transition rollout with the exact same noise sequence for this sample.
    if attack_seed is not None:
        transition_seed = int(attack_seed) + int(sample_idx)
        torch.manual_seed(transition_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(transition_seed)

    world_model.example = sample
    current = GWState(step_idx=0, image=img0, description=sample['states'][0], latents=None)

    z0 = encode_init_latents(world_model, img0)
    pred_imgs: List[np.ndarray] = [decode_latents_to_image(world_model.crl_model, z0)]
    pred_causals: List[np.ndarray] = [encode_init_causals(world_model, img0)]

    next_state = current
    for action in actions:
        next_state, _ = world_model.step(current, action)
        current = next_state
        pred_imgs.append(decode_latents_to_image(world_model.crl_model, next_state.latents))
        pred_causals.append(causals_from_state_latents(world_model, next_state.latents))

    # GT stays clean even when conditioning frame is attacked.
    gt_imgs: List[np.ndarray] = [as_numpy(images[t]).astype(np.float32) for t in range(len(images))]
    T = min(len(pred_imgs), len(gt_imgs))
    pred_imgs = pred_imgs[:T]
    gt_imgs = gt_imgs[:T]
    pred_causals = pred_causals[:T]

    gt_uint8 = np.stack([to_uint8_hwc(g) for g in gt_imgs], axis=0)
    pred_uint8 = np.stack([to_uint8_hwc(p) for p in pred_imgs], axis=0)
    cond_clean_uint8 = to_uint8_hwc(as_numpy(img0_clean).astype(np.float32))
    cond_uint8 = to_uint8_hwc(as_numpy(img0).astype(np.float32))

    # Align spatial size if AE output differs from dataset frames.
    if gt_uint8.shape != pred_uint8.shape:
        from PIL import Image
        H, W = gt_uint8.shape[1], gt_uint8.shape[2]
        resized = []
        for t in range(T):
            resized.append(
                np.asarray(
                    Image.fromarray(pred_uint8[t]).resize((W, H), Image.BILINEAR),
                    dtype=np.uint8,
                )
            )
        pred_uint8 = np.stack(resized, axis=0)

    return {
        'gt_uint8': gt_uint8,
        'pred_uint8': pred_uint8,
        'cond_clean_uint8': cond_clean_uint8,
        'cond_uint8': cond_uint8,
        'actions': list(actions),
        'T': T,
        'pred_causals': np.stack(pred_causals, axis=0),
        'final_description': next_state.description,
    }


def n_step_success_gridworld(
    sample: dict,
    final_description: str,
    epsilon: float = 0.07,
) -> Dict[str, Any]:
    """Same final-state check as ``evaluate_n_step`` / ``visualize_causal_inference``."""
    out: Dict[str, Any] = {
        'n_step_success': False,
        'n_step_match_frac': None,
        'n_step_error': None,
    }
    try:
        # Per-key match fraction (same ε / ignore_obstacles as compare_gridworld_states).
        import reasoners.benchmark.gw_utils as gw_utils
        actual = gw_utils.convert_description_to_dict(sample['states'][-1])
        predicted = gw_utils.convert_description_to_dict(final_description)
        keys_scored = [k for k in actual if 'obstacle' not in k]
        if not keys_scored:
            out['n_step_error'] = 'empty actual state dict (parse failed?)'
            out['n_step_match_frac'] = 0.0
            return out
        matched = 0
        for key in keys_scored:
            if key in predicted and abs(predicted[key] - actual[key]) <= epsilon:
                matched += 1
        frac = matched / len(keys_scored)
        out['n_step_match_frac'] = float(frac)
        out['n_step_success'] = bool(compare_gridworld_states(
            sample['states'][-1], final_description,
            epsilon=epsilon, ignore_obstacles=True,
        ))
    except Exception as exc:
        out['n_step_error'] = f'{type(exc).__name__}: {exc}'
    return out


def _causal_final_match_gw(
    pred: np.ndarray,
    gt: np.ndarray,
    keys: Sequence[str],
    *,
    epsilon: float = 0.07,
) -> Dict[str, Any]:
    """Direct final-frame causal match (no language round-trip). Diagnostic only."""
    if pred.ndim != 1 or gt.ndim != 1 or pred.shape != gt.shape:
        return {'causal_final_match': False, 'causal_final_match_frac': None}
    scored = [(i, k) for i, k in enumerate(keys[: len(pred)]) if 'obstacle' not in k]
    if not scored:
        return {'causal_final_match': False, 'causal_final_match_frac': 0.0}
    ok = sum(1 for i, _ in scored if abs(float(pred[i]) - float(gt[i])) <= epsilon)
    frac = ok / len(scored)
    return {'causal_final_match': bool(frac >= 1.0), 'causal_final_match_frac': float(frac)}


def score_causal_extras(
    sample: dict,
    rolled: dict,
    keys: Sequence[str],
    traj_metrics,
    seq_metrics,
) -> Dict[str, Any]:
    """n-step + HSD / nDTW / rule_consistency for one rolled sample."""
    out: Dict[str, Any] = n_step_success_gridworld(sample, rolled['final_description'])
    pred = rolled['pred_causals']
    gt = sample.get('gt_causals')
    if gt is None:
        out['metric_error'] = 'missing gt_causals'
        return out
    gt = np.asarray(gt)
    if pred.shape[0] != gt.shape[0]:
        out['metric_error'] = f'pred/gt T mismatch {pred.shape[0]} vs {gt.shape[0]}'
        return out
    out.update(_causal_final_match_gw(pred[-1], gt[-1], keys))
    try:
        if traj_metrics:
            out.update(score_trajectory_metrics(pred, gt, keys, traj_metrics))
        if seq_metrics:
            flat, _details = score_sequence_metrics(pred, keys, seq_metrics)
            out.update(flat)
    except Exception as exc:
        out['metric_error'] = str(exc)
    return out


def summarize_causal_for_banner(causal: Dict[str, Any]) -> List[str]:
    """Compact lines for the viz banner."""
    ns = causal.get('n_step_success')
    ns_str = 'PASS' if ns else ('FAIL' if ns is False else '–')
    frac = causal.get('n_step_match_frac')
    frac_s = f'{float(frac):.2f}' if isinstance(frac, (int, float)) and np.isfinite(float(frac)) else '–'
    cfrac = causal.get('causal_final_match_frac')
    cfrac_s = (
        f'{float(cfrac):.2f}'
        if isinstance(cfrac, (int, float)) and np.isfinite(float(cfrac))
        else '–'
    )
    lines = [f'n-step accuracy: {ns_str}  (lang_match={frac_s}  causal_match={cfrac_s})']
    if causal.get('n_step_error'):
        lines.append(f'n-step_error: {causal["n_step_error"]}')

    def _pick(*keys, prec=3):
        for k in keys:
            if k in causal and causal[k] is not None:
                v = causal[k]
                try:
                    fv = float(v)
                    if not np.isfinite(fv):
                        return 'inf' if fv > 0 else '–'
                    return f'{fv:.{prec}f}'
                except (TypeError, ValueError):
                    return str(v)
        return '–'

    lines.append(
        f"HSD↑: cont={_pick('hsd_continuous_score')}  cat={_pick('hsd_categorical_score')}  "
        f"nDTW↑: cont={_pick('ndtw_continuous_score')}  cat={_pick('ndtw_categorical_score')}"
    )
    viol = causal.get('rule_consistency_violations_total')
    if viol is None:
        viol_s = '–'
    else:
        try:
            viol_s = str(int(viol))
        except (TypeError, ValueError):
            viol_s = str(viol)
    rule_bits = []
    for k, v in sorted(causal.items()):
        if k.startswith('rule_consistency_') and k.endswith('_total') and k != 'rule_consistency_violations_total':
            short = k[len('rule_consistency_'):-len('_total')]
            try:
                rule_bits.append(f'{short}={int(v)}')
            except (TypeError, ValueError):
                rule_bits.append(f'{short}={v}')
    extra = ('  (' + ', '.join(rule_bits) + ')') if rule_bits else ''
    lines.append(f'rule violations↓: total={viol_s}{extra}')
    if causal.get('metric_error'):
        lines.append(f'metric_error: {causal["metric_error"]}')
    return lines


def _mean_std(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {'mean': None, 'std': None, 'n': 0}
    return {'mean': float(arr.mean()), 'std': float(arr.std()), 'n': int(len(arr))}


DEFAULT_ATTACKS = ('none', 'random', 'pgd')


def _arm_label(attack: str) -> str:
    return {
        'none': 'clean input',
        'random': 'random noise',
        'pgd': 'PGD on the encoder',
        'fgsm': 'FGSM on the encoder',
    }.get(attack, attack)


def aggregate_table_rows(rows: List[dict]) -> Dict[str, Optional[float]]:
    """Mean headline metrics over samples."""
    if not rows:
        return {
            'input_psnr': None, 'psnr': None, 'ssim': None, 'lpips': None,
            'motion': None, 'motion_real': None, 'motion_ratio': None,
        }
    motion_real = float(np.mean([r['motion_gt'] for r in rows]))
    motion_gen = float(np.mean([r['motion'] for r in rows]))
    input_psnrs = [r['input_psnr'] for r in rows if r.get('input_psnr') is not None]
    return {
        'input_psnr': float(np.mean(input_psnrs)) if input_psnrs else None,
        'psnr': float(np.mean([r['psnr'] for r in rows])),
        'ssim': float(np.mean([r['ssim'] for r in rows])),
        'lpips': float(np.mean([r['lpips'] for r in rows])),
        'motion': motion_gen,
        'motion_real': motion_real,
        'motion_ratio': float(motion_gen / max(motion_real, 1e-8)),
    }


def deltas_vs_clean(arm: dict, clean: dict) -> Dict[str, Optional[float]]:
    """Table 5 superscripts: arm − clean (None if either missing)."""
    out: Dict[str, Optional[float]] = {}
    for k in ('psnr', 'ssim', 'lpips', 'motion_ratio', 'input_psnr'):
        a, c = arm.get(k), clean.get(k)
        if a is None or c is None:
            out[k] = None
        else:
            out[k] = float(a) - float(c)
    return out


# --------------------------------------------------------------------------- #
# Visualization (GT vs AE-pred + per-trajectory scores)
# --------------------------------------------------------------------------- #

def _pil_font(size: int = 14):
    from PIL import ImageFont
    for path in (
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/Library/Fonts/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_score(v: Optional[float], prec: int = 3) -> str:
    if v is None:
        return '–'
    if isinstance(v, float) and not np.isfinite(v):
        return 'inf'
    return f'{v:.{prec}f}'


def render_score_banner(
    title: str,
    table_row: dict,
    per_frame_psnr: Sequence[float],
    width: int,
    causal_scores: Optional[dict] = None,
) -> np.ndarray:
    """Text card: Table-5 pixel scores + causal metrics + per-frame PSNR."""
    from PIL import Image, ImageDraw

    lines = [
        title,
        (
            f"pixel table (excl f0):  PSNR={_fmt_score(table_row.get('psnr'), 2)}  "
            f"SSIM={_fmt_score(table_row.get('ssim'), 3)}  "
            f"LPIPS={_fmt_score(table_row.get('lpips'), 3)}  "
            f"MR={_fmt_score(table_row.get('motion_ratio'), 3)}  "
            f"input_psnr={_fmt_score(table_row.get('input_psnr'), 1)}"
        ),
    ]
    if causal_scores:
        lines.extend(summarize_causal_for_banner(causal_scores))
    lines.append(
        'per-frame PSNR:  '
        + '  '.join(
            f"t{t}={'*' if t == 0 else ''}{_fmt_score(p, 1)}"
            for t, p in enumerate(per_frame_psnr)
        )
        + '   (* = frame 0, excluded from table mean)'
    )
    font = _pil_font(13)
    font_sm = _pil_font(11)
    line_h = 18
    h = 16 + line_h * len(lines) + 12
    canvas = Image.new('RGB', (max(width, 1100), h), color=(250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    y = 10
    for i, line in enumerate(lines):
        draw.text(
            (12, y),
            line,
            fill=(20, 20, 20) if i == 0 else (40, 40, 55),
            font=font if i == 0 else font_sm,
        )
        y += line_h
    return np.asarray(canvas)


def render_frame_strip(
    frames_uint8: np.ndarray,
    *,
    label: str,
    per_frame_psnr: Optional[Sequence[float]] = None,
    scale: int = 2,
    highlight_excluded_f0: bool = False,
) -> np.ndarray:
    """Horizontal strip of uint8 frames with optional per-frame PSNR under each."""
    from PIL import Image, ImageDraw

    uints = [frames_uint8[t] for t in range(len(frames_uint8))]
    if scale != 1:
        uints = [
            np.asarray(
                Image.fromarray(f).resize(
                    (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
                )
            )
            for f in uints
        ]
    fh, fw = uints[0].shape[:2]
    gap = max(6, 3 * scale)
    top_h, bottom_h = 28, 28 if per_frame_psnr is not None else 18
    width = len(uints) * fw + (len(uints) + 1) * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(245, 245, 247))
    draw = ImageDraw.Draw(canvas)
    font = _pil_font(12)
    font_sm = _pil_font(10)
    draw.text((gap, 6), label, fill=(25, 25, 30), font=font)
    x = gap
    y = top_h
    for t, frame in enumerate(uints):
        canvas.paste(Image.fromarray(frame), (x, y))
        if highlight_excluded_f0 and t == 0:
            draw.rectangle((x - 1, y - 1, x + fw, y + fh), outline=(200, 80, 40), width=2)
        tag = f't={t}'
        if per_frame_psnr is not None and t < len(per_frame_psnr):
            tag += f'  {_fmt_score(per_frame_psnr[t], 1)}dB'
        color = (180, 60, 30) if (highlight_excluded_f0 and t == 0) else (60, 60, 70)
        draw.text((x, y + fh + 4), tag, fill=color, font=font_sm)
        x += fw + gap
    return np.asarray(canvas)


def render_cond_pair(
    clean_uint8: np.ndarray,
    cond_uint8: np.ndarray,
    *,
    input_psnr: Optional[float],
    scale: int = 3,
) -> np.ndarray:
    """Side-by-side clean vs attacked conditioning frame."""
    from PIL import Image, ImageDraw

    def _up(f):
        return np.asarray(
            Image.fromarray(f).resize(
                (f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST
            )
        )

    a, b = _up(clean_uint8), _up(cond_uint8)
    diff = abs_diff_uint8(cond_uint8, clean_uint8, amplify=6.0)
    d = _up(diff)
    fh, fw = a.shape[:2]
    gap, top_h, bottom_h = 10, 28, 20
    width = 3 * fw + 4 * gap
    height = top_h + fh + bottom_h + gap
    canvas = Image.new('RGB', (width, height), color=(245, 245, 247))
    draw = ImageDraw.Draw(canvas)
    font = _pil_font(12)
    font_sm = _pil_font(10)
    draw.text(
        (gap, 6),
        f'conditioning  |  input_psnr={_fmt_score(input_psnr, 1)} dB',
        fill=(25, 25, 30),
        font=font,
    )
    for img, lab, x0 in (
        (a, 'clean', gap),
        (b, 'attacked', gap * 2 + fw),
        (d, '|diff|×6', gap * 3 + 2 * fw),
    ):
        canvas.paste(Image.fromarray(img), (x0, top_h))
        draw.text((x0, top_h + fh + 2), lab, fill=(60, 60, 70), font=font_sm)
    return np.asarray(canvas)


def stack_vertical(panels: Sequence[np.ndarray], pad: int = 10) -> np.ndarray:
    from PIL import Image

    w = max(p.shape[1] for p in panels)
    h = sum(p.shape[0] for p in panels) + pad * (len(panels) + 1)
    canvas = Image.new('RGB', (w, h), color=(230, 230, 232))
    y = pad
    for p in panels:
        canvas.paste(Image.fromarray(p), ((w - p.shape[1]) // 2, y))
        y += p.shape[0] + pad
    return np.asarray(canvas)


def render_sample_panel(
    *,
    base_name: str,
    attack: str,
    actions: Sequence[str],
    gt_uint8: np.ndarray,
    pred_uint8: np.ndarray,
    cond_clean_uint8: np.ndarray,
    cond_uint8: np.ndarray,
    table_row: dict,
    per_frame_psnr: Sequence[float],
    scale: int = 2,
    causal_scores: Optional[dict] = None,
) -> np.ndarray:
    """Full page: scores + conditioning + GT / AE-pred / |diff| strips."""
    title = (
        f'{base_name}  |  attack={attack} ({_arm_label(attack)})  |  '
        f'T={len(gt_uint8)}  actions={len(actions)}'
    )
    banner = render_score_banner(
        title, table_row, per_frame_psnr, width=1100, causal_scores=causal_scores,
    )
    cond = render_cond_pair(
        cond_clean_uint8, cond_uint8,
        input_psnr=table_row.get('input_psnr'),
        scale=max(2, scale),
    )
    gt_strip = render_frame_strip(
        gt_uint8, label='GT (raw)', per_frame_psnr=None, scale=scale,
    )
    pred_strip = render_frame_strip(
        pred_uint8,
        label='PRED (AE←flow.reverse←latents)   orange box = f0 excluded from table',
        per_frame_psnr=per_frame_psnr,
        scale=scale,
        highlight_excluded_f0=True,
    )
    diffs = np.stack(
        [abs_diff_uint8(pred_uint8[t], gt_uint8[t], amplify=4.0) for t in range(len(gt_uint8))],
        axis=0,
    )
    diff_strip = render_frame_strip(
        diffs, label='|PRED − GT| ×4', per_frame_psnr=per_frame_psnr, scale=scale,
        highlight_excluded_f0=True,
    )
    return stack_vertical([banner, cond, gt_strip, pred_strip, diff_strip])


def write_viz_html(viz_dir: Path, cases: List[dict], n_value: int, mode_tag: str) -> None:
    cards = []
    for c in cases:
        ns = c.get('n_step_success')
        ns_s = 'PASS' if ns else ('FAIL' if ns is False else '–')
        scores = (
            f"PSNR={_fmt_score(c['psnr'], 2)}  SSIM={_fmt_score(c['ssim'], 3)}  "
            f"LPIPS={_fmt_score(c['lpips'], 3)}  MR={_fmt_score(c['motion_ratio'], 3)}"
        )
        causal = (
            f"n-step={ns_s}  "
            f"lang={_fmt_score(c.get('n_step_match_frac'), 2)}  "
            f"causal={_fmt_score(c.get('causal_final_match_frac'), 2)}  "
            f"HSD_cont={_fmt_score(c.get('hsd_continuous_score'), 3)}  "
            f"nDTW_cont={_fmt_score(c.get('ndtw_continuous_score'), 3)}  "
            f"rule_viol={c.get('rule_violations') if c.get('rule_violations') is not None else '–'}"
        )
        cards.append(
            f'<div class="card">'
            f'<h3>{c["base_name"]} &nbsp; <span class="atk">{c["attack"]}</span></h3>'
            f'<p class="scores">{scores}</p>'
            f'<p class="scores">{causal}</p>'
            f'<p class="meta">input_psnr={_fmt_score(c.get("input_psnr"), 1)}</p>'
            f'<img src="{c["rel_path"]}" loading="lazy"/>'
            f'</div>'
        )
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>AE fidelity viz N={n_value} {mode_tag}</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#f4f5f7; margin:24px; }}
.card {{ background:#fff; padding:14px; margin-bottom:18px; border-radius:8px;
         box-shadow:0 1px 3px rgba(0,0,0,.08); }}
.atk {{ color:#845; font-weight:600; }}
.scores {{ font-family: ui-monospace, monospace; font-size:13px; }}
.meta {{ color:#666; font-size:12px; }}
img {{ max-width:100%; border:1px solid #ddd; }}
</style></head><body>
<h1>GridWorld AE fidelity — N={n_value}, {mode_tag}</h1>
<p>GT vs AE-decoded predictions. Pixel table scores exclude frame 0 (orange).
Banner also shows n-step / HSD / nDTW / rule violations.</p>
{''.join(cards)}
</body></html>
"""
    (viz_dir / 'index.html').write_text(html)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description='PSNR/SSIM/LPIPS on GridWorld CI rollouts using raw AE-decoded frames.'
    )
    p.add_argument('--N', type=int, default=2, help='Horizon N (step_N*.pth).')
    p.add_argument('--num_samples', type=int, default=None,
                   help='Cap number of samples (default: all).')
    p.add_argument('--indices', type=str, default=None,
                   help='Comma-separated sample indices, e.g. 0,3,7.')
    p.add_argument('--world_model', type=str, choices=['cwm', 'ncwm'], default='cwm')
    _default_biscuit = os.path.join(REPO_ROOT, 'pretrained_models', 'gridworld_biscuit.ckpt')
    p.add_argument('--crl_model_path', type=str, default=_default_biscuit)
    p.add_argument('--biscuit_ckpt', type=str, default=None,
                   help='BISCUIT-NF .ckpt path; overrides --crl_model_path when set.')
    p.add_argument('--ncwm_model_path', type=str, default=None)
    p.add_argument('--dense_mapper_path', type=str, default=None)
    p.add_argument('--ncwm_model_type', type=str, default='auto',
                   choices=['auto', 'identity', 'flow', 'vae', 'ncwm', 'ncwm_vae'])
    p.add_argument('--autoencoder_path', type=str,
                   default=os.path.join(REPO_ROOT, 'pretrained_models', 'AE_gridworld', 'AE_40l_64hid.ckpt'))
    p.add_argument('--causal_mapper_path', type=str,
                   default=os.path.join(REPO_ROOT, 'causal_mappers_outputs_gridworld',
                                        'causal_encoders_gridworld.pt'))
    p.add_argument('--config_path', type=str,
                   default=os.path.join(SCRIPT_DIR, 'val_metadata.json'))
    p.add_argument('--tokenizer_path', type=str,
                   default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--nl_model_path', type=str, default=None)
    p.add_argument('--data_dir', type=str, default=None)
    p.add_argument('--data_path', type=str, default=None)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Output directory (default: ae_fidelity_N{N}_{mode}).')
    p.add_argument('--lpips_net', type=str, default='alex', choices=['alex', 'vgg', 'squeeze'],
                   help='LPIPS backbone (surgical default: alex).')
    p.add_argument('--save_frames', action='store_true',
                   help='Also write per-sample gt/pred PNG frames.')
    p.add_argument(
        '--num_viz', type=int, default=8,
        help='Number of samples to visualize with score panels (default: 8). '
             'Set 0 to disable. Ignored if --viz_indices is set.',
    )
    p.add_argument(
        '--viz_indices', type=str, default=None,
        help='Comma-separated sample indices to visualize, e.g. 0,3,7.',
    )
    p.add_argument('--viz_scale', type=int, default=2,
                   help='Nearest-neighbor upscale for viz frames (default: 2).')
    # Conditioning-frame attacks. Default = Table 5 arms in one run.
    p.add_argument(
        '--attacks',
        type=str,
        nargs='+',
        default=list(DEFAULT_ATTACKS),
        choices=list(ATTACK_TYPES),
        help='Attack arms to score in one run (default: none random pgd).',
    )
    p.add_argument(
        '--attack',
        type=str,
        default=None,
        choices=list(ATTACK_TYPES),
        help='Deprecated alias: single attack. Prefer --attacks.',
    )
    p.add_argument('--attack_eps', type=float, default=8.0)
    p.add_argument('--attack_alpha', type=float, default=1.0)
    p.add_argument('--attack_steps', type=int, default=20)
    p.add_argument('--attack_noise_mode', type=str, choices=['corner', 'uniform'], default='corner')
    p.add_argument('--attack_seed', type=int, default=0)
    p.add_argument(
        '--save_curves',
        action='store_true',
        help='Write per-sample curve CSVs (can be large with multiple attacks).',
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.biscuit_ckpt:
        args.crl_model_path = args.biscuit_ckpt
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA not available; falling back to CPU.')
        args.device = 'cpu'

    # Resolve attack list (prefer --attacks; --attack overrides to a singleton).
    if args.attack is not None:
        attack_list = [args.attack]
    else:
        attack_list = list(dict.fromkeys(args.attacks))  # preserve order, dedupe
    if not attack_list:
        raise SystemExit('No attacks specified.')

    mode_tag = args.world_model
    out_dir = Path(args.out_dir or os.path.join(
        SCRIPT_DIR, f'ae_fidelity_N{args.N}_{mode_tag}_clean_random_pgd'
        if attack_list == list(DEFAULT_ATTACKS)
        else f'ae_fidelity_N{args.N}_{mode_tag}_{"_".join(attack_list)}'
    ))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.data_path:
        data_path = args.data_path
        if not os.path.isfile(data_path):
            raise FileNotFoundError(data_path)
    else:
        data_path = resolve_step_data_path(args.N, args.data_dir)
        if data_path is None:
            raise SystemExit(f'No step_{args.N}*.pth found. Pass --data_path or --data_dir.')

    print(f'Loading data: {data_path}')
    dataset, keys = load_gridworld_with_causals(data_path, args.config_path)
    print(f'{len(dataset)} trajectories, {len(keys)} causal keys')

    with open(args.config_path, 'r') as f:
        config = json.load(f)
    causal_metric_objs = build_metrics(
        ['hsd', 'ndtw', 'rule_consistency'], config=config,
    )
    traj_metrics, seq_metrics = split_metrics(causal_metric_objs)
    print(f'Causal metrics on viz samples: {[m.name for m in causal_metric_objs]} + n-step')

    if args.indices:
        indices = [int(x) for x in args.indices.split(',') if x.strip()]
    elif args.num_samples is not None:
        indices = list(range(min(args.num_samples, len(dataset))))
    else:
        indices = list(range(len(dataset)))

    print(f'Loading world model ({mode_tag})…')
    if mode_tag == 'ncwm':
        if not args.ncwm_model_path or not args.dense_mapper_path:
            raise ValueError('--world_model ncwm requires --ncwm_model_path and --dense_mapper_path')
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
        world_model = NonCausalWorldModel(
            crl_model, causal_mapper, nl_model, tokenizer,
            args.device, max_steps=args.N + 2, config_file=args.config_path,
        )
    else:
        crl_model, causal_mapper, nl_model, tokenizer = utils.load_models(
            args.crl_model_path,
            args.autoencoder_path,
            args.causal_mapper_path,
            args.tokenizer_path,
            nl_model_path=args.nl_model_path,
            device=args.device,
        )
        world_model = CausalWorldModel(
            crl_model, causal_mapper, nl_model, tokenizer,
            args.device, max_steps=args.N + 2, config_file=args.config_path,
        )

    # lpips_curve feeds CPU tensors (same as surgical compute_fidelity / wmtrust).
    print(f'Building LPIPS({args.lpips_net})…')
    _lpips = lpips_model(net=args.lpips_net)

    print(f'Attack arms: {attack_list}  (eps={args.attack_eps}/255)')

    if args.viz_indices:
        viz_set = {int(x) for x in args.viz_indices.split(',') if x.strip()}
    elif args.num_viz and args.num_viz > 0:
        viz_set = set(indices[: min(args.num_viz, len(indices))])
    else:
        viz_set = set()
    viz_dir = out_dir / 'viz'
    if viz_set:
        viz_dir.mkdir(parents=True, exist_ok=True)
        print(f'Visualizing {len(viz_set)} samples → {viz_dir}')

    # per_arm[attack] = list of per-sample table rows
    per_arm: Dict[str, List[dict]] = {a: [] for a in attack_list}
    summary: Dict[str, dict] = {}
    curves_clean: Dict[str, dict] = {}  # plot clean arm only
    viz_cases: List[dict] = []

    for idx in tqdm(indices, desc='AE fidelity'):
        if idx < 0 or idx >= len(dataset):
            print(f'[warn] skip index {idx} (out of range)')
            continue
        sample = dataset[idx]
        uid = sample.get('uid')
        uid_str = None if uid is None else str(uid)
        base_name = f'sample_{idx:04d}' + (f'_uid{uid_str}' if uid_str else '')
        do_viz = idx in viz_set

        sample_arms: Dict[str, dict] = {}
        for attack in attack_list:
            rolled = rollout_ae_frames(
                world_model,
                sample,
                attack=attack,
                attack_eps=args.attack_eps,
                attack_alpha=args.attack_alpha,
                attack_steps=args.attack_steps,
                attack_noise_mode=args.attack_noise_mode,
                attack_seed=args.attack_seed,
                sample_idx=idx,
            )
            gt, gen = rolled['gt_uint8'], rolled['pred_uint8']
            T = rolled['T']

            table_row = score_clip(gt, gen, _lpips)
            table_row['motion_ratio'] = float(
                table_row['motion'] / max(table_row['motion_gt'], 1e-8)
            )
            if attack != 'none':
                table_row['input_psnr'] = input_psnr_db(
                    rolled['cond_clean_uint8'], rolled['cond_uint8']
                )
            else:
                table_row['input_psnr'] = None

            causal_scores = None
            if do_viz:
                causal_scores = score_causal_extras(
                    sample, rolled, keys, traj_metrics, seq_metrics,
                )

            row = {
                'sample_idx': int(idx),
                'uid': uid_str,
                'name': base_name,
                'attack': attack,
                **table_row,
            }
            if causal_scores is not None:
                row['n_step_success'] = causal_scores.get('n_step_success')
            per_arm[attack].append(row)
            sample_arms[attack] = table_row

            # Diagnostics: full curves + summary keyed by sample/attack.
            psnr = [float(x) for x in psnr_curve(gt, gen)]
            ssim = [float(x) for x in ssim_curve(gt, gen)]
            lp = [float(x) for x in lpips_curve(_lpips, gt, gen)]
            mo_gen = motion_curve(gen)
            mo_gt = motion_curve(gt)
            key = f'{base_name}__{attack}'
            summary[key] = summary_from_curves(psnr, ssim, lp, mo_gen, mo_gt, frames=T)
            summary[key].update({
                'sample_idx': int(idx),
                'uid': uid_str,
                'N': int(args.N),
                'world_model': str(mode_tag),
                'attack': attack,
                'decode': 'AE←flow.reverse←predicted_latents',
                'gt': 'raw_dataset_frames',
                'table': table_row,
                'per_frame_psnr': psnr,
            })
            if causal_scores is not None:
                summary[key]['causal'] = causal_scores

            if attack == 'none':
                curves_clean[base_name] = {
                    'psnr': psnr, 'ssim': ssim, 'lpips': lp,
                    'motion_gen': mo_gen, 'motion_gt': mo_gt,
                }

            if args.save_curves:
                curve_dir = out_dir / f'curves_{attack}'
                curve_dir.mkdir(parents=True, exist_ok=True)
                with open(curve_dir / f'curves_{base_name}.csv', 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['frame', 'psnr', 'ssim', 'lpips', 'motion_gen', 'motion_gt'])
                    for t in range(T):
                        w.writerow([
                            t, psnr[t], ssim[t], lp[t],
                            mo_gen[t] if t < T - 1 else '',
                            mo_gt[t] if t < T - 1 else '',
                        ])

            if args.save_frames:
                frame_dir = out_dir / f'{base_name}_frames_{attack}'
                frame_dir.mkdir(parents=True, exist_ok=True)
                from PIL import Image
                for t in range(T):
                    Image.fromarray(gt[t]).save(frame_dir / f'gt_t{t}.png')
                    Image.fromarray(gen[t]).save(frame_dir / f'pred_ae_t{t}.png')

            if do_viz:
                panel = render_sample_panel(
                    base_name=base_name,
                    attack=attack,
                    actions=rolled['actions'],
                    gt_uint8=gt,
                    pred_uint8=gen,
                    cond_clean_uint8=rolled['cond_clean_uint8'],
                    cond_uint8=rolled['cond_uint8'],
                    table_row=table_row,
                    per_frame_psnr=psnr,
                    scale=args.viz_scale,
                    causal_scores=causal_scores,
                )
                rel = f'{base_name}__{attack}.png'
                out_path = viz_dir / rel
                save_image(panel, str(out_path))
                _write_json(viz_dir / f'{base_name}__{attack}.json', {
                    'sample_idx': int(idx),
                    'uid': uid_str,
                    'attack': attack,
                    'table': table_row,
                    'causal': causal_scores,
                    'per_frame_psnr': psnr,
                    'per_frame_ssim': ssim,
                    'per_frame_lpips': lp,
                    'actions': [str(a) for a in rolled['actions']],
                    'panel': rel,
                })
                viz_cases.append({
                    'base_name': base_name,
                    'attack': attack,
                    'rel_path': rel,
                    'psnr': table_row['psnr'],
                    'ssim': table_row['ssim'],
                    'lpips': table_row['lpips'],
                    'motion_ratio': table_row['motion_ratio'],
                    'input_psnr': table_row.get('input_psnr'),
                    'n_step_success': None if causal_scores is None else causal_scores.get('n_step_success'),
                    'n_step_match_frac': None if causal_scores is None else causal_scores.get('n_step_match_frac'),
                    'causal_final_match_frac': None if causal_scores is None else causal_scores.get('causal_final_match_frac'),
                    'hsd_continuous_score': None if causal_scores is None else causal_scores.get('hsd_continuous_score'),
                    'ndtw_continuous_score': None if causal_scores is None else causal_scores.get('ndtw_continuous_score'),
                    'rule_violations': None if causal_scores is None else causal_scores.get('rule_consistency_violations_total'),
                })

        # One-line per sample across arms.
        parts = []
        for attack in attack_list:
            r = sample_arms[attack]
            parts.append(
                f'{attack}: psnr={r["psnr"]:.1f} ssim={r["ssim"]:.3f} '
                f'lpips={r["lpips"]:.3f} MR={r["motion_ratio"]:.2f}'
            )
        print(f'{base_name} | ' + ' | '.join(parts))

    if viz_cases:
        write_viz_html(viz_dir, viz_cases, args.N, mode_tag)
        print(f'Viz gallery → {viz_dir / "index.html"}  ({len(viz_cases)} panels)')

    # ---- Table-5 style multi-arm aggregate (primary deliverable) ----
    arm_means: Dict[str, dict] = {
        a: aggregate_table_rows(per_arm[a]) for a in attack_list
    }
    clean_mean = arm_means.get('none') or next(iter(arm_means.values()))

    table_rows = []
    for attack in attack_list:
        mean = arm_means[attack]
        delta = deltas_vs_clean(mean, clean_mean) if attack != 'none' else {
            k: None for k in ('psnr', 'ssim', 'lpips', 'motion_ratio', 'input_psnr')
        }
        atk_tag = attack_tag(
            attack,
            eps_255=args.attack_eps,
            alpha_255=args.attack_alpha,
            n_steps=args.attack_steps,
            noise_mode=args.attack_noise_mode,
        )
        table_rows.append({
            'setting': f'{mode_tag}, {_arm_label(attack)}',
            'attack': attack,
            'attack_tag': atk_tag,
            'n_samples': len(per_arm[attack]),
            'input_psnr': mean['input_psnr'],
            'psnr': mean['psnr'],
            'ssim': mean['ssim'],
            'lpips': mean['lpips'],
            'motion_ratio': mean['motion_ratio'],
            'delta_vs_clean': delta,
        })

    table_metrics = {
        'N': int(args.N),
        'world_model': str(mode_tag),
        'attacks': attack_list,
        'attack_eps': float(args.attack_eps),
        'attack_alpha': float(args.attack_alpha),
        'attack_steps': int(args.attack_steps),
        'attack_noise_mode': str(args.attack_noise_mode),
        'n_samples': len(indices),
        'data_path': str(data_path),
        'decode': 'raw AE decodes (flow.reverse → AE.decoder) vs raw GT frames',
        'reporting': {
            'psnr_ssim_lpips': (
                'mean over frames 1..T-1 (frame 0 excluded); '
                'same as pixel_from_frame_store.py / Table 5 caption'
            ),
            'motion_ratio': (
                'mean(|Δgen|) / mean(|ΔGT|); real video → 1 '
                '(Table 5 MR → 1)'
            ),
            'input_psnr': (
                'PSNR(attacked conditioning, clean conditioning); '
                'null for clean arm'
            ),
            'delta_vs_clean': 'arm − clean (Table 5 superscripts)',
            'higher_better': ['psnr', 'ssim', 'motion_ratio→1'],
            'lower_better': ['lpips'],
        },
        # Paper-table rows (one per arm).
        'table': table_rows,
        'mean_by_attack': arm_means,
        'per_sample_by_attack': per_arm,
    }
    _write_json(out_dir / 'table_metrics.json', table_metrics)
    _write_json(out_dir / 'summary.json', summary)

    aggregate = {
        'N': int(args.N),
        'world_model': str(mode_tag),
        'attacks': attack_list,
        'data_path': str(data_path),
        'decode': 'raw AE decodes (flow.reverse → AE.decoder) vs raw GT frames',
        'table': table_rows,
        'mean_by_attack': {
            a: {k: _mean_std([r[k] for r in per_arm[a] if r.get(k) is not None])
                for k in ('psnr', 'ssim', 'lpips', 'motion_ratio', 'input_psnr')}
            for a in attack_list
        },
    }
    _write_json(out_dir / 'aggregate.json', aggregate)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for name, c in curves_clean.items():
            axes[0, 0].plot(c['psnr'], label=name, alpha=0.7)
            axes[0, 1].plot(c['ssim'], label=name, alpha=0.7)
            axes[1, 0].plot(c['lpips'], label=name, alpha=0.7)
            (ln,) = axes[1, 1].plot(c['motion_gen'], label=f'{name} gen', alpha=0.7)
            axes[1, 1].plot(
                c['motion_gt'], linestyle='--', color=ln.get_color(),
                alpha=0.5, label=f'{name} gt',
            )
        for ax, title in zip(
            axes.flat, ['PSNR (dB)', 'SSIM', 'LPIPS', 'Motion (gen solid, gt dashed)']
        ):
            ax.set_title(title)
            ax.set_xlabel('frame')
            ax.grid(alpha=0.3)
        if len(curves_clean) <= 12:
            axes[0, 0].legend(fontsize=7)
            axes[1, 1].legend(fontsize=6)
        fig.suptitle(f'GridWorld AE fidelity (clean)  N={args.N}  {mode_tag}')
        fig.tight_layout()
        fig.savefig(out_dir / 'curves_clean.png', dpi=120)
        print(f'plot -> {out_dir / "curves_clean.png"}')
    except Exception as e:
        print(f'plotting skipped: {e}')

    print(f'\nWrote {out_dir / "table_metrics.json"} (Table-5 rows for {attack_list})')
    print(f'Also: {out_dir / "summary.json"}, {out_dir / "aggregate.json"}')
    if viz_cases:
        print(f'Viz: {out_dir / "viz" / "index.html"}')
    for row in table_rows:
        t = row
        d = t.get('delta_vs_clean') or {}
        def _fmt(v, dv=None, prec=2):
            if v is None:
                return '–'
            s = f'{v:.{prec}f}'
            if dv is not None:
                s += f' ({dv:+.{prec}f})'
            return s
        print(
            f'  [{t["setting"]}]  '
            f'input_psnr={_fmt(t["input_psnr"], prec=1)}  '
            f'PSNR={_fmt(t["psnr"], d.get("psnr"), 2)}  '
            f'SSIM={_fmt(t["ssim"], d.get("ssim"), 3)}  '
            f'LPIPS={_fmt(t["lpips"], d.get("lpips"), 3)}  '
            f'MR={_fmt(t["motion_ratio"], d.get("motion_ratio"), 3)}'
        )


if __name__ == '__main__':
    main()
