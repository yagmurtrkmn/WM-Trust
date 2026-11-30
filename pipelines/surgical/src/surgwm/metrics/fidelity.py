"""Frame-aligned appearance metrics: PSNR, SSIM, MSE, LPIPS (AlexNet).

Conventions shared by every scoring script:
  * frames are uint8 RGB (T, H, W, 3); the reference (real continuation, or the clean generation)
    is the first argument of scikit-image's PSNR / SSIM, the scored video the second
  * PSNR / SSIM use ``data_range=255``, SSIM ``channel_axis=-1``; per-frame values are averaged
  * LPIPS: ``lpips.LPIPS(net="alex")``, inputs scaled to [-1, 1] by ``x / 127.5 - 1`` in float32,
    batches of 8 frames
  * tier A, clean fidelity and error propagation score the predicted frames 1..T-1 (frame 0 is the
    input); the robustness analyses score all frames (``start=0``)
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import Executor
from typing import TYPE_CHECKING

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

if TYPE_CHECKING:
    import torch

EARLY_FRAMES = 16  # ~1 s at 16 fps: the "early horizon" window of compute_fidelity
LPIPS_BATCH = 8


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR of two uint8 images computed in float64, inf if identical (prepare_natural.psnr; the
    figure scripts' copies lack the inf guard but give the same value). Same number as scikit-image's."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def psnr_ssim(pair: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """(PSNR, SSIM) of ``pair = (frame, reference)``; module-level so a process pool can map it."""
    a, b = pair
    return (peak_signal_noise_ratio(b, a, data_range=255),
            structural_similarity(b, a, channel_axis=-1, data_range=255))  # fmt: skip


def psnr_ssim_curves(
    v: Iterable[np.ndarray], ref: Iterable[np.ndarray], pool: Executor | None = None
) -> tuple[list[float], list[float]]:
    """Per-frame PSNR and SSIM of ``v`` against ``ref`` (zipped, so the shorter sets the length).

    ``pool``: an optional process pool (score_clean / score_tierA use ``chunksize=4``); the values
    do not depend on it.
    """
    pairs = zip(v, ref, strict=False)
    out = list(pool.map(psnr_ssim, pairs, chunksize=4)) if pool is not None else list(map(psnr_ssim, pairs))
    return [o[0] for o in out], [o[1] for o in out]


def psnr_curve(v: np.ndarray, ref: np.ndarray) -> list[float]:
    """Per-frame PSNR of ``v`` against ``ref`` over their common length."""
    return [peak_signal_noise_ratio(r, f, data_range=255) for f, r in zip(v, ref, strict=False)]


def ssim_curve(v: np.ndarray, ref: np.ndarray) -> list[float]:
    """Per-frame SSIM of ``v`` against ``ref`` over their common length."""
    return [
        structural_similarity(r, f, channel_axis=-1, data_range=255) for f, r in zip(v, ref, strict=False)
    ]


def mse_curve(v: np.ndarray, ref: np.ndarray) -> list[float]:
    """Per-frame MSE on the 0..255 scale, float32 arithmetic (as score_tierA / score_errprop)."""
    return [float(((a.astype(np.float32) - b) ** 2).mean()) for a, b in zip(v, ref, strict=False)]


def mse_from_psnr(curve: Iterable[float]) -> float:
    """Mean MSE recovered exactly from a per-frame PSNR curve (score_clean's Persistence Skill input)."""
    return float(np.mean(255.0**2 / 10 ** (np.array(list(curve)) / 10)))


def load_lpips(device: str | None = None) -> torch.nn.Module:
    """LPIPS with AlexNet features in eval mode, moved to ``device`` if given."""
    import lpips

    net = lpips.LPIPS(net="alex", verbose=False).eval()
    return net.to(device) if device is not None else net


def _to_lpips_input(frames: np.ndarray, device: str | None) -> torch.Tensor:
    import torch

    t = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float()
    if device is not None:
        t = t.to(device)
    return t / 127.5 - 1


def lpips_curve(
    net: torch.nn.Module, a: np.ndarray, b: np.ndarray, batch: int = LPIPS_BATCH, device: str | None = None
) -> list[float]:
    """Per-frame LPIPS between two (T, H, W, 3) uint8 arrays of equal length.

    ``device``: where the frames go (the net must already be there); None keeps them on the CPU,
    as compute_fidelity / ablation_divergence did.
    """
    import torch

    vals = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            ta = _to_lpips_input(a[i : i + batch], device)
            tb = _to_lpips_input(b[i : i + batch], device)
            vals.extend(net(ta, tb).flatten().tolist())
    return vals


def lpips_mean(
    net: torch.nn.Module, a: np.ndarray, b: np.ndarray, batch: int = LPIPS_BATCH, device: str | None = None
) -> float:
    """Mean of ``lpips_curve`` (the robustness analyses' ``lpips_mean`` / ``L``)."""
    return float(np.mean(lpips_curve(net, a, b, batch, device)))


def frame_metrics(net: torch.nn.Module, v: np.ndarray, ref: np.ndarray, device: str | None = None) -> dict:
    """Mean PSNR, SSIM, LPIPS of ``v`` against ``ref`` over their common length (all frames).

    Equals evaluate_stage2_full.frame_metrics, compile_paper_table.vs, analyze_natural.cmp and the
    psnr/ssim/lpips of analyze_stage3.compare and analyze_stage5.
    """
    t = min(len(v), len(ref))
    v, ref = v[:t], ref[:t]
    return {"psnr": float(np.mean(psnr_curve(v, ref))),
            "ssim": float(np.mean(ssim_curve(v, ref))),
            "lpips": lpips_mean(net, v, ref, device=device)}  # fmt: skip


def mean_abs_pixel_diff(a: np.ndarray, b: np.ndarray, dtype=np.float64) -> float:
    """Mean |a - b| on the 0..255 scale. analyze_stage3 computes it in float64, analyze_stage2 in
    int16 (``dtype=np.int16``); the reduction differs in the last bits only."""
    return float(np.abs(a.astype(dtype) - b.astype(dtype)).mean())


def vs_real(
    net: torch.nn.Module,
    v: np.ndarray,
    gt: np.ndarray,
    pool: Executor | None = None,
    device: str | None = None,
    start: int = 1,
) -> dict:
    """Scores of a video against the real continuation, frames ``start``..T-1, as tier A and error
    propagation store them: mean psnr / ssim / lpips / mse and the psnr and lpips curves."""
    p, s = psnr_ssim_curves(v[start:], gt[start:], pool)
    lp = lpips_curve(net, v[start:], gt[start:], device=device)
    mse = mse_curve(v[start:], gt[start:])
    return dict(psnr=float(np.mean(p)), ssim=float(np.mean(s)), lpips=float(np.mean(lp)),
                mse=float(np.mean(mse)), curves=dict(psnr=p, lpips=lp))  # fmt: skip
