"""Pixel metrics against the code they were copied from.

What these tests prove: the text of the copied functions is still that text, and the wrappers
around scikit-image compute what the original line computed, on frames made here.

What they do not prove: that the surgical numbers come out of this code. That needs the surgical
videos, which are not in this repository. The check for it is one command on the machine that has
them, rescoring four clips and comparing with summary.json.

LPIPS is checked for text only: it needs the package and its weights, and the numbers it produces
are not reproducible from anything stored here.
"""
import inspect

import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from wmtrust.metrics import pixel

# ---- the originals, frozen here verbatim (the original surgical codebase, compute_fidelity.py) ---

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


def frames(seed, t=4, h=48, w=64):
    """Two clips: a smooth scene and a blurred, noisier version of it, both uint8."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (t, h, w, 3)).astype(float)
    for _ in range(3):                      # cheap blur, so the frames look like frames
        base = (base + np.roll(base, 1, axis=1) + np.roll(base, 1, axis=2)) / 3
    gt = np.clip(base, 0, 255).astype(np.uint8)
    gen = np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8)
    return gt, gen


def test_copied_sources_are_verbatim():
    assert inspect.getsource(pixel.lpips_curve) == inspect.getsource(lpips_curve)
    assert inspect.getsource(pixel.motion_curve) == inspect.getsource(motion_curve)


def test_psnr_and_ssim_match_the_original_lines():
    for seed in range(5):
        gt, gen = frames(seed)
        T = len(gen)
        original_psnr = [peak_signal_noise_ratio(gt[t], gen[t], data_range=255) for t in range(T)]
        original_ssim = [structural_similarity(gt[t], gen[t], channel_axis=-1, data_range=255)
                         for t in range(T)]
        assert pixel.psnr_curve(gt, gen) == original_psnr
        assert pixel.ssim_curve(gt, gen) == original_ssim


def test_motion_matches_the_original():
    _, gen = frames(0)
    assert pixel.motion_curve(gen) == motion_curve(gen)
    assert len(pixel.motion_curve(gen)) == len(gen) - 1


def test_ssim_keeps_the_default_window():
    """The Wang et al. settings give a different number; this records which one is in use."""
    gt, gen = frames(1)
    default = pixel.ssim_curve(gt, gen)[0]
    wang = structural_similarity(gt[0], gen[0], channel_axis=-1, data_range=255,
                                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
    assert default != wang
    assert abs(default - wang) < 0.1          # same metric, different window, not a different scale


def test_lpips_net_is_alex():
    """The group's decision, held in the code rather than in a sentence: vgg is a different scale."""
    import inspect as _inspect
    assert _inspect.signature(pixel.lpips_model).parameters["net"].default == "alex"
    assert 'lpips.LPIPS(net=net, verbose=False).eval()' in _inspect.getsource(pixel.lpips_model)


def test_summary_shape():
    gt, gen = frames(2)
    psnr, ssim = pixel.psnr_curve(gt, gen), pixel.ssim_curve(gt, gen)
    lp = [0.1, 0.2, 0.3, 0.4]
    s = pixel.summary_from_curves(psnr, ssim, lp, pixel.motion_curve(gen), pixel.motion_curve(gt))
    assert s["frames"] == 4
    assert s["first_frame"]["psnr"] == psnr[0]
    assert s["overall"]["lpips"] == pytest.approx(0.25)
