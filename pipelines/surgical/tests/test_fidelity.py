import numpy as np
import pytest
import torch

from surgwm.metrics.fidelity import (
    frame_metrics,
    lpips_curve,
    mean_abs_pixel_diff,
    mse_curve,
    mse_from_psnr,
    psnr,
    psnr_curve,
    psnr_ssim,
    psnr_ssim_curves,
    ssim_curve,
    vs_real,
)


def video(t=5, h=24, w=32, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (t, h, w, 3), dtype=np.uint8)


class FakeLPIPS(torch.nn.Module):
    """Mean squared difference per sample, shaped like lpips' (N, 1, 1, 1) output."""

    def forward(self, a, b):
        assert a.min() >= -1 and a.max() <= 1
        return ((a - b) ** 2).mean(dim=(1, 2, 3), keepdim=True)


def test_identical_frames():
    v = video()
    p, s = psnr_ssim((v[0], v[0]))
    assert p == np.inf and s == pytest.approx(1.0)
    assert all(x == np.inf for x in psnr_curve(v, v))
    assert ssim_curve(v, v) == pytest.approx([1.0] * len(v))
    assert mse_curve(v, v) == [0.0] * len(v)
    assert mean_abs_pixel_diff(v, v) == 0.0


def test_psnr_known_answer():
    a = np.zeros((1, 8, 8, 3), np.uint8)
    b = np.full((1, 8, 8, 3), 10, np.uint8)  # MSE 100
    assert psnr_curve(b, a)[0] == pytest.approx(10 * np.log10(255**2 / 100))
    assert mse_curve(b, a) == [100.0]
    assert mse_from_psnr(psnr_curve(b, a)) == pytest.approx(100.0)
    assert mean_abs_pixel_diff(b, a) == 10.0
    assert mean_abs_pixel_diff(b, a, dtype=np.int16) == 10.0


def test_curves_and_pool_agree():
    from concurrent.futures import ThreadPoolExecutor

    v, ref = video(seed=1), video(seed=2)
    p0, s0 = psnr_ssim_curves(v, ref)
    with ThreadPoolExecutor(2) as pool:
        p1, s1 = psnr_ssim_curves(v, ref, pool)
    assert p0 == p1 and s0 == s1
    assert p0 == psnr_curve(v, ref) and s0 == ssim_curve(v, ref)


def test_lpips_curve_batches_and_scaling():
    net = FakeLPIPS()
    a, b = video(t=11, seed=3), video(t=11, seed=4)
    c8 = lpips_curve(net, a, b)
    c3 = lpips_curve(net, a, b, batch=3)
    assert len(c8) == 11 and c8 == pytest.approx(c3)
    fa, fb = a.astype(np.float32) / 127.5 - 1, b.astype(np.float32) / 127.5 - 1
    ref = ((fa - fb) ** 2).mean(axis=(1, 2, 3))
    assert c8 == pytest.approx(ref.tolist(), rel=1e-5)
    assert lpips_curve(net, a, a) == [0.0] * 11


def test_frame_metrics_and_vs_real():
    net = FakeLPIPS()
    v, gt = video(t=6, seed=5), video(t=7, seed=6)
    m = frame_metrics(net, v, gt)
    assert set(m) == {"psnr", "ssim", "lpips"}
    assert m["psnr"] == pytest.approx(np.mean(psnr_curve(v, gt[:6])))
    r = vs_real(net, v, gt[:6])
    assert len(r["curves"]["psnr"]) == 5  # frames 1..T-1
    assert r["mse"] == pytest.approx(np.mean(mse_curve(v[1:], gt[1:6])))
    frozen = np.broadcast_to(gt[0], gt.shape)
    assert vs_real(net, frozen, gt)["psnr"] == pytest.approx(np.mean(psnr_curve(frozen[1:], gt[1:])))


def test_float64_psnr_matches_skimage():
    a, b = video(t=1, seed=7)[0], video(t=1, seed=8)[0]
    assert psnr(a, b) == pytest.approx(psnr_curve(a[None], b[None])[0], rel=1e-12)
    assert psnr(a, a) == float("inf")
