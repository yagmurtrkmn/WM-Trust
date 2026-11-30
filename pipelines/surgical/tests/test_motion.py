import cv2
import numpy as np
import pytest

from surgwm.metrics.motion import (
    flicker,
    flow_curve,
    flow_mean,
    flow_stats,
    grey,
    motion_curve,
    motion_ratio,
    sharpness,
)


def texture(h=128, w=160, seed=0):
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur(rng.integers(0, 256, (h + 40, w + 40)).astype(np.float32), (0, 0), 3)
    t = (t - t.min()) / (t.max() - t.min()) * 255
    return np.repeat(t.astype(np.uint8)[..., None], 3, axis=2)


def translating(n=4, dx=4):
    big = texture()
    return np.stack([big[20:148, 20 + i * dx : 180 + i * dx] for i in range(n)])


def test_constant_video_has_no_motion():
    v = np.repeat(texture()[None, 20:148, 20:180], 5, axis=0)
    assert flicker(v) == 0.0
    assert motion_curve(v) == [0.0] * 4
    # Farneback leaves a few thousandths of a pixel on identical frames
    assert flow_mean(v) == pytest.approx(0.0, abs=0.01)
    s = flow_stats(v)
    assert s["total"] == pytest.approx(0.0, abs=0.01) and s["object"] == pytest.approx(0.0, abs=0.01)


def test_flicker_known_answer():
    v = np.zeros((3, 4, 4, 3), np.uint8)
    v[1] = 255
    assert flicker(v) == pytest.approx(1.0)
    assert motion_curve(v) == pytest.approx([1.0, 1.0])


def test_translation_is_camera_motion():
    v = translating(dx=4)
    full = flow_mean(v, scale=None)
    half = flow_mean(v, scale=0.5, rescale=True)
    assert full == pytest.approx(4.0, rel=0.15)
    assert half == pytest.approx(4.0, rel=0.2)
    assert flow_mean(v, scale=0.5, rescale=False) == pytest.approx(half * 0.5, rel=1e-6)
    s = flow_stats(v)
    assert s["total"] == pytest.approx(half, rel=1e-5)  # same flow, field scaled before the norm
    assert s["camera"] > 0.8 * s["total"] and s["object"] < 0.3 * s["total"]


def test_flow_variants_shapes():
    v = translating(n=3)
    assert len(flow_curve(v)) == 2
    assert grey(v, None)[0].shape == (128, 160)
    assert grey(v, 0.5)[0].shape == (64, 80)
    assert np.isnan(flow_mean(v[:1]))
    m32 = flow_mean(v, scale=None, mean_dtype=np.float32)
    assert m32 == pytest.approx(flow_mean(v, scale=None), rel=1e-6)


def test_motion_ratio_pooled():
    assert motion_ratio([1.0, 3.0], [2.0, 2.0]) == 1.0  # sum/sum, not mean of ratios (0.5, 1.5)
    assert motion_ratio([1.0, 1.0], [4.0, 1.0]) == pytest.approx(0.4)


def test_sharpness_flat_frame():
    v = np.full((2, 16, 16, 3), 7, np.uint8)
    assert sharpness(v) == [0.0, 0.0]
