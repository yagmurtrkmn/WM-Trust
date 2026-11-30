import numpy as np

from surgwm.attacks.corruptions import fractal_transmission, gaussian, smoke


def image(h=40, w=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_fractal_transmission_range():
    f = fractal_transmission(40, 64, np.random.default_rng(0))
    assert f.shape == (40, 64) and f.dtype == np.float32
    assert f.min() == 0 and f.max() == 1


def test_smoke_range_and_identity():
    img = image()
    out = smoke(img, 0.3, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)
    assert np.array_equal(smoke(img, 0.0, np.random.default_rng(0)), img)  # strength 0: no plume


def test_smoke_moves_toward_airlight():
    black = np.zeros((40, 64, 3), np.uint8)
    out = smoke(black, 0.5, np.random.default_rng(0))
    assert out.min() >= 0 and out.max() <= 240  # at most the airlight, never above it
    assert out.mean() > 0


def test_gaussian():
    img = image()
    a, b = gaussian(img, 30, np.random.default_rng(1)), gaussian(img, 30, np.random.default_rng(1))
    assert np.array_equal(a, b) and a.dtype == np.uint8 and a.shape == img.shape
    assert np.array_equal(gaussian(img, 0, np.random.default_rng(1)), img)


def test_one_generator_for_all_frames():
    rng = np.random.default_rng(0)
    first = smoke(image(), 0.07, rng)
    second = smoke(image(), 0.07, rng)  # the generator moves on: a different plume
    assert not np.array_equal(first, second)
