import numpy as np
import pytest
import torch

from surgwm.defences.denoise import (
    DRAWS,
    linear_alphas_cumprod,
    noisy,
    smoothed_latents,
    tile_grid,
    timestep_for_sigma,
)
from surgwm.defences.preprocess import DEFENCES, bit_depth, blur, jpeg, median, resample
from surgwm.defences.verdict import DIFFERENT_SCENE, verdict


def image(h=48, w=80, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_defences_keep_shape_and_dtype():
    names = "jpeg95 jpeg85 jpeg75 jpeg50 blur0.5 blur1.0 blur2.0 bits6 bits5 bits4 median3 resize0.5"
    assert [n for n, _ in DEFENCES] == names.split()
    img = image()
    for _, fn in DEFENCES:
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_single_defences():
    a = np.array([[[0, 3, 4], [128, 254, 255]]], np.uint8)
    assert bit_depth(a, 6).tolist() == [[[2, 2, 6], [130, 254, 254]]]
    flat = np.full((32, 32, 3), 77, np.uint8)
    for out in (blur(flat, 2.0), median(flat, 3), resample(flat, 0.5)):
        assert np.array_equal(out, flat)
    assert np.abs(jpeg(flat, 95).astype(int) - 77).max() <= 1


def test_verdict():
    assert verdict(0.8, 0.8).startswith("UNUSABLE")
    assert verdict(0.2, 0.24).startswith("WORKS")
    assert verdict(0.2, 1.0).startswith("partial")
    assert verdict(0.2, 2.0) == "ATTACK SURVIVES"
    assert verdict(0.2, 1.0, undefended=1.5) == "ATTACK SURVIVES"
    assert DIFFERENT_SCENE == 0.736


def test_adm_timestep_for_sigma():
    abar = torch.tensor(linear_alphas_cumprod(), dtype=torch.float64)
    t, a = timestep_for_sigma(abar, 0.10)
    assert t == 57
    assert (1 - a) / a == pytest.approx(0.2**2, rel=0.05)
    assert timestep_for_sigma(abar, 0.0)[0] == 0


def test_tiles_cover_a_frame():
    pad_h, pad_w, coords = tile_grid(704, 1280)
    assert (pad_h, pad_w) == (128, 128) and len(coords) == 28
    covered = np.zeros((704 + pad_h, 1280 + pad_w), bool)
    for y, x in coords:
        covered[y : y + 256, x : x + 256] = True
    assert covered.all()


def test_noisy():
    x = torch.rand(1, 3, 1, 8, 8) * 2 - 1
    assert noisy(x, 0.0, torch.Generator().manual_seed(0)) is x
    a = noisy(x, 0.1, torch.Generator().manual_seed(0))
    b = noisy(x, 0.1, torch.Generator().manual_seed(0))
    assert torch.equal(a, b) and a.min() >= -1 and a.max() <= 1


class SumVAE:
    def encode(self, x):
        return x.reshape(1, -1)


def test_smoothed_latents_are_nested_running_means():
    x = torch.rand(1, 3, 1, 8, 8) * 2 - 1
    z = smoothed_latents(SumVAE(), None, x, 0.1, seed=3)
    assert sorted(z) == list(DRAWS)
    first = noisy(x, 0.1, torch.Generator().manual_seed(3))
    assert torch.equal(z[1], SumVAE().encode(first))
    assert torch.allclose(smoothed_latents(SumVAE(), None, x, 0.0, seed=3)[32], x.reshape(1, -1))
    only = smoothed_latents(SumVAE(), None, x, 0.1, seed=3, n_max=1, denoise_only=True)
    assert list(only) == [1] and torch.equal(only[1], x.reshape(1, -1))
