import numpy as np
import pytest
import torch

from surgwm.vae import rel_disp, to_array, to_tensor


def test_rel_disp():
    z0 = torch.ones(2, 8)
    assert rel_disp(2 * z0, z0) == pytest.approx(1.0)
    assert rel_disp(z0, z0) == 0.0


def test_array_tensor_round_trip():
    a = np.random.default_rng(0).integers(0, 256, (6, 10, 3), dtype=np.uint8)
    t = to_tensor(a, device="cpu")
    assert t.shape == (1, 3, 1, 6, 10) and t.dtype == torch.float32
    assert t.min() >= -1 and t.max() <= 1
    assert np.array_equal(to_array(t), a)
    assert (to_array(torch.full_like(t, 2.0)) == 255).all() and (
        to_array(torch.full_like(t, -2.0)) == 0
    ).all()
