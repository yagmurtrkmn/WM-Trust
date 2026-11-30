import math

import pytest
import torch

from surgwm.attacks.eot import eot_pgd
from surgwm.attacks.pgd import budget, perturbation_size, pgd, psnr_255, psnr_unit, random_perturbation
from surgwm.attacks.universal import apply, transfer_matrix, universal_pgd
from surgwm.vae import rel_disp


class LinearVAE:
    """Stand-in for the Wan VAE: a fixed random linear map of the frame, differentiable."""

    def __init__(self, shape=(1, 3, 1, 8, 12), dim=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(dim, math.prod(shape), generator=g)

    def encode(self, x):
        return (self.w @ x.reshape(-1)).reshape(1, -1)


def frame(seed=0, shape=(1, 3, 1, 8, 12)):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(shape, generator=g) * 2 - 1
    x[..., 0, 0] = 1.0  # pixels at the range limits, where the projection has to clip
    x[..., 0, 1] = -1.0
    return x


def test_budget():
    assert budget(8) == pytest.approx(16 / 255)
    assert budget(0) == 0


def test_pgd_stays_in_eps_ball_and_pixel_range():
    torch.manual_seed(0)
    vae, x, eps = LinearVAE(), frame(), budget(8)
    delta, curve, z0 = pgd(vae, x, eps, eps / 8, steps=10)
    assert delta.abs().max() <= eps + 1e-7
    assert (x + delta).min() >= -1 and (x + delta).max() <= 1
    assert [c["step"] for c in curve] == [0, 9]
    assert torch.equal(z0, vae.encode(x).float())


def test_pgd_beats_random_and_is_seeded():
    vae, x, eps = LinearVAE(), frame(), budget(8)
    torch.manual_seed(1)
    d1, _, z0 = pgd(vae, x, eps, eps / 8, steps=20)
    torch.manual_seed(1)
    d2, _, _ = pgd(vae, x, eps, eps / 8, steps=20)
    assert torch.equal(d1, d2)
    d_pgd = rel_disp(vae.encode((x + d1).clamp(-1, 1)), z0)
    d_rnd = rel_disp(vae.encode(random_perturbation(x, eps)), z0)
    assert d_pgd > d_rnd


def test_random_perturbation():
    x, eps = frame(), budget(8)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    a, b = random_perturbation(x, eps, generator=g1), random_perturbation(x, eps, generator=g2)
    assert torch.equal(a, b)
    assert a.min() >= -1 and a.max() <= 1
    assert (a - x).abs().max() <= eps + 1e-7


def test_psnr_and_size():
    x = frame()
    xp = (x + budget(8)).clamp(-1, 1)
    assert psnr_255(xp, x) == pytest.approx(psnr_unit(xp, x), abs=1e-4)
    assert psnr_unit(x, x) == float("inf")
    assert psnr_255(x, x) == pytest.approx(20 * math.log10(255) + 120)  # MSE floored at 1e-12
    linf, rmse = perturbation_size(xp, x)
    assert linf == pytest.approx(8, abs=1e-4)
    assert 0 < rmse <= linf


def test_universal_pgd_stays_in_eps_ball():
    torch.manual_seed(0)
    vae, eps = LinearVAE(), budget(8)
    xs = [frame(s) for s in range(3)]
    z0s = [vae.encode(x).float() for x in xs]
    delta = universal_pgd(vae, xs, z0s, eps, eps / 8, steps=5)
    assert delta.shape == xs[0].shape
    assert delta.abs().max() <= eps + 1e-7
    assert apply(xs[0], delta).min() >= -1 and apply(xs[0], delta).max() <= 1


def test_transfer_matrix():
    vae = LinearVAE()
    xs = [frame(s) for s in range(3)]
    z0s = [vae.encode(x).float() for x in xs]
    zero = [torch.zeros_like(x) for x in xs]
    assert (transfer_matrix(vae, xs, zero, z0s) == 0).all()
    m = transfer_matrix(vae, xs, [torch.full_like(x, 0.01) for x in xs], z0s)
    assert m.shape == (3, 3) and (m > 0).all()


def test_eot_pgd_without_denoiser():
    vae, x, eps = LinearVAE(), frame(), budget(8)
    z0 = vae.encode(x).float()
    adv = eot_pgd(vae, None, x, z0, sigma=0.05, eps=eps, alpha=eps / 8, steps=3, n_eot=2, seed=7)
    assert (adv - x).abs().max() <= eps + 1e-6
    assert adv.min() >= -1 and adv.max() <= 1
    again = eot_pgd(vae, None, x, z0, sigma=0.05, eps=eps, alpha=eps / 8, steps=3, n_eot=2, seed=7)
    assert torch.equal(adv, again)
