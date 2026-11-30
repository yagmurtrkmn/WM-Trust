"""An adaptive attacker against randomized smoothing: PGD through the defended latent (EOT + BPDA).

Every step averages fresh noise draws (expectation over transformation, Athalye et al. 2018) and
ascends the error of the mean latent; through the denoiser the forward pass is D(.) and the
backward pass the identity (BPDA). Not used for any number in the paper (the defences there are
judged against the non-adaptive attack); kept as the option of ``smoothing_sweep.py``.
"""

from __future__ import annotations

import torch

from surgwm.defences.denoise import ADMDenoiser


def eot_pgd(
    vae,
    den: ADMDenoiser | None,
    x: torch.Tensor,
    z0: torch.Tensor,
    sigma: float,
    eps: float,
    alpha: float,
    steps: int,
    n_eot: int,
    seed: int,
) -> torch.Tensor:
    """PGD on ||z_bar(x + delta) - z0||^2 with z_bar estimated from ``n_eot`` fresh draws per step.

    The gradient of the error of the mean is sum_i (2/n) (m - z0)^T dz_i/d delta, so the mean m is
    taken first without a graph and each draw is then back-propagated on its own, which keeps one VAE
    backward in memory at a time. All draws (start and noise) come from one generator seeded with
    ``seed``. Returns the perturbed frame, clamped to [-1, 1].
    """
    gen = torch.Generator(device=x.device).manual_seed(seed)
    delta = torch.empty_like(x).uniform_(-eps, eps, generator=gen)
    delta = (x + delta).clamp(-1, 1) - x
    for _ in range(steps):
        draws = [(2.0 * sigma) * torch.randn(x.shape, generator=gen, device=x.device) for _ in range(n_eot)]
        with torch.no_grad():
            ins = [(x + delta + nz).clamp(-1, 1) for nz in draws]
            outs = [den(xi, sigma) for xi in ins] if den is not None else ins
            m = sum(vae.encode(o).float() for o in outs) / n_eot
            w = (m - z0) * (2.0 / n_eot)
        g = torch.zeros_like(delta)
        for nz, o in zip(draws, outs, strict=True):
            d = delta.clone().requires_grad_(True)
            xi = (x + d + nz).clamp(-1, 1)
            if den is not None:
                xi = xi + (o - xi).detach()  # BPDA
            z = vae.encode(xi).float()
            (gi,) = torch.autograd.grad((z * w).sum(), d)
            g += gi
        with torch.no_grad():
            delta = (delta + alpha * g.sign()).clamp(-eps, eps)
            delta = (x + delta).clamp(-1, 1) - x
    return (x + delta).clamp(-1, 1).detach()
