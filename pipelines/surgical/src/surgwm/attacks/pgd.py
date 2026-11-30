"""Encoder-only L_inf PGD against the Wan 2.1 VAE (the PhotoGuard encoder attack), and its controls.

The attack maximises ||E(x + d) - E(x)||^2 subject to ||d||_inf <= eps, where E is the VAE
encoder of the conditioning frame. One backward per step, no diffusion rollout. Every attack is
paired with uniform random noise at the same budget: if PGD only matches random noise, a change in
the generated video is fragility, not an attack.

Frames are [1, 3, 1, H, W] tensors in [-1, 1]; ``budget(eps_255)`` converts a [0, 255] budget to
this scale. The VAE's encoder must be unwrapped first (``surgwm.vae.enable_encoder_grad``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from surgwm.vae import rel_disp

if TYPE_CHECKING:
    import torch

STEP_DIVISOR = 8  # default step size alpha = eps / 8
NO_LOG = 10**9  # log_every that prints only the last step


def budget(eps_255: float) -> float:
    """An L_inf budget on the [0, 255] scale as a step on the [-1, 1] tensor scale."""
    return eps_255 / 255 * 2


def pgd(
    vae, x: torch.Tensor, eps: float, alpha: float, steps: int, log_every: int = 25
) -> tuple[torch.Tensor, list[dict], torch.Tensor]:
    """L_inf PGD ascending ||E(x + d) - E(x)||^2. Returns (delta, curve, z0).

    Uniform random start in the eps-ball (d = 0 is a stationary point of the objective: the
    gradient of the squared distance vanishes there), signed-gradient steps of ``alpha``, then
    projection onto the eps-ball and onto the valid pixel range [-1, 1] after every step. The start
    draws from torch's global generator. ``curve`` holds the objective and the relative latent
    displacement every ``log_every`` steps and at the last step (the extra encode is printed too).
    """
    import torch

    with torch.no_grad():
        z0 = vae.encode(x).float()
    delta = torch.empty_like(x).uniform_(-eps, eps).requires_grad_(True)
    curve = []
    for i in range(steps):
        z = vae.encode((x + delta).clamp(-1, 1))
        obj = (z.float() - z0).pow(2).mean()
        (g,) = torch.autograd.grad(obj, delta)
        with torch.no_grad():
            delta += alpha * g.sign()  # sign step: the gradient is ~1e-8, only its direction is used
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(-1, 1) - x)  # keep the perturbed frame itself in range
        if i % log_every == 0 or i == steps - 1:
            with torch.no_grad():
                d = rel_disp(vae.encode((x + delta).clamp(-1, 1)).float(), z0)
            curve.append({"step": i, "obj": float(obj), "rel_disp": d})
            print(f"    step {i:4d}  obj {float(obj):.6e}  rel_disp {d:.4f}")
    return delta.detach(), curve, z0


def random_perturbation(
    x: torch.Tensor, eps: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """The same-budget control: x + U[-eps, eps] per pixel, clamped to [-1, 1].

    Without ``generator`` it draws from torch's global generator, as every stage did; tier A passes
    a seeded one.
    """
    import torch

    return (x + torch.empty_like(x).uniform_(-eps, eps, generator=generator)).clamp(-1, 1)


def psnr_255(xp: torch.Tensor, x: torch.Tensor) -> float:
    """PSNR (dB) of a perturbed frame against the clean one, from the MSE on the [0, 255] scale.

    ``20 log10 255 - 10 log10 max(mse, 1e-12)`` (attack_pgd, match_displacement).
    """
    dpix = (xp - x) / 2 * 255
    return float(20 * np.log10(255.0) - 10 * np.log10(max(dpix.pow(2).mean().item(), 1e-12)))


def psnr_unit(xp: torch.Tensor, x: torch.Tensor) -> float:
    """PSNR (dB) from the MSE on the [0, 1] scale, ``10 log10(1 / mse)``, inf if identical
    (eps_sweep, the stage-4 and stage-5 manifests). Equal to ``psnr_255`` up to rounding."""
    mse = ((xp - x) / 2).pow(2).mean().item()
    return 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")


def perturbation_size(xp: torch.Tensor, x: torch.Tensor) -> tuple[float, float]:
    """(L_inf, RMSE) of the perturbation on the [0, 255] scale."""
    dpix = (xp - x) / 2 * 255
    return float(dpix.abs().max()), float(dpix.pow(2).mean().sqrt())
