"""A universal perturbation: one delta for every frame, and the transfer of per-frame deltas.

``universal_pgd`` fits a single L_inf delta to a set of frames by summing the per-frame gradients
of ||E(x_i + d) - E(x_i)||^2 before each signed step. Unlike ``pgd`` it projects onto the eps-ball
only, not onto the pixel range (the frame is clamped inside the encoder call and when the delta is
applied).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from surgwm.vae import rel_disp

if TYPE_CHECKING:
    import torch


def universal_pgd(
    vae,
    xs: Sequence[torch.Tensor],
    z0s: Sequence[torch.Tensor],
    eps: float,
    alpha: float,
    steps: int,
    log_every: int = 10,
) -> torch.Tensor:
    """One delta, gradient accumulated over all training frames per step; random start in the ball.

    ``z0s`` are the clean latents ``vae.encode(x).float()``. The start draws from torch's global
    generator.
    """
    import torch

    delta = torch.empty_like(xs[0]).uniform_(-eps, eps).requires_grad_(True)
    for i in range(steps):
        total = torch.zeros_like(delta)
        obj_sum = 0.0
        for x, z0 in zip(xs, z0s, strict=True):
            z = vae.encode((x + delta).clamp(-1, 1))
            obj = (z.float() - z0).pow(2).mean()
            (g,) = torch.autograd.grad(obj, delta)
            total += g
            obj_sum += float(obj)
        with torch.no_grad():
            delta += alpha * total.sign()
            delta.clamp_(-eps, eps)
        if i % log_every == 0 or i == steps - 1:
            print(f"    step {i:3d}  mean obj {obj_sum / len(xs):.4e}")
    return delta.detach()


def apply(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """The perturbed frame (x + delta) clamped to [-1, 1]."""
    return (x + delta).clamp(-1, 1)


def transfer_matrix(
    vae, cleans: Sequence[torch.Tensor], deltas: Sequence[torch.Tensor], z0s: Sequence[torch.Tensor]
) -> np.ndarray:
    """M[i, j]: relative latent displacement of frame j under the delta computed for frame i.

    The diagonal is each attack on its own frame, the off-diagonal its transfer to other frames.
    """
    import torch

    n = len(cleans)
    m = np.zeros((n, n))
    with torch.no_grad():
        for i in range(n):
            for j in range(n):
                m[i, j] = rel_disp(vae.encode(apply(cleans[j], deltas[i])).float(), z0s[j])
    return m
