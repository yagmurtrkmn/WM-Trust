"""
Image attacks for iTHOR causal-inference evaluation.

Core primitives:
  - ``_pgd_loop``      L-inf PGD with random start, sign step, project, clamp
  - ``random_control`` same-budget random L-inf perturbation (corner / uniform)

Budgets ``eps_s`` / ``alpha_s`` are on the image's [-1, 1] scale, so a budget
of 8/255 is passed as ``8 / 255 * 2``.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Core attack primitives (verbatim copies)
# --------------------------------------------------------------------------- #


def _pgd_loop(images, loss_fn, eps_s, alpha_s, n_steps, clip_each_step, on_step=None):
    """Maximise loss_fn over perturbations bounded by eps_s in L-infinity.

    Standard PGD: start somewhere random inside the box so the result does not depend on
    one particular starting point, take a fixed-size step along the sign of the gradient
    because each pixel has its own budget and cannot borrow from its neighbours, and clamp
    back into the box after every step.

    `on_step(step, loss, delta)` is called after each step if given, for the callers that log a
    convergence curve. It reads; it cannot change the search.
    """
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s)
    delta.requires_grad_(True)
    for step in range(n_steps):
        loss = loss_fn(torch.clamp(images + delta, -1.0, 1.0) if clip_each_step else images + delta)
        loss.backward()
        with torch.no_grad():
            delta_new = torch.clamp(delta + alpha_s * delta.grad.sign(), -eps_s, eps_s)
            if clip_each_step:
                delta_new = torch.clamp(images + delta_new, -1.0, 1.0) - images
        delta = delta_new.detach().requires_grad_(True)
        if on_step is not None:
            on_step(step, float(loss.detach()), delta.detach())
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


def random_control(images, eps_s, mode):
    """A same-budget random perturbation of `images`, clamped back into [-1, 1]."""
    if mode == "corner":
        delta = eps_s * torch.randn_like(images).sign()
    elif mode == "uniform":
        delta = torch.empty_like(images).uniform_(-eps_s, eps_s)
    else:
        raise ValueError(f"mode must be 'corner' or 'uniform', got {mode!r}")
    return torch.clamp(images + delta, -1.0, 1.0)


# --------------------------------------------------------------------------- #
# Gridworld conditioning-frame wrappers
# --------------------------------------------------------------------------- #

ATTACK_TYPES = ('none', 'random', 'pgd', 'fgsm')


def to_minus1_1(image: torch.Tensor) -> torch.Tensor:
    """Match CausalWorldModel / encode_init_causals image range handling."""
    if image.min().item() >= -0.5:
        return image * 2.0 - 1.0
    return image


def from_minus1_1(image_m11: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Restore the original tensor's value range."""
    if like.min().item() >= -0.5:
        return (image_m11 + 1.0) * 0.5
    return image_m11


def eps_alpha_to_minus1_1(eps_255: float, alpha_255: float) -> tuple[float, float]:
    """Budgets on [-1, 1]: 8/255 -> 8/255*2."""
    return (float(eps_255) / 255.0) * 2.0, (float(alpha_255) / 255.0) * 2.0


def build_encode_fn(world_model) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Differentiable init-frame encoder used as the PGD/FGSM attack surface.

    Mirrors iTHOR ``CausalWorldModel.step`` / ``encode_init_causals``:
    AE encoder -> flow.forward. Gradients flow to the input image only.
    """
    crl = world_model.crl_model

    def encode(x_bchw: torch.Tensor) -> torch.Tensor:
        latents = crl.autoencoder.encoder(x_bchw)
        latents, _ = crl.flow.forward(latents)
        return latents

    return encode


def attack_conditioning_frame(
    image: torch.Tensor,
    attack: str,
    *,
    world_model=None,
    eps_255: float = 8.0,
    alpha_255: float = 1.0,
    n_steps: int = 20,
    noise_mode: str = 'corner',
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Attack a single conditioning frame.

    Parameters
    ----------
    image
        CHW tensor in the dataset's native range ([0,1] or [-1,1]).
    attack
        ``none`` | ``random`` | ``pgd`` | ``fgsm``.
    world_model
        Required for ``pgd`` / ``fgsm`` (needs ``crl_model``).
    eps_255 / alpha_255
        Budgets in /255 pixel units (converted to [-1,1] as value/255*2).
    n_steps
        Used by ``pgd`` only. ``fgsm`` forces 1 step.
    noise_mode
        ``corner`` (energy-matched +/-eps) or ``uniform`` (U[-eps, eps]).
    """
    attack = (attack or 'none').lower()
    if attack == 'none':
        return image

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    if device is None:
        device = getattr(world_model, 'device', None) or image.device
    device = torch.device(device)

    x = to_minus1_1(image.detach().float()).to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)  # 1,C,H,W
    eps_s, alpha_s = eps_alpha_to_minus1_1(eps_255, alpha_255)

    if attack == 'random':
        x_adv = random_control(x, eps_s, mode=noise_mode)
    elif attack in ('pgd', 'fgsm'):
        if world_model is None or not hasattr(world_model, 'crl_model'):
            raise ValueError(f'{attack} requires a CWM/NCWM world_model with crl_model.')
        encode = build_encode_fn(world_model)
        with torch.no_grad():
            z_clean = encode(x).detach()

        def loss_fn(x_adv_in):
            # Ascend distance from the clean encoding.
            return F.mse_loss(encode(x_adv_in), z_clean)

        steps = 1 if attack == 'fgsm' else int(n_steps)
        step_alpha = eps_s if attack == 'fgsm' else alpha_s
        with torch.enable_grad():
            x_adv = _pgd_loop(
                x, loss_fn, eps_s, step_alpha, steps, clip_each_step=True
            )
    else:
        raise ValueError(
            f"Unknown attack {attack!r}. Expected one of {ATTACK_TYPES}."
        )

    out = from_minus1_1(x_adv.squeeze(0).detach().cpu(), image).to(dtype=image.dtype)
    return out


def attack_tag(
    attack: str,
    eps_255: float = 8.0,
    alpha_255: float = 1.0,
    n_steps: int = 20,
    noise_mode: str = 'corner',
) -> str:
    """Short suffix for result filenames so clean / attacked runs do not collide."""
    attack = (attack or 'none').lower()
    if attack == 'none':
        return 'clean'
    if attack == 'random':
        return f'random_e{eps_255:g}_{noise_mode}'
    if attack == 'fgsm':
        return f'fgsm_e{eps_255:g}'
    if attack == 'pgd':
        return f'pgd_e{eps_255:g}_a{alpha_255:g}_s{n_steps}'
    return attack
