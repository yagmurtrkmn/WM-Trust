"""Randomized smoothing at the encoder, with a one-step diffusion denoiser (C-DAPT).

A smoothing sample x + sigma * xi is cleaned by one denoising step of the 256x256 unconditional
ImageNet ADM (guided-diffusion), the denoiser of Carlini et al. (2023); the defended latent is the
mean over N such samples,

    z_bar(x) = (1/N) sum_i E( D( x + sigma * xi_i ) ),   xi_i ~ N(0, I),   D = identity or ADM.

sigma is on the [0, 1] pixel scale (2 sigma on the [-1, 1] tensors). C-DAPT, the defence of the
generated tables, is one draw at sigma 0.10 through the denoiser.

ADM itself is not a pip dependency: ``ADMDenoiser`` imports ``guided_diffusion`` if it is installed
and otherwise loads it from the checkout at ``paths.adm_repo()`` (scripts/download_weights.sh).
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys

import numpy as np
import torch

from surgwm import paths

DRAWS = (1, 8, 32)  # noise draws averaged; nested running means of the same 32 draws
TILE, STRIDE, TILE_BATCH = 256, 192, 28  # 28 tiles cover a 1280x704 frame

# The 256x256 unconditional ADM, as guided-diffusion's model card configures it
ADM_CFG = dict(
    image_size=256,
    num_channels=256,
    num_res_blocks=2,
    num_heads=4,
    num_head_channels=64,
    attention_resolutions="32,16,8",
    channel_mult="",
    dropout=0.0,
    class_cond=False,
    use_checkpoint=False,
    use_scale_shift_norm=True,
    resblock_updown=True,
    use_fp16=False,
    use_new_attention_order=False,
    learn_sigma=True,
    diffusion_steps=1000,
    noise_schedule="linear",
    timestep_respacing="",
    use_kl=False,
    predict_xstart=False,
    rescale_timesteps=False,
    rescale_learned_sigmas=False,
    num_heads_upsample=-1,
)


def _script_util():
    """``guided_diffusion.script_util``: the installed package, else the checkout in paths.adm_repo()."""
    try:
        return importlib.import_module("guided_diffusion.script_util")
    except ModuleNotFoundError:
        pass
    root = paths.adm_repo() / "guided_diffusion"
    if not (root / "__init__.py").exists():
        raise ModuleNotFoundError(f"guided_diffusion is not installed and not found at {root}")
    spec = importlib.util.spec_from_file_location(
        "guided_diffusion", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["guided_diffusion"] = module
    spec.loader.exec_module(module)
    return importlib.import_module("guided_diffusion.script_util")


def linear_alphas_cumprod(steps: int = 1000) -> np.ndarray:
    """alpha-bar of guided-diffusion's linear schedule (betas 1e-4 .. 0.02), for checks without the
    model; ``ADMDenoiser`` uses the diffusion object's own array."""
    betas = np.linspace(1000 / steps * 0.0001, 1000 / steps * 0.02, steps, dtype=np.float64)
    return np.cumprod(1.0 - betas)


def timestep_for_sigma(abar: torch.Tensor, sigma01: float) -> tuple[int, float]:
    """The diffusion step t whose noise level matches sigma, and alpha-bar at t.

    A smoothing sample N(x, s^2 I) scaled by sqrt(a_t) matches the forward process at the t where
    s^2 = (1 - a_t) / a_t, with s on the model's [-1, 1] scale (twice the [0, 1] sigma).
    """
    s = 2.0 * float(sigma01)
    t = int(torch.argmin(((1.0 - abar) / abar - s * s).abs()).item())
    return t, float(abar[t])


def tile_grid(
    h: int, w: int, tile: int = TILE, stride: int = STRIDE
) -> tuple[int, int, list[tuple[int, int]]]:
    """(pad_h, pad_w, top-left corners): the frame is reflect-padded at the bottom and right so that
    tiles of ``tile`` at ``stride`` cover it exactly."""
    pad_h = (-(h - tile)) % stride
    pad_w = (-(w - tile)) % stride
    coords = [
        (y, xx)
        for y in range(0, h + pad_h - tile + 1, stride)
        for xx in range(0, w + pad_w - tile + 1, stride)
    ]
    return pad_h, pad_w, coords


class ADMDenoiser:
    """One-shot diffusion denoising, tiled to cover a 1280x704 frame.

    Follows the driving study's ADM denoiser. Tiles of 256 with stride 192 are blended with a
    raised-cosine (Hann) window; the 28 tiles of a frame go through the model in one batch. fp16 by
    default, converted as guided-diffusion's own sampling scripts do.
    """

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        device: str = "cuda",
        tile: int = TILE,
        stride: int = STRIDE,
        batch: int = TILE_BATCH,
        fp16: bool = True,
    ):
        create_model_and_diffusion = _script_util().create_model_and_diffusion
        model, diffusion = create_model_and_diffusion(**{**ADM_CFG, "use_fp16": fp16})
        model.load_state_dict(
            torch.load(paths.adm_checkpoint() if path is None else path, map_location="cpu")
        )
        if fp16:
            model.convert_to_fp16()
        self.model = model.eval().requires_grad_(False).to(device)
        self.abar = torch.tensor(np.asarray(diffusion.alphas_cumprod), dtype=torch.float64)
        self.device, self.tile, self.stride, self.batch = device, tile, stride, batch
        w = torch.hann_window(tile, periodic=False).clamp_min(1e-3)
        self.win = (w[:, None] * w[None, :]).to(device)

    def timestep(self, sigma01: float) -> tuple[int, float]:
        """(t, alpha-bar_t) for a [0, 1]-scale sigma; t = 57 for sigma 0.10."""
        return timestep_for_sigma(self.abar, sigma01)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Denoise ``x`` ([1, 3, 1, H, W] in [-1, 1]), which ALREADY carries the smoothing noise."""
        t, a = self.timestep(sigma)
        xt = (a**0.5) * x[:, :, 0].float()
        _, _, h, w = xt.shape
        pad_h, pad_w, coords = tile_grid(h, w, self.tile, self.stride)
        xp = torch.nn.functional.pad(xt, (0, pad_w, 0, pad_h), mode="reflect")
        acc = torch.zeros_like(xp)
        wsum = torch.zeros((1, 1, xp.shape[2], xp.shape[3]), device=xp.device)
        for k in range(0, len(coords), self.batch):
            cs = coords[k : k + self.batch]
            patches = torch.cat([xp[:, :, y : y + self.tile, xx : xx + self.tile] for y, xx in cs])
            tt = torch.full((len(cs),), t, device=self.device, dtype=torch.long)
            eps = self.model(patches, tt)[:, :3]
            x0 = (patches - ((1.0 - a) ** 0.5) * eps) / (a**0.5)
            for (y, xx), p in zip(cs, x0, strict=True):
                acc[:, :, y : y + self.tile, xx : xx + self.tile] += p * self.win
                wsum[:, :, y : y + self.tile, xx : xx + self.tile] += self.win
        out = (acc / wsum.clamp_min(1e-6))[:, :, :h, :w]
        return out.clamp(-1, 1)[:, :, None].to(x.dtype)


def noisy(x: torch.Tensor, sigma: float, gen: torch.Generator) -> torch.Tensor:
    """x + sigma * xi on the [0, 1] scale, i.e. 2 sigma on the [-1, 1] tensors, kept in range.

    sigma <= 0 returns ``x`` unchanged and draws nothing.
    """
    if sigma <= 0:
        return x
    return (x + (2.0 * sigma) * torch.randn(x.shape, generator=gen, device=x.device)).clamp(-1, 1)


@torch.no_grad()
def smoothed_latents(
    vae,
    den: ADMDenoiser | None,
    x: torch.Tensor,
    sigma: float,
    seed: int,
    n_max: int = max(DRAWS),
    denoise_only: bool = False,
) -> dict[int, torch.Tensor]:
    """{N: z_bar} for every N in DRAWS up to ``n_max``, as running means over the same draws.

    The draws come from a generator seeded with ``seed`` on x's device, so clean and attacked frames
    of a clip get the same noise when called with the same seed. ``denoise_only`` hands the denoiser
    the frame without noise (it is still told sigma): the control for "is it the noise or the
    denoiser".
    """
    gen = torch.Generator(device=x.device).manual_seed(seed)
    acc, out = 0.0, {}
    for i in range(1, n_max + 1):
        xi = x if denoise_only else noisy(x, sigma, gen)
        if den is not None:
            xi = den(xi, sigma)
        acc = acc + vae.encode(xi).float()
        if i in DRAWS:
            out[i] = acc / i
    return out
