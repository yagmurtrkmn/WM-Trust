"""The Wan 2.1 VAE of Cosmos-H-Surgical: loading, the encoder-gradient unwrap, latent displacement.

The conditioning frame reaches the model only through this VAE's encoder, so every attack and
defence of the robustness study is measured on it. The VAE comes from NVIDIA's package
(``cosmos_predict2``, installed by scripts/setup_cosmos.sh); importing it pulls in
transformer_engine, which needs a GPU node (it looks for libnvrtc).

Frames are float tensors [1, 3, 1, H, W] in [-1, 1] (``surgwm.io.frames.load_frame``). A budget
on the [0, 255] scale is twice as large on this scale: ``eps_255 / 255 * 2``.

Facts the attacks rely on (checked when the attack was built):
  * ``WanVAE.encode`` carries ``@torch.no_grad()``; without unwrapping it every gradient is zero
  * the encoder's forward pass is deterministic, so a latent change comes from the perturbation alone;
    its backward pass is not (memory-efficient attention), so two PGD runs with one seed end in
    slightly different frames unless ``torch.use_deterministic_algorithms(True)`` is set
  * one backward pass at 1280x704 peaks at about 7.8 GiB
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from surgwm import paths

if TYPE_CHECKING:
    import torch


def enable_encoder_grad() -> bool:
    """Unwrap ``@torch.no_grad()`` on ``WanVAE.encode`` so gradients reach the input frame.

    Returns False if there was nothing to unwrap. For attacks only; never use it in a generation path.
    """
    from cosmos_predict2._src.predict2.tokenizers.wan2pt1 import WanVAE

    if hasattr(WanVAE.encode, "__wrapped__"):
        WanVAE.encode = WanVAE.encode.__wrapped__
        return True
    return False


def load_vae(vae_pth: str | os.PathLike | None = None):
    """The Wan 2.1 VAE interface as Cosmos-H-Surgical builds it (bfloat16, no latent mean/std).

    ``vae_pth`` defaults to ``paths.wan_vae_checkpoint()`` (tokenizer.pth of Cosmos-Predict2.5-2B).
    """
    from cosmos_predict2._src.predict2.tokenizers.wan2pt1 import Wan2pt1VAEInterface

    pth = paths.wan_vae_checkpoint() if vae_pth is None else vae_pth
    return Wan2pt1VAEInterface(vae_pth=str(pth), load_mean_std=False)


def rel_disp(z: torch.Tensor, z0: torch.Tensor) -> float:
    """Relative latent displacement ||z - z0|| / ||z0|| (Frobenius norms over the whole latent)."""
    return float((z - z0).norm() / z0.norm())


def to_tensor(a: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """uint8 RGB (H, W, 3) -> float32 [1, 3, 1, H, W] in [-1, 1]."""
    import torch

    t = torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)[None, :, None]
    return (t * 2 - 1).to(device)


def to_array(x: torch.Tensor) -> np.ndarray:
    """[1, 3, 1, H, W] in [-1, 1] -> uint8 RGB (H, W, 3), clamped and rounded to nearest."""
    return ((x[0, :, 0].clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()
