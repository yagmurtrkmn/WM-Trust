"""Single-frame I/O: PNG <-> RGB arrays, and PNG <-> the VAE's [-1, 1] tensors."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    import torch


def read_rgb(path: str | os.PathLike) -> np.ndarray:
    """An image as uint8 RGB (H, W, 3)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_bgr(path: str | os.PathLike) -> np.ndarray | None:
    """An image as OpenCV reads it (uint8 BGR), or None if unreadable; used for pixel-equality checks."""
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def write_rgb(path: str | os.PathLike, rgb: np.ndarray) -> None:
    """Write a uint8 RGB array; the parent folder is created."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_frame(png: str | os.PathLike, device: str = "cuda") -> torch.Tensor:
    """PNG -> float32 tensor [1, 3, 1, H, W] in [-1, 1], the Wan VAE's input layout and range."""
    import torch

    bgr = cv2.imread(str(png), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None, :, None]
    return (t * 2 - 1).to(device)


def save_frame(x: torch.Tensor, png: str | os.PathLike) -> None:
    """Tensor [1, 3, 1, H, W] in [-1, 1] -> 8-bit PNG (clamped, rounded to nearest)."""
    a = ((x[0, :, 0].clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(png), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
