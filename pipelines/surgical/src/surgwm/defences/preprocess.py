"""Pixel-space pre-processing defences: JPEG, Gaussian blur, bit-depth reduction, median, resampling.

Each takes and returns a uint8 RGB (H, W, 3) frame: a defender sits before the encoder and sees
only the frame. ``DEFENCES`` is the sweep of the study, twelve settings in the order of its table.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from functools import partial

import cv2
import numpy as np


def jpeg(a: np.ndarray, quality: int) -> np.ndarray:
    """JPEG round trip through Pillow at ``quality``."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with an odd kernel of 2 * round(3 sigma) + 1 pixels."""
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(a, (k, k), sigma)


def bit_depth(a: np.ndarray, bits: int) -> np.ndarray:
    """Quantise to ``bits`` bits per channel, each value moved to the middle of its bin."""
    step = 1 << (8 - bits)
    return ((a // step) * step + step // 2).clip(0, 255).astype(np.uint8)


def median(a: np.ndarray, k: int) -> np.ndarray:
    """k x k median filter."""
    return cv2.medianBlur(a, k)


def resample(a: np.ndarray, scale: float) -> np.ndarray:
    """Downscale by ``scale`` (area) and back up to the original size (bilinear)."""
    h, w = a.shape[:2]
    small = cv2.resize(a, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


DEFENCES: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("jpeg95", partial(jpeg, quality=95)),
    ("jpeg85", partial(jpeg, quality=85)),
    ("jpeg75", partial(jpeg, quality=75)),
    ("jpeg50", partial(jpeg, quality=50)),
    ("blur0.5", partial(blur, sigma=0.5)),
    ("blur1.0", partial(blur, sigma=1.0)),
    ("blur2.0", partial(blur, sigma=2.0)),
    ("bits6", partial(bit_depth, bits=6)),
    ("bits5", partial(bit_depth, bits=5)),
    ("bits4", partial(bit_depth, bits=4)),
    ("median3", partial(median, k=3)),
    ("resize0.5", partial(resample, scale=0.5)),
]
