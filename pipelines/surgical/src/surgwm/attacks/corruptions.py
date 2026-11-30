"""Natural corruptions of a conditioning frame: electrocautery smoke and Gaussian sensor noise.

Smoke uses the scattering model of corruption benchmarks, I' = I * t + A * (1 - t), with a smooth
multi-scale (fractal) transmission map t that is denser toward the top of the frame, where smoke
rises and collects, and a near-white airlight A.

Both work on uint8 (H, W, 3) arrays and draw from a ``numpy.random.Generator``; the robustness
study passes frames as OpenCV reads them (BGR), one generator for all frames and corruptions.
"""

from __future__ import annotations

import cv2
import numpy as np

# Airlight, in the channel order of the input. The study passes BGR frames, so the plume colour is
# (R, G, B) = (240, 238, 235); the original comment called it "slightly cool white".
AIRLIGHT = (235, 238, 240)


def fractal_transmission(
    h: int, w: int, rng: np.random.Generator, octaves: int = 4, base: int = 4
) -> np.ndarray:
    """Smooth multi-scale field in [0, 1] (float32, h x w); low values are dense plume.

    The sum of random grids of base * 2**o cells, upsampled bicubically, at halving amplitude,
    then rescaled to [0, 1].
    """
    field = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        g = rng.random((base * 2**o, base * 2**o)).astype(np.float32)
        field += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5
    field -= field.min()
    field /= max(field.max(), 1e-6)
    return field


def smoke(img: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """I' = I * t + A * (1 - t); ``strength`` sets how opaque the densest plume gets."""
    h, w = img.shape[:2]
    f = fractal_transmission(h, w, rng)
    grad = np.linspace(1.15, 0.85, h, dtype=np.float32)[:, None]  # denser toward the top
    t = 1.0 - strength * np.clip(f * grad, 0, 1)
    t = cv2.GaussianBlur(t, (0, 0), sigmaX=w * 0.01)[:, :, None]
    a = np.array(AIRLIGHT, np.float32)
    return np.clip(img.astype(np.float32) * t + a * (1.0 - t), 0, 255).astype(np.uint8)


def gaussian(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise of standard deviation ``sigma`` on the [0, 255] scale, clipped."""
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
