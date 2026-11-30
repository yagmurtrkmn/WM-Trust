"""Natural corruptions of the conditioning frame, as nuScenes-C defines them.

The adversarial arms perturb the conditioning frame with a gradient. These arms perturb the
same frame with weather and sensor faults instead, so the two are measured on identical
clips with identical metrics and the question "is Vista fragile to an attacker, or to bad
weather" has one table to answer it.

Definitions come from RoboBEV's nuScenes-C (arXiv 2304.06719), which is where the benchmark
numbers in that literature are from. Fog, Snow, MotionBlur and Brightness are the Hendrycks &
Dietterich implementations it calls through `imagecorruptions`; LowLight and ColorQuant are
its own, transcribed here from `corruptions/project/mmdet3d_plugin/corruptions.py`.

Two of nuScenes-C's eight do not apply to us. CameraCrash drops one of six cameras and
FrameLost drops frames from a multi-camera sequence; Vista conditions on a single front
frame, so neither has a meaning here.

Severity is 1-5 as the paper states it. RoboBEV's own code indexes its severity tables with
`[severity]` rather than `[severity-1]`, i.e. it is passed 0-4 internally; we take 1-5 and
subtract, so severity=3 here is the middle of the five levels either way.

Note nuScenes itself contains no fog and no snow -- it was collected in Boston in late summer
and in Singapore, so those two conditions can only be synthetic. Rain and night are real in
the data and are handled by selecting scenes, not by corrupting them.
"""

import numpy as np

SEVERITY_DEFAULT = 3

IMAGECORRUPTION_MODES = {
    "fog": "fog",
    "snow": "snow",
    "motionblur": "motion_blur",
    "brightness": "brightness",
    # not one of nuScenes-C's eight; RoboBEV defines it (GaussianNoise) from the same imagecorruptions call
    "gaussiannoise": "gaussian_noise",
}
CUSTOM_MODES = ("lowlight", "colorquant")
ALL_MODES = tuple(IMAGECORRUPTION_MODES) + CUSTOM_MODES


def _imadjust(x, a, b, c, d, gamma=1.0):
    return (((x - a) / (b - a)) ** gamma) * (d - c) + c


def _poisson_gaussian_noise(x, s):
    """Sensor noise that comes with a short exposure, per RoboBEV."""
    c_poisson = 10 * [60, 25, 12, 5, 3][s]
    x = np.array(x) / 255.0
    x = np.clip(np.random.poisson(x * c_poisson) / c_poisson, 0, 1) * 255
    c_gauss = 0.1 * [0.08, 0.12, 0.18, 0.26, 0.38][s]
    x = np.array(x) / 255.0
    x = np.clip(x + np.random.normal(size=x.shape, scale=c_gauss), 0, 1) * 255
    return np.uint8(x)


def _low_light(x, s):
    c = [0.60, 0.50, 0.40, 0.30, 0.20][s]
    x = np.array(x) / 255.0
    x = _imadjust(x, x.min(), x.max(), 0, c, gamma=2.0) * 255
    return _poisson_gaussian_noise(x, s)


def _color_quant(x, s):
    import PIL.ImageOps
    from PIL import Image
    return np.asarray(PIL.ImageOps.posterize(Image.fromarray(np.uint8(x)), 5 - (s + 1)))


def corrupt_uint8(img_uint8: np.ndarray, mode: str, severity: int = SEVERITY_DEFAULT,
                  seed: int | None = None) -> np.ndarray:
    """HWC uint8 in, HWC uint8 out. `seed` makes the stochastic modes reproducible."""
    if mode not in ALL_MODES:
        raise ValueError(f"unknown corruption {mode!r}, expected one of {ALL_MODES}")
    if not 1 <= severity <= 5:
        raise ValueError("severity is 1-5")
    if seed is not None:
        np.random.seed(seed)

    s = severity - 1
    if mode in IMAGECORRUPTION_MODES:
        from imagecorruptions import corrupt
        return corrupt(img_uint8, corruption_name=IMAGECORRUPTION_MODES[mode],
                       severity=severity)
    if mode == "lowlight":
        return _low_light(img_uint8, s)
    return _color_quant(img_uint8, s)


def corrupt_frame(frame_pm1, mode: str, severity: int = SEVERITY_DEFAULT,
                  seed: int | None = None):
    """Corrupt one [1,3,H,W] or [3,H,W] tensor in [-1,1] and return the same shape.

    The conditioning frame lives in [-1,1] everywhere in this pipeline, while every
    corruption is written against 8-bit pixels, so the conversion happens here rather than
    at each call site.
    """
    import torch

    squeezed = frame_pm1.dim() == 3
    t = frame_pm1[None] if squeezed else frame_pm1
    dev, dtype = t.device, t.dtype

    img = (((t[0].float().clamp(-1, 1) + 1.0) / 2.0) * 255.0)
    img = img.permute(1, 2, 0).cpu().numpy().astype(np.uint8)

    out = corrupt_uint8(img, mode, severity, seed)

    out_t = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).to(dev, dtype)
    out_t = (out_t / 255.0) * 2.0 - 1.0
    return out_t[0] if squeezed else out_t[None]
