"""Per-frame PSNR, SSIM, LPIPS and motion, on (T, H, W, 3) uint8 frames.

All four come from the original surgical codebase, whose choices the group settled on: scikit-image
defaults on uint8, and LPIPS with net="alex". Driving used torchmetrics on floats and robot used
net="vgg"; both were recomputed from their saved videos with this code.

Curves rather than means: with a stochastic world model only the early horizon tracks the
reference, so the decay is the signal and the mean is derived from it, never the other way round.
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

EARLY_FRAMES = 16  # ~1 s at 16 fps: "early horizon" summary window


def lpips_model(net: str = "alex"):
    """The model compute_fidelity.py builds for lpips_curve: `lpips.LPIPS(net, verbose=False).eval()`.

    It is a function here so the choice of network is made once. The robot study used net="vgg",
    which is not the same scale: on identical frames vgg reads 0.2923 where alex reads 0.1937.
    Passing anything else is a decision about what the numbers mean, not a detail.
    """
    import lpips
    return lpips.LPIPS(net=net, verbose=False).eval()


def psnr_curve(gt, gen):
    """Per-frame PSNR. The call is compute_fidelity.py's line, argument for argument."""
    return [peak_signal_noise_ratio(gt[t], gen[t], data_range=255) for t in range(len(gen))]


def ssim_curve(gt, gen):
    """Per-frame SSIM, scikit-image's default window (7x7, flat).

    Not the 11x11 gaussian of Wang et al. 2004 (`gaussian_weights=True, sigma=1.5,
    use_sample_covariance=False`); state the setting wherever SSIM is reported.
    """
    return [structural_similarity(gt[t], gen[t], channel_axis=-1, data_range=255)
            for t in range(len(gen))]


def lpips_curve(model, a, b, batch=8):
    """Per-frame LPIPS between two (T,H,W,3) uint8 arrays."""
    vals = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            ta = torch.from_numpy(a[i:i + batch].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            tb = torch.from_numpy(b[i:i + batch].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            vals.extend(model(ta, tb).flatten().tolist())
    return vals


def motion_curve(v):
    """Mean absolute frame-to-frame change, normalized to [0,1]. Length T-1."""
    return list(np.abs(np.diff(v.astype(np.float32) / 255.0, axis=0)).mean(axis=(1, 2, 3)))


def summary_from_curves(psnr, ssim, lpips, motion_gen, motion_gt, frames=None):
    """The summary compute_fidelity.py writes per sample, from the curves it wrote next to it."""
    return {
        "frames": frames if frames is not None else len(psnr),
        "first_frame": {"psnr": psnr[0], "ssim": ssim[0], "lpips": lpips[0]},
        f"early_{EARLY_FRAMES}f": {"psnr": float(np.mean(psnr[:EARLY_FRAMES])),
                                   "ssim": float(np.mean(ssim[:EARLY_FRAMES])),
                                   "lpips": float(np.mean(lpips[:EARLY_FRAMES]))},
        "overall": {"psnr": float(np.mean(psnr)), "ssim": float(np.mean(ssim)),
                    "lpips": float(np.mean(lpips))},
        "motion": {"gen_mean": float(np.mean(motion_gen)), "gt_mean": float(np.mean(motion_gt)),
                   "gen_over_gt": float(np.mean(motion_gen) / max(np.mean(motion_gt), 1e-8))},
    }
