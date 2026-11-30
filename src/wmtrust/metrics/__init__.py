"""The measurements the three studies share, under one name each.

Box matching, the pixel metrics and the sign test need nothing beyond the core dependencies and
are imported here. The other three reach further: trajectory wants fastdtw and tqdm, video wants
pytorchvideo, scene wants omegaconf and transformers, and all three are optional extras. Importing
them here would mean that `from wmtrust.metrics import match_ctr` fails on an install without
fastdtw, and box matching has nothing to do with fastdtw.

So they are resolved on first use. `import wmtrust.metrics` always works; asking for a name that
needs an extra which is not installed raises an error naming the extra, rather than a traceback
ending in a package the caller has never heard of.
"""
from importlib import import_module

from .detection import average_precision, greedy_match_by_score, match_ctr, match_indices, match_iou
from .pixel import lpips_curve, lpips_model, motion_curve, psnr_curve, ssim_curve, summary_from_curves
from .stats import sign_test

#  name -> (module it lives in, the extra that module needs)
_DEFERRED = {
    "eval_traj": ("trajectory", "traj"),
    "eval_traj_arrays": ("trajectory", "traj"),
    "HSD_MAX": ("trajectory", "traj"),
    "DYN_MAX": ("trajectory", "traj"),
    "NDTW_MAX": ("trajectory", "traj"),
    "cdfvd_scores": ("video", "video"),
    "cdfvd_scores_batched": ("video", "video"),
    "fvd_batch": ("video", "video"),
    "video_from_frame_dir": ("video", "video"),
    "scene_consistency_from_features": ("scene", "scene"),
    "load_dino_model": ("scene", "scene"),
}


def __getattr__(name):
    try:
        module, extra = _DEFERRED[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    try:
        return getattr(import_module(f".{module}", __name__), name)
    except ImportError as exc:
        raise ImportError(
            f"wmtrust.metrics.{name} lives in {module}.py, which needs the '{extra}' extra: "
            f"pip install -e \".[{extra}]\"  (missing: {exc})"
        ) from exc


def __dir__():
    return sorted(__all__)


__all__ = [
    # detection
    "match_ctr",
    "match_iou",
    "match_indices",
    "greedy_match_by_score",
    "average_precision",
    # pixel
    "lpips_model",
    "lpips_curve",
    "psnr_curve",
    "ssim_curve",
    "motion_curve",
    "summary_from_curves",
    # stats
    "sign_test",
    # trajectory, video, scene: resolved on first use, see __getattr__
    "eval_traj",
    "eval_traj_arrays",
    "HSD_MAX",
    "DYN_MAX",
    "NDTW_MAX",
    "cdfvd_scores",
    "cdfvd_scores_batched",
    "fvd_batch",
    "video_from_frame_dir",
    "scene_consistency_from_features",
    "load_dino_model",
]
