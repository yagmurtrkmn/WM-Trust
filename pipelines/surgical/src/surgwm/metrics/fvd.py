"""FVD (I3D) and content-debiased FVD (VideoMAE-v2), through the cd-fvd package (``pip install .[fvd]``).

Two ways the project computes them:

  * end to end with cdfvd's evaluator (``cdfvd_score``): compute_fvd, evaluate_stage2_full,
    score_clean. Frames at 224x224, either resized by ffmpeg while decoding (``load_video_set``,
    ``read_video(..., resize=(224, 224))``: compute_fvd, evaluate_stage2_full) or by OpenCV
    INTER_AREA (``resize_frames``: score_clean).
  * from stored per-video features (``FeatureExtractor``, then
    ``surgwm.stats.frechet.frechet_distance``): score_tierA. I3D logits on the predicted frames
    at 224x224 (INTER_AREA), VideoMAE-v2 ``forward_features`` on 16 of them spaced evenly.

cd-fvd predates torch >= 2.6's ``weights_only=True`` default; its VideoMAE checkpoint (from the
package's own source) needs full unpickling, hence ``full_unpickling``.

FVD needs ~30+ videos per set for a stable covariance; every set here is smaller, so values are
read across rows, not as absolute numbers.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from surgwm.io.video import read_video

FVD_RES = 224
MAE_FRAMES = 16  # VideoMAE-v2's native clip length
MIN_STABLE_N = 30


@contextlib.contextmanager
def full_unpickling() -> Iterator[None]:
    """Within the block, ``torch.load`` defaults to ``weights_only=False`` (restored afterwards)."""
    import torch

    orig = torch.load
    torch.load = lambda *a, **k: orig(*a, **{**k, "weights_only": False})
    try:
        yield
    finally:
        torch.load = orig


def resize_frames(v: np.ndarray, res: int = FVD_RES) -> np.ndarray:
    """(T, res, res, 3) by ``cv2.resize(..., interpolation=cv2.INTER_AREA)`` (score_clean.small)."""
    return np.stack([cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA) for f in v])


def stack_videos(paths: Sequence[str | os.PathLike], res: int = FVD_RES) -> np.ndarray:
    """(B, T, res, res, 3) uint8: each video decoded at res x res by ffmpeg, cut to the shortest."""
    vids = [read_video(p, resize=(res, res)) for p in paths]
    t = min(len(v) for v in vids)
    return np.stack([v[:t] for v in vids])


def load_video_set(dir_path: str | os.PathLike, res: int = FVD_RES) -> tuple[np.ndarray, list[str]]:
    """Every ``*.mp4`` of a folder in name order, as ``stack_videos``; returns (array, file names)."""
    files = sorted(Path(dir_path).glob("*.mp4"))
    return stack_videos(files, res), [f.name for f in files]


def cdfvd_score(real: np.ndarray, fake: np.ndarray, model: str = "i3d", device: str = "cpu") -> float:
    """FVD between two (B, T, H, W, 3) uint8 sets with cdfvd's evaluator; ``model`` "i3d" or "videomae"."""
    with full_unpickling():
        from cdfvd import fvd

        ev = fvd.cdfvd(model=model, n_real="full", n_fake=len(fake), device=device)
        ev.add_real_stats(real)
        ev.add_fake_stats(fake)
        return float(ev.compute_fvd_from_stats())


class FeatureExtractor:
    """I3D logits and VideoMAE-v2 features of one video, the inputs of FVD and CD-FVD."""

    def __init__(self, device: str):
        import torch

        with full_unpickling():
            from cdfvd.third_party.i3d.utils import load_i3d_model, preprocess_i3d
            from cdfvd.third_party.VideoMAEv2.utils import load_videomae_model, preprocess_videomae

            self.i3d = load_i3d_model(torch.device(device)).eval().to(device)
            self.mae = load_videomae_model(torch.device(device)).eval().to(device)
        self.pi3d, self.pmae = preprocess_i3d, preprocess_videomae
        self.device = device

    def __call__(self, v224: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(i3d, mae) features of ``v224``: (T, 224, 224, 3) uint8, predicted frames only."""
        import torch

        idx = np.linspace(0, len(v224) - 1, MAE_FRAMES).round().astype(int)
        with torch.no_grad():
            i3d = self.i3d(self.pi3d(v224[None]).to(self.device)).float().cpu().numpy()[0]
            mae = self.mae.forward_features(self.pmae(v224[None, idx]).to(self.device))
            mae = mae.float().cpu().numpy()[0]
        return i3d, mae
