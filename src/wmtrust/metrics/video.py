"""One FVD for the three studies: the `cdfvd` package, as the surgical study calls it.

Standard FVD on I3D, and content-debiased FVD on VideoMAE. Loading the clips stays with each study since the formats
differ; fvd_batch and video_from_frame_dir here are the steps after loading, and they deliberately
do not resize, because both backbones do that themselves.

Install: pip install -e ".[video]"
"""
from __future__ import annotations

import numpy as np
import torch

CDFVD_MODELS = (("i3d", "fvd_i3d"), ("videomae", "cd_fvd_videomae"))


def _cdfvd(real_batches, fake_batches, n_real: int, n_fake: int, device: str, models) -> dict:
    """The surgical study's call sequence, fed one or more batches per side.

    The batch arguments are callables, not iterables: each backbone walks both sides again and a
    generator cannot be reused. n_real and n_fake are the totals, since they size the estimator.
    """
    # cdfvd predates torch>=2.6's weights_only=True default; its VideoMAE checkpoint, downloaded
    # from the package's own source, needs full unpickling. Scoped to this call and put back after.
    original_load = torch.load
    torch.load = lambda *a, **k: original_load(*a, **{**k, "weights_only": False})
    try:
        from cdfvd import fvd

        out = {"n_real": n_real, "n_fake": n_fake,
               "unstable_small_n": bool(min(n_real, n_fake) < 30)}
        for model, key in models:
            ev = fvd.cdfvd(model=model, n_real="full", n_fake=n_fake, device=device)
            for batch in real_batches():
                ev.add_real_stats(batch)
            for batch in fake_batches():
                ev.add_fake_stats(batch)
            out[key] = float(ev.compute_fvd_from_stats())

            # The covariance this distance is taken on is dim x dim, so it is singular until there
            # are more videos than dimensions, and a Frechet distance computed from a singular
            # covariance is dominated by estimator bias rather than by the model. I3D's features
            # are 400-d, which puts the real threshold at 401 videos -- more than ten times the
            # n < 30 flag above, and that flag is why a run of 40 once looked sound. It is kept
            # because it is the surgical study's, and this one is reported beside it.
            dim = int(ev.real_stats.get_mean_cov()[0].shape[0])
            out[f"{key}_feature_dim"] = dim
            out[f"{key}_full_rank_covariance"] = bool(min(n_real, n_fake) > dim)
        return out
    finally:
        torch.load = original_load


def cdfvd_scores(real, fake, device: str = "cpu", models=CDFVD_MODELS) -> dict:
    """FVD between two (B, T, H, W, 3) uint8 sets at 224x224, as the surgical study computes it.

    Returns the score per backbone plus two warnings about the estimate: unstable_small_n, and the
    covariance rank, which is the one that matters. Use cdfvd_scores_batched when the set will not
    fit in memory -- a thousand 25-frame clips is several GB per arm.
    """
    return _cdfvd(lambda: (real,), lambda: (fake,), len(real), len(fake), device, models)


def cdfvd_scores_batched(real_batches, fake_batches, n_real: int, n_fake: int,
                         device: str = "cpu", models=CDFVD_MODELS) -> dict:
    """cdfvd_scores for a set too large to hold at once, fed in batches.

    The batch callables are re-entered once per backbone. Same numbers as cdfvd_scores on the
    concatenation, which tests/test_cdfvd.py requires exactly.
    """
    return _cdfvd(real_batches, fake_batches, n_real, n_fake, device, models)


def fvd_batch(videos):
    """Trim the clips to the shortest and stack them: what cdfvd needs, and nothing more.

    No resize. Both backbones resize to 224 themselves -- I3D with bilinear interpolate, VideoMAE
    with transforms.Resize -- so resizing first does not help, it replaces their filter with ours
    and makes two studies' numbers differ by whichever resizer each happened to reach for. Hand the
    clips over at their own resolution.
    """
    out = []
    for v in videos:
        a = np.asarray(v)
        if a.ndim != 4 or a.shape[-1] != 3:
            raise ValueError(f"expected one (T, H, W, 3) array per clip, got {a.shape}")
        if a.dtype != np.uint8:
            raise ValueError(f"frames must be uint8 on a 0-255 scale, got {a.dtype}")
        out.append(a)
    if not out:
        raise ValueError("no clips to stack")
    sizes = {v.shape[1:] for v in out}
    if len(sizes) > 1:
        raise ValueError(f"clips must share a frame size to stack; got {sorted(sizes)}")
    n = min(len(v) for v in out)
    return np.stack([v[:n] for v in out])


FRAME_EXTENSIONS = (".jpg", ".jpeg", ".png")


def video_from_frame_dir(path, extensions=FRAME_EXTENSIONS) -> np.ndarray:
    """A directory of numbered image files -> (T, H, W, 3) uint8, in filename order.

    The robot study's layout, and what lets it compute FVD at all: the metric was always callable,
    the missing piece was a reader. Greyscale and RGBA are reduced to RGB, anything else refused.
    """
    import os

    from skimage.io import imread

    names = sorted(f for f in os.listdir(path) if f.lower().endswith(tuple(extensions)))
    if not names:
        raise ValueError(f"no {', '.join(extensions)} frames in {path}")
    frames = []
    for name in names:
        a = imread(os.path.join(path, name))
        if a.ndim == 2:
            a = np.repeat(a[:, :, None], 3, axis=2)
        elif a.ndim == 3 and a.shape[2] == 4:
            a = a[:, :, :3]
        if a.ndim != 3 or a.shape[2] != 3:
            raise ValueError(f"{os.path.join(path, name)} is not an RGB image, it is {a.shape}")
        frames.append(np.ascontiguousarray(a, dtype=np.uint8))
    return np.stack(frames)
