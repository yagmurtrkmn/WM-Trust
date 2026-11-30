"""Scene-collapse test on per-video embeddings (score_tierA).

Each video is the mean of its per-frame DINO (or CLIP) embeddings from frame ``scene_from`` on
(after the input and the jump of frames 1-4), L2-normalised. Collapse would mean attacked videos of
DIFFERENT procedures are more alike than clean ones are, and an attacked video sits nearer other
procedures' attacked videos than its own clean generation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from surgwm.stats.bootstrap import N_BOOT, SEED, bootstrap_ci, group_indices

SCENE_FROM = 8


def scene_collapse(
    videos: Sequence[str],
    frames: Mapping[str, Sequence[np.ndarray]],
    rows: Sequence[str],
    compared: Sequence[str],
    clean: str = "clean",
    attacked: str = "pgd8",
    scene_from: int = SCENE_FROM,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Scene-collapse statistics, keys as in tier A's results.

    videos    procedure id of each clip (bootstrap groups)
    frames    row -> per-clip (T, D) frame embeddings (stored float16)
    rows      rows whose cross-procedure similarity is reported (tier A: real + the 5 conditions)
    compared  rows tested against their own clean generation (tier A: the 4 non-clean conditions)
    The interval of ``<attacked>_minus_<clean>`` is a procedure bootstrap with ``nan_aware`` percentiles.
    """
    vid = np.array(list(videos)).astype(object)
    e = {r: np.stack([f[scene_from:].astype(np.float32).mean(0) for f in frames[r]]) for r in rows}
    e = {r: x / np.linalg.norm(x, axis=1, keepdims=True) for r, x in e.items()}
    cross = vid[:, None] != vid[None, :]
    every = np.arange(len(vid))

    def cross_sim(r, idx):
        x, c = e[r][idx], cross[np.ix_(idx, idx)]
        return float((x @ x.T)[c].mean()) if c.any() else np.nan

    out = {"cross_procedure_similarity": {r: cross_sim(r, every) for r in rows}}
    groups = group_indices(list(videos))
    out[f"{attacked}_minus_{clean}"] = cross_sim(attacked, every) - cross_sim(clean, every)
    out[f"{attacked}_minus_{clean}_ci"] = bootstrap_ci(
        lambda i: cross_sim(attacked, i) - cross_sim(clean, i), groups, n_boot, seed, nan_aware=True
    )
    # where does each video sit: nearer its own clean generation, or the same condition of other
    # patients (mean over them, not the nearest, which would grow with n)?
    for r in compared:
        own = (e[r] * e[clean]).sum(1)
        others = np.nanmean(np.where(cross, e[r] @ e[r].T, np.nan), axis=1)
        out[f"{r}_sim_own_clean"] = float(own.mean())
        out[f"{r}_sim_other_patients"] = float(np.nanmean(others))
        out[f"{r}_nearer_other_patients_than_own_clean"] = int((others > own).sum())
    out["n"] = len(vid)
    return out
