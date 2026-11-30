"""Percentile bootstrap over clips or over procedures.

One resampling scheme serves every script: draw ``len(groups)`` group indices with replacement by
``np.random.default_rng(seed).integers(0, len(groups), len(groups))`` per resample, and pool the
member clips of the drawn groups. Groups are either single clips (clip bootstrap) or the clips of
one procedure, procedures in sorted order of their video id (procedure bootstrap).

The old scripts all reduce to it:
  fidelity/score_clean.py   clip groups, one rng shared by all statistics; same draws as a fresh
                            rng per statistic, since every statistic sees the same 2000 resamples
  tierA/score_tierA.py      ``boot_ci``: fresh rng per statistic, procedure or clip groups,
                            ``np.nanpercentile``  -> ``nan_aware=True``
  errprop/score_errprop.py  ``boot``: ``rng.choice(sorted labels)``, which draws the same indices as
  errprop/track_errprop.py  ``rng.integers``, ``np.percentile``  -> ``group_indices(labels)``
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import numpy as np

N_BOOT = 2000
SEED = 0
LEVEL = 95.0


def group_indices(labels: Sequence[Hashable]) -> list[np.ndarray]:
    """Clip indices of each group, groups in sorted label order (procedure bootstrap)."""
    arr = np.array(labels).astype(object)
    return [np.flatnonzero(arr == g) for g in sorted(set(labels))]


def clip_groups(n: int) -> list[np.ndarray]:
    """One group per clip (clip bootstrap)."""
    return [np.array([i]) for i in range(n)]


def resamples(groups: Sequence[np.ndarray], n_boot: int = N_BOOT, seed: int = SEED) -> list[np.ndarray]:
    """The ``n_boot`` resampled clip-index arrays of a seeded bootstrap over ``groups``."""
    rng = np.random.default_rng(seed)
    g = len(groups)
    return [np.concatenate([groups[k] for k in rng.integers(0, g, g)]) for _ in range(n_boot)]


def percentile_interval(values, level: float = LEVEL, nan_aware: bool = False) -> list[float]:
    """[lo, hi] percentile interval; ``nan_aware`` ignores NaN statistics (np.nanpercentile)."""
    pct = np.nanpercentile if nan_aware else np.percentile
    a = (100.0 - level) / 2
    return [float(pct(values, a)), float(pct(values, 100.0 - a))]


def bootstrap_ci(
    stat: Callable[[np.ndarray], float],
    groups: Sequence[np.ndarray],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    nan_aware: bool = False,
    level: float = LEVEL,
) -> list[float]:
    """95% percentile interval of ``stat(idx)`` over resampled ``groups`` (lists of clip indices)."""
    vals = [stat(idx) for idx in resamples(groups, n_boot, seed)]
    return percentile_interval(vals, level, nan_aware)
