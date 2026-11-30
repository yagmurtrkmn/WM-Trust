"""Paired sign test."""

from __future__ import annotations

from collections.abc import Sequence
from math import comb


def sign_test(diffs: Sequence[float], drop_ties: bool = False) -> tuple[int, int, float]:
    """One-sided exact sign test that the paired differences are positive: (n_pos, n, p).

    p = P(X >= n_pos), X ~ Binomial(n, 1/2). By default every pair counts, ties included, as in the
    robustness analyses; ``drop_ties=True`` counts only non-zero differences and returns p = NaN
    when none are left (hallucination/measure_trajectory.py).
    """
    pos = sum(1 for d in diffs if d > 0)
    if drop_ties:
        n = sum(1 for d in diffs if d != 0)
        if not n:
            return pos, n, float("nan")
    else:
        n = len(diffs)
    return pos, n, sum(comb(n, k) for k in range(pos, n + 1)) / 2**n
