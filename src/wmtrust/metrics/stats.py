"""Paired tests over clips.

The original driving codebase had two functions of the same name: final_report.py
computed a one-sided p, traj_report.py a two-sided one, and both appeared in reported tables. Two
functions cannot keep one name, so they are one function here and the caller says which it wants.
The bodies of both are the originals', and tests/test_stats.py compares this function with frozen
copies of both over every (worse, better) pair up to 60, so no reported p-value can move.

A sign test counts, clip by clip, whether one arm is worse than the other. It asks about direction
rather than size, which is what survives the heavy tails of metrics built from inverse distances.
"""
from __future__ import annotations

import math


def sign_test(worse: int, better: int, alternative: str) -> float:
    """p-value of a sign test on the clips where two arms differ.

    worse, better  clips where the treated arm scored worse, and better, than the reference.
                   Ties are left out before calling, as a sign test requires.
    alternative    "greater": the treated arm is worse more often than chance, the one-sided test
                   final_report.py reported; "two-sided": any difference, as traj_report.py.
                   There is no default on purpose: the two give different p-values on the same
                   counts, so the caller has to say which test is being reported.
    """
    n = worse + better
    if n == 0:
        return float("nan")
    if alternative == "greater":
        return sum(math.comb(n, i) for i in range(worse, n + 1)) / 2 ** n
    if alternative == "two-sided":
        k = min(worse, better)
        tail = sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n
        return min(1.0, 2 * tail)
    raise ValueError(f"alternative must be 'greater' or 'two-sided', got {alternative!r}")
