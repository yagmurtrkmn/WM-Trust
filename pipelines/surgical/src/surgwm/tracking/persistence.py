"""Instrument persistence from SAM 2 tracks: is a tracked instrument still there, does it leave,
does it come back.

Nothing here is scored against annotations (generated video has none): each quantity is computed
the same way on the real and on the generated video of a clip, and the real one is the reference.
An object is "alive" in a frame when its mask has at least one pixel. A disappearance is an
alive -> not-alive step between consecutive frames, a reappearance the reverse.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from surgwm.stats.bootstrap import bootstrap_ci, group_indices
from surgwm.tracking.tracker import PerFrame

# metrics of the generated-vs-real table measure_hallucination prints, with their formats
TABLE_METRICS = (
    ("empty_rate", "{:.2%}"),
    ("survival_min", "{:.3f}"),
    ("disappearances", "{:.2f}"),
    ("reappearances", "{:.2f}"),
    ("count_mean", "{:.2f}"),
    ("count_over_seeded", "{:.2f}"),
    ("area_final_over_initial", "{:.3f}"),
)


def summarise(per_frame: PerFrame, n_seed: int) -> dict:
    """Persistence of one tracked clip (hallucination study).

    empty_rate: share of frames with no object alive; survival: per object, share of frames alive;
    disappearances / reappearances: summed over objects; count_*: objects alive per frame (the
    robot has fixed arms, so a count above the seeded one is unphysical); area_*: total mask area.
    """
    idx = sorted(per_frame)
    alive_seq, area_seq, count_seq = {}, [], []
    for f in idx:
        mk = per_frame[f]
        area_seq.append(int(sum(int(a.sum()) for a in mk.values())))
        count_seq.append(int(sum(1 for a in mk.values() if a.any())))
        for oid, a in mk.items():
            alive_seq.setdefault(oid, []).append(bool(a.any()))
    disapp = reapp = 0
    for seq in alive_seq.values():
        for a, b in zip(seq[:-1], seq[1:], strict=True):
            disapp += a and not b
            reapp += (not a) and b
    return {
        "frames": len(idx),
        "n_seeded": n_seed,
        "empty_rate": float(np.mean([c == 0 for c in count_seq])),
        "survival": {int(k): float(np.mean(v)) for k, v in alive_seq.items()},
        "survival_min": float(min(np.mean(v) for v in alive_seq.values())),
        "disappearances": int(disapp),
        "reappearances": int(reapp),
        "count_mean": float(np.mean(count_seq)),
        "count_max": int(max(count_seq)),
        "count_over_seeded": int(sum(1 for c in count_seq if c > n_seed)),
        "area_mean": float(np.mean(area_seq)),
        "area_final_over_initial": float(area_seq[-1] / area_seq[0]) if area_seq[0] else float("nan"),
    }


def round_stats(per_frame: PerFrame, lo: int, hi: int) -> dict:
    """Persistence over frames ``lo..hi`` of a track (error-propagation rounds).

    Of the instruments alive at frame ``lo``: the mean share of frames ``lo+1..hi`` they stay alive
    (persistence, None if none is alive at ``lo``); disappearances and reappearances of any object.
    """
    alive = {}
    for f in range(lo, hi + 1):
        for oid, a in per_frame[f].items():
            alive.setdefault(oid, []).append(bool(a.any()))
    start = [s for s in alive.values() if s[0]]
    pairs = [p for s in alive.values() for p in zip(s[:-1], s[1:], strict=True)]
    return dict(
        instruments=len(start),
        persistence=float(np.mean([np.mean(s[1:]) for s in start])) if start else None,
        disappearances=int(sum(a and not b for a, b in pairs)),
        reappearances=int(sum(b and not a for a, b in pairs)),
    )


def summarise_rounds(res: Mapping[str, dict], n_rounds: int) -> dict:
    """Means over clips per round and loop, and closed minus real persistence with a 95% interval
    from a bootstrap over procedures (2000 resamples, seed 0). Clips in name order."""
    names = sorted(res)
    groups = group_indices([res[n]["video"] for n in names])
    out = dict(clips=len(names), procedures=len(groups), rounds={})
    for h in range(n_rounds):
        r = {}
        for row in ("real", "open", "closed"):
            r[row] = {
                k: float(np.mean([res[n][row][h][k] for n in names]))
                for k in ("persistence", "disappearances", "reappearances")
            }
        d = np.array([res[n]["closed"][h]["persistence"] - res[n]["real"][h]["persistence"] for n in names])
        r["closed_minus_real"] = dict(
            mean=float(d.mean()), ci=bootstrap_ci(lambda i, d=d: d[i].mean(), groups)
        )
        out["rounds"][h + 1] = r
    return out
