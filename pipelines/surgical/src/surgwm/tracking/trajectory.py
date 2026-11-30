"""Object-level motion fidelity: EWMBench's HSD, nDTW and DYN on SAM 2 instrument tracks.

A trajectory is the centroid of each instrument's mask per frame, normalised to [0, 1] by frame
width and height, (-1, -1) where the mask is empty (EWMBench's input format). Object k of the
generated video is object k of the real one: both were seeded from the same list of masks.

Two versions, as the driving study reports them:
  ewmbench    one object per clip, EWMBench's choice (the one whose real path spans the largest
              distance); the number comparable with the robot and driving studies
  per_object  every seeded instrument in turn with EWMBench's functions, averaged; EWMBench's
              one-object rule was made for one gripper, a surgical clip holds two or three tools

Static baseline: every instrument held at its first position for the whole clip.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.distance import pdist

from surgwm.stats.paired import sign_test
from surgwm.tracking import ewmbench as E
from surgwm.tracking.tracker import PerFrame

METRICS = ("hsd", "ndtw", "dyn")
# provenance string stored in trajectory_<concept>.json (kept as the original run wrote it)
SCORING = "ewmbench_trajectory.py == wmtrust/metrics/trajectory.py (sha256 6bbdfca2...)"


def centroids(per_frame: PerFrame, n_obj: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame mask centroid of each seeded object, [T, n_obj, 2] float32 in [0, 1], and the mask
    areas [T, n_obj] (pixels). Objects were seeded as ids 1..n_obj."""
    idx = sorted(per_frame)
    traj = np.full((len(idx), n_obj, 2), -1.0, dtype=np.float32)
    area = np.zeros((len(idx), n_obj), dtype=np.int64)
    for t, f in enumerate(idx):
        for oid, m in per_frame[f].items():
            k = oid - 1
            if not 0 <= k < n_obj:
                continue
            ys, xs = np.nonzero(m)
            if len(xs):
                h, w = m.shape
                traj[t, k] = [xs.mean() / w, ys.mean() / h]
                area[t, k] = len(xs)
    return traj, area


def static_prediction(traj_gt: np.ndarray) -> np.ndarray:
    """Every object held at its starting position (after EWMBench's gap filling) for the whole clip."""
    filled, _ = E.traj_interpo_fill(traj_gt.copy())
    return np.repeat(filled[:1], len(traj_gt), axis=0).astype(np.float32)


def score_ewmbench(pred: np.ndarray, gt: np.ndarray) -> dict:
    """EWMBench's normalised scores, the raw ones, and the object its rule picked.

    A prediction identical to the reference divides by zero inside EWMBench (possible only for the
    static baseline against a motionless instrument); it is recorded, not raised. EWMBench also
    takes the convex hull of EVERY real path; a perfectly still instrument (one repeated centroid)
    makes scipy raise QhullError for the whole clip. Such a clip is recorded as degenerate and left
    out of the EWMBench mean; the per-object version still scores it.
    """
    try:
        out = {k: float(v) for k, v in E.eval_traj_arrays(pred, gt).items()}
        fp, inv_p = E.traj_interpo_fill(pred.copy())
        fg, inv_g = E.traj_interpo_fill(gt.copy())
        hsd_raw, idx = E.HAUSDORFF(fp, fg, inv_p, inv_g)
        out.update(
            hsd_raw=float(hsd_raw),
            dyn_raw=float(E.DYNAMICS(fp, fg, inv_p, inv_g, idx)),
            ndtw_raw=float(E.NDTW(fp, fg, inv_p, inv_g, idx)),
            # EWMBench scores 1/d_H; d_H itself is the worst-case deviation as a frame fraction
            hausdorff_frac=float(1.0 / hsd_raw) if hsd_raw else float("nan"),
            obj_index=int(idx),
            n_obj_total=int(fg.shape[1]),
            degenerate=False,
        )
        return out
    except ZeroDivisionError:
        return {
            "hsd": 1.0,
            "ndtw": 1.0,
            "dyn": float("nan"),
            "degenerate": True,
            "reason": "prediction identical to reference (EWMBench divides by zero)",
        }
    except QhullError:
        nan = float("nan")
        return {
            "hsd": nan,
            "ndtw": nan,
            "dyn": nan,
            "degenerate": True,
            "reason": "a real path is static or collinear (EWMBench convex hull fails)",
        }


def score_per_object(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Every object in turn, EWMBench's functions with the object index pinned."""
    fp, inv_p = E.traj_interpo_fill(pred.copy())
    fg, inv_g = E.traj_interpo_fill(gt.copy())
    rows = []
    for j in range(gt.shape[1]):
        if inv_g[j]:
            continue  # no usable real path to compare against
        if inv_p[j]:
            rows.append({"obj": j, "hsd": 0.0, "ndtw": 0.0, "dyn": 0.0, "pred_invalid": True})
            continue
        try:
            d_h = float(E.hausdorff_distance(fp[:, j], fg[:, j]))
            hsd = min(1.0, (1.0 / d_h) / E.HSD_MAX)
        except ZeroDivisionError:
            d_h, hsd = 0.0, 1.0
        try:
            ndtw = min(1.0, float(E.NDTW(fp, fg, inv_p, inv_g, j)) / E.NDTW_MAX)
        except ZeroDivisionError:
            ndtw = 1.0
        dyn_raw = float(E.DYNAMICS(fp, fg, inv_p, inv_g, j))
        rows.append(
            {
                "obj": j,
                "hsd": hsd,
                "ndtw": ndtw,
                "dyn": min(1.0, dyn_raw / E.DYN_MAX),
                "hsd_dist": d_h,
                "dyn_raw": dyn_raw,
                "pred_invalid": False,
            }
        )
    mean = {k: float(np.mean([r[k] for r in rows])) for k in METRICS} if rows else {}
    return {"objects": rows, "mean": mean}


def path_extent(traj: np.ndarray) -> list[float]:
    """Largest pairwise distance along each object's path (frame fractions), NaN for an invalid path.

    The quantity EWMBench's farthest_distance computes, taken directly so that a static or collinear
    path gives 0 or its length instead of a convex-hull error.
    """
    filled, inv = E.traj_interpo_fill(traj.copy())
    return [
        float("nan") if inv[j] else float(pdist(filled[:, j]).max(initial=0.0)) for j in range(traj.shape[1])
    ]


def score_clip(traj_gt: np.ndarray, traj_gen: np.ndarray, seed_frame: int, n_seeded: int) -> dict:
    """All scores of one clip: both versions for the generated video and the static baseline, and
    the generated / real path extent."""
    static = static_prediction(traj_gt)
    ew_gen, ew_static = score_ewmbench(traj_gen, traj_gt), score_ewmbench(static, traj_gt)
    po_gen, po_static = score_per_object(traj_gen, traj_gt), score_per_object(static, traj_gt)
    ext_gen, ext_gt = path_extent(traj_gen), path_extent(traj_gt)
    ratios = [
        g / r for g, r in zip(ext_gen, ext_gt, strict=True) if r and not np.isnan(g) and not np.isnan(r)
    ]
    return {
        "seed_frame": seed_frame,
        "n_seeded": n_seeded,
        "frames": {"real": int(len(traj_gt)), "generated": int(len(traj_gen))},
        "ewmbench": {"generated": ew_gen, "static": ew_static},
        "per_object": {"generated": po_gen, "static": po_static},
        "path_extent": {
            "generated": ext_gen,
            "real": ext_gt,
            "ratio_mean": float(np.mean(ratios)) if ratios else float("nan"),
        },
    }


def aggregate(results: Mapping[str, dict]) -> dict:
    """Means over clips of both versions and arms (NaN-aware; degenerate EWMBench clips drop out),
    mean d_H and path-extent ratio, a one-sided sign test of generated against static per metric
    (ties dropped), and the list of degenerate EWMBench scores. Empty if no clip was scored."""
    agg = {}
    if not results:
        return agg
    for ver in ("ewmbench", "per_object"):
        for arm in ("generated", "static"):
            vals = [(r[ver][arm] if ver == "ewmbench" else r[ver][arm]["mean"]) for r in results.values()]
            vals = [v for v in vals if v]
            agg.setdefault(ver, {})[arm] = {k: float(np.nanmean([v[k] for v in vals])) for k in METRICS}
    dfrac = [r["ewmbench"]["generated"].get("hausdorff_frac") for r in results.values()]
    dfrac = [d for d in dfrac if d is not None and not np.isnan(d)]
    ext = [
        r["path_extent"]["ratio_mean"]
        for r in results.values()
        if not np.isnan(r["path_extent"]["ratio_mean"])
    ]
    agg["hausdorff_frac_generated_mean"] = float(np.mean(dfrac)) if dfrac else float("nan")
    agg["path_extent_ratio_gen_over_real"] = float(np.mean(ext)) if ext else float("nan")
    for k in METRICS:
        d = [
            r["ewmbench"]["generated"][k] - r["ewmbench"]["static"][k]
            for r in results.values()
            if not np.isnan(r["ewmbench"]["generated"][k]) and not np.isnan(r["ewmbench"]["static"][k])
        ]
        pos, n, p = sign_test(d, drop_ties=True)
        agg.setdefault("vs_static", {})[k] = {"better": pos, "n": n, "p_one_sided": p}
    agg["ewmbench_degenerate"] = [
        {"clip": n, "arm": a, "reason": r["ewmbench"][a]["reason"]}
        for n, r in results.items()
        for a in ("generated", "static")
        if r["ewmbench"][a].get("degenerate")
    ]
    return agg


def trajectory_file(passing: list[str], results: Mapping[str, dict], gate: dict) -> dict:
    """Content of trajectory_<concept>.json."""
    return {
        "gate": gate,
        "n_passing": len(passing),
        "n_scored": len(results),
        "scoring": SCORING,
        "constants": {"hsd_max": E.HSD_MAX, "dyn_max": E.DYN_MAX, "ndtw_max": E.NDTW_MAX},
        "aggregate": aggregate(results),
        "samples": results,
    }
