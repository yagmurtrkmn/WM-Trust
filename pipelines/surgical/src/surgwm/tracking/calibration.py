"""SAM 2 calibration on real clips, and the gate that admits a clip to tracking on generated video.

Calibration: the tracker is seeded on a real clip and its masks are scored against the 1 Hz
annotations inside the clip (IoU of the union of all tracked objects with the annotated mask).
Whatever it gets wrong on real video is the floor under any claim about generated video.

Gate: a clip is admitted when the tracker follows its REAL continuation, mean IoU >= 0.60 over the
annotated checkpoints and none below 0.50. The gate looks at real video only, so it cannot depend
on the generations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from surgwm.data.sarrarp50 import H, W
from surgwm.tracking.tracker import PerFrame, iou

GATE_MEAN_IOU, GATE_MIN_IOU = 0.60, 0.50

# Pre-registered decision rule of the calibration, on the clip means:
#   mean IoU >= 0.70 and empty-frame rate < 5%  -> PROCEED
#   0.50 <= mean IoU                            -> PROCEED WITH CAVEATS
#   otherwise                                   -> STOP
PROCEED_IOU, MAX_EMPTY_RATE, CAVEAT_IOU = 0.70, 0.05, 0.50


def passes_gate(ious: Sequence[float]) -> bool:
    """The gate on the non-NaN checkpoint IoUs of one clip."""
    return bool(ious and np.mean(ious) >= GATE_MEAN_IOU and np.min(ious) >= GATE_MIN_IOU)


def admitted(samples: Mapping[str, dict]) -> list[str]:
    """Clips of a calibration file (``samples`` of sam2_deploy_gt_<concept>.json) that pass the gate,
    in file order. Uses the stored ``mean_iou``, which is the mean of the same IoUs."""
    passing = []
    for name, v in samples.items():
        ious = [c["iou"] for c in v["checkpoints"] if not np.isnan(c["iou"])]
        if ious and v["mean_iou"] >= GATE_MEAN_IOU and min(ious) >= GATE_MIN_IOU:
            passing.append(name)
    return passing


def score_checkpoints(per_frame: PerFrame, checkpoints: Sequence[tuple[int, int, np.ndarray]]) -> list[dict]:
    """IoU of the union of tracked masks against each annotated checkpoint the track reached."""
    rows = []
    for idx, src, gt in checkpoints:
        mk = per_frame.get(idx)
        if mk is None:
            continue
        union = np.zeros((H, W), bool)
        for a in mk.values():
            if a.shape == union.shape:
                union |= a
        rows.append(
            {
                "clip_frame": idx,
                "source_frame": src,
                "iou": iou(union, gt),
                "n_alive": int(sum(1 for a in mk.values() if a.any())),
                "pred_px": int(union.sum()),
                "gt_px": int(gt.sum()),
            }
        )
    return rows


def clip_record(per_frame: PerFrame, rows: list[dict], n_objects: int, **fields) -> dict:
    """One clip of a calibration file: ``fields`` (mode, concept, source, seed frames) first, then
    frame count, checkpoints, IoU summary, empty-frame rate and per-object survival."""
    alive_frac = {}
    for oid in range(1, n_objects + 1):
        alive = sum(1 for mk in per_frame.values() if oid in mk and mk[oid].any())
        alive_frac[oid] = alive / max(len(per_frame), 1)
    empty = sum(1 for mk in per_frame.values() if not any(a.any() for a in mk.values()))
    ious = [r["iou"] for r in rows if not np.isnan(r["iou"])]
    return {
        **fields,
        "n_objects": n_objects,
        "frames": len(per_frame),
        "checkpoints": rows,
        "mean_iou": float(np.mean(ious)) if ious else None,
        "min_iou": float(np.min(ious)) if ious else None,
        "empty_frames": empty,
        "empty_rate": empty / max(len(per_frame), 1),
        "object_survival": alive_frac,
    }


def aggregate(results: Mapping[str, dict]) -> dict:
    """Clip count, mean / median of the clip mean IoUs, mean empty-frame rate, and the verdict."""
    ious = [v["mean_iou"] for v in results.values() if v["mean_iou"] is not None]
    er = [v["empty_rate"] for v in results.values()]
    agg = {
        "clips": len(results),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "median_iou": float(np.median(ious)) if ious else None,
        "mean_empty_rate": float(np.mean(er)) if er else None,
    }
    if agg["mean_iou"] is not None:
        agg["verdict"] = (
            "PROCEED"
            if agg["mean_iou"] >= PROCEED_IOU and agg["mean_empty_rate"] < MAX_EMPTY_RATE
            else "PROCEED WITH CAVEATS"
            if agg["mean_iou"] >= CAVEAT_IOU
            else "STOP"
        )
    return agg
