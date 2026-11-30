#!/usr/bin/env python
"""Instrument persistence over the error-propagation rounds (SAM 2 tracks).

Protocol of hallucination/measure_hallucination.py: SAM 2.1 Hiera-L, every instrument seeded with
its ground-truth mask, nothing scored against annotations on generated video.

  gate     real video only, so it cannot depend on the generations: the three real rounds as one
           17.25 s sequence, seeded at the first frame, scored against the 1 Hz annotations after
           it. A clip is admitted at mean IoU >= 0.60 with no checkpoint below 0.50. If fewer than
           --min-clips are admitted the measurement stops there.
  measure  admitted clips only.
             real, closed   one continuous track of the three rounds from the first-frame masks;
                            a closed round's frame 0 repeats the last frame of the round before,
                            so it is dropped
             open           one track per round; round 1 is the closed round 1, later rounds are
                            seeded from the real track at that round's start (the frame the open
                            loop was given)
           per round, of the instruments alive at its start: the share of later frames they stay
           tracked (persistence), and the exits and returns of any instrument; means per round and
           closed minus real persistence with a 95% bootstrap interval over procedures.

Inputs:  $SURGWM_RUNS/errprop (clips.json, gt/, outputs/), SAR-RARP50 masks
Output:  $SURGWM_RUNS/errprop/instruments.json

Usage (SAM 2 env; see slurm/track_errprop.sbatch):
  python experiments/error_propagation/track_errprop.py [--max N] [--min-clips 10]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from surgwm import paths
from surgwm.data.sarrarp50 import (
    ANNOTATION_STEP,
    CONCEPT_CLASSES,
    MIN_INSTANCE_FRAC,
    H,
    W,
    gt_mask_at,
    source_to_gen_index,
)
from surgwm.generation.cosmos import rollout_stem
from surgwm.io.jsonfile import read_json, write_json
from surgwm.tracking import tracker
from surgwm.tracking.calibration import GATE_MEAN_IOU, GATE_MIN_IOU, passes_gate
from surgwm.tracking.persistence import round_stats, summarise_rounds
from surgwm.tracking.tracker import PerFrame, iou

RUN = "errprop"
ROUNDS, STEP = 3, 92  # frames per round after the shared first one
SOURCE_PER_ROUND = 345  # 60 fps source frames in a round
CLASSES = CONCEPT_CLASSES["instrument"]


def gate(c: dict, per_frame: PerFrame) -> dict:
    """The real track against the 1 Hz annotations after the seed frame, per checkpoint."""
    start = c["rounds"][0]["start_frame"]
    rows = []
    for src in range(start + 1, start + ROUNDS * SOURCE_PER_ROUND + 1):
        if src % ANNOTATION_STEP:
            continue
        gt = gt_mask_at(c["video"], src, CLASSES)
        if gt is None:
            continue
        idx = source_to_gen_index(src, start)
        if idx not in per_frame:
            continue
        union = np.zeros((H, W), bool)
        for a in per_frame[idx].values():
            union |= a
        rows.append(dict(frame=idx, source=src, round=min(idx // STEP, ROUNDS - 1) + 1, iou=iou(union, gt)))
    ious = [r["iou"] for r in rows if not np.isnan(r["iou"])]
    return dict(
        checkpoints=rows,
        mean_iou=float(np.mean(ious)) if ious else None,
        min_iou=float(np.min(ious)) if ious else None,
        passed=passes_gate(ious),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=None, help="only the first N clips of clips.json")
    ap.add_argument("--clips", nargs="*", default=None, help="only these clips (checks)")
    ap.add_argument("--min-clips", type=int, default=10)
    args = ap.parse_args()

    run = paths.runs(RUN)
    outs, out_path = run / "outputs", run / "instruments.json"
    predictor = tracker.load_predictor()

    clips = read_json(run / "clips.json")[: args.max]
    if args.clips is not None:
        clips = [c for c in clips if c["name"] in args.clips]
    tracks, gates, seeds = {}, {}, {}
    for c in clips:
        name, start = c["name"], c["rounds"][0]["start_frame"]
        seeds[name] = tracker.seed_masks(c["video"], start, CLASSES)
        if not seeds[name]:
            print(f"SKIP {name}: no instrument annotated at frame {start}", flush=True)
            gates[name] = dict(checkpoints=[], mean_iou=None, min_iou=None, passed=False)
            continue
        tracks[name] = tracker.track_sequence(
            predictor, [paths.resolve(p, run) for p in c["gt"]], seeds[name]
        )
        gates[name] = gate(c, tracks[name])
        g = gates[name]
        per = {h: [r["iou"] for r in g["checkpoints"] if r["round"] == h] for h in range(1, ROUNDS + 1)}
        print(
            f"{name:30s} seeded {len(seeds[name])}  mean IoU {g['mean_iou'] or 0:.3f}  "
            f"min {g['min_iou'] or 0:.3f}  "
            f"per round "
            + " ".join(f"{np.nanmean(v):.2f}" if v else "--" for v in per.values())
            + ("  PASS" if g["passed"] else ""),
            flush=True,
        )

    passing = [c for c in clips if gates[c["name"]]["passed"]]
    result = dict(
        gate=dict(mean_iou=GATE_MEAN_IOU, min_iou=GATE_MIN_IOU, min_clips=args.min_clips),
        n_clips=len(clips),
        n_passing=len(passing),
        gates=gates,
    )
    write_json(out_path, result, indent=1, default=float)
    print(f"\ngate: {len(passing)}/{len(clips)} clips admitted", flush=True)
    if len(passing) < args.min_clips:
        print(f"fewer than {args.min_clips} clips admitted: stopping before the generated videos")
        return

    res = {}
    for c in passing:
        name = c["name"]
        real = tracks[name]
        closed = tracker.track_sequence(
            predictor,
            [outs / f"{rollout_stem(name, h, 'closed')}.mp4" for h in range(1, ROUNDS + 1)],
            seeds[name],
        )
        span = [((h - 1) * STEP, h * STEP) for h in range(1, ROUNDS + 1)]
        row = dict(
            video=c["video"],
            n_seeded=len(seeds[name]),
            real=[round_stats(real, *s) for s in span],
            closed=[round_stats(closed, *s) for s in span],
            open=[round_stats(closed, *span[0])],
        )
        for h in range(2, ROUNDS + 1):
            start = [a for a in real[(h - 1) * STEP].values() if a.sum() >= MIN_INSTANCE_FRAC * W * H]
            row["open"].append(
                round_stats(
                    tracker.track_sequence(predictor, [outs / f"{rollout_stem(name, h, 'open')}.mp4"], start),
                    0,
                    STEP,
                )
                if start
                else dict(instruments=0, persistence=None, disappearances=0, reappearances=0)
            )
        res[name] = row
        print(
            name
            + "  persistence real/open/closed per round: "
            + "  ".join(
                "/".join(f"{row[k][h]['persistence'] or 0:.2f}" for k in ("real", "open", "closed"))
                for h in range(ROUNDS)
            ),
            flush=True,
        )

    # a round with no instrument alive at its start has no persistence value: leave the clip out of the mean
    complete = {
        n: r
        for n, r in res.items()
        if all(r[k][h]["persistence"] is not None for k in ("real", "open", "closed") for h in range(ROUNDS))
    }
    result.update(clips=res, summary=summarise_rounds(complete, ROUNDS))
    write_json(out_path, result, indent=1, default=float)
    print(json.dumps(result["summary"], indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
