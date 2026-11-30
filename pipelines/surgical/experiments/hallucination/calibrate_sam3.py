#!/usr/bin/env python
"""Phase 0: can SAM 3 find the annotated objects on REAL frames? (It cannot.)

SAM 3 is prompted with one noun phrase per class on the annotated SAR-RARP50 frames, after the
deployment transform, and scored against the masks (surgwm.tracking.detector): per concept, the
precision / recall curve over 19 thresholds, IoU at 0.5, best-F1 point and whether it clears the
pre-registered bar (P, R >= 0.7). The paper's "zero recall on real frames" is the smoke run: the
first 6 annotated frames of each dev video (30 frames).

The mock detector tests the scorer without a GPU: with --mock-miss 0 --mock-fp 0 it must report
precision = recall = 1 for every class present.

Inputs:  SAR-RARP50 test split (video_left.avi, segmentation/)
Output:  $SURGWM_RUNS/hallucination/metrics/sam3_calibration_<tag>.json (tag: <split>_<detector>)

Usage (SAM 2 / SAM 3 env, see slurm/calibrate_sam3.sbatch):
  python experiments/hallucination/calibrate_sam3.py --split dev --detector sam3 \
      --max-frames-per-video 6 --tag smoke
  python experiments/hallucination/calibrate_sam3.py --split dev --detector mock     # scorer check, CPU
"""

from __future__ import annotations

import argparse

from surgwm import paths
from surgwm.io.jsonfile import write_json
from surgwm.tracking.detector import (
    CONCEPTS,
    DEV_VIDEOS,
    TEST_VIDEOS,
    Calibration,
    SAM3Detector,
    load_annotated_frames,
    load_masks,
)

RUN = "hallucination"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--detector", choices=["mock", "sam3"], default="mock")
    ap.add_argument("--model-id", default="facebook/sam3")
    ap.add_argument("--max-frames-per-video", type=int, default=0, help="0 = all")
    ap.add_argument("--mock-miss", type=float, default=0.0)
    ap.add_argument("--mock-fp", type=float, default=0.0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    videos = {"dev": DEV_VIDEOS, "test": TEST_VIDEOS, "all": DEV_VIDEOS + TEST_VIDEOS}[args.split]
    out_dir = paths.runs(RUN, "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = Calibration()
    det = SAM3Detector(args.model_id) if args.detector == "sam3" else cal.mock(args.mock_miss, args.mock_fp)

    for video in videos:
        masks = load_masks(video)
        if not masks:
            print(f"{video}: no masks, skipping")
            continue
        ids = sorted(masks)
        if args.max_frames_per_video:
            ids = ids[: args.max_frames_per_video]
        frames = load_annotated_frames(video, ids)
        print(f"{video}: {len(ids)} annotated frames, {len(frames)} decoded")
        for fid in ids:
            img = frames.get(fid)
            if img is None:
                continue
            cal.add(det, img, masks[fid], key=(video, fid))

    summary = cal.summary(args.split, args.detector)
    print(f"\n{'concept':30s} {'best F1':>8s} {'P@best':>7s} {'R@best':>7s} {'IoU@.5':>7s} {'verdict':>16s}")
    for concept in CONCEPTS:
        c = summary["concepts"][concept]
        best, iou = c["best_f1"], c["iou_at_0.5"]
        if best:
            print(
                f"{concept:30s} {best['f1']:8.3f} {best['precision']:7.3f} {best['recall']:7.3f} "
                f"{iou if iou is not None else float('nan'):7.3f} "
                f"{'USABLE' if c['usable_for_claims'] else 'detector-limited':>16s}"
            )
        else:
            print(
                f"{concept:30s} {'--':>8s} {'--':>7s} {'--':>7s} {'--':>7s} {c['no_result_reason']:>16s}"
                f"   (gt-positive frames: {c['gt_positive_frames']})"
            )

    tag = args.tag or f"{args.split}_{args.detector}"
    path = write_json(out_dir / f"sam3_calibration_{tag}.json", summary, indent=2, default=float)
    print(f"\n{summary['frames']} frames scored -> {path}")


if __name__ == "__main__":
    main()
