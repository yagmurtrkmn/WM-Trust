#!/usr/bin/env python
"""SAM 2 tracking calibration on REAL clips: the gate for every tracking result.

Given a correct mask at the start, how well does SAM 2 hold the instruments over 5.8 s of real
surgery? Each round-2 clip's real continuation is tracked at 16 fps (the generation frame rate,
3.75x the motion per frame of the 60 fps source) with one object per instrument instance, and
scored against the 1 Hz annotations inside the clip. Whatever fails here is the null rate under
"the object disappeared in the generation".

  deploy  seed at clip frame 0 with the annotation nearest the anchor (0-27 source frames off), as
          on generated video. The reported calibration and the gate file.
  clean   seed on the first exactly annotated frame inside the clip: tracking quality alone.

Pre-registered rule on the clip means: IoU >= 0.70 and empty-frame rate < 5% -> PROCEED;
IoU >= 0.50 -> PROCEED WITH CAVEATS; else STOP. Per clip, the gate of measure_hallucination.py
admits mean IoU >= 0.60 with no checkpoint below 0.50.

Inputs:  $SURGWM_RUNS/round2 (manifest.json, gt/*_gt.mp4, outputs/<name>.mp4), SAR-RARP50 masks
Output:  $SURGWM_RUNS/hallucination/metrics/sam2_<mode>_<source>_<concept>.json

Usage (SAM 2 env, see slurm/calibrate_sam2.sbatch):
  python experiments/hallucination/calibrate_sam2.py --mode deploy --concept instrument
"""

from __future__ import annotations

import argparse

from surgwm import paths
from surgwm.data.sarrarp50 import CONCEPT_CLASSES, gt_mask_at, instances
from surgwm.io.jsonfile import read_json, write_json
from surgwm.tracking import calibration, tracker

RUN, CLIPS = "hallucination", "round2"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["clean", "deploy"], default="deploy")
    ap.add_argument("--concept", default="instrument", choices=list(CONCEPT_CLASSES))
    ap.add_argument("--samples", nargs="*", default=None, help="default: all round-2 samples")
    ap.add_argument("--source", default="gt", choices=["gt", "gen"])
    args = ap.parse_args()

    classes = CONCEPT_CLASSES[args.concept]
    r2 = paths.runs(CLIPS)
    manifest = {m["name"]: m for m in read_json(r2 / "manifest.json")}
    names = args.samples or list(manifest)

    predictor = tracker.load_predictor()
    print(
        f"SAM2 loaded: {tracker.MODEL_REPO}\nmode={args.mode} concept={args.concept} source={args.source}\n"
    )

    results = {}
    for name in names:
        m = manifest[name]
        anchor, video = m["anchor_frame"], m["video"]
        clip = paths.resolve(m["gt_clip"], r2) if args.source == "gt" else r2 / "outputs" / f"{name}.mp4"
        if not clip.exists():
            print(f"SKIP {name}: clip missing")
            continue

        cps = tracker.clip_checkpoints(video, anchor, classes)
        if not cps:
            print(f"SKIP {name}: no annotated checkpoints in window")
            continue

        if args.mode == "clean":
            seed_idx, seed_src, seed_mask = cps[0]  # exactly annotated
            seed_offset = 0
            score_cps = [c for c in cps if c[0] > seed_idx]
        else:
            near = tracker.nearest_annotation(video, anchor)
            seed_idx, seed_src, seed_offset = 0, near, abs(near - anchor)
            seed_mask = gt_mask_at(video, near, classes)
            score_cps = cps
        if seed_mask is None or not seed_mask.any():
            print(f"SKIP {name}: empty seed mask")
            continue

        objs = instances(seed_mask)
        if not objs:
            print(f"SKIP {name}: no instance above area floor")
            continue

        per_frame = tracker.track_clip(predictor, clip, objs, seed_frame=seed_idx, start_frame_idx=seed_idx)
        rows = calibration.score_checkpoints(per_frame, score_cps)
        r = results[name] = calibration.clip_record(
            per_frame,
            rows,
            len(objs),
            mode=args.mode,
            concept=args.concept,
            source=args.source,
            seed_frame_clip=seed_idx,
            seed_frame_src=seed_src,
            seed_offset=seed_offset,
        )
        surv = ", ".join(f"{v:.2f}" for v in r["object_survival"].values())
        nan = float("nan")
        print(
            f"{name:28s} objs={len(objs)} seed@clip{seed_idx} "
            f"IoU {r['mean_iou'] if r['mean_iou'] is not None else nan:.3f} "
            f"(min {r['min_iou'] if r['min_iou'] is not None else nan:.3f}) "
            f"empty {r['empty_frames']}/{r['frames']} survival [{surv}]"
        )

    agg = calibration.aggregate(results)
    if "verdict" in agg:
        print(
            f"\n{'=' * 70}\nclips {agg['clips']}  mean IoU {agg['mean_iou']:.3f}  "
            f"median {agg['median_iou']:.3f}  empty rate {agg['mean_empty_rate']:.3%}\n"
            f"pre-registered verdict: {agg['verdict']}\n{'=' * 70}"
        )

    tag = f"sam2_{args.mode}_{args.source}_{args.concept}"
    path = write_json(
        paths.runs(RUN, "metrics", f"{tag}.json"),
        {"aggregate": agg, "samples": results},
        indent=2,
        default=float,
    )
    print(f"-> {path}")


if __name__ == "__main__":
    main()
