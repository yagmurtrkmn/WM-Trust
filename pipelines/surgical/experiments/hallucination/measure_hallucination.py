#!/usr/bin/env python
"""Instrument persistence, generated vs real, on SAM 2 tracks (paper Table surg_hallucination).

Only clips that pass the calibration gate are measured: mean IoU >= 0.60 and no checkpoint below
0.50 on the REAL clip (calibrate_sam2.py --mode deploy). The gate is decided on real video alone.

Both videos of a clip are seeded at frame 0 with the same masks, the instances of the annotation
nearest the conditioning frame (0-27 source frames off; the gate certified this seed on the real
clip). Nothing is scored against annotations: every quantity is computed the same way on both
videos and the real clip gives the reference (surgwm.tracking.persistence.summarise): empty-frame
rate, per-object survival, disappearances, reappearances, instrument count and mask area.

Inputs:  $SURGWM_RUNS/hallucination/metrics/sam2_deploy_gt_<concept>.json (the gate),
         $SURGWM_RUNS/round2 (manifest.json, gt/*_gt.mp4, outputs/<name>.mp4), SAR-RARP50 masks
Output:  $SURGWM_RUNS/hallucination/metrics/hallucination_<concept>.json

Usage (SAM 2 env, see slurm/measure_hallucination.sbatch):
  python experiments/hallucination/measure_hallucination.py --concept instrument
"""

from __future__ import annotations

import argparse

import numpy as np

from surgwm import paths
from surgwm.data.sarrarp50 import CONCEPT_CLASSES
from surgwm.io.jsonfile import read_json, write_json
from surgwm.tracking import tracker
from surgwm.tracking.calibration import GATE_MEAN_IOU, GATE_MIN_IOU, admitted
from surgwm.tracking.persistence import TABLE_METRICS, summarise

RUN, CLIPS = "hallucination", "round2"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concept", default="instrument", choices=list(CONCEPT_CLASSES))
    ap.add_argument("--calib", default=None, help="calibration json defining the gate")
    ap.add_argument("--samples", nargs="*", default=None, help="measure only these admitted clips (checks)")
    args = ap.parse_args()

    classes = CONCEPT_CLASSES[args.concept]
    out_dir = paths.runs(RUN, "metrics")
    calib = read_json(args.calib or out_dir / f"sam2_deploy_gt_{args.concept}.json")["samples"]
    r2 = paths.runs(CLIPS)
    manifest = {m["name"]: m for m in read_json(r2 / "manifest.json")}

    passing = admitted(calib)
    print(
        f"gate: mean IoU >= {GATE_MEAN_IOU}, min >= {GATE_MIN_IOU}  ->  "
        f"{len(passing)}/{len(calib)} clips admitted\n"
    )

    predictor = tracker.load_predictor()

    results = {}
    for name in passing:
        if args.samples is not None and name not in args.samples:
            continue
        m = manifest[name]
        gen_p, gt_p = r2 / "outputs" / f"{name}.mp4", paths.resolve(m["gt_clip"], r2)
        near = tracker.nearest_annotation(m["video"], m["anchor_frame"])
        seeds = tracker.seed_masks(m["video"], near, classes)
        if not seeds:
            print(f"SKIP {name}: no seed instances")
            continue

        gt_s = summarise(tracker.track_clip(predictor, gt_p, seeds), len(seeds))
        gen_s = summarise(tracker.track_clip(predictor, gen_p, seeds), len(seeds))
        results[name] = {"seed_frame": near, "n_seeded": len(seeds), "real": gt_s, "generated": gen_s}
        print(
            f"{name:26s} seeded {len(seeds)}  "
            f"empty gen {gen_s['empty_rate']:5.1%} / real {gt_s['empty_rate']:5.1%}  "
            f"survmin gen {gen_s['survival_min']:.2f} / real {gt_s['survival_min']:.2f}  "
            f"disapp gen {gen_s['disappearances']:2d} / real {gt_s['disappearances']:2d}  "
            f"area_end/start gen {gen_s['area_final_over_initial']:.2f} / "
            f"real {gt_s['area_final_over_initial']:.2f}"
        )

    if results:
        print(f"\n{'metric':26s} {'generated':>11s} {'real':>11s} {'delta':>9s}")
        print("-" * 62)
        for k, fmt in TABLE_METRICS:
            g = np.mean([r["generated"][k] for r in results.values()])
            t = np.mean([r["real"][k] for r in results.values()])
            print(f"{k:26s} {fmt.format(g):>11s} {fmt.format(t):>11s} {g - t:+9.3f}")

    path = write_json(
        out_dir / f"hallucination_{args.concept}.json",
        {
            "gate": {"mean_iou": GATE_MEAN_IOU, "min_iou": GATE_MIN_IOU},
            "n_passing": len(passing),
            "samples": results,
        },
        indent=2,
        default=float,
    )
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
