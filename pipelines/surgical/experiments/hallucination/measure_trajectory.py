#!/usr/bin/env python
"""Instrument trajectories, generated vs real: EWMBench's HSD, nDTW and DYN on SAM 2 tracks.

Same clips, seeds and gate as measure_hallucination.py, so the trajectory scores describe the same
instruments as the persistence numbers; the seeded instance count is checked against the
persistence file and any mismatch printed. A trajectory is each instrument's mask centroid per
frame (surgwm.tracking.trajectory). Scored in two versions (EWMBench's one object per clip, and
every instrument in turn), each against a static baseline in which the instruments never move, with
a one-sided sign test over clips (does the generated video beat not moving at all?).

The centroids are saved (trajectory_tracks_<concept>.json), so --rescore recomputes every score on
the CPU without tracking again.

Inputs:  $SURGWM_RUNS/hallucination/metrics/sam2_deploy_gt_<concept>.json (the gate),
         .../hallucination_<concept>.json (seed counts, optional), $SURGWM_RUNS/round2, SAR-RARP50 masks
Outputs: $SURGWM_RUNS/hallucination/metrics/trajectory_<concept>.json,
         .../trajectory_tracks_<concept>.json (centroids and mask areas per frame)

Usage (SAM 2 env, see slurm/measure_trajectory.sbatch):
  python experiments/hallucination/measure_trajectory.py --concept instrument
  python experiments/hallucination/measure_trajectory.py --rescore      # from the saved centroids
"""

from __future__ import annotations

import argparse

import numpy as np

from surgwm import paths
from surgwm.data.sarrarp50 import CONCEPT_CLASSES
from surgwm.io.jsonfile import read_json, write_json
from surgwm.tracking import tracker
from surgwm.tracking.calibration import GATE_MEAN_IOU, GATE_MIN_IOU, admitted
from surgwm.tracking.trajectory import centroids, score_clip, trajectory_file

RUN, CLIPS = "hallucination", "round2"


def print_clip(name: str, r: dict) -> None:
    ew_gen, ew_static = r["ewmbench"]["generated"], r["ewmbench"]["static"]
    print(
        f"{name[:26]:26s} {ew_gen.get('obj_index', -1):>2d}/{r['n_seeded']:<1d} | "
        f"{ew_gen['hsd']:6.3f} {ew_gen['ndtw']:6.3f} {ew_gen['dyn']:6.3f} | "
        f"{ew_static['hsd']:6.3f} {ew_static['ndtw']:6.3f} {ew_static['dyn']:6.3f} | "
        f"{r['path_extent']['ratio_mean']:6.2f}"
    )


def print_aggregate(agg: dict) -> None:
    print("\n" + "=" * 92)
    print(f"{'version':12s} {'arm':10s} {'HSD':>7s} {'nDTW':>7s} {'DYN':>7s}   (scores in [0,1], 1 = best)")
    for ver in ("ewmbench", "per_object"):
        for arm in ("generated", "static"):
            a = agg[ver][arm]
            print(f"{ver:12s} {arm:10s} {a['hsd']:7.3f} {a['ndtw']:7.3f} {a['dyn']:7.3f}")
    print(
        "\nworst-case deviation d_H (generated, EWMBench object): "
        f"{agg['hausdorff_frac_generated_mean']:.3f} of the frame"
    )
    print(
        "instrument path extent, generated / real:               "
        f"{agg['path_extent_ratio_gen_over_real']:.2f}"
    )
    print("\nDoes the generated video beat 'the instruments never move'? (EWMBench version)")
    for k, v in agg["vs_static"].items():
        print(
            f"  {k:5s} generated better on {v['better']}/{v['n']} clips, "
            f"one-sided sign p = {v['p_one_sided']:.4f}"
        )
    degen = agg["ewmbench_degenerate"]
    if degen:
        print(f"\n  NOTE: {len(degen)} EWMBench score(s) degenerate, excluded from its mean:")
        for d in degen:
            print(f"    {d['clip']} [{d['arm']}]: {d['reason']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concept", default="instrument", choices=list(CONCEPT_CLASSES))
    ap.add_argument("--rescore", action="store_true", help="score the saved centroids, no tracking (CPU)")
    ap.add_argument("--samples", nargs="*", default=None, help="score only these admitted clips (checks)")
    args = ap.parse_args()

    classes = CONCEPT_CLASSES[args.concept]
    out_dir = paths.runs(RUN, "metrics")
    tracks_path = out_dir / f"trajectory_tracks_{args.concept}.json"
    calib = read_json(out_dir / f"sam2_deploy_gt_{args.concept}.json")["samples"]
    prior_path = out_dir / f"hallucination_{args.concept}.json"
    prior = read_json(prior_path)["samples"] if prior_path.exists() else {}

    passing = admitted(calib)
    print(
        f"gate: mean IoU >= {GATE_MEAN_IOU}, min >= {GATE_MIN_IOU}  ->  "
        f"{len(passing)}/{len(calib)} clips admitted\n"
    )

    if args.rescore:
        saved = read_json(tracks_path)
    else:
        r2 = paths.runs(CLIPS)
        manifest = {m["name"]: m for m in read_json(r2 / "manifest.json")}
        predictor = tracker.load_predictor()

    results, tracks = {}, {}
    print(
        f"{'clip':26s} {'obj':>4s} | {'--- generated ---':^20s} | {'--- static ---':^20s} | extent gen/real"
    )
    print(
        f"{'':26s} {'':>4s} | {'HSD':>6s} {'nDTW':>6s} {'DYN':>6s} | {'HSD':>6s} {'nDTW':>6s} {'DYN':>6s} |"
    )
    print("-" * 92)
    for name in passing:
        if args.samples is not None and name not in args.samples:
            continue
        if args.rescore:
            if name not in saved:
                print(f"SKIP {name}: no saved track")
                continue
            near, n_seeded = saved[name]["seed_frame"], len(saved[name]["real"]["centroid"][0])
        else:
            m = manifest[name]
            near = tracker.nearest_annotation(m["video"], m["anchor_frame"])
            seeds = tracker.seed_masks(m["video"], near, classes)
            if not seeds:
                print(f"SKIP {name}: no seed instances")
                continue
            n_seeded = len(seeds)
        if name in prior and prior[name]["n_seeded"] != n_seeded:
            print(
                f"  NOTE {name}: seeded {n_seeded} now vs {prior[name]['n_seeded']} in the "
                f"persistence run -- the two analyses are NOT on the same objects"
            )

        if args.rescore:
            traj_gt = np.asarray(saved[name]["real"]["centroid"], dtype=np.float32)
            traj_gen = np.asarray(saved[name]["generated"]["centroid"], dtype=np.float32)
        else:
            gen_p, gt_p = r2 / "outputs" / f"{name}.mp4", paths.resolve(m["gt_clip"], r2)
            traj_gt, area_gt = centroids(tracker.track_clip(predictor, gt_p, seeds), n_seeded)
            traj_gen, area_gen = centroids(tracker.track_clip(predictor, gen_p, seeds), n_seeded)
        results[name] = score_clip(traj_gt, traj_gen, near, n_seeded)
        print_clip(name, results[name])
        if not args.rescore:
            tracks[name] = {
                "seed_frame": near,
                "real": {"centroid": traj_gt.tolist(), "area": area_gt.tolist()},
                "generated": {"centroid": traj_gen.tolist(), "area": area_gen.tolist()},
            }
            # write as we go: a crash late in the run must not cost the clips already tracked
            write_json(tracks_path, tracks, indent=None)

    out = trajectory_file(passing, results, {"mean_iou": GATE_MEAN_IOU, "min_iou": GATE_MIN_IOU})
    if results:
        print_aggregate(out["aggregate"])
    path = write_json(out_dir / f"trajectory_{args.concept}.json", out, indent=2, default=float)
    print(f"\n-> {path}")
    if not args.rescore:
        print(f"-> {tracks_path}  (centroids; no need to re-track)")


if __name__ == "__main__":
    main()
