#!/usr/bin/env python
"""Clean-generation fidelity against reference predictions, one clip per action segment.

Pool: every clean generation of the pilot round 2 (14 clips) and of robustness stages 2 (8) and
4 (6), all with the released settings (35 steps, guidance 7, seed 0). Where two runs share a
segment, the stage-2/4 run is kept (round-3 protocol, mask-annotated anchor): 26 clips.

Rows, each scored against the real continuation:
  gen         Cosmos-H-Surgical output
  frozen      the conditioning frame x0 repeated for every frame (the "nothing moves" prediction)
  frozen_gen  the model's own first frame repeated: the same prediction after the VAE has degraded
              x0, so gen vs frozen_gen differs only in the predicted motion

Appearance is scored on the predicted frames 1..T-1 (frame 0 is the input; the frozen frame would
score it perfectly); all-frame values of gen are stored too (``gen_allframes``).
  PSNR / SSIM   scikit-image per frame, averaged;  LPIPS  AlexNet
  flow          Farneback, half-resolution grey, px/frame at native resolution, split per frame pair
                into camera (median flow vector) and object (residual)
  MR            sum of generated flow / sum of real flow, pooled over clips
  VBench        flicker, subject (DINO) and background (CLIP) consistency
  FVD           I3D, generated vs real and frozen vs real on all frames at 224x224; n is below what
                FVD needs, stored for reference only
Persistence Skill against the frozen frame on clip means, S_m = (m_gen - m_frozen) / (m* - m_frozen)
with m* = 0 for LPIPS and MSE, 1 for SSIM; MSE is recovered from the per-frame PSNR. 95% intervals:
bootstrap over clips (2000 resamples, seed 0).

Inputs   $SURGWM_RUNS/round2 (manifest.json, outputs/, gt/, specs/), robustness/stage2 and stage4
         (manifest.json, outputs/, specs/), round4 (manifest.json, and gt/ for the stage clips:
         the round-3 clips' ground truth, copied unchanged into round 4)
Output   $SURGWM_RUNS/fidelity/clean_fidelity.json: {"aggregate", "per_clip"}

Usage:
  python experiments/clean_fidelity/score_clean.py score     # GPU, see slurm/score.sbatch
  python experiments/clean_fidelity/score_clean.py report    # CPU: aggregate again from per_clip
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from surgwm import paths
from surgwm.io.jsonfile import read_json, write_json
from surgwm.metrics.fidelity import mse_from_psnr, psnr_curve, psnr_ssim, psnr_ssim_curves
from surgwm.metrics.motion import flicker, flow_stats, motion_ratio
from surgwm.metrics.skill import skills
from surgwm.stats.bootstrap import N_BOOT, SEED, clip_groups, percentile_interval, resamples

RUN = "fidelity"
OUT_NAME = "clean_fidelity.json"
STAGES = ("stage2", "stage4")  # robustness stages whose clean runs join the pool
ROWS = ("gen", "frozen", "frozen_gen")
METRICS = ("psnr", "ssim", "lpips")
SKILL_METRICS = ("lpips", "ssim", "mse")  # key order of the stored skill dicts


def default_out() -> Path:
    """$SURGWM_RUNS/fidelity/clean_fidelity.json."""
    return paths.runs(RUN, OUT_NAME)


def clip_pool(log=print) -> list[dict]:
    """One clean generation per segment, with its real continuation and conditioning frame."""
    r4 = {m["name"]: m for m in read_json(paths.runs("round4", "manifest.json"))}
    r2 = paths.runs("round2")
    clips = {}
    for r in read_json(r2 / "manifest.json"):
        clips[(r["video"], tuple(r["segment"]))] = dict(
            name=r["name"],
            source="round2",
            action=r["action"],
            video=r["video"],
            segment=r["segment"],
            anchor=r["anchor_frame"],
            gen=r2 / "outputs" / f"{r['name']}.mp4",
            gt=r2 / r["gt_clip"],
            x0=r2 / r["input_frame"],
        )
    for stage in STAGES:
        d = paths.runs("robustness", stage)
        for r in read_json(d / "manifest.json"):
            if r["condition"] != "clean":
                continue
            m = r4[r["base"]]
            assert m["round"] == 3, f"{stage}/{r['base']} is not a round-3 clip"
            key = (m["video"], tuple(m["segment"]))
            if key in clips:
                prev = clips[key]
                log(f"segment {key}: {prev['source']}/{prev['name']} replaced by {stage}/{r['base']}")
            # the stage manifests point at round 3's gt/; round 4 holds the same files
            clips[key] = dict(
                name=r["base"],
                source=stage,
                action=m["action"],
                video=m["video"],
                segment=m["segment"],
                anchor=m["anchor_frame"],
                gen=d / "outputs" / f"{r['name']}.mp4",
                gt=paths.runs("round4") / m["gt_clip"],
                x0=d / "specs" / f"{r['name']}.png",
            )
    return sorted(clips.values(), key=lambda c: (c["action"], c["name"]))


# ---------------------------------------------------------------------------- score (GPU)


def score(args: argparse.Namespace) -> None:
    """Score every clip of the pool (or --only) and write clean_fidelity.json."""
    import torch

    from surgwm.io.frames import read_rgb
    from surgwm.io.video import read_video
    from surgwm.metrics.consistency import Consistency
    from surgwm.metrics.fidelity import load_lpips, lpips_curve
    from surgwm.metrics.fvd import MIN_STABLE_N, cdfvd_score, resize_frames

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(dev)
    cons = Consistency(dev)
    clips = clip_pool()
    if args.only:
        clips = [c for c in clips if f"{c['source']}/{c['name']}" in args.only]
    print(
        f"{len(clips)} clips: "
        + ", ".join(
            f"{a} {sum(c['action'] == a for c in clips)}" for a in sorted({c["action"] for c in clips})
        ),
        flush=True,
    )
    per, fvd_sets = {}, {"real": [], "gen": [], "frozen": []}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        for c in clips:
            gen, gt = read_video(c["gen"]), read_video(c["gt"])
            x0 = read_rgb(c["x0"])
            assert gen.shape == gt.shape and x0.shape == gt.shape[1:], (
                c["name"],
                gen.shape,
                gt.shape,
                x0.shape,
            )
            t = len(gt)
            frozen = np.broadcast_to(x0, gt.shape)
            rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in c.items()}
            rec["frames"] = t
            rec["x0_vs_gt0_psnr"] = float(psnr_curve(x0[None], gt[:1])[0])
            rec["gen0_vs_x0_psnr"] = float(psnr_curve(gen[:1], x0[None])[0])
            curves = {}
            for row, v in (
                ("gen", gen),
                ("frozen", frozen),
                ("frozen_gen", np.broadcast_to(gen[0], gt.shape)),
            ):
                p, s = psnr_ssim_curves(v[1:], gt[1:], pool)
                lp = lpips_curve(net, v[1:], gt[1:], device=dev)
                curves[row] = dict(psnr=p, ssim=s, lpips=lp)
                rec[row] = dict(psnr=float(np.mean(p)), ssim=float(np.mean(s)), lpips=float(np.mean(lp)))
            p0, s0 = psnr_ssim((gen[0], gt[0]))
            l0 = lpips_curve(net, gen[:1], gt[:1], device=dev)[0]
            rec["gen_allframes"] = dict(
                psnr=float((p0 + sum(curves["gen"]["psnr"])) / t),
                ssim=float((s0 + sum(curves["gen"]["ssim"])) / t),
                lpips=float((l0 + sum(curves["gen"]["lpips"])) / t),
            )
            rec["curves"] = curves
            rec["flow_gen"], rec["flow_real"] = flow_stats(gen, pool), flow_stats(gt, pool)
            rec["flicker_gen"], rec["flicker_real"] = flicker(gen), flicker(gt)
            rec["cons_gen"], rec["cons_real"], rec["cons_frozen"] = cons(gen), cons(gt), cons(frozen[:2])
            per[f"{c['source']}/{c['name']}"] = rec
            for k, v in (("real", gt), ("gen", gen), ("frozen", frozen)):
                fvd_sets[k].append(resize_frames(v))
            g, f, fg = rec["gen"], rec["frozen"], rec["frozen_gen"]
            print(
                f"{c['source']:6s} {c['name']:26s} gen PSNR {g['psnr']:5.2f} SSIM {g['ssim']:.3f} "
                f"LPIPS {g['lpips']:.3f} | frozen {f['psnr']:5.2f} {f['ssim']:.3f} {f['lpips']:.3f} | "
                f"frozen gen0 {fg['psnr']:5.2f} {fg['ssim']:.3f} {fg['lpips']:.3f} | "
                f"flow {rec['flow_gen']['total']:.2f}/{rec['flow_real']['total']:.2f} | "
                f"x0~gt0 {rec['x0_vs_gt0_psnr']:.1f} dB",
                flush=True,
            )

    full = summarise(per)
    write_json(args.out, dict(aggregate=full, per_clip=per), indent=1, default=float)  # before FVD
    if args.only:
        print(f"--only: FVD skipped\n-> {args.out}")
        return
    real, gen_s, frz = (np.stack(fvd_sets[k]) for k in ("real", "gen", "frozen"))
    n = len(per)
    full["fvd_i3d"] = dict(
        gen=cdfvd_score(real, gen_s, "i3d", device=dev),
        frozen=cdfvd_score(real, frz, "i3d", device=dev),
        n=n,
        unstable_small_n=n < MIN_STABLE_N,
    )
    write_json(args.out, dict(aggregate=full, per_clip=per), indent=1, default=float)
    print(json.dumps({k: v for k, v in full.items() if k != "by_action"}, indent=1, default=float))
    print(f"-> {args.out}")


# ---------------------------------------------------------------------------- aggregate (CPU)


def summarise(per: dict) -> dict:
    """Aggregates, bootstrap intervals and Persistence Skill from the per-clip records.

    Adds each row's ``mse`` (recovered from its per-frame PSNR curve) to the records in place.
    """
    names = list(per)
    n = len(names)
    for k in names:
        for row in ROWS:
            per[k][row]["mse"] = mse_from_psnr(per[k]["curves"][row]["psnr"])
    vals = {(row, m): np.array([per[k][row][m] for k in names]) for row in ROWS for m in METRICS + ("mse",)}
    flow_gen = np.array([per[k]["flow_gen"]["total"] for k in names])
    flow_real = np.array([per[k]["flow_real"]["total"] for k in names])

    def aggregate(idx):
        a = {row: {m: float(vals[row, m][idx].mean()) for m in METRICS + ("mse",)} for row in ROWS}
        a["skill"] = skills(a["gen"], a["frozen"], SKILL_METRICS)
        a["skill_frozen_gen"] = skills(a["frozen_gen"], a["frozen"], SKILL_METRICS)
        a["mr"] = motion_ratio(flow_gen[idx], flow_real[idx])
        return a

    full = aggregate(np.arange(n))
    boots = [aggregate(idx) for idx in resamples(clip_groups(n), N_BOOT, SEED)]

    def ci(get):
        return percentile_interval([get(b) for b in boots])

    full["ci"] = {f"{row}_{m}": ci(lambda b, r=row, mm=m: b[r][mm]) for row in ROWS for m in METRICS}
    full["ci"].update({f"skill_{m}": ci(lambda b, mm=m: b["skill"][mm]) for m in SKILL_METRICS})
    full["ci"]["mr"] = ci(lambda b: b["mr"])
    for ref in ("frozen", "frozen_gen"):
        full[f"gen_beats_{ref}"] = {
            "psnr": int((vals["gen", "psnr"] > vals[ref, "psnr"]).sum()),
            "ssim": int((vals["gen", "ssim"] > vals[ref, "ssim"]).sum()),
            "lpips": int((vals["gen", "lpips"] < vals[ref, "lpips"]).sum()),
            "n": n,
        }
    for side in ("gen", "real"):
        for comp in ("total", "camera", "object"):
            full[f"flow_{side}_{comp}"] = float(np.mean([per[k][f"flow_{side}"][comp] for k in names]))
        full[f"flicker_{side}"] = float(np.mean([per[k][f"flicker_{side}"] for k in names]))
    for side in ("gen", "real", "frozen"):
        for m in ("subject", "background"):
            full[f"{m}_{side}"] = float(np.mean([per[k][f"cons_{side}"][m] for k in names]))
    full["gen_allframes"] = {m: float(np.mean([per[k]["gen_allframes"][m] for k in names])) for m in METRICS}
    full["n"] = n
    full["by_action"] = {}
    for a in sorted({per[k]["action"] for k in names}):
        idx = np.array([i for i, k in enumerate(names) if per[k]["action"] == a])
        full["by_action"][a] = {**aggregate(idx), "n": int(len(idx))}
    return full


def report(args: argparse.Namespace) -> None:
    """Recompute the aggregate from the stored per-clip records (no video decoding)."""
    d = read_json(args.input)
    full = summarise(d["per_clip"])
    full["fvd_i3d"] = d["aggregate"]["fvd_i3d"]
    write_json(args.out, dict(aggregate=full, per_clip=d["per_clip"]), indent=1, default=float)
    print(json.dumps({k: v for k, v in full.items() if k != "by_action"}, indent=1, default=float))
    print(f"-> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score every clean generation of the pool (GPU)")
    s.add_argument("--out", type=Path, default=None, help=f"default $SURGWM_RUNS/{RUN}/{OUT_NAME}")
    s.add_argument(
        "--only",
        nargs="+",
        metavar="SOURCE/NAME",
        help="score only these clips, e.g. stage4/needlePuncture_video_46 (checks; FVD skipped)",
    )
    r = sub.add_parser("report", help="aggregate again from the stored per-clip records (CPU)")
    r.add_argument(
        "--in", dest="input", type=Path, default=None, help=f"default $SURGWM_RUNS/{RUN}/{OUT_NAME}"
    )
    r.add_argument("--out", type=Path, default=None, help="default: overwrite --in")
    args = ap.parse_args()
    if args.cmd == "score":
        args.out = args.out or default_out()
        score(args)
    else:
        args.input = args.input or default_out()
        args.out = args.out or args.input
        report(args)


if __name__ == "__main__":
    main()
