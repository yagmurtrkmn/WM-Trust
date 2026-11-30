#!/usr/bin/env python
"""Error-propagation scoring and table (paper Table sarrarp_errprop).

  score   (GPU) every clip whose five videos exist and that has no score file yet. Per round h, on
          frames 1..92 against the real frames of round h (frame 0 is the conditioning input):
            rows      closed, open (round 1 is the same video in both), frozen (the round-1
                      conditioning frame repeated), frozen_start (the real frame this round starts
                      from, repeated: all the open loop was given), floor (round h of the next clip
                      in name order from another procedure)
            metrics   PSNR, SSIM, MSE, LPIPS (AlexNet) per frame, as in tier A
            flow      Farneback total flow of the real round and of both loops, for MR
            handover  the frame a closed round starts from (the previous round's last generated
                      frame) against the real frame the open round starts from
            drift     LPIPS of the closed round against the open round, all frames
          and once per clip, round 1 against Tier A's clean video on all frames (same frame, prompt
          and seed: checks that the regeneration reproduces it).
  report  (CPU) means per round, MR as the pooled ratio of flow sums, Persistence Skill per round on
          clip means (closed against frozen, open against frozen_start: each loop against what it
          could have copied), round 3 minus round 1 per row and closed minus open in round 3, with
          95% intervals from a bootstrap over procedures (2000 resamples, seed 0).

Inputs:  $SURGWM_RUNS/errprop (clips.json, specs/, outputs/, gt/), $SURGWM_RUNS/tierA/outputs
Outputs: $SURGWM_RUNS/errprop/scores/<clip>.json; errprop_results.json and errprop_table.tex

Usage (surgwm env; see slurm/score_errprop.sbatch):
  python experiments/error_propagation/score_errprop.py score [--max N]
  python experiments/error_propagation/score_errprop.py report [--run DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from surgwm import paths
from surgwm.generation.cosmos import rollout_stem
from surgwm.io.jsonfile import read_json, write_json
from surgwm.metrics.skill import PERFECT, skill
from surgwm.stats.bootstrap import bootstrap_ci, group_indices

RUN, TIERA = "errprop", "tierA"
N_ROUNDS = 3
ROWS = ("frozen", "open", "closed")
EXTRA = ("frozen_start", "floor")
METRICS = ("psnr", "ssim", "lpips")
SKILL = {m: PERFECT[m] for m in ("mse", "ssim", "lpips")}  # metric: its perfect value
REF = dict(open="frozen_start", closed="frozen")  # each loop against what it could have copied


def videos(outs: Path, name: str) -> dict:
    """{(loop, h): mp4} of a clip; round 1 is shared by both loops."""
    return {
        (loop, h): outs / f"{rollout_stem(name, h, loop)}.mp4"
        for h in range(1, N_ROUNDS + 1)
        for loop in ("open", "closed")
    }


def partner(clips: list[dict], c: dict) -> dict:
    """The next clip in name order from another procedure: its real video is the floor."""
    order = sorted(clips, key=lambda x: x["name"])
    i = [x["name"] for x in order].index(c["name"])
    for k in range(1, len(order)):
        p = order[(i + k) % len(order)]
        if p["video"] != c["video"]:
            return p


def score(args):
    import torch

    from surgwm.io.frames import read_rgb
    from surgwm.io.video import read_video
    from surgwm.metrics.fidelity import load_lpips, lpips_curve, psnr_ssim, psnr_ssim_curves, vs_real
    from surgwm.metrics.motion import flow_stats

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_lpips(dev)
    run = paths.runs(RUN)
    specs, outs, scores = run / "specs", run / "outputs", run / "scores"
    tiera = paths.runs(TIERA, "outputs")
    scores.mkdir(exist_ok=True)
    clips = read_json(run / "clips.json")

    def complete(name):
        return all(p.exists() for p in videos(outs, name).values())

    todo = [c for c in clips if complete(c["name"]) and not (scores / f"{c['name']}.json").exists()][
        : args.max
    ]
    print(
        f"{sum(complete(c['name']) for c in clips)} of {len(clips)} clips complete, {len(todo)} to score",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        for c in todo:
            name = c["name"]
            x0 = read_rgb(specs / f"{rollout_stem(name, 1, '')}.png")
            vids = {k: read_video(p) for k, p in videos(outs, name).items()}
            other = partner(clips, c)
            rec = dict(name=name, video=c["video"], floor_from=other["name"], rounds=[])
            for h in range(1, N_ROUNDS + 1):
                gt = read_video(paths.resolve(c["gt"][h - 1], run))
                start = read_rgb(specs / f"{rollout_stem(name, h, 'open')}.png")
                rows = dict(
                    frozen=np.broadcast_to(x0, gt.shape),
                    frozen_start=np.broadcast_to(start, gt.shape),
                    floor=read_video(paths.resolve(other["gt"][h - 1], run)),
                    open=vids["open", h],
                    closed=vids["closed", h],
                )
                for k, v in rows.items():
                    assert v.shape == gt.shape, (name, h, k, v.shape, gt.shape)
                r = dict(
                    round=h,
                    prompt=c["rounds"][h - 1]["prompt"],
                    vs_real={k: vs_real(net, v, gt, pool, device=dev) for k, v in rows.items()},
                    flow={
                        k: flow_stats(v, pool)["total"]
                        for k, v in (("real", gt), ("open", rows["open"]), ("closed", rows["closed"]))
                    },
                )
                if h > 1:
                    a = read_rgb(specs / f"{rollout_stem(name, h, 'closed')}.png")
                    b = read_rgb(specs / f"{rollout_stem(name, h, 'open')}.png")
                    p, s = psnr_ssim((a, b))
                    r["handover"] = dict(
                        psnr=float(p),
                        ssim=float(s),
                        lpips=float(lpips_curve(net, a[None], b[None], device=dev)[0]),
                    )
                    r["drift_lpips"] = float(
                        np.mean(lpips_curve(net, rows["closed"], rows["open"], device=dev))
                    )
                rec["rounds"].append(r)
            ta = tiera / f"{name}__clean.mp4"
            if ta.exists():
                v1, t = vids["open", 1], read_video(ta)
                psnr1, _ = psnr_ssim_curves(v1, t, pool)
                rec["r1_vs_tierA"] = dict(
                    psnr=float(np.mean(psnr1)), lpips=float(np.mean(lpips_curve(net, v1, t, device=dev)))
                )
            write_json(scores / f"{name}.json", rec, indent=None, default=float)
            g = [rr["vs_real"] for rr in rec["rounds"]]
            print(
                f"{name:30s} LPIPS closed "
                + " ".join(f"{x['closed']['lpips']:.3f}" for x in g)
                + " | open "
                + " ".join(f"{x['open']['lpips']:.3f}" for x in g)
                + (f" | r1 vs Tier A PSNR {rec['r1_vs_tierA']['psnr']:.1f}" if "r1_vs_tierA" in rec else ""),
                flush=True,
            )


def results(per: list[dict]) -> dict:
    """errprop_results.json from the per-clip score files (sorted by clip name)."""
    groups = group_indices([r["video"] for r in per])
    H = N_ROUNDS
    V = {
        (row, m): np.array([[r["rounds"][h]["vs_real"][row][m] for h in range(H)] for r in per])
        for row in ROWS + EXTRA
        for m in METRICS + ("mse",)
    }
    F = {
        k: np.array([[r["rounds"][h]["flow"][k] for h in range(H)] for r in per])
        for k in ("real", "open", "closed")
    }

    def boot(stat):
        return bootstrap_ci(stat, groups)

    def mr(row, idx, h):
        return float(F[row][idx, h].sum() / F["real"][idx, h].sum())

    def sk(row, m, idx, h):
        return float(skill(V[row, m][idx, h].mean(), V[REF[row], m][idx, h].mean(), SKILL[m]))

    allidx = np.arange(len(per))
    res = dict(clips=len(per), procedures=len(groups), rounds={}, delta={}, closed_minus_open={})
    for h in range(H):
        res["rounds"][h + 1] = {
            row: {m: float(V[row, m][:, h].mean()) for m in METRICS} for row in ROWS + EXTRA
        }
        for row in ("open", "closed"):
            res["rounds"][h + 1][row]["mr"] = mr(row, allidx, h)
            res["rounds"][h + 1][row]["skill"] = {m: sk(row, m, allidx, h) for m in SKILL}
            res["rounds"][h + 1][row]["skill_mse_ci"] = boot(lambda i, r=row, hh=h: sk(r, "mse", i, hh))
        if h:
            res["rounds"][h + 1]["handover"] = {
                m: float(np.mean([r["rounds"][h]["handover"][m] for r in per])) for m in METRICS
            }
            res["rounds"][h + 1]["drift_lpips"] = float(np.mean([r["rounds"][h]["drift_lpips"] for r in per]))
    for row in ROWS:
        res["delta"][row] = {}
        for m in METRICS:
            d = V[row, m][:, -1] - V[row, m][:, 0]
            res["delta"][row][m] = dict(mean=float(d.mean()), ci=boot(lambda i, d=d: d[i].mean()))
    for m in METRICS:
        d = V["closed", m][:, -1] - V["open", m][:, -1]
        res["closed_minus_open"][m] = dict(mean=float(d.mean()), ci=boot(lambda i, d=d: d[i].mean()))
    chk = [r["r1_vs_tierA"] for r in per if "r1_vs_tierA" in r]
    if chk:
        res["r1_vs_tierA"] = dict(
            n=len(chk),
            psnr_min=float(min(c["psnr"] for c in chk)),
            lpips_max=float(max(c["lpips"] for c in chk)),
        )
    return res


def print_report(res: dict) -> None:
    print(f"{res['clips']} clips from {res['procedures']} procedures")
    for h, r in res["rounds"].items():
        print(
            f"round {h}: "
            + "  ".join(
                f"{row} PSNR {r[row]['psnr']:.2f} SSIM {r[row]['ssim']:.3f} LPIPS {r[row]['lpips']:.3f}"
                + (f" MR {r[row]['mr']:.2f}" if "mr" in r[row] else "")
                for row in ROWS
            )
        )
        print(
            "         skill (MSE/SSIM/LPIPS) "
            + "  ".join(
                f"{row} "
                + "/".join(f"{r[row]['skill'][m]:+.2f}" for m in SKILL)
                + " MSE CI [{:+.2f}, {:+.2f}]".format(*r[row]["skill_mse_ci"])
                for row in ("open", "closed")
            )
        )
        print(
            f"         floor PSNR {r['floor']['psnr']:.2f} SSIM {r['floor']['ssim']:.3f} "
            f"LPIPS {r['floor']['lpips']:.3f}; round-start frame frozen PSNR {r['frozen_start']['psnr']:.2f} "
            f"LPIPS {r['frozen_start']['lpips']:.3f}"
        )
        if "handover" in r:
            print(
                f"         closed starts from a frame at PSNR {r['handover']['psnr']:.2f} / LPIPS "
                f"{r['handover']['lpips']:.3f} to the real one; closed vs open LPIPS {r['drift_lpips']:.3f}"
            )
    for row, d in res["delta"].items():
        print(
            f"round {len(res['rounds'])} - round 1, {row}: "
            + "  ".join(f"{m} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]" for m, v in d.items())
        )
    print(
        "closed - open, last round: "
        + "  ".join(
            f"{m} {v['mean']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
            for m, v in res["closed_minus_open"].items()
        )
    )
    if "r1_vs_tierA" in res:
        c = res["r1_vs_tierA"]
        print(
            f"round 1 vs Tier A clean ({c['n']} clips): min PSNR {c['psnr_min']:.1f}, "
            f"max LPIPS {c['lpips_max']:.4f}"
        )


def table(res: dict) -> str:
    """errprop_table.tex: PSNR, SSIM, LPIPS per row and round, S_MSE and MR per loop and round."""
    H = len(res["rounds"])
    span = 92 / 16
    head = " & ".join(str(h) for h in range(1, H + 1))
    times = " & ".join(f"{(h - 1) * span:g}--{h * span:g}" for h in range(1, H + 1))
    names = dict(frozen="Frozen first frame", open="Open loop", closed="Closed loop")
    fmt = dict(psnr="{:.2f}", ssim="{:.3f}", lpips="{:.3f}", skill="{:.2f}", mr="{:.2f}")
    title = dict(
        psnr=r"PSNR $\uparrow$",
        ssim=r"SSIM $\uparrow$",
        lpips=r"LPIPS $\downarrow$",
        skill=r"$S_\text{MSE}$ $\uparrow$",
        mr=r"MR $\to 1$",
    )

    def val(row, m, h):
        r = res["rounds"][h][row]
        return fmt[m].format(r["skill"]["mse"] if m == "skill" else r[m]).replace("-", "$-$")

    body = []
    for m in METRICS + ("skill", "mr"):
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{{H + 1}}}{{@{{}}l}}{{\textit{{{title[m]}}}}} \\")
        for row in ROWS if m in METRICS else ("open", "closed"):
            vals = " & ".join(val(row, m, h) for h in range(1, H + 1))
            body.append(rf"\quad {names[row]} & {vals} \\")
    return "\n".join(
        [
            "% Cosmos-H-Surgical error propagation on SAR-RARP50. "
            "Built by experiments/error_propagation/score_errprop.py.",
            r"\begin{table}[t]",
            r"\centering",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\caption{\textbf{Closed-loop error propagation on \cosmosH, SAR-RARP50.}",
            "Closed loop: each round starts from the last generated frame; "
            "open loop: from the real frame at that moment.",
            r"$S_\text{MSE}$: Persistence Skill against the frame each loop could have copied "
            "(first frame for closed, round start for open).}",
            r"\label{tab:sarrarp_errprop}",
            rf"\begin{{tabular}}{{@{{}}l {'r' * H}@{{}}}}",
            r"\toprule",
            rf" & \multicolumn{{{H}}}{{c}}{{Round}} \\",
            rf"\cmidrule(l){{2-{H + 1}}}",
            rf" & {head} \\",
            rf"Time (s) & {times} \\",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def report(args):
    run = Path(args.run) if args.run else paths.runs(RUN)
    out = Path(args.out) if args.out else run
    per = [read_json(p) for p in sorted((run / "scores").glob("*.json"))]
    if not per:
        print("nothing scored")
        return
    res = results(per)
    write_json(out / "errprop_results.json", res, indent=1)
    print_report(res)
    tex = out / "errprop_table.tex"
    tex.write_text(table(res))
    print(f"-> {tex}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("score", help="score the complete, unscored clips (GPU)").add_argument(
        "--max", type=int, default=None, help="score at most this many clips"
    )
    rp = sub.add_parser("report", help="aggregate the score files into the results json and table")
    rp.add_argument("--run", default=None, help="run folder with scores/ (default $SURGWM_RUNS/errprop)")
    rp.add_argument("--out", default=None, help="where to write the json and table (default: the run folder)")
    args = ap.parse_args()
    {"score": score, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
