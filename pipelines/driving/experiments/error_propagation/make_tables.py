"""Error propagation tables, one per dataset, rows = settings and columns = rounds.

Recall: real video (detector ceiling), frozen first frame, open loop, closed loop; PSNR/SSIM/LPIPS: frozen, open,
closed; FVD and MR: open, closed. Round 1 is the same video in both loops.

  python make_tables.py OUTDIR
"""
import glob, json, os, sys

from wmtrust import paths

CFG = {
    "waymo": {"dir": str(paths.get("OUT_ROOT", "errprop")), "label": "Waymo daylight", "tag": "waymo"},
    "nusc": {"dir": str(paths.get("OUT_ROOT", "errprop_nusc")), "label": "nuScenes clear", "tag": "nuscenes"},
}


def load(ds):
    d = CFG[ds]["dir"]
    cl = [c for f in sorted(glob.glob(f"{d}/ep_s*.json")) for c in json.load(open(f))["clips"]]
    return d, cl


def recall(cl, h, arm, keep=None):
    r = [c["rounds"][h]["arms"][arm] for c in cl if keep is None or keep(c)]
    return 100 * sum(x["hit"] for x in r) / max(sum(x["gt"] for x in r), 1)


def mean(cl, h, arm, k):
    return sum(c["rounds"][h]["arms"][arm][k] for c in cl) / len(cl)


def fvd(ds, d, h, arm):
    a = "closed" if h == 1 else arm             # round 1: one video for both loops
    f = f"{d}/fvd24_{a}_r{h}.json" if ds == "waymo" else f"{d}/fvd_r{h}_{a}.json"
    return json.load(open(f))["fvd"]["fvd_i3d"] if os.path.exists(f) else None


def mr(d, h, arm):
    f = f"{d}/motion_r{h}.json"
    if not os.path.exists(f):
        return None
    m = json.load(open(f))["clips"]
    a = "closed" if (h == 1 and arm == "open" and "open" not in m[0]["v"]) else arm
    return sum(c["v"][a]["motion"] for c in m) / sum(c["v"]["real"]["motion"] for c in m)


def cell(x, fmt):
    return "\\dots" if x is None else format(x, fmt)


def table(ds):
    d, cl = load(ds)
    n, R = len(cl), len(cl[0]["rounds"])
    if ds == "nusc":
        spans = [sum(c["rounds"][h]["span_s"] for c in cl) / n for h in range(R)]
    else:
        spans = [2.4] * R
    t0, times = 0.0, []
    for s in spans:
        times.append(f"{t0:.1f}--{t0 + s:.1f}"); t0 += s
    rows = [r"\multicolumn{6}{@{}l}{\textit{Recall} $\uparrow$} \\"]
    for lab, arm in (("Real video (detector ceiling)", "real"), ("Frozen first frame", "frozen_x0"), ("Open loop", "open"), ("Closed loop", "closed")):
        rows.append(rf"\quad {lab} & " + " & ".join(f"{recall(cl, h, arm):.1f}" for h in range(R)) + r" \\")
    for name, k, fmt, arrow in (("PSNR", "psnr", ".2f", r"$\uparrow$"), ("SSIM", "ssim", ".3f", r"$\uparrow$"), ("LPIPS", "lpips", ".3f", r"$\downarrow$")):
        rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{name}}} {arrow}}} \\")
        for lab, arm in (("Frozen first frame", "frozen_x0"), ("Open loop", "open"), ("Closed loop", "closed")):
            rows.append(rf"\quad {lab} & " + " & ".join(format(mean(cl, h, arm, k), fmt) for h in range(R)) + r" \\")
    rows += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{FVD} $\downarrow$} \\"]
    for lab, arm in (("Open loop", "open"), ("Closed loop", "closed")):
        rows.append(rf"\quad {lab} & " + " & ".join(cell(fvd(ds, d, h, arm), ".1f") for h in range(1, R + 1)) + r" \\")
    rows += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{MR} $\to 1$} \\"]
    for lab, arm in (("Open loop", "open"), ("Closed loop", "closed")):
        rows.append(rf"\quad {lab} & " + " & ".join(cell(mr(d, h, arm), ".2f") for h in range(1, R + 1)) + r" \\")
    head = (r" & \multicolumn{5}{c}{Round} \\" + "\n" + r"\cmidrule(l){2-6}" + "\n" + " & " + " & ".join(str(h + 1) for h in range(R)) + r" \\"
            + "\n" + r"Time (s) & " + " & ".join(rf"{{\scriptsize {t}}}" for t in times) + r" \\")
    if ds == "waymo":
        cap = (rf"{n} drives, one clip each, five rounds of 24 frames (10\,Hz, 2.4\,s each). "
               r"Recall is against the lidar boxes on every frame, with the detector on the real frames as the ceiling.")
    else:
        rp = sorted(c["rounds"][0].get("repro_psnr", 0) for c in cl)[n // 2]
        sub = lambda c: max(x["span_s"] for x in c["rounds"]) <= 2.1
        ns = sum(map(sub, cl)); dmax = max(abs(recall(cl, h, "closed", sub) - recall(cl, h, "closed")) for h in range(R))
        cap = (rf"{n} scenes, each starting at its first published clip, five rounds of 24 consecutive frames (12\,Hz, {sum(spans) / R:.2f}\,s per round on average). "
               rf"Round 1 reproduces the published clean videos (median {rp:.0f}\,dB PSNR); later rounds start between published clips. "
               r"Recall is on the about four annotated keyframes of each round, with the detector on the real frames as the ceiling. "
               rf"Restricting to the {ns} scenes whose rounds all span at most 2.1\,s moves no closed-loop recall by more than {dmax:.1f} points.")
    tex = rf"""% Error propagation on Vista, {CFG[ds]['label']}. Built by make_tables.py from {d}/ep_s*.json, FVD and motion files.
\begin{{table}}[t]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}l rrrrr@{{}}}}
\toprule
{head}
\midrule
""" + "\n".join(rows) + rf"""
\bottomrule
\end{{tabular}}
\caption{{\textbf{{Closed-loop error propagation on \vista, {CFG[ds]['label']}.}}
{cap}
Closed loop: each round starts from the last frame the previous round generated; open loop: the same round started from the real frame at that moment, with the same seed; round 1 is the same video in both.
Frozen first frame: the first real frame repeated, a prediction of no change.
Pixel metrics, FVD (24 frames, I3D) and MR (motion ratio; real video = 1, frozen frame = 0) are against the real frames of the round; FVD over {n} clips is read across rounds only.
Each round is conditioned on one frame, unlike \vista's own three-frame rollout; the open loop controls for this.}}
\label{{tab:{CFG[ds]['tag']}_errprop}}
\end{{table}}
"""
    return tex


for ds in ("waymo", "nusc"):
    out = os.path.join(sys.argv[1], f"driving_{CFG[ds]['tag']}_errprop.tex")
    open(out, "w").write(table(ds))
    print("wrote", out)
