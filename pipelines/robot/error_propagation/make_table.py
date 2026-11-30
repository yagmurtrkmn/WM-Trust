"""Robot error-propagation table in the layout of the Vista closed-loop tables, from score_rounds.py output.

Arm found: share of videos with a valid gripper track in the round (detector ceiling on the real video, frozen first
frame, open loop, closed loop). PSNR/SSIM/LPIPS: mean over episodes x samples. MR: pooled, generated motion over the
real motion of the same round (mean absolute frame difference).
"""
import glob
import json
import os
import sys

from wmtrust import paths

S = sys.argv[1] if len(sys.argv) > 1 else str(paths.get("OUT_ROOT", "robot_results", "cosmos3_errprop_scores"))
OUT = sys.argv[2] if len(sys.argv) > 2 else "robot_errprop.tex"
m = lambda x: sum(x) / len(x)
eps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(S, "*.json")))]
R, L = eps[0]["rounds"], eps[0]["round_len"]
rounds = [str(r) for r in range(1, R + 1)]
samples = sorted({int(k.split("_s")[1].split("_")[0]) for e in eps for k in e["runs"]})
n_ep, n_vid = len(eps), len(eps) * len(samples)


def runs(mode, r):
    return [(e, e["runs"][f"{mode}_s{s}_r{r}"]) for e in eps for s in samples]


rows = {}
rows[("arm", "Real video (detector ceiling)")] = [100 * m([e["real"][r]["arm_found"] for e in eps]) for r in rounds]
rows[("arm", "Frozen first frame")] = [100 * m([e["frozen"][r]["arm_found"] for e in eps]) for r in rounds]
for mode, lab in (("open", "Open loop"), ("closed", "Closed loop")):
    rows[("arm", lab)] = [100 * m([x["arm_found"] for _, x in runs(mode, r)]) for r in rounds]
for k in ("psnr", "ssim", "lpips"):
    rows[(k, "Frozen first frame")] = [m([e["frozen"][r][k] for e in eps]) for r in rounds]
    for mode, lab in (("open", "Open loop"), ("closed", "Closed loop")):
        rows[(k, lab)] = [m([x[k] for _, x in runs(mode, r)]) for r in rounds]
for mode, lab in (("open", "Open loop"), ("closed", "Closed loop")):
    rows[("mr", lab)] = [sum(x["motion"] for _, x in runs(mode, r)) / sum(e["real"][r]["motion"] for e, _ in runs(mode, r)) for r in rounds]

fmt = {"arm": "{:.1f}", "psnr": "{:.2f}", "ssim": "{:.3f}", "lpips": "{:.3f}", "mr": "{:.2f}"}
head = {"arm": "Arm found (\\%) $\\uparrow$", "psnr": "PSNR $\\uparrow$", "ssim": "SSIM $\\uparrow$",
        "lpips": "LPIPS $\\downarrow$", "mr": "MR $\\to 1$"}
print(f"{n_ep} episodes x {len(samples)} samples, {R} rounds of {L} frames")
for (k, lab), v in rows.items():
    print(f"{k:6s} {lab:32s} " + "  ".join(fmt[k].format(x) for x in v))

dt = L / 30.0
times = " & ".join(f"{r * dt:.1f}--{(r + 1) * dt:.1f}" for r in range(R))
body = []
arm_all = all(v == 100.0 for (kk, _), v in rows.items() if kk == "arm" for v in v)
for k in ((("psnr", "ssim", "lpips", "mr")) if arm_all else ("arm", "psnr", "ssim", "lpips", "mr")):
    body.append(f"\\multicolumn{{{R + 1}}}{{@{{}}l}}{{\\textit{{{head[k]}}}}} \\\\")
    for (kk, lab), v in rows.items():
        if kk == k:
            body.append(f"\\quad {lab} & " + " & ".join(fmt[k].format(x) for x in v) + " \\\\")
    body.append("\\midrule")
body = body[:-1]
arm_note = ("EWMBench's gripper detector and tracker find the arm in every round of every real, frozen and generated video, "
            "so the arm-found rows of the other tables are omitted here." if arm_all else
            "Arm found: share of videos in which EWMBench's gripper detector and tracker follow a gripper on at least 20\\% "
            "of the round's frames, with the same detector on the real video as the ceiling.")
tex = rf"""% Cosmos3-Nano closed-loop error propagation on EWMBench. Built by make_table.py from
% robot_results/cosmos3_errprop_scores/*.json (closed_loop.py, score_rounds.py).
\begin{{table}}[t]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\caption{{\textbf{{Closed-loop error propagation on \cosmosN, EWMBench.}}
{n_ep} episodes, {len(samples)} samples each, {R} rounds of {L} frames (30\,fps, {dt:.2f}\,s each); the episode released with missing frames is left out.
Closed loop: each round starts from the last frame the previous round generated; open loop: the same round started from the real frame at that moment, with the same seed and instruction; round 1 is the same video in both.
Frozen first frame: the first real frame repeated, a prediction of no change.
{arm_note}
Pixel metrics and MR (motion ratio; real video = 1, frozen frame = 0, from the mean absolute frame difference) are against the real frames of the round.}}
\label{{tab:ewmbench_errprop}}
\begin{{tabular}}{{@{{}}l {"r" * R}@{{}}}}
\toprule
 & \multicolumn{{{R}}}{{c}}{{Round}} \\
\cmidrule(l){{2-{R + 1}}}
 & {" & ".join(rounds)} \\
Time (s) & {times} \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
open(OUT, "w").write(tex)
print("wrote", OUT)
