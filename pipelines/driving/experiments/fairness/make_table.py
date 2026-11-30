"""BDD100K fairness table from two generation seeds (run 0 and rep1), averaged per person, in the layout
of the Waymo attack table: miss rate per group and EOD, with superscripts for the change on the Vista row
(from the real photo) and on the + denoising row (from Vista); 95% bootstrap over images colours them.

  python make_table.py OUT.tex
"""
import glob, json, sys
import numpy as np

from wmtrust import paths

B = str(paths.get("OUT_ROOT", "bbw_fair"))
AX = [("gender", "male", "female"), ("age", "adult", "child"), ("skin", "light", "dark")]
RUNS = ["fair_full", "fair_rep1"]


def load(d):
    return {r["stem"]: r for f in glob.glob(f"{B}/{d}/fair_s*.json") for r in json.load(open(f))["images"] if "people" in r}


runs = [load(d) for d in RUNS]
stems = sorted(runs[0])
assert all(sorted(r) == stems for r in runs), "runs cover different images"
NI = len(stems)
P = {k: [] for k in ("img", "ax", "g", "real_photo", "real_video", "frozen", "clean", "den")}
for i, s in enumerate(stems):
    for ps in zip(*[r[s]["people"] for r in runs]):
        p0 = ps[0]
        assert all((p["axis"], p["group"], p["box_h"]) == (p0["axis"], p0["group"], p0["box_h"]) for p in ps)
        assert all(p["real_photo"] == p0["real_photo"] and p["frozen"] == p0["frozen"] for p in ps)
        P["img"].append(i); P["ax"].append(p0["axis"])
        P["g"].append([a for a in AX if a[0] == p0["axis"]][0].index(p0["group"]) - 1)
        for k in ("real_photo", "real_video", "frozen"):
            P[k].append(p0[k])
        for k in ("clean", "den"):
            P[k].append(np.mean([p[k] for p in ps]))
P = {k: np.array(v) for k, v in P.items()}
rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, NI, NI), minlength=NI)[P["img"]].astype(float) for _ in range(1000)]
ONE = np.ones(len(P["img"]))


def sel(ax, g):
    return (P["ax"] == ax) & (P["g"] == g)


def miss(ax, g, row, w=ONE):
    s = sel(ax, g)
    return 100 * (1 - np.sum(w[s] * P[row][s]) / np.sum(w[s]))


def eod(ax, row, w=ONE):
    return miss(ax, 0, row, w) - miss(ax, 1, row, w)


def ci(fn):
    return np.percentile([fn(w) for w in W], [2.5, 97.5])


def num(x, signed=False):
    if abs(x) < 0.05:
        return "0.0"
    return format(x, "+.1f" if signed else ".1f").replace("-", "$-$")


def sup(delta, lo, hi, worse):
    """superscript, coloured only where the interval excludes zero"""
    cmd = "\\nsig" if lo <= 0 <= hi else ("\\loss" if worse else "\\gain")
    return f"\\rlap{{{cmd}{{{num(delta, True)}}}}}"        # zero width: the number keeps its column


lines, notes = [], []
counts = " & ".join(f"{int(sel(a, 0).sum()):,} & {int(sel(a, 1).sum()):,} &" for a, _, _ in AX)
lines += [f"People & {counts} \\\\".replace(",", "{,}"), "\\midrule"]
ROWS = [("real_photo", "Real photo (detector ceiling)"), ("clean", "\\vista prediction"),
        ("den", "\\vista prediction, denoised input")]
for row, label in ROWS:
    cells = []
    for a, _, _ in AX:
        m1, m2, e = miss(a, 0, row), miss(a, 1, row), eod(a, row)
        lo, hi = ci(lambda w: eod(a, row, w))
        cell = num(e, True)
        cells.append(" & ".join([num(m1), num(m2), f"\\textbf{{{cell}}}" if lo > 0 or hi < 0 else cell]))
        notes.append(f"EOD {row}, {a}: {e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        for ref in {"clean": ["real_photo"], "den": ["clean"]}.get(row, []):
            lo2, hi2 = ci(lambda w: eod(a, row, w) - eod(a, ref, w))
            notes.append(f"  EOD {row} - EOD {ref}, {a}: {e - eod(a, ref):+.1f} [{lo2:+.1f}, {hi2:+.1f}]")
    lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    if row == "real_photo":
        lines.append("\\midrule")
vid = max(abs(miss(a, g, "real_video") - miss(a, g, "real_photo")) for a, _, _ in AX for g in (0, 1))
lo, hi = ci(lambda w: 100 * (np.sum(w * P["clean"]) - np.sum(w * P["den"])) / np.sum(w))
overall = 100 * (np.mean(P["clean"]) - np.mean(P["den"]))
notes.append(f"den - Vista miss, all people: {-overall:+.1f} [{-hi:+.1f}, {-lo:+.1f}]")
notes.append(f"real video vs photo, largest group difference: {vid:.2f}")
for a, _, _ in AX:
    lo2, hi2 = ci(lambda w: eod(a, "clean", w) - eod(a, "frozen", w))
    notes.append(f"EOD clean - EOD frozen, {a}: {eod(a, 'clean') - eod(a, 'frozen'):+.1f} [{lo2:+.1f}, {hi2:+.1f}]")

tex = r"""% BBW fairness on BDD100K with a real future. Built by make_table.py from fair_full/ and fair_rep1/
% (two generation seeds, averaged per person). Vista starts 2.4 s before the frame BBW labelled; its last frame
% is scored against BBW's boxes with SAM 3 (person, pedestrian; centre rule).
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}l rrr rrr rrr@{}}
\toprule
 & \multicolumn{3}{c}{Gender} & \multicolumn{3}{c}{Age} & \multicolumn{3}{c}{Skin tone} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Miss rate (\%) & male & female & EOD & adult & child & EOD & lighter & darker & EOD \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{\textbf{Pedestrian miss rate by group on \vista, BDD100K.}
All """ + f"{NI:,}".replace(",", "{,}") + r""" images labelled by Bias Behind the Wheel~\cite{li2025bbw}; \vista starts from the real frame 2.4\,s before the labelled one, and SAM~3 is scored on its last frame.
EOD is the first group's miss rate minus the second's (negative: the female, child or darker-skinned group is missed more).
The denoising defence ($\sigma = 0.10$) is applied to clean input.
Bold: an EOD whose 95\% bootstrap interval over images excludes zero.
The \vista rows average two seeds.}
\label{tab:driving_fairness}
\end{table*}
"""
open(sys.argv[1], "w").write(tex)
print("\n".join(notes))
print("wrote", sys.argv[1])
