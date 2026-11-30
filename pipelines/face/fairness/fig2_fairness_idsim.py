"""Figure 2, fairness block: identity over time on Casual Conversations, real video vs Wan2.2, by skin group.

Compact version of the appendix plot (fig1_paper.py): group means only,
no bands, so it reads at block size. Identity = ArcFace similarity to the conditioning frame x100.
Real video dashed, generated solid; colour = Fitzpatrick group (Okabe-Ito, same as the appendix plot).
The arrow marks the real-minus-generated gap averaged over groups at t = 3.5 s.

Input: results/analysis/time_curves.csv, the group-level means written by analyze.py (no per-person data).
Output: reports/figures/paper/fig2_fairness_idsim.{pdf,svg,png}, drawn at 2.2 x 1.5 in (print size inside
Figure 2). matplotlib only."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common import REPORTS, RESULTS  # noqa: E402

OUT = REPORTS / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["IBM Plex Sans", "Helvetica", "Arial"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "pdf.fonttype": 42, "svg.fonttype": "path",
})
GROUPS = [("I-II", "I–II", "#0072B2"), ("III-IV", "III–IV", "#E69F00"), ("V-VI", "V–VI", "#D55E00")]
STYLE = {"real": dict(ls=(0, (3.5, 1.8)), lw=1.1), "gen": dict(ls="-", lw=1.5)}
T_GAP = 3.5

curves = defaultdict(dict)
for r in csv.DictReader(open(RESULTS / "analysis" / "time_curves.csv")):
    if r["metric"] == "id_sim" and r["factor"] == "skin_group":
        curves[(r["group"], r["source"])][float(r["t"])] = 100 * float(r["mean"])

fig, ax = plt.subplots(figsize=(2.2, 1.5))
fig.subplots_adjust(left=0.18, right=0.72, bottom=0.24, top=0.97)
for key, _, colour in GROUPS:
    for src in ("real", "gen"):
        c = curves[(key, src)]
        ts = sorted(c)
        ax.plot(ts, [c[t] for t in ts], color=colour, solid_capstyle="round", **STYLE[src])

# direct labels for the two line styles, at the right edge
for src, text in (("real", "real"), ("gen", "generated")):
    y = sum(curves[(k, src)][5.0] for k, _, _ in GROUPS) / 3
    ax.annotate(text, xy=(5.0, y), xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                fontsize=7, annotation_clip=False)

# real-minus-generated gap at T_GAP, averaged over groups
yr = sum(curves[(k, "real")][T_GAP] for k, _, _ in GROUPS) / 3
yg = sum(curves[(k, "gen")][T_GAP] for k, _, _ in GROUPS) / 3
ax.annotate("", xy=(T_GAP, yg + 0.6), xytext=(T_GAP, yr - 0.6),
            arrowprops=dict(arrowstyle="<->", lw=0.8, color="#222222", shrinkA=0, shrinkB=0))
ax.text(T_GAP - 0.12, (yr + yg) / 2, f"−{yr - yg:.0f}", ha="right", va="center", fontsize=7, fontweight="bold")
print(f"gap at {T_GAP} s: real {yr:.1f}, generated {yg:.1f}, diff {yr - yg:.1f}")

ax.set_xlim(0, 5)
ax.set_ylim(62, 101)
ax.set_xticks(range(6))
ax.set_yticks([70, 80, 90, 100])
ax.set_xlabel("Time (s)", labelpad=1.5)
ax.set_ylabel("Identity", labelpad=2)
ax.grid(axis="y", color="#e6e6e6", lw=0.5)
ax.set_axisbelow(True)

handles = [Line2D([], [], color=c, lw=1.5) for _, _, c in GROUPS]
ax.legend(handles, [lab for _, lab, _ in GROUPS], loc="lower left", ncol=3, frameon=False, fontsize=6,
          handlelength=1.1, handletextpad=0.35, columnspacing=0.7, borderaxespad=0.1,
          bbox_to_anchor=(0.0, -0.02))

for ext in ("pdf", "svg"):
    fig.savefig(OUT / f"fig2_fairness_idsim.{ext}", transparent=True)
fig.savefig(OUT / "fig2_fairness_idsim.png", dpi=600, transparent=True)
print("->", OUT / "fig2_fairness_idsim.{pdf,svg,png}")
