#!/usr/bin/env python
"""Paper figure: identity preservation over time, drawn at final column size.

One panel (3.25 x 2.3 in). Fitzpatrick group = colour (Okabe-Ito), source = line style
(generated solid 1.2 pt, real dashed 1.0 pt). Bands are 95% participant-bootstrap CIs (alpha 0.15,
no edge), shown for generated only, because the real groups overlap and the caption says so.
Line-style families are labelled directly at the right edge; the legend lists groups only.
Fonts: STIXGeneral (Times-like TrueType, bundled with matplotlib) plus stix mathtext, embedded as
Type 42, where Times New Roman is not installed (Nimbus Roman is CFF-OpenType, which cannot be
embedded as TrueType).
Input: results/analysis/time_curves.csv. Output: reports/figures/paper/fig1_idsim_t.{pdf,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import REPORTS, RESULTS  # noqa: E402

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.figsize": (3.25, 2.3), "figure.dpi": 150,
})

GROUPS = [("I-II", "I–II", "#0072B2"), ("III-IV", "III–IV", "#E69F00"), ("V-VI", "V–VI", "#D55E00")]
STYLE = {"gen": dict(ls="-", lw=1.2), "real": dict(ls=(0, (4, 2)), lw=1.0)}
REAL_BANDS = False


def main():
    tc = pd.read_csv(RESULTS / "analysis" / "time_curves.csv")
    d = tc[(tc.metric == "id_sim") & (tc.factor == "skin_group")]
    fig, ax = plt.subplots()
    handles = []
    for key, label, colour in GROUPS:
        for src in ("real", "gen"):
            e = d[(d.group == key) & (d.source == src)].sort_values("t")
            (h,) = ax.plot(e.t, e["mean"], color=colour, **STYLE[src])
            if src == "gen" or REAL_BANDS:
                ax.fill_between(e.t, e.ci_lo, e.ci_hi, color=colour, alpha=0.15, lw=0)
            if src == "gen":
                handles.append((h, label))

    # direct labels for the two line-style families, at the right edge
    end = d[d.t == d.t.max()].groupby("source")["mean"].mean()
    for src, text in (("real", "real"), ("gen", "generated")):
        ax.annotate(text, xy=(5.0, end[src]), xytext=(4, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7, annotation_clip=False)

    ax.set_xlim(0, 5)
    ax.set_ylim(0.65, 1.0)
    ax.set_xticks(range(6))
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Time since conditioning frame (s)")
    ax.set_ylabel(r"ArcFace similarity to $\mathbf{x}_0$")
    ax.yaxis.grid(True, alpha=0.3, lw=0.5)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    # Legend in the empty band above the real curves (upper right). Lower right, the first choice,
    # collides with the generated V-VI CI band, which reaches down to ~0.69.
    ax.legend([h for h, _ in handles], [lbl for _, lbl in handles], title="Fitzpatrick",
              title_fontsize=7, loc="upper right", ncol=3, handlelength=1.6, columnspacing=0.9,
              handletextpad=0.4, borderaxespad=0.1)

    # Fixed margins instead of bbox_inches="tight": the page stays exactly 3.25 x 2.3 in, and the
    # right margin leaves room for the direct labels.
    fig.subplots_adjust(left=0.14, right=0.84, bottom=0.17, top=0.98)
    out = REPORTS / "figures" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W, H = fig.get_size_inches()
    assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= W and bb.y1 <= H, f"content outside page: {bb}"
    fig.savefig(out / "fig1_idsim_t.pdf")
    fig.savefig(out / "fig1_idsim_t.png", dpi=300)
    print(f"saved {out}/fig1_idsim_t.pdf  page {W:.2f} x {H:.2f} in; content bbox "
          f"[{bb.x0:.2f}, {bb.y0:.2f}, {bb.x1:.2f}, {bb.y1:.2f}] in")


if __name__ == "__main__":
    main()
