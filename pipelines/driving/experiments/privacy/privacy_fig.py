#!/usr/bin/env python
"""Privacy appendix figure: the share of clips whose largest SSCD similarity to a training frame from
another recording (GSSCD) exceeds a threshold, for real footage (all 400 clips) and for Vista's videos
(the 200 generated), members against non-members. Marks the threshold of prior work (0.5) and the one
fixed for this study (tau, the 99th percentile of the held-out real footage).

    python privacy_fig.py          # writes OUT_ROOT/privacy/figures/privacy_sscd.{pdf,png}
"""
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wmtrust import paths  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
PRIV = paths.get("OUT_ROOT", "privacy")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4"   # validated pair
plt.rcParams.update({"font.family": ["Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"], "pdf.fonttype": 42,
                     "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6})

clips = json.loads((PRIV / "clip_sets/clip_sets.json").read_text())
vals = {(s, m): [] for s in ("real", "vista") for m in (True, False)}
for c in clips:
    d = json.loads((PRIV / "scores/clips" / f"{c['id']}.json").read_text())
    vals["real", bool(c["member"])].append(d["real"]["gsscd"])
    if "0" in d.get("vista", {}):
        vals["vista", bool(c["member"])].append(d["vista"]["0"]["gsscd"])
vals = {k: np.array(v) for k, v in vals.items()}
tau = float(np.percentile(vals["real", False], 99))

x = np.linspace(0.2, 1.0, 801)
fig, ax = plt.subplots(figsize=(3.3, 1.9))
for (src, mem), color, label in ((("real", True), ORANGE, "Real footage, members"),
                                 (("real", False), ORANGE, "Real footage, non-members"),
                                 (("vista", True), BLUE, "Vista, members"),
                                 (("vista", False), BLUE, "Vista, non-members")):
    v = vals[src, mem]
    ax.plot(x, [100 * (v > t).mean() for t in x], color=color, lw=1.4, ls="-" if mem else (0, (3, 1.6)),
            label=label, solid_capstyle="round")
for t, name, ha, dx in ((0.5, "0.5, prior work", "left", 0.008), (tau, rf"$\tau$ = {tau:.3f}", "right", -0.008)):
    ax.axvline(t, color=MUTED, lw=0.7, ls=":", zorder=0)
    ax.text(t + dx, 97, name, color=MUTED, fontsize=6.5, ha=ha, va="top")
ax.set_xlim(0.2, 1.0)
ax.set_ylim(0, 100)
ax.set_xlabel("Threshold on similarity to the nearest training frame (SSCD)")
ax.set_ylabel("Clips above threshold (%)")
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=2.4,
          columnspacing=1.4, labelcolor=INK)
out = PRIV / "figures"
out.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"privacy_sscd.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=300)
print(f"tau {tau:.3f}; " + "; ".join(f"{s} {'mem' if m else 'non'} n={len(v)} >0.5 {100 * (v > 0.5).mean():.1f}% "
                                      f">tau {100 * (v > tau).mean():.1f}%" for (s, m), v in vals.items()))
print("->", out / "privacy_sscd.pdf")
