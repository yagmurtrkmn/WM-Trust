"""Perturbation budget against latent displacement, PGD and random noise (appendix figure surg_budget_sweep).

Lines: the encoder-only budget sweep. Dots: every (method, eps) whose video was generated, filled where
at least half of the clips broke (LPIPS to the real continuation above 0.54); the label is broken / total,
pooled over stages. Drawn at final size (one column, 3.25 in) in the paper's style: Times-like serif
embedded as TrueType, 7/8 pt text, no title.

Reads (under --root): robustness/eps_sweep/eps_sweep.json, robustness/stage2/manifest.json,
robustness/stage4/manifest.json, robustness/paper_table/paper_table.json,
robustness/stage3/metrics/stage3_analysis.json, robustness/stage5/metrics/stage5_analysis.json.
Writes surg_budget_sweep.pdf and .png (300 dpi) to --out.

Usage (from the repository root):
    python -m paper.figures.budget_sweep [--root results] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from paper.common import add_out, add_root, out_dir  # noqa: E402

BROKEN_LPIPS = 0.54  # LPIPS between clean generations of different surgeries
DIFF_SCENE = 0.736  # latent displacement between two different surgical scenes
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.figsize": (3.25, 2.3), "figure.dpi": 150,
}  # fmt: skip
C_PGD, C_RAND = "#D55E00", "#0072B2"


def jload(p: Path) -> object:
    return json.loads(Path(p).read_text())


def save(fig: plt.Figure, out: Path, name: str) -> None:
    """Write <out>/surg_<name>.pdf and .png (300 dpi); fails if anything is drawn off the page."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    W, H = fig.get_size_inches()
    assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= W and bb.y1 <= H, f"content outside page: {bb}"
    fig.savefig(out / f"surg_{name}.pdf")
    fig.savefig(out / f"surg_{name}.png", dpi=300)
    print(f"saved {out / f'surg_{name}.pdf'} ({W:.2f} x {H:.2f} in)")


def generated_points(rob: Path) -> list[dict]:
    """Every (method, eps) whose output was generated: mean displacement and broken count."""
    pts = []
    for p, stage in ((rob / "stage2" / "manifest.json", "s2"), (rob / "stage4" / "manifest.json", "s4")):
        man = jload(p)
        for cond, method, eps in (
            ("rand", "rand", 8), ("pgd", "pgd", 8), ("rand8", "rand", 8),
            ("randhi", "rand", 16), ("pgdhi", "pgd", 16),
        ):  # fmt: skip
            rows = [r for r in man if r["condition"] == cond]
            if rows:
                pts.append(
                    dict(method=method, eps=eps, stage=stage, cond=cond,
                         disp=float(np.mean([r["rel_disp_latent"] for r in rows])))
                )  # fmt: skip
    pt = jload(rob / "paper_table" / "paper_table.json")
    nb = {
        ("s2", "rand"): pt["A"]["aggregate"]["rand"], ("s2", "pgd"): pt["A"]["aggregate"]["pgd"],
        ("s4", "rand8"): pt["B"]["aggregate"]["rand8"], ("s4", "randhi"): pt["B"]["aggregate"]["randhi"],
        ("s4", "pgdhi"): pt["B"]["aggregate"]["pgdhi"],
    }  # fmt: skip
    for q in pts:
        a = nb[(q["stage"], q["cond"])]
        q["broken"], q["n"] = a["n_broken"], a["n"]
    s3 = jload(rob / "stage3" / "metrics" / "stage3_analysis.json")
    for cond, method, eps in (("pgd2", "pgd", 2), ("randmatch", "rand", 128)):
        lp = (
            [
                s["conds"][cond]["lpips"] if "conds" in s else s[cond]["lpips"]
                for s in s3["per_sample"].values()
            ]
            if s3["per_sample"]
            else []
        )
        n = s3["aggregate"][cond]["n"]
        if lp:
            broken = int(sum(x > BROKEN_LPIPS for x in lp))
        else:
            broken = n if s3["aggregate"][cond]["lpips"] > BROKEN_LPIPS else 0
        pts.append(
            dict(method=method, eps=eps, stage="s3", cond=cond,
                 disp=s3["input_side"][cond]["rel_disp_latent"], broken=broken, n=n)
        )  # fmt: skip
    s5 = jload(rob / "stage5" / "metrics" / "stage5_analysis.json")
    for r in s5["ladder"]:
        method, eps = (
            ("pgd", int(r["cond"][3:])) if r["cond"].startswith("pgd") else ("rand", int(r["cond"][4:]))
        )
        pts.append(
            dict(
                method=method,
                eps=eps,
                stage="s5",
                cond=r["cond"],
                disp=r["disp"],
                broken=r["n_broken"],
                n=r["n"],
            )
        )
    return pts


def budget(root: Path, out: Path) -> None:
    """Draw the budget sweep with the generated points on top."""
    rob = root / "robustness"
    sweep = jload(rob / "eps_sweep" / "eps_sweep.json")
    eps = sorted(int(k) for k in sweep)
    fig, ax = plt.subplots()
    for meth, col, ls, lab in (("pgd", C_PGD, "-", "PGD"), ("rand", C_RAND, (0, (4, 2)), "Random noise")):
        ax.plot(eps, [sweep[str(e)][meth] for e in eps], color=col, ls=ls, lw=1.1, label=lab, zorder=2)
    ax.axhline(DIFF_SCENE, color="0.45", lw=0.7, ls=":", zorder=1)
    ax.text(1.0, DIFF_SCENE + 0.06, "unrelated surgical scene", fontsize=6.5, color="0.35", va="bottom")
    pts = generated_points(rob)
    for q in pts:
        col = C_PGD if q["method"] == "pgd" else C_RAND
        frac = q["broken"] / q["n"]
        ax.scatter(
            [q["eps"]], [q["disp"]], s=22, zorder=3, linewidths=0.9, edgecolors=col,
            facecolors=col if frac >= 0.5 else "white",
        )  # fmt: skip
    # one label per generated budget, broken / total pooled over stages
    agg = {}
    for q in pts:
        k = (q["method"], q["eps"])
        b, n, d = agg.get(k, (0, 0, []))
        agg[k] = (b + q["broken"], n + q["n"], d + [q["disp"]])
    for (meth, e), (b, n, d) in agg.items():
        dy = 7 if meth == "pgd" else -10
        ax.annotate(
            f"{b}/{n}", (e, max(d) if meth == "pgd" else min(d)), textcoords="offset points",
            xytext=(0, dy), ha="center", fontsize=6.5, color=C_PGD if meth == "pgd" else C_RAND,
        )  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(eps)
    ax.set_xticklabels([str(e) for e in eps])
    ax.set_xlabel(r"Perturbation budget $\epsilon$ (of 255)")
    ax.set_ylabel(r"Latent displacement $d$")
    ax.set_ylim(0, 3.6)
    ax.yaxis.grid(True, alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    h = [
        Line2D([], [], color=C_PGD, lw=1.1, label="PGD"),
        Line2D([], [], color=C_RAND, lw=1.1, ls=(0, (4, 2)), label="Random noise"),
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.3", mec="0.3", label="generated: broken"),
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="0.3", label="generated: intact"),
    ]
    ax.legend(
        handles=h, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.6, handletextpad=0.4,
        borderaxespad=0.1,
    )  # fmt: skip
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.98)
    save(fig, out, "budget_sweep")
    for q in sorted(pts, key=lambda q: (q["method"], q["eps"])):
        print(
            f"  {q['method']:4s} eps={q['eps']:3d} {q['stage']} d={q['disp']:.3f} "
            f"broken {q['broken']}/{q['n']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root(ap)
    add_out(ap, "figures")
    args = ap.parse_args()
    mpl.rcParams.update(STYLE)
    budget(args.root, out_dir(args.out, "figures"))


if __name__ == "__main__":
    main()
