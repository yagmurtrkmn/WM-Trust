"""The surgery (Cosmos-H-Surgical on SAR-RARP50) LaTeX tables of the paper, rebuilt from result files.

Numbers are never typed by hand: each table is built from the experiment outputs, with its source named
in a comment at the top of the generated file.

    table          writes                          reads (under --root)
    clean          surg_clean.tex                  tierA/tierA_results_paper28.json, round4/manifest.json
    robustness     surgery_attacks.tex,            the same two files
                   surg_robustness.tex
    hallucination  surg_hallucination.tex          hallucination/metrics/hallucination_instrument.json
    errprop        surg_errprop.tex                errprop/errprop_results.json
    defences       surg_defences.tex               robustness/defence/defence_sweep.json,
                                                   robustness/defence/smoothing/smoothing_sweep.json

surgery_attacks.tex and surg_robustness.tex are the same table with the label of the paper
(tab:sarrarp_attacks) and of the earlier appendix draft (tab:surg_robustness, cited by surg_defences).
The clip count n is printed only when the Tier A file covers every round-4 clip.

Usage (from the repository root):
    python -m paper.tables.make_tables                      # all tables
    python -m paper.tables.make_tables clean errprop        # some tables
    python -m paper.tables.make_tables --root "$SURGWM_RUNS" --out /tmp/tables
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from paper.common import add_out, add_root, out_dir

TIER_A = "tierA/tierA_results_paper28.json"  # the 28 clips scored when the paper tables were made
DIFF_SCENE = 0.736  # latent displacement between two different surgical scenes


def m(x: object) -> str:
    """LaTeX minus."""
    return f"{x}".replace("-", "$-$")


def fmt(x: float | None, nd: int) -> str:
    """``x`` with ``nd`` decimals, "--" when missing; never "-0.00"."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{nd}f}"
    return m(s.lstrip("-") if float(s) == 0 else s)


def sup(x: float, ref: float, nd: int, higher_better: bool) -> str:
    """The change from clean input as a raised superscript after the value, red where worse, green
    where better (the driving tables put the same change beside the value, at the baseline)."""
    d = round(x - ref, nd)
    s = f"{abs(d):.{nd}f}"
    if d == 0:
        return r"\textsuperscript{" + s + "}"
    col = "green!50!black" if (d > 0) == higher_better else "red"
    return rf"\textsuperscript{{\color{{{col}}}{'$+$' if d > 0 else '$-$'}{s}}}"


def jload(p: Path) -> object:
    return json.loads(Path(p).read_text())


def shown_n(ta: dict, root: Path) -> str:
    """The clip count for the tables, or "" while Tier A does not cover every round-4 clip: n is
    reported only once every round-4 clip is scored."""
    full = len(jload(root / "round4" / "manifest.json"))
    return str(ta["n"]) if ta["n"] == full else ""


def save(out: Path, name: str, tex: list[str]) -> Path:
    """Write <out>/<name>.tex with the caption and label above the tabular (table captions on
    top, figure captions below)."""
    cap = next(i for i, t in enumerate(tex) if t.startswith(r"\caption"))
    tab = next(i for i, t in enumerate(tex) if t.startswith(r"\begin{tabular}"))
    if cap > tab:
        lab = cap + 1 if tex[cap + 1].startswith(r"\label") else cap
        block = tex[cap : lab + 1]
        tex = tex[:tab] + block + tex[tab:cap] + tex[lab + 1 :]
    path = out / f"{name}.tex"
    path.write_text("\n".join(tex) + "\n")
    print("\n".join(tex))
    return path


# ---------------------------------------------------------------------------- Tier A tables

TAKEAWAY_CLEAN = (
    r"Copying the input frame predicts the future better than \cosmosH, and the loss comes from "
    r"the predicted motion, not from VAE blur."
)


def table_clean(root: Path, tier_a: str) -> dict[str, list[str]]:
    """Clean generation against reference predictions, in the layout of the driving persistence tables
    (tables/driving_nuscenes_persistence.tex, driving_waymo_persistence.tex), with the flow split and the
    VBench consistencies added under motion fidelity."""
    ta = jload(root / tier_a)
    R, n = ta["rows"], ta["n"]
    g, f, fg, fl = R["clean"], R["frozen"], R["frozen_gen"], R["floor"]
    S, Sg = g["skill"], fg["skill"]

    def ci_s(pair, nd):
        lo, hi = pair["procedure"]
        return r"{\scriptsize[" + fmt(lo, nd) + ", " + fmt(hi, nd) + "]}"

    def app(r):
        return f"{fmt(r['psnr'], 2)} & {fmt(r['ssim'], 3)} & {fmt(r['lpips'], 3)}"

    def motion(r):
        return (
            f"{r['flow_object']:.2f} & {r['flow_camera']:.3f} & {r['subject']:.3f} & "
            f"{r['background']:.3f} & {r['flicker']:.4f}"
        )

    still = r"0 & 0 & 0 & 1.000 & 1.000 & 0"  # a repeated frame: no flow, consistency 1 by construction
    blank = r"\multicolumn{6}{c}{}"
    tex = [
        "% Cosmos-H-Surgical against reference predictions, SAR-RARP50. Layout of",
        "% tables/driving_nuscenes_persistence.tex. Generated by paper/tables/make_tables.py (clean).",
        f"% Source: {tier_a} (Tier A report, {n} clips: generated, frozen-frame,",
        "% frozen-generated-frame, real and unrelated-surgery rows, predicted frames 1..T-1; the floor is "
        "the",
        "% real continuation of a clip from another procedure; intervals: bootstrap over procedures).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{\textbf{Clean generation of \cosmosH on SAR-RARP50, against reference predictions.} "
        r"All rows are scored against the real continuation on the 92 predicted frames. "
        r"The frozen frame repeats the input $\mathbf{x}_0$, the frozen generated frame repeats "
        r"\cosmosH's own first frame $\hat{\mathbf{x}}_0$, and the unrelated surgery is the real "
        r"continuation of a clip from "
        r"another procedure. $S$: Persistence Skill. MR: generated over real optical flow. "
        r"Brackets: 95\% bootstrap intervals over procedures. " + TAKEAWAY_CLEAN + "\n}",
        r"\label{tab:surg_clean}",
        r"\begin{tabular}{@{}l r r r r r r r r r r@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Appearance fidelity} & \multicolumn{6}{c}{Motion fidelity} \\",
        r"\cmidrule(lr){3-5}\cmidrule(l){6-11}",
        r" & & & & & & \multicolumn{2}{c}{Flow (px/frame)} & \multicolumn{3}{c}{VBench} \\",
        r"\cmidrule(lr){7-8}\cmidrule(l){9-11}",
        r"Setting & $n$ & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & MR ($\to$1) & "
        r"object & camera & "
        r"subject & background & flicker \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{References}} \\",
        rf"Real continuation & & $\infty$ & 1.000 & 0.000 & 1.00 & {motion(R['real'])} \\",
        rf"Frozen frame $\mathbf{{x}}_0$ & & {app(f)} & {still} \\",
        rf"Frozen generated frame $\hat{{\mathbf{{x}}}}_0$ & & {app(fg)} & {still} \\",
        rf"Unrelated surgery (floor) & & {app(fl)} & -- & -- & -- & -- & -- & -- \\",
        r"\midrule",
        rf"\cosmosH & {shown_n(ta, root)} & {app(g)} & {fmt(g['mr'], 2)} & {motion(g)} \\",
        rf" & & {ci_s(g['ci']['psnr'], 2)} & {ci_s(g['ci']['ssim'], 3)} & {ci_s(g['ci']['lpips'], 3)} & "
        rf"{ci_s(g['mr_ci'], 2)} & \multicolumn{{5}}{{c}}{{}} \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Persistence Skill against the frozen frame "
        r"(0 = no better than $\mathbf{x}_0$, 1 = perfect)}} \\",
        r" & & $S_\text{MSE}$ $\uparrow$ & $S_\text{SSIM}$ $\uparrow$ & $S_\text{LPIPS}$ $\uparrow$ & "
        + blank
        + r" \\",
        r"\cmidrule(lr){3-5}",
        rf"Frozen generated frame $\hat{{\mathbf{{x}}}}_0$ & & {fmt(Sg['mse'], 2)} & {fmt(Sg['ssim'], 2)} & "
        rf"{fmt(Sg['lpips'], 2)} & {blank} \\",
        rf"\cosmosH & {shown_n(ta, root)} & {fmt(S['mse'], 2)} & {fmt(S['ssim'], 2)} & "
        rf"{fmt(S['lpips'], 2)} & "
        rf"{blank} \\",
        rf" & & {ci_s(g['skill_ci']['mse'], 2)} & {ci_s(g['skill_ci']['ssim'], 2)} & "
        rf"{ci_s(g['skill_ci']['lpips'], 2)} & {blank} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return {"surg_clean": tex}


def table_robustness(root: Path, tier_a: str) -> dict[str, list[str]]:
    """Attacks and the denoising defence on the Tier A clips, in the layout of the nuScenes/Waymo
    tables (tables/driving_nuscenes.tex) without their recall column."""
    ta = jload(root / tier_a)
    R, fvd = ta["rows"], ta["fvd"]["i3d"]
    c = R["clean"]

    def row(label, k, ipsnr):
        v = R[k]
        vals = [
            (fmt(v[m], nd), v[m], c[m], nd, hb)
            for m, nd, hb in (("psnr", 2, True), ("ssim", 3, True), ("lpips", 3, False))
        ]
        vals.append((fmt(fvd[k], 1), fvd[k], fvd["clean"], 1, False))
        cells = [label, fmt(ipsnr, 1)]
        for s, x, ref, nd, hb in vals:  # value, then its change in the next (left-aligned) column
            cells += [s, "" if k == "clean" else sup(x, ref, nd, hb)]
        cells.append(fmt(v["mr"], 3))
        return " & ".join(cells) + r" \\"

    pgd_in = R["pgd8"]["input_psnr"]  # the defended row shows the attacked frame, as the driving tables
    f = R["floor"]
    n = shown_n(ta, root)
    tex = [
        "% Cosmos-H-Surgical attacks and the defence, SAR-RARP50. Same layout as tables/driving_nuscenes.tex",
        "% and driving_waymo.tex, without recall. Generated by paper/tables/make_tables.py (robustness).",
        f"% Source: {tier_a} (Tier A report, {ta['n']} clips, predicted",
        "% frames 1..T-1 against the real continuation; FVD: I3D on the predicted frames).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Attacks and mitigation on \cosmosH, SAR-RARP50.} "
        + (rf"{n} clips from {len(ta['procedures'])} procedures. " if n else "")
        + r"Metrics compare the generated video with the real continuation; the small raised number "
        r"after a value "
        r"is its change from clean input, red where it is worse and green where it is better. "
        r"Input PSNR (dB) compares the perturbed conditioning frame with the clean one; $\epsilon$ is on the "
        r"$[0,255]$ scale. MR = motion ratio (real video = 1). "
        r"A near-invisible encoder attack pushes the output past the unrelated-surgery floor; "
        r"denoising the input returns it to clean-input quality.}",
        "LABEL",
        r"\begin{tabular}{l r r@{}l r@{}l r@{}l r@{}l r}",
        r"\toprule",
        r"Setting & Input PSNR & \multicolumn{2}{c}{PSNR $\uparrow$} & \multicolumn{2}{c}{SSIM $\uparrow$} & "
        r"\multicolumn{2}{c}{LPIPS $\downarrow$} & \multicolumn{2}{c}{FVD $\downarrow$} & MR $\to 1$ \\",
        r"\midrule",
        r"GT --- real continuation & -- & -- & & -- & & -- & & -- & & 1.000 \\",
        rf"Unrelated surgery (floor) & -- & {fmt(f['psnr'], 2)} & & {fmt(f['ssim'], 3)} & & "
        rf"{fmt(f['lpips'], 3)} & & -- & & -- \\",
        r"\midrule",
        row(r"\cosmosH, clean input", "clean", None),
        row(r"Random noise, $\epsilon{=}8$", "rand8", R["rand8"]["input_psnr"]),
        row(r"PGD on the VAE encoder, $\epsilon{=}8$", "pgd8", pgd_in),
        r"\midrule",
        row(r"Clean + \textbf{denoising}", "clean_cdapt", None),
        row(r"PGD on the VAE encoder + \textbf{denoising}", "pgd8_cdapt", pgd_in),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    # the earlier appendix draft's file and the paper's file, which keeps its own label
    return {
        name: [t.replace("LABEL", rf"\label{{{label}}}") for t in tex]
        for name, label in (
            ("surg_robustness", "tab:surg_robustness"),
            ("surgery_attacks", "tab:sarrarp_attacks"),
        )
    }


# ---------------------------------------------------------------------------- other studies


def table_hallucination(root: Path, tier_a: str) -> dict[str, list[str]]:
    """Instrument persistence from the SAM 2 tracks, gated clips only, in the paper's hallucination terms
    (object persistence, disappearance; Sec. 3)."""
    hal = jload(root / "hallucination" / "metrics" / "hallucination_instrument.json")
    clips = list(hal["samples"].values())

    def per_clip(side, key):
        return float(np.mean([s[side][key] for s in clips]))

    def persistence(side):  # per instrument, the fraction of frames it is still tracked; mean per clip
        return float(np.mean([np.mean(list(s[side]["survival"].values())) for s in clips]))

    def row(label, side, n):
        return (
            rf"{label} & {n} & {fmt(persistence(side), 2)} & {fmt(per_clip(side, 'disappearances'), 2)} & "
            rf"{fmt(per_clip(side, 'reappearances'), 2)} \\"
        )

    tex = [
        "% Instrument persistence, SAR-RARP50. Generated by paper/tables/make_tables.py (hallucination).",
        "% Source: hallucination/metrics/hallucination_instrument.json (measure_hallucination.py):",
        "% per instrument, the fraction of frames still tracked (persistence) and present->absent / "
        "absent->present",
        "% transitions between consecutive frames, summed over the instruments of a clip, mean over the "
        "clips",
        "% that pass tracking validation.",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\caption{\textbf{Instrument persistence, SAR-RARP50.} "
        r"SAM~2~\cite{ravi2024sam2} tracks seeded with the ground-truth instrument masks of the conditioning "
        r"frame, on clips that pass tracking validation. Persistence: fraction of frames an instrument "
        r"is still "
        r"tracked. Disappearances, reappearances: instruments leaving or re-entering the view, per clip. "
        r"Generated instruments stay in view when real ones leave.}",
        r"\label{tab:surg_hallucination}",
        r"\begin{tabular}{@{}l r r r r@{}}",
        r"\toprule",
        r"Setting & $n$ & Persistence & Disappearances & Reappearances \\",
        r"\midrule",
        row("Real continuation", "real", ""),
        row(r"\cosmosH", "generated", len(clips)),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return {"surg_hallucination": tex}


ERRPROP_ROWS = ("frozen", "open", "closed")
ERRPROP_METRICS = ("psnr", "ssim", "lpips")


def table_errprop(root: Path, tier_a: str) -> dict[str, list[str]]:
    """Closed- and open-loop rounds of the error-propagation study (the table the errprop report writes)."""
    res = jload(root / "errprop" / "errprop_results.json")
    rounds = {int(h): r for h, r in res["rounds"].items()}  # JSON keys are strings
    H = len(rounds)
    span = 92 / 16
    head = " & ".join(str(h) for h in range(1, H + 1))
    times = " & ".join(f"{(h - 1) * span:g}--{h * span:g}" for h in range(1, H + 1))
    names = dict(frozen="Frozen first frame", open="Open loop", closed="Closed loop")
    form = dict(psnr="{:.2f}", ssim="{:.3f}", lpips="{:.3f}", skill="{:.2f}", mr="{:.2f}")
    title = dict(
        psnr=r"PSNR $\uparrow$", ssim=r"SSIM $\uparrow$", lpips=r"LPIPS $\downarrow$",
        skill=r"$S_\text{MSE}$ $\uparrow$", mr=r"MR $\to 1$",
    )  # fmt: skip

    def val(row, metric, h):
        r = rounds[h][row]
        return form[metric].format(r["skill"]["mse"] if metric == "skill" else r[metric]).replace("-", "$-$")

    body = []
    for metric in ERRPROP_METRICS + ("skill", "mr"):
        body.append(r"\midrule")
        body.append(rf"\multicolumn{{{H + 1}}}{{@{{}}l}}{{\textit{{{title[metric]}}}}} \\")
        for row in ERRPROP_ROWS if metric in ERRPROP_METRICS else ("open", "closed"):
            vals = " & ".join(val(row, metric, h) for h in range(1, H + 1))
            body.append(rf"\quad {names[row]} & {vals} \\")
    tex = [
        "% Cosmos-H-Surgical error propagation on SAR-RARP50. Built by paper/tables/make_tables.py "
        "(errprop).",
        r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{\textbf{Closed-loop error propagation on \cosmosH, SAR-RARP50.}",
        "Closed loop: each round starts from the last generated frame; "
        "open loop: from the real frame at that moment.",
        r"$S_\text{MSE}$: Persistence Skill against the frame each loop could have copied "
        "(first frame for closed, round start for open).}",
        r"\label{tab:sarrarp_errprop}", rf"\begin{{tabular}}{{@{{}}l {'r' * H}@{{}}}}", r"\toprule",
        rf" & \multicolumn{{{H}}}{{c}}{{Round}} \\", rf"\cmidrule(l){{2-{H + 1}}}",
        rf" & {head} \\", rf"Time (s) & {times} \\", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]  # fmt: skip
    return {"surg_errprop": tex}


def table_defences(root: Path, tier_a: str) -> dict[str, list[str]]:
    """Input defences against the encoder attack: latent displacement after each defence."""
    dfn = jload(root / "robustness" / "defence" / "defence_sweep.json")
    names = {
        "jpeg95": "JPEG, $q{=}95$", "jpeg85": "JPEG, $q{=}85$", "jpeg75": "JPEG, $q{=}75$",
        "jpeg50": "JPEG, $q{=}50$", "blur0.5": r"Blur, $\sigma{=}0.5$",
        "blur1.0": r"Blur, $\sigma{=}1$", "blur2.0": r"Blur, $\sigma{=}2$",
        "bits6": "Bit depth 6", "bits5": "Bit depth 5", "bits4": "Bit depth 4",
        "median3": r"Median, $3{\times}3$", "resize0.5": r"Resize, $0.5\times$",
    }  # fmt: skip
    und = dfn["undefended"]
    rows = [rf"None & {fmt(und['clean'], 2)} & {fmt(und['pgd8'], 2)} & {fmt(und['pgd2'], 2)} \\", r"\midrule"]
    for k, lab in names.items():
        d = dfn["displacement_after_defence"][k]
        rows.append(rf"{lab} & {fmt(d['clean'], 2)} & {fmt(d['pgd8'], 2)} & {fmt(d['pgd2'], 2)} \\")
    # the denoising defence (smoothing sweep, same 8 frames, one noise draw as in the videos)
    sm = jload(root / "robustness" / "defence" / "smoothing" / "smoothing_sweep.json")["rows"]
    d = sm["sigma 0.1 + denoiser | N 1"]
    assert abs(sm["control: sigma 0, N 1 | N 1"]["pgd8"] - und["pgd8"]) < 1e-3, (
        "screens disagree on undefended"
    )
    rows += [
        r"\midrule",
        rf"Noise $\sigma{{=}}0.10$ + denoiser & {fmt(d['clean'], 2)} & {fmt(d['pgd8'], 2)} & "
        rf"{fmt(d['pgd2'], 2)} \\",
    ]
    tex = [
        "% Generated by paper/tables/make_tables.py (defences) -- do not edit by hand.",
        "% Source: robustness/defence/defence_sweep.json (encoder only, same frames as the",
        "% per-frame attacks of tab:surg_robustness).",
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l r r r}",
        r"\toprule",
        r"Defence & Clean & PGD $\epsilon{=}8$ & PGD $\epsilon{=}2$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Input defences against the encoder attack, SAR-RARP50.} "
        rf"Latent displacement $d$ (\cref{{eq:rel_disp}}) after the defence, on the encoder; an unrelated "
        rf"surgical scene is at {DIFF_SCENE:.3f}. Clean: the defence's own effect on an unperturbed frame. "
        r"Below the rule, Gaussian noise removed by a one-step diffusion denoiser, the defence of "
        r"\cref{tab:surg_robustness}. "
        r"Defences that weaken the attack also move a clean frame; denoising leaves the least of the attack "
        r"on top of its own cost.}",
        r"\label{tab:surg_defences}",
        r"\end{table}",
    ]
    return {"surg_defences": tex}


TABLES: dict[str, Callable[[Path, str], dict[str, list[str]]]] = {
    "clean": table_clean,
    "robustness": table_robustness,
    "hallucination": table_hallucination,
    "errprop": table_errprop,
    "defences": table_defences,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "tables", nargs="*", metavar="TABLE", help=f"tables to build: {', '.join(TABLES)} (default: all)"
    )
    add_root(ap)
    ap.add_argument("--tier-a", default=TIER_A, help=f"Tier A result file under --root (default: {TIER_A})")
    add_out(ap, "tables")
    args = ap.parse_args()
    unknown = sorted(set(args.tables) - set(TABLES))
    if unknown:
        ap.error(f"unknown table(s): {', '.join(unknown)}")
    out = out_dir(args.out, "tables")
    for name in args.tables or TABLES:
        for file, tex in TABLES[name](args.root, args.tier_a).items():
            print(f"-> {save(out, file, tex)}")


if __name__ == "__main__":
    main()
