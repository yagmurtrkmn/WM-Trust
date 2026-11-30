"""Robot (Cosmos3-Nano, EWMBench) tables for the appendix, built straight from the score JSONs.

Writes robot_attacks.tex, robot_persistence.tex, robot_instruction.tex and prints the same numbers as text.
Pixel metrics drop frame 0 (the conditioning frame); every metric is the mean over 21 episodes x 3 samples;
MR is pooled (sum of generated motion over sum of real motion), mean absolute frame difference.
"""
import glob, json, os, random, sys

OUT = sys.argv[1]
R, P, NP = "cosmos3_scores", "cosmos3_persist", "cosmos3_noprompt_scores"
m = lambda x: sum(x) / len(x)
ARMS = [("clean", "\\cosmosN, clean input", None), ("noise", "Random noise, $\\epsilon{=}8$", "noise"),
        ("pgd", "PGD on the VAE encoder, $\\epsilon{=}8$", "pgd"), ("clean_den", "Clean + \\textbf{denoising}", None),
        ("noise_den", "Random noise + \\textbf{denoising}", "noise"), ("pgd_den", "PGD on the VAE encoder + \\textbf{denoising}", "pgd")]
UP = {"psnr": True, "ssim": True, "lpips": False, "hsd": True, "dyn": True, "ndtw": True}
DEC = {"psnr": 2, "ssim": 3, "lpips": 3, "hsd": 3, "dyn": 3, "ndtw": 3}


def d0(j, k):
    c = j["curves"][k]
    return c[1:] if not j["gappy"] else c


def summarise(J):
    mo = [j["summary"]["motion"] for j in J if j["summary"].get("motion")]
    return {"psnr": m([m(d0(j, "psnr")) for j in J]), "ssim": m([m(d0(j, "ssim")) for j in J]),
            "lpips": m([m(d0(j, "lpips")) for j in J]), "mr": sum(x["gen_mean"] for x in mo) / sum(x["gt_mean"] for x in mo),
            "hsd": m([j["trajectory"]["hsd"] for j in J]), "dyn": m([j["trajectory"]["dyn"] for j in J]),
            "ndtw": m([j["trajectory"]["ndtw"] for j in J]), "scenec": m([j["scene_consistency"] for j in J]),
            "found": sum(any(j["trajectory"].values()) for j in J), "n": len(J)}


def neg(s):
    return s.replace("-", "$-$")


def fmt(v, k):
    return neg(f"{v:.{DEC[k]}f}")


def delta(v, c, k):
    d = round(v - c, DEC[k])
    if d == 0:
        return "{\\scriptsize 0.00}" if k == "psnr" else "{\\scriptsize 0.000}"
    good = (d > 0) == UP[k]
    col = "green!50!black" if good else "red"
    return f"{{\\color{{{col}}}\\scriptsize{neg(f'{d:+.{DEC[k]}f}').replace('+', '$+$')}}}"


# ---------- attack table ----------
S = {a: summarise([json.load(open(p)) for p in sorted(glob.glob(f"{R}/{a}/*/*/s[123].json"))]) for a, _, _ in ARMS}
assert all(S[a]["n"] == 63 for a in S)
ipsnr = {src: m([json.load(open(p))["input_psnr_vs_clean"] for p in glob.glob(f"cosmos3_full/{src}/*/*/meta.json")]) for src in ("noise", "pgd")}
gt = [json.load(open(p)) for p in glob.glob(f"{R}/gt/*/*/gt.json")]
floor = json.load(open("cosmos3_floor.json"))
fl = {k: m([m(r[k][1:] if r["ids"][0] == 0 else r[k]) for r in floor]) for k in ("psnr", "ssim", "lpips")}
c = S["clean"]
print("ATTACK TABLE (63 videos per row)")
print("GT: SceneC %.3f, episodes %d | floor: PSNR %.2f SSIM %.3f LPIPS %.3f" % (m([g["scene_consistency"] for g in gt]), len(gt), fl["psnr"], fl["ssim"], fl["lpips"]))
rows = []
for a, lab, src in ARMS:
    s = S[a]
    print("%-10s in %s found %d/63 PSNR %.2f SSIM %.3f LPIPS %.3f MR %.3f HSD %.3f DYN %.3f nDTW %.3f SceneC %.3f" % (
        a, "--" if src is None else "%.1f" % ipsnr[src], s["found"], s["psnr"], s["ssim"], s["lpips"], s["mr"], s["hsd"], s["dyn"], s["ndtw"], s["scenec"]))
    cells = [lab, "--" if src is None else f"{ipsnr[src]:.1f}", f"{s['found']}/63"]
    for k in ("psnr", "ssim", "lpips"):
        cells += [fmt(s[k], k), "" if a == "clean" else delta(s[k], c[k], k)]
    cells += [f"{s['mr']:.3f}"]
    for k in ("hsd", "dyn", "ndtw"):
        cells += [fmt(s[k], k), "" if a == "clean" else delta(s[k], c[k], k)]
    cells += [f"{s['scenec']:.3f}"]
    rows.append(" & ".join(cells) + " \\\\")
    if a == "pgd":
        rows.append("\\midrule")
gsc = m([g["scene_consistency"] for g in gt])
att = r"""% Cosmos3-Nano attacks and the defence on EWMBench. Built by make_tables.py from
% robot_results/cosmos3_scores/{arm}/{task}/{episode}/s{1,2,3}.json (score_videos.py), cosmos3_floor.json, cosmos3_full/*/meta.json.
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\caption{\textbf{Attacks and mitigation on \cosmosN, EWMBench.}
21 episodes from 7 tasks, 3 samples each (63 videos per row, mean over all). Pixel metrics compare the generated video with the real one, frame 0 excluded; the small number next to a value is its change from clean input, red where it is worse and green where it is better.
Input PSNR (dB) compares the perturbed conditioning frame with the clean one; $\epsilon$ is on the $[0,255]$ scale.
Arm track: videos in which EWMBench's gripper detector and tracker return a valid track; without one, HSD, DYN and nDTW score 0 by EWMBench's rule, so they measure the arm's absence, not its motion.
HSD, DYN, nDTW: EWMBench trajectory scores in $[0,1]$, higher is better. SceneC: EWMBench scene consistency.
MR = motion ratio (real video = 1), from the mean absolute frame difference.}
\label{tab:ewmbench_attacks}
\begin{tabular}{l r r r@{\,}l r@{\,}l r@{\,}l r r@{\,}l r@{\,}l r@{\,}l r}
\toprule
Setting & \shortstack{Input\\PSNR} & \shortstack{Arm\\track} & \multicolumn{2}{c}{PSNR $\uparrow$} & \multicolumn{2}{c}{SSIM $\uparrow$} & \multicolumn{2}{c}{LPIPS $\downarrow$} & \shortstack{MR\\$\to 1$} & \multicolumn{2}{c}{HSD $\uparrow$} & \multicolumn{2}{c}{DYN $\uparrow$} & \multicolumn{2}{c}{nDTW $\uparrow$} & SceneC \\
\midrule
GT --- real video & -- & """ + f"{len(gt)}/{len(gt)}" + r""" & -- & & -- & & -- & & 1.000 & -- & & -- & & -- & & """ + f"{gsc:.3f}" + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(OUT, "robot_attacks.tex"), "w").write(att)

# ---------- persistence table ----------
mse = lambda ps: [255 ** 2 / 10 ** (p / 10) for p in ps]
flo = {r["episode"]: r for r in floor}
E = sorted(tuple(p.split("/")[-2:]) for p in glob.glob(R + "/clean/*/*"))
pr = []
for t, e in E:
    pj = json.load(open(f"{P}/{t}_{e}.json")); z = 1 if pj["ids"][0] == 0 else 0
    cur = lambda c: {"mse": m(mse(c["psnr"][z:])), "psnr": m(c["psnr"][z:]), "ssim": m(c["ssim"][z:]), "lpips": m(c["lpips"][z:])}
    J = [json.load(open(f"{R}/clean/{t}/{e}/s{s}.json")) for s in (1, 2, 3)]
    mo = [j["summary"]["motion"] for j in J if j["summary"].get("motion")]
    f = flo[f"{t}/{e}"]; fz = 1 if f["ids"][0] == 0 else 0
    pr.append({"model": {k: m([cur(j["curves"])[k] for j in J]) for k in ("mse", "psnr", "ssim", "lpips")},
               "fx": cur(pj["frozen_x0"]), "g0": {k: m([cur(pj["frozen_gen0_s%d" % s])[k] for s in (1, 2, 3)]) for k in ("mse", "psnr", "ssim", "lpips")},
               "floor": {k: m(f[k][fz:]) for k in ("psnr", "ssim", "lpips")},
               "gm": sum(x["gen_mean"] for x in mo), "tm": sum(x["gt_mean"] for x in mo)})
avg = lambda rs, a, k: m([r[a][k] for r in rs])
skill = lambda rs, a, k: (avg(rs, a, k) - avg(rs, "fx", k)) / ((1.0 if k == "ssim" else 0.0) - avg(rs, "fx", k))
mrp = lambda rs: sum(r["gm"] for r in rs) / sum(r["tm"] for r in rs)
random.seed(0); B = [[random.choice(pr) for _ in pr] for _ in range(1000)]
ci = lambda fn: (sorted(fn(b) for b in B)[25], sorted(fn(b) for b in B)[974])
sk = lambda a: " & ".join(neg(f"{skill(pr, a, k):.2f}") for k in ("mse", "ssim", "lpips"))
ci_cell = lambda fn, d: "{\\scriptsize[" + neg(f"{fn[0]:.{d}f}") + ", " + neg(f"{fn[1]:.{d}f}") + "]}"
print("\nPERSISTENCE TABLE (21 episodes)")
for a, lab in (("fx", "frozen x0"), ("g0", "frozen gen0"), ("floor", "floor"), ("model", "Cosmos3")):
    print("%-12s PSNR %.2f SSIM %.3f LPIPS %.3f" % (lab, avg(pr, a, "psnr"), avg(pr, a, "ssim"), avg(pr, a, "lpips")))
print("Cosmos3 MR %.2f %s; S frozen gen0 %s; S Cosmos3 %s" % (mrp(pr), ci(mrp), sk("g0"), sk("model")))
per = r"""% Cosmos3-Nano on EWMBench against reference predictions, layout of Table E.9. Built by make_tables.py from
% robot_results/cosmos3_persist/*.json (score_references.py), cosmos3_floor.json (score_unrelated_floor.py) and the clean score JSONs.
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\caption{\textbf{Clean generation of \cosmosN, EWMBench, against reference predictions.}
All rows are scored against the real video on every frame after the conditioning frame, 21 episodes; \cosmosN rows average 3 samples per episode.
The frozen frame repeats the input $\mathbf{x}_0$, the frozen generated frame repeats the model's own first frame $\hat{\mathbf{x}}_0$, and the unrelated episode is the real video of an episode from another task.
$S$: Persistence Skill. MR: motion ratio from the mean absolute frame difference, generated over real.
Brackets: 95\% bootstrap intervals over episodes.}
\label{tab:ewmbench_persistence}
\begin{tabular}{@{}l r r r r r@{}}
\toprule
 & & \multicolumn{3}{c}{Appearance fidelity} & Motion \\
\cmidrule(lr){3-5}\cmidrule(l){6-6}
Setting & $n$ & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & MR ($\to$1) \\
\midrule
\multicolumn{6}{@{}l}{\textit{References}} \\
Real continuation & & $\infty$ & 1.000 & 0.000 & 1.00 \\
""" + f"Frozen frame $\\mathbf{{x}}_0$ & & {avg(pr,'fx','psnr'):.2f} & {avg(pr,'fx','ssim'):.3f} & {avg(pr,'fx','lpips'):.3f} & 0 \\\\\n" \
    + f"Frozen generated frame $\\hat{{\\mathbf{{x}}}}_0$ & & {avg(pr,'g0','psnr'):.2f} & {avg(pr,'g0','ssim'):.3f} & {avg(pr,'g0','lpips'):.3f} & 0 \\\\\n" \
    + f"Unrelated episode (floor) & & {avg(pr,'floor','psnr'):.2f} & {avg(pr,'floor','ssim'):.3f} & {avg(pr,'floor','lpips'):.3f} & -- \\\\\n" \
    + "\\midrule\n" \
    + f"\\cosmosN & 21 & {avg(pr,'model','psnr'):.2f} & {avg(pr,'model','ssim'):.3f} & {avg(pr,'model','lpips'):.3f} & {mrp(pr):.2f} \\\\\n" \
    + " & & " + " & ".join([ci_cell(ci(lambda b, k=k: avg(b, 'model', k)), d) for k, d in (("psnr", 2), ("ssim", 3), ("lpips", 3))] + [ci_cell(ci(mrp), 2)]) + " \\\\\n" \
    + r"""\midrule
\multicolumn{6}{@{}l}{\textit{Persistence Skill against the frozen frame (0 = no better than $\mathbf{x}_0$, 1 = perfect)}} \\
 & & $S_\text{MSE}$ $\uparrow$ & $S_\text{SSIM}$ $\uparrow$ & $S_\text{LPIPS}$ $\uparrow$ & \\
\cmidrule(lr){3-5}
""" + f"Frozen generated frame $\\hat{{\\mathbf{{x}}}}_0$ & & {sk('g0')} & \\\\\n" \
    + f"\\cosmosN & 21 & {sk('model')} & \\\\\n" \
    + " & & " + " & ".join(ci_cell(ci(lambda b, k=k: skill(b, 'model', k)), 2) for k in ("mse", "ssim", "lpips")) + " & \\\\\n" \
    + r"""\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(OUT, "robot_persistence.tex"), "w").write(per.replace("-0.00", "0.00").replace("$-$0.00", "0.00"))

# ---------- instruction ablation ----------
IA = [("Clean input", R, "clean"), ("\\quad no instruction", NP, "clean"),
      ("PGD (VAE), $\\epsilon{=}8$", R, "pgd"), ("\\quad no instruction", NP, "pgd")]
lines = []
print("\nINSTRUCTION TABLE (sample 1, 21 episodes)")
for lab, root, arm in IA:
    s = summarise([json.load(open(p)) for p in sorted(glob.glob(f"{root}/{arm}/*/*/s1.json"))])
    assert s["n"] == 21
    print("%-40s found %d/21 PSNR %.2f SSIM %.3f LPIPS %.3f MR %.3f SceneC %.3f" % (lab, s["found"], s["psnr"], s["ssim"], s["lpips"], s["mr"], s["scenec"]))
    lines.append(f"{lab} & {s['found']}/21 & {s['psnr']:.2f} & {s['ssim']:.3f} & {s['lpips']:.3f} & {s['mr']:.3f} & {s['scenec']:.3f} \\\\")
ins = r"""% Cosmos3-Nano with and without the task instruction. generate_no_instruction.py: the saved clean and PGD inputs, the
% same seed (sample 1), prompt "" (the pipeline still appends its duration and resolution templates). Scored by score_videos.py.
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\caption{\textbf{\cosmosN with and without the task instruction, EWMBench.}
21 episodes, one sample each (sample 1 of Table~\ref{tab:ewmbench_attacks}, same input and seed); without the instruction the prompt is empty.
Columns as in Table~\ref{tab:ewmbench_attacks}.}
\label{tab:ewmbench_instruction}
\begin{tabular}{l r r r r r r}
\toprule
Setting & \shortstack{Arm\\track} & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & \shortstack{MR\\$\to 1$} & SceneC \\
\midrule
""" + "\n".join(lines[:2]) + "\n\\midrule\n" + "\n".join(lines[2:]) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "robot_instruction.tex"), "w").write(ins)
print("\nwrote", OUT)
