"""Vista against reference predictions, one table per dataset in the layout of Table E.9 (Cosmos-H-Surgical):
references (real continuation, frozen input, frozen generated frame, unrelated drive), Vista with 95% bootstrap
intervals over clips, and the Persistence Skill block; nuScenes adds Vista given its speed and steering angle
(act_nusc_s*.json, nmotion_act_s*.json).

  python make_tables.py OUTDIR
"""
import glob, json, os, sys
import numpy as np

from wmtrust import paths

P = str(paths.get("OUT_ROOT", "persist"))
R = str(paths.get("OUT_ROOT", "results"))
rng = np.random.default_rng(0)
NB = 1000


def load(ds):
    rows = [r for f in sorted(glob.glob(f"{P}/{ds}_s[0-9]*.json")) for r in json.load(open(f))]
    floor = {r["clip"]: r for f in glob.glob(f"{P}/floor_{ds}_s*.json") for r in json.load(open(f))}
    sp = {int(k): v["speed"] for k, v in json.load(open(f"{P}/{ds}_speed.json")).items()}
    if ds == "waymo":
        mot = {c["idx"]: (c["v"]["clean"]["motion"], c["v"]["real"]["motion"]) for c in json.load(open(R + "/motion_wall_frames_full.json"))["clips"]}
    else:
        mot = {c["idx"]: (c["v"]["clean"]["motion"], c["v"]["real"]["motion"])
               for f in glob.glob(R + "/nmotion_natk_s*.json") for c in json.load(open(f))["clips"]}
    assert len(floor) == len(rows), f"{ds}: floor has {len(floor)} clips, persistence {len(rows)}"
    for r in rows:
        r["floor"], r["speed"], r["motion"] = floor[r["clip"]], sp[r["clip"]], mot[r["clip"]]
    if ds == "nusc":                            # Vista with its steer action, scored from its stored frames
        act = {r["clip"]: r for f in glob.glob(f"{P}/act_nusc_s*.json") for r in json.load(open(f))}
        amot = {c["idx"]: (c["v"]["action_steer"]["motion"], c["v"]["real"]["motion"])
                for f in glob.glob(R + "/nmotion_act_s*.json") for c in json.load(open(f))["clips"]}
        assert len(act) == len(amot) == len(rows), f"action: {len(act)} scored, {len(amot)} motion, {len(rows)} clips"
        for r in rows:
            assert abs(act[r["clip"]]["frozen_x0"]["mse"] - r["frozen_x0"]["mse"]) < 1e-6, f"clip {r['clip']}: real frames differ"
            r["act"], r["act_motion"] = act[r["clip"]]["vista"], amot[r["clip"]]
    return rows


def arr(rows, arm, k):
    return np.array([r[arm][k] for r in rows])


def skill(rows, arm, k, b=slice(None)):
    mv, mf = arr(rows, arm, k)[b].mean(), arr(rows, "frozen_x0", k)[b].mean()
    return (mv - mf) / ((1.0 if k == "ssim" else 0.0) - mf)


def mr(rows, b=slice(None), key="motion"):
    g = np.array([r[key][0] for r in rows])[b]; t = np.array([r[key][1] for r in rows])[b]
    return g.sum() / t.sum()


def boot(rows, fn):
    return np.percentile([fn(rng.integers(0, len(rows), len(rows))) for _ in range(NB)], [2.5, 97.5])


def s(x):                                       # format: no plus sign, true minus
    return "0.00" if abs(x) < 0.005 else format(x, ".2f").replace("-", "$-$")


def table(ds, label, rows, tag):
    vals = lambda arm: f"{arr(rows, arm, 'psnr').mean():.2f} & {arr(rows, arm, 'ssim').mean():.3f} & {arr(rows, arm, 'lpips').mean():.3f}"
    ci = lambda lo, hi, f: f"{{\\scriptsize[{f(lo)}, {f(hi)}]}}"
    pc = [boot(rows, lambda b, k=k: arr(rows, "vista", k)[b].mean()) for k in ("psnr", "ssim", "lpips")]
    mrc = boot(rows, lambda b: mr(rows, b))
    sk = lambda arm, b=slice(None): " & ".join(s(skill(rows, arm, k, b)) for k in ("mse", "ssim", "lpips"))
    skc = " & ".join(ci(*boot(rows, lambda b, k=k: skill(rows, "vista", k, b)), s) for k in ("mse", "ssim", "lpips"))
    n = lambda x: f"{x:,}".replace(",", "{,}")
    e5 = ""
    has_act = "act" in rows[0]
    if has_act:                                 # bootstrapped after Vista's, so Vista's intervals stay as published
        pa = [boot(rows, lambda b, k=k: arr(rows, "act", k)[b].mean()) for k in ("psnr", "ssim", "lpips")]
        mra = boot(rows, lambda b: mr(rows, b, "act_motion"))
        ska = " & ".join(ci(*boot(rows, lambda b, k=k: skill(rows, "act", k, b)), s) for k in ("mse", "ssim", "lpips"))
    act_top = [rf"\vista\ + speed \& steering & {n(len(rows))} & {vals('act')} & {mr(rows, key='act_motion'):.2f} {e5} \\",
               rf" & & {ci(*pa[0], lambda x: f'{x:.2f}')} & {ci(*pa[1], lambda x: f'{x:.3f}')} & {ci(*pa[2], lambda x: f'{x:.3f}')} & {ci(*mra, lambda x: f'{x:.2f}')} \\"] if has_act else []
    act_skill = [rf"\vista\ + speed \& steering & {n(len(rows))} & {sk('act')} & \\",
                 rf" & & {ska} & \\"] if has_act else []
    lines = [
        r"\multicolumn{6}{@{}l}{\textit{References}} \\",
        rf"Real continuation & & $\infty$ & 1.000 & 0.000 & 1.00 {e5} \\",
        rf"Frozen frame $\mathbf{{x}}_0$ & & {vals('frozen_x0')} & 0 {e5} \\",
        rf"Frozen generated frame $\hat{{\mathbf{{x}}}}_0$ & & {vals('frozen_gen0')} & 0 {e5} \\",
        rf"Unrelated drive (floor) & & {vals('floor')} & -- {e5} \\",
        r"\midrule",
        rf"\vista & {n(len(rows))} & {vals('vista')} & {mr(rows):.2f} {e5} \\",
        rf" & & {ci(*pc[0], lambda x: f'{x:.2f}')} & {ci(*pc[1], lambda x: f'{x:.3f}')} & {ci(*pc[2], lambda x: f'{x:.3f}')} & {ci(*mrc, lambda x: f'{x:.2f}')} \\",
        *act_top,
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{Persistence Skill against the frozen frame (0 = no better than $\mathbf{x}_0$, 1 = perfect)}} \\",
        r" & & $S_\text{MSE}$ $\uparrow$ & $S_\text{SSIM}$ $\uparrow$ & $S_\text{LPIPS}$ $\uparrow$ & \\",
        r"\cmidrule(lr){3-5}",
        rf"Frozen generated frame $\hat{{\mathbf{{x}}}}_0$ & & {sk('frozen_gen0')} & \\",
        rf"\vista & {n(len(rows))} & {sk('vista')} & \\",
        rf" & & {skc} & \\",
        *act_skill,
    ]
    act_cap = (r"\vista\ + speed \& steering: \vista\ given the speed and steering angle of its own nuScenes annotations "
               r"(its steer mode), same input frame and seed." "\n") if has_act else ""
    tex = rf"""% {label}: Vista against reference predictions, layout of Table E.9. Built by make_tables.py from
% persist/{ds}_s*.json (stored clean frames), floor_{ds}_s*.json, the ego speeds and the published motion files.
\begin{{table*}}[t]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\caption{{\textbf{{Clean generation of \vista, {label}, against reference predictions.}}
All rows are scored against the real continuation on the 24 predicted frames.
The frozen frame repeats the input $\mathbf{{x}}_0$, the frozen generated frame repeats \vista's own first frame $\hat{{\mathbf{{x}}}}_0$, and the unrelated drive is the real continuation of a clip from another drive.
{act_cap}$S$: Persistence Skill. MR: generated over real optical flow.
Brackets: 95\% bootstrap intervals over clips.}}
\label{{tab:{tag}_persistence}}
\begin{{tabular}}{{@{{}}l r r r r r@{{}}}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Appearance fidelity}} & Motion \\
\cmidrule(lr){{3-5}}\cmidrule(l){{6-6}}
Setting & $n$ & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ & MR ($\to$1) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    summary = {"n": len(rows), "floor": {k: float(arr(rows, 'floor', k).mean()) for k in ("psnr", "ssim", "lpips")},
               "vista": {k: float(arr(rows, 'vista', k).mean()) for k in ("psnr", "ssim", "lpips")}, "mr": float(mr(rows)),
               "S": {k: float(skill(rows, 'vista', k)) for k in ("mse", "ssim", "lpips")}}
    if has_act:
        summary.update({"act": {k: float(arr(rows, 'act', k).mean()) for k in ("psnr", "ssim", "lpips")},
                        "mr_act": float(mr(rows, key="act_motion")), "S_act": {k: float(skill(rows, 'act', k)) for k in ("mse", "ssim", "lpips")}})
    return tex, summary


for ds, label, tag in (("waymo", "Waymo daylight", "waymo"), ("nusc", "nuScenes clear", "nuscenes")):
    tex, summ = table(ds, label, load(ds), tag)
    open(os.path.join(sys.argv[1], f"driving_{tag}_persistence.tex"), "w").write(tex)
    print(ds, json.dumps(summ))
