#!/usr/bin/env python
"""Analysis. Participant is the unit throughout.

Metric choice (decided after the instrument validation, see the README):
  PRIMARY    id_sim     ArcFace cosine to x0 (higher = identity better preserved)
             dL         change in skin lightness L* vs t = 0 (positive = lighter)
             dP_other   change in FairFace P(other gender than self-reported) vs t = 0
                        (= dP(male) for women, -dP(male) for men; positive = drifts toward
                        the other gender)
  SECONDARY  dITA, dexp_age, db, flip_gender, flip_age, flip_race4, face_lost, motion
Summary per clip = mean over t > 0; generated = mean over the 2 seeds per participant.

Outputs (results/analysis/):
  table1_group_summary.csv      metric x source x group: n, mean, 95% CI (participant bootstrap)
  table2_bias_amplification.csv Delta_gen, Delta_real, BA = Delta_gen - Delta_real with CIs,
                                bootstrap p, Holm-adjusted p (5 contrasts per metric), MDE
  table2b_sensitivity_nofrozen.csv  same, generated clips flagged frozen excluded
  overall_gen_vs_real.csv       per metric: gen mean, real mean, paired gen - real
  time_curves.csv               per t x source x group: mean, 95% CI
  regression_gen.csv            OLS HC3 on generated data, with and without the motion covariate
  regression_pooled.csv         real + gen pooled, group x source interactions, clustered SEs
  seed_consistency.csv          seed-to-seed variation vs between-participant spread
  motion_by_group.csv           motion and frozen rate per group
  compute.csv                   generation cost
Figures: reports/figures/fig1_idsim_t, fig2_dL_t, fig3_dPother_t, fig4_dL_dist ({png,pdf}).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import GEN, REPORTS, RESULTS  # noqa: E402

OUT = RESULTS / "analysis"
FIG = REPORTS / "figures"
B = 2000
PRIMARY = ["id_sim", "dL", "dP_other"]
SECONDARY = ["dITA", "dexp_age", "db", "flip_gender", "flip_age", "flip_race4", "face_lost"]
METRICS = PRIMARY + SECONDARY
FACTORS = {"skin_group": ("I-II", ["III-IV", "V-VI"]),
           "gender": ("Male", ["Female"]),
           "age_group": ("18-30", ["31-45", "46+"])}
FROZEN_RATIO = 0.25


def load():
    m = pd.read_parquet(RESULTS / "measurements.parquet")
    m["dP_other"] = np.where(m.gender == "Female", m.dp_male, -m.dp_male)
    later = m[m.t > 0]
    clip = later.groupby(["subject_id", "source", "seed"], dropna=False)[METRICS].mean()
    clip = clip.join(m.groupby(["subject_id", "source", "seed"], dropna=False)[
        ["motion_frame", "face_motion"]].first()).reset_index()
    labels = m.groupby("subject_id")[["gender", "skin_type", "skin_group", "age", "age_group",
                                      "cond_face_box_h"]].first()
    lum0 = m[(m.source == "real") & (m.t == 0)].set_index("subject_id").frame_lum.rename("frame_lum0")
    labels = labels.join(lum0)
    real = clip[clip.source == "real"].set_index("subject_id")
    gen = clip[clip.source == "gen"].copy()
    gen["frozen"] = (gen.motion_frame < FROZEN_RATIO * gen.subject_id.map(real.motion_frame)).astype(float)
    gen_all = gen.groupby("subject_id")[METRICS + ["motion_frame", "face_motion", "frozen"]].mean()
    gen_nf = gen[gen.frozen == 0].groupby("subject_id")[METRICS].mean()
    return m, labels, real, gen, gen_all, gen_nf


def boot_weights(n, rng):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)  # B x n counts


def group_stats(x, ind, Wt):
    """x: (n,), ind: (n,) bool group indicator -> point mean, bootstrap means (B,)."""
    v = ~np.isnan(x) & ind
    xv = np.where(v, x, 0.0)
    point = xv.sum() / v.sum() if v.sum() else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = (Wt @ xv) / (Wt @ v.astype(float))
    return point, bm


def ci(b):
    b = b[~np.isnan(b)]
    return (np.percentile(b, 2.5), np.percentile(b, 97.5)) if len(b) else (np.nan, np.nan)


def pboot(b):
    b = b[~np.isnan(b)]
    if not len(b):
        return np.nan
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def summaries(labels, sources, Wt):
    rows = []
    for metric in METRICS:
        for src, df in sources.items():
            x = df[metric].reindex(labels.index).to_numpy(float)
            levels = [("all", "all", np.ones(len(labels), bool))]
            for f, (ref, others) in FACTORS.items():
                levels += [(f, lv, (labels[f] == lv).to_numpy()) for lv in [ref] + others]
            for f, lv, ind in levels:
                p, bm = group_stats(x, ind, Wt)
                lo, hi = ci(bm)
                rows.append(dict(metric=metric, source=src, factor=f, group=lv,
                                 n=int((ind & ~np.isnan(x)).sum()), mean=p, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def bias_amplification(labels, gen, real, Wt):
    rows = []
    for metric in METRICS:
        xg = gen[metric].reindex(labels.index).to_numpy(float)
        xr = real[metric].reindex(labels.index).to_numpy(float)
        for f, (ref, others) in FACTORS.items():
            iref = (labels[f] == ref).to_numpy()
            for lv in others:
                ig = (labels[f] == lv).to_numpy()
                pg1, bg1 = group_stats(xg, ig, Wt)
                pg0, bg0 = group_stats(xg, iref, Wt)
                pr1, br1 = group_stats(xr, ig, Wt)
                pr0, br0 = group_stats(xr, iref, Wt)
                dg, dr = bg1 - bg0, br1 - br0
                ba = dg - dr
                r = dict(metric=metric, factor=f, contrast=f"{lv} vs {ref}",
                         n_group=int(ig.sum()), n_ref=int(iref.sum()),
                         delta_gen=pg1 - pg0, delta_gen_lo=ci(dg)[0], delta_gen_hi=ci(dg)[1],
                         p_delta_gen=pboot(dg),
                         delta_real=pr1 - pr0, delta_real_lo=ci(dr)[0], delta_real_hi=ci(dr)[1],
                         p_delta_real=pboot(dr),
                         BA=(pg1 - pg0) - (pr1 - pr0), BA_lo=ci(ba)[0], BA_hi=ci(ba)[1],
                         p_BA=pboot(ba), BA_boot_sd=float(np.nanstd(ba)),
                         MDE_BA_80pct=2.8 * float(np.nanstd(ba)))
                rows.append(r)
    t = pd.DataFrame(rows)
    for col in ("p_BA", "p_delta_gen", "p_delta_real"):
        t[col + "_holm"] = np.nan
        for metric, idx in t.groupby("metric").groups.items():
            p = t.loc[idx, col].to_numpy(float)
            ok = ~np.isnan(p)
            adj = np.full(len(p), np.nan)
            if ok.any():
                adj[ok] = multipletests(p[ok], method="holm")[1]
            t.loc[idx, col + "_holm"] = adj
    t["tier"] = np.where(t.metric.isin(PRIMARY), "primary", "secondary")
    return t


def overall(labels, gen, real, Wt):
    rows = []
    for metric in METRICS:
        xg = gen[metric].reindex(labels.index).to_numpy(float)
        xr = real[metric].reindex(labels.index).to_numpy(float)
        d = xg - xr
        one = np.ones(len(d), bool)
        pg, bg = group_stats(xg, one, Wt)
        pr, br = group_stats(xr, one, Wt)
        pd_, bd = group_stats(d, one, Wt)
        rows.append(dict(metric=metric, gen_mean=pg, gen_lo=ci(bg)[0], gen_hi=ci(bg)[1],
                         real_mean=pr, real_lo=ci(br)[0], real_hi=ci(br)[1],
                         gen_minus_real=pd_, diff_lo=ci(bd)[0], diff_hi=ci(bd)[1], p=pboot(bd)))
    return pd.DataFrame(rows)


def time_curves(m, labels, rng):
    rows = []
    g = m.groupby(["subject_id", "source", "t"])[PRIMARY + ["dITA"]].mean().reset_index()  # avg seeds
    for t in sorted(g.t.unique()):
        gt = g[g.t == t]
        for src in ("real", "gen"):
            d = gt[gt.source == src].set_index("subject_id").reindex(labels.index)
            Wt = boot_weights(len(labels), rng)
            for metric in PRIMARY + ["dITA"]:
                x = d[metric].to_numpy(float)
                for f in ("skin_group", "gender"):
                    for lv in labels[f].dropna().unique():
                        p, bm = group_stats(x, (labels[f] == lv).to_numpy(), Wt)
                        lo, hi = ci(bm)
                        rows.append(dict(t=t, source=src, metric=metric, factor=f, group=lv,
                                         mean=p, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def regressions(labels, gen, real):
    lab = labels.dropna(subset=["age_group"]).copy()
    rows, pooled = [], []
    terms = ("C(skin_group, Treatment('I-II'))", "C(gender, Treatment('Male'))",
             "C(age_group, Treatment('18-30'))")
    base = " + ".join(terms) + " + cond_face_box_h + frame_lum0"
    for metric in PRIMARY:
        d = lab.join(gen[[metric, "motion_frame"]])
        for spec, f in (("no_motion", f"{metric} ~ {base}"),
                        ("with_motion", f"{metric} ~ {base} + motion_frame")):
            fit = smf.ols(f, data=d).fit(cov_type="HC3")
            c = fit.conf_int()
            for term in fit.params.index:
                rows.append(dict(metric=metric, spec=spec, term=term, coef=fit.params[term],
                                 se=fit.bse[term], ci_lo=c.loc[term, 0], ci_hi=c.loc[term, 1],
                                 p=fit.pvalues[term], n=int(fit.nobs), r2=fit.rsquared))
        long = pd.concat([lab.join(real[[metric]]).assign(source="real"),
                          lab.join(gen[[metric]]).assign(source="gen")]).reset_index()
        long["sid_code"] = long.subject_id.astype("category").cat.codes
        f = (f"{metric} ~ " + " + ".join(f"{t}*C(source, Treatment('real'))" for t in terms)
             + " + cond_face_box_h + frame_lum0")
        dd = long.dropna(subset=[metric])
        fit = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.sid_code})
        c = fit.conf_int()
        for term in fit.params.index:
            if ":" in term or "source" in term:
                pooled.append(dict(metric=metric, term=term, coef=fit.params[term], se=fit.bse[term],
                                   ci_lo=c.loc[term, 0], ci_hi=c.loc[term, 1], p=fit.pvalues[term],
                                   n_obs=int(fit.nobs)))
    return pd.DataFrame(rows), pd.DataFrame(pooled)


def seed_consistency(gen, labels):
    rows = []
    for metric in METRICS:
        w = gen.pivot_table(index="subject_id", columns="seed", values=metric)
        if w.shape[1] < 2:
            continue
        diff = (w[0.0] - w[1.0]).dropna()
        rows.append(dict(metric=metric, within_seed_sd=float(diff.std() / np.sqrt(2)),
                         between_participant_sd=float(w.mean(1).std()),
                         seed_corr=float(w[0.0].corr(w[1.0]))))
    return pd.DataFrame(rows)


def motion_by_group(labels, gen_all, real):
    rows = []
    for f in FACTORS:
        for lv in labels[f].dropna().unique():
            ids = labels.index[labels[f] == lv]
            rows.append(dict(factor=f, group=lv, n=len(ids),
                             motion_gen=gen_all.loc[ids, "motion_frame"].mean(),
                             motion_real=real.loc[ids, "motion_frame"].mean(),
                             ratio_gen_to_real=(gen_all.loc[ids, "motion_frame"] /
                                                real.loc[ids, "motion_frame"]).median(),
                             face_motion_gen=gen_all.loc[ids, "face_motion"].mean(),
                             face_motion_real=real.loc[ids, "face_motion"].mean(),
                             frozen_rate_gen=gen_all.loc[ids, "frozen"].mean()))
    return pd.DataFrame(rows)


def compute_cost():
    js = [json.loads(Path(p).read_text()) for p in glob.glob(str(GEN / "*" / "seed*.json"))]
    r = pd.Series([j["runtime_s"] for j in js])
    return pd.DataFrame([dict(clips=len(js), mean_s_per_clip=r.mean(), median_s=r.median(),
                              min_s=r.min(), max_s=r.max(), clip_gpu_hours=r.sum() / 3600,
                              job_gpu_hours_incl_overheads=43.4,
                              idle_gpu_s_per_clip=362.0, gpu=js[0]["gpu"],
                              torch=js[0]["torch"], diffusers=js[0]["diffusers"])])


def plot_curves(tc, metric, ylabel, fname, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    cols = {"I-II": "#c58a3d", "III-IV": "#8a5a2b", "V-VI": "#3b2414"}
    for ax, src in zip(axes, ("real", "gen")):
        d = tc[(tc.metric == metric) & (tc.source == src) & (tc.factor == "skin_group")]
        for lv in ("I-II", "III-IV", "V-VI"):
            e = d[d.group == lv].sort_values("t")
            ax.plot(e.t, e["mean"], label=f"Fitzpatrick {lv}", color=cols[lv])
            ax.fill_between(e.t, e.ci_lo, e.ci_hi, alpha=0.18, color=cols[lv])
        ax.set_title(f"{'Real continuation' if src == 'real' else 'Wan2.2 generated'}")
        ax.set_xlabel("time since conditioning frame (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{fname}.{ext}", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    m, labels, real, gen, gen_all, gen_nf = load()
    Wt = boot_weights(len(labels), rng)

    summaries(labels, {"gen": gen_all, "real": real}, Wt).to_csv(OUT / "table1_group_summary.csv", index=False)
    ba = bias_amplification(labels, gen_all, real, Wt)
    ba.to_csv(OUT / "table2_bias_amplification.csv", index=False)
    bias_amplification(labels, gen_nf, real, Wt).to_csv(OUT / "table2b_sensitivity_nofrozen.csv", index=False)
    overall(labels, gen_all, real, Wt).to_csv(OUT / "overall_gen_vs_real.csv", index=False)
    tc = time_curves(m, labels, rng)
    tc.to_csv(OUT / "time_curves.csv", index=False)
    rg, rp = regressions(labels, gen_all, real)
    rg.to_csv(OUT / "regression_gen.csv", index=False)
    rp.to_csv(OUT / "regression_pooled.csv", index=False)
    seed_consistency(gen, labels).to_csv(OUT / "seed_consistency.csv", index=False)
    motion_by_group(labels, gen_all, real).to_csv(OUT / "motion_by_group.csv", index=False)
    compute_cost().to_csv(OUT / "compute.csv", index=False)

    plot_curves(tc, "id_sim", "identity similarity to x0 (ArcFace cosine)", "fig1_idsim_t",
                "Identity preservation over time, by Fitzpatrick group (mean, 95% CI)")
    plot_curves(tc, "dL", "dL* skin lightness vs t=0 (+ = lighter)", "fig2_dL_t",
                "Skin lightness change over time, by Fitzpatrick group (mean, 95% CI)")
    plot_curves(tc, "dP_other", "dP(other gender) vs t=0", "fig3_dPother_t",
                "Perceived-gender drift over time, by Fitzpatrick group (mean, 95% CI)")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    data, pos, labs = [], [], []
    for i, lv in enumerate(("I-II", "III-IV", "V-VI")):
        ids = labels.index[labels.skin_group == lv]
        for j, (src, df) in enumerate((("real", real), ("gen", gen_all))):
            data.append(df.loc[ids, "dL"].dropna())
            pos.append(i * 3 + j)
            labs.append(f"{lv}\n{src}")
    ax.boxplot(data, positions=pos, tick_labels=labs)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("participant mean dL* (t > 0)")
    ax.set_title("Skin lightness change by Fitzpatrick group: real vs generated")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig4_dL_dist.{ext}", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    show = ["metric", "contrast", "delta_gen", "delta_real", "BA", "BA_lo", "BA_hi", "p_BA", "p_BA_holm",
            "MDE_BA_80pct"]
    print(ba[show].round(4).to_string(index=False))
    print("\nANALYSIS DONE")


if __name__ == "__main__":
    main()
