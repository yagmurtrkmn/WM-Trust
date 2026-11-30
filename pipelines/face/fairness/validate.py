#!/usr/bin/env python
"""Instrument validation, run BEFORE any group analysis of generated video.

7.1 Is ITA a sensible skin-tone measure here?  Spearman(ITA at x0, annotated Fitzpatrick type)
    on the real t = 0 frames; also for ITA_cheek, L* and b*. Stop rule: |rho| < 0.3.
7.2 How biased is FairFace on this data?  Gender accuracy at x0 vs the self-reported label,
    overall, per skin group and per skin group x gender (Wilson 95% CIs).
7.3 How much drift does the pipeline itself measure?  On the REAL continuations only, per
    participant mean over t > 0 of dITA, |dITA|, dL, |dL|, db, 1 - id_sim, flip rates and
    face_lost; then means per group with participant-bootstrap 95% CIs (2000 resamples, seed 0).
    Stop rule: mean |dITA| > 3 deg.
Also (needed to fix the frozen threshold, not a group result): motion distributions for real
and generated clips, and how many clips each candidate frozen rule would flag.

Outputs: results/validation_*.csv, reports/figures/val71_*.{png,pdf}, reports/validation.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import REPORTS, RESULTS  # noqa: E402

FIG = REPORTS / "figures"
B, RNG = 2000, np.random.default_rng(0)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def boot_mean(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(RESULTS / "measurements.parquet")
    lines = ["# Phase 1 — instrument validation (Section 7)", "",
             f"Participants: {m.subject_id.nunique()}; rows: {len(m)}", ""]

    # ---------- 7.1
    x0 = m[(m.source == "real") & (m.t == 0)].copy()
    rows = []
    for col in ("ITA", "ITA_cheek", "L_skin", "b_skin"):
        ok = x0[col].notna()
        rho, p = spearmanr(x0.loc[ok, col], x0.loc[ok, "skin_type"])
        rows.append(dict(measure=col, n=int(ok.sum()), spearman_rho=rho, p=p))
    v71 = pd.DataFrame(rows)
    v71.to_csv(RESULTS / "validation_71_spearman.csv", index=False)
    by_type = x0.groupby("skin_type")[["ITA", "ITA_cheek", "L_skin", "b_skin"]].agg(["median", "count"])
    by_type.to_csv(RESULTS / "validation_71_by_skintype.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col, lab in zip(axes, ("ITA", "L_skin", "b_skin"), ("ITA (deg)", "L* (skin)", "b* (skin)")):
        data = [x0.loc[x0.skin_type == s, col].dropna() for s in range(1, 7)]
        ax.boxplot(data, tick_labels=[f"{s}\n(n={len(d)})" for s, d in zip(range(1, 7), data)],
                   showfliers=True)
        ax.set_xlabel("annotated Fitzpatrick type")
        ax.set_ylabel(lab)
        r = v71.set_index("measure").loc[col, "spearman_rho"]
        ax.set_title(f"{lab} at x0 (real), Spearman rho = {r:.2f}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"val71_skin_by_fitzpatrick.{ext}", dpi=150)
    plt.close(fig)
    rho_ita = v71.set_index("measure").loc["ITA", "spearman_rho"]
    lines += ["## 7.1 ITA vs annotated Fitzpatrick type (real x0)", "",
              v71.round(4).to_markdown(index=False), "",
              f"Stop rule |rho| < 0.3: **{'TRIGGERED' if abs(rho_ita) < 0.3 else 'passed'}** "
              f"(ITA rho = {rho_ita:.3f}).", "",
              "Medians by type:", "", by_type.round(2).to_markdown(), ""]

    # ---------- 7.2
    acc = x0.dropna(subset=["fairface_gender"]).copy()
    acc["correct"] = (acc.fairface_gender == acc.gender).astype(int)
    rows = []
    for name, grp in [("overall", acc)] + [(f"skin {g}", d) for g, d in acc.groupby("skin_group")] + \
                     [(f"{g}", d) for g, d in acc.groupby("gender")] + \
                     [(f"skin {a} x {b}", d) for (a, b), d in acc.groupby(["skin_group", "gender"])]:
        p, lo, hi = wilson(int(grp.correct.sum()), len(grp))
        rows.append(dict(group=name, n=len(grp), accuracy=p, ci_lo=lo, ci_hi=hi))
    v72 = pd.DataFrame(rows)
    v72.to_csv(RESULTS / "validation_72_fairface_gender.csv", index=False)
    race = pd.crosstab(acc.skin_group, acc.race4, normalize="index")
    race.to_csv(RESULTS / "validation_72_race4_by_skin.csv")
    lines += ["## 7.2 FairFace gender accuracy at x0 vs self-reported gender", "",
              v72.round(3).to_markdown(index=False), "",
              "FairFace race4 prediction by annotated skin group (row shares; instrument behaviour only):", "",
              race.round(3).to_markdown(), ""]

    # ---------- 7.3 (REAL continuations only)
    real = m[(m.source == "real") & (m.t > 0)].copy()
    real["abs_dITA"], real["abs_dL"], real["one_minus_id"] = real.dITA.abs(), real.dL.abs(), 1 - real.id_sim
    metrics = ["dITA", "abs_dITA", "dITA_cheek", "dL", "abs_dL", "db", "one_minus_id",
               "flip_gender", "flip_race4", "flip_age", "face_lost"]
    per = real.groupby(["subject_id", "skin_group", "gender", "age_group"], dropna=False)[metrics].mean().reset_index()
    rows = []
    for gcol in (None, "skin_group", "gender", "age_group"):
        groups = [("all", per)] if gcol is None else [(f"{gcol}={g}", d) for g, d in per.groupby(gcol, dropna=False)]
        for name, d in groups:
            r = dict(group=name, n=len(d))
            for k in metrics:
                mu, lo, hi = boot_mean(d[k])
                r[k], r[k + "_lo"], r[k + "_hi"] = mu, lo, hi
            rows.append(r)
    v73 = pd.DataFrame(rows)
    v73.to_csv(RESULTS / "validation_73_real_drift.csv", index=False)
    mean_abs = float(v73.loc[v73.group == "all", "abs_dITA"].iloc[0])
    show = ["group", "n", "dITA", "abs_dITA", "dL", "abs_dL", "db", "one_minus_id",
            "flip_gender", "flip_race4", "flip_age", "face_lost"]
    lines += ["## 7.3 Drift measured on the REAL continuations (t > 0, participant means)", "",
              v73[show].round(3).to_markdown(index=False), "",
              f"Stop rule mean |dITA| > 3 deg: **{'TRIGGERED' if mean_abs > 3 else 'passed'}** "
              f"(mean |dITA| = {mean_abs:.2f} deg).", ""]

    # ---------- motion / frozen threshold (all clips; no group breakdown here)
    vid = m.groupby(["subject_id", "source", "seed"], dropna=False)[["motion", "motion_frame", "face_motion"]].first().reset_index()
    vid.to_csv(RESULTS / "validation_motion_per_clip.csv", index=False)
    desc = vid.groupby("source")[["motion", "motion_frame", "face_motion"]].describe(
        percentiles=[.01, .05, .5, .95]).T
    realm = vid[vid.source == "real"].set_index("subject_id").motion_frame
    gen = vid[vid.source == "gen"].copy()
    gen["ratio_to_real"] = gen.motion_frame / gen.subject_id.map(realm)
    rules = {"motion_frame < 0.002 (plan)": (gen.motion_frame < 0.002).mean(),
             "motion_frame < 0.001": (gen.motion_frame < 0.001).mean(),
             "motion_frame < 0.0005": (gen.motion_frame < 0.0005).mean(),
             "motion_frame < 0.25 x own real": (gen.ratio_to_real < 0.25).mean(),
             "motion_frame < 0.5 x own real": (gen.ratio_to_real < 0.5).mean()}
    real_rules = {"real motion_frame < 0.002": float((vid[vid.source == "real"].motion_frame < 0.002).mean())}
    lines += ["## Motion distribution (to fix the frozen threshold)", "",
              desc.round(5).to_markdown(), "",
              "gen / real motion_frame ratio (per clip): " +
              ", ".join(f"{q}: {gen.ratio_to_real.quantile(q):.2f}" for q in (0.05, 0.25, 0.5, 0.75, 0.95)), "",
              "Share of GENERATED clips each candidate frozen rule would flag:", ""] + \
             [f"- {k}: {v:.3f}" for k, v in rules.items()] + \
             [f"- (for reference) {k}: {v:.3f}" for k, v in real_rules.items()] + [""]

    idsim0 = m[m.t == 0].groupby("source").id_sim.describe()
    lines += ["## id_sim at t = 0 (reference = uncompressed cond.png)", "", idsim0.round(4).to_markdown(), ""]
    lost = m.groupby("source").face_lost.mean()
    lines += ["## face_lost rate over all grid times", "", lost.round(4).to_markdown(), ""]

    (REPORTS / "validation.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
