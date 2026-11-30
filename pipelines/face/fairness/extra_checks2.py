"""Follow-up: tail of the excess identity loss by group, MR definition, MDE for the intersectional contrasts. Group-level output only (printed)."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import RESULTS

B = 2000
m = pd.read_parquet(RESULTS / "measurements.parquet")
later = m[m.t > 0]
keys = ["subject_id", "source", "seed"]
clip = later.groupby(keys, dropna=False)[["id_sim"]].mean().join(m.groupby(keys, dropna=False)[["motion_frame"]].first()).reset_index()
lab = m.groupby("subject_id")[["gender", "skin_group", "age_group"]].first()
real = clip[clip.source == "real"].set_index("subject_id").reindex(lab.index)
g = clip[clip.source == "gen"].groupby("subject_id")[["id_sim", "motion_frame"]].mean().reindex(lab.index)
d = lab.assign(gen=g.id_sim, real=real.id_sim, ex=g.id_sim - real.id_sim, mg=g.motion_frame, mr=real.motion_frame)
n = len(d)
W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B).astype(float)
REF = dict(skin_group=("I-II", ["III-IV", "V-VI"]), gender=("Male", ["Female"]), age_group=("18-30", ["31-45", "46+"]))


def bm(x, ind):
    v = ~np.isnan(x) & ind
    return np.where(v, x, 0).sum() / v.sum(), (W @ np.where(v, x, 0)) / (W @ v.astype(float))


def pb(b):
    return min(1.0, 2 * min(np.nanmean(b <= 0), np.nanmean(b >= 0)))


def tail(name, x):
    print(f"{name}: all {np.nanmean(x):.3f}")
    res = []
    for f, (ref, others) in REF.items():
        pr, br = bm(x, (d[f] == ref).to_numpy())
        print(f"  {ref} {pr:.3f}", end="")
        for o in others:
            po, bo = bm(x, (d[f] == o).to_numpy())
            b = bo - br
            res.append((o, po - pr, np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5), pb(b)))
            print(f" | {o} {po:.3f}", end="")
        print()
    h = multipletests([r[4] for r in res], method="holm")[1]
    for r, hh in zip(res, h):
        print(f"    {r[0]:7s} diff {r[1] * 100:+.1f} [{r[2] * 100:+.1f}, {r[3] * 100:+.1f}] p {r[4]:.3f} Holm {hh:.3f}")


ex = d.ex.to_numpy()
q = np.nanpercentile(ex, 25)
tail(f"worst quartile of excess loss (excess < {q * 100:.1f})", np.where(np.isnan(ex), np.nan, (ex < q).astype(float)))
tail("excess loss of 20 points or more", np.where(np.isnan(ex), np.nan, (ex <= -0.20).astype(float)))
thr = np.nanpercentile(d.real, 5)
r = d.real.to_numpy()
tail(f"REAL video below the same threshold {thr:.3f}", np.where(np.isnan(r), np.nan, (r < thr).astype(float)))
gv = d.gen.to_numpy()
print("share gen below threshold minus share real below threshold, by group:")
bel_g, bel_r = np.where(np.isnan(gv), np.nan, (gv < thr).astype(float)), np.where(np.isnan(r), np.nan, (r < thr).astype(float))
for f, (ref, others) in REF.items():
    for lv in [ref] + others:
        i = (d[f] == lv).to_numpy()
        print(f"  {lv:7s} gen {np.nanmean(bel_g[i]):.3f} real {np.nanmean(bel_r[i]):.3f}")

print("\nMR definitions")
ratio = (d.mg / d.mr)
print(f"  pooled {np.nanmean(d.mg) / np.nanmean(d.mr):.3f}  median of per-participant ratios {ratio.median():.3f}  mean of ratios {ratio.mean():.3f}")
print(f"  real motion: mean {d.mr.mean():.5f} median {d.mr.median():.5f} p95 {d.mr.quantile(.95):.5f}; gen: mean {d.mg.mean():.5f} median {d.mg.median():.5f} p95 {d.mg.quantile(.95):.5f}")
print(f"  pooled without the top 5% most-moving real clips: {d.mg[d.mr <= d.mr.quantile(.95)].mean() / d.mr[d.mr <= d.mr.quantile(.95)].mean():.3f}")

print("\nMDE of intersectional contrasts vs I-II Male (x100, 2.8 x bootstrap SD)")
cell = d.skin_group + " " + d.gender
_, bref = bm(ex, (cell == "I-II Male").to_numpy())
print("  " + ", ".join(f"{c}: {2.8 * np.nanstd(bm(ex, (cell == c).to_numpy())[1] - bref) * 100:.1f}" for c in ["I-II Female", "III-IV Male", "III-IV Female", "V-VI Male", "V-VI Female"]))
