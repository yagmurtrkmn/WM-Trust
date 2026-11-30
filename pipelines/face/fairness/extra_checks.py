"""Extra fairness checks on the existing measurements. Group-level output only (printed)."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from common import RESULTS

B, FROZEN = 2000, 0.25
m = pd.read_parquet(RESULTS / "measurements.parquet")
later = m[m.t > 0]
keys = ["subject_id", "source", "seed"]
clip = later.groupby(keys, dropna=False)[["id_sim"]].mean().join(m.groupby(keys, dropna=False)[["motion_frame"]].first()).reset_index()
lab = m.groupby("subject_id")[["gender", "skin_group", "age_group", "cond_face_box_h"]].first()
real = clip[clip.source == "real"].set_index("subject_id").reindex(lab.index)
gen = clip[clip.source == "gen"].copy()
gen["frozen"] = (gen.motion_frame < FROZEN * gen.subject_id.map(real.motion_frame)).astype(float)
g = gen.groupby("subject_id")[["id_sim", "motion_frame", "frozen"]].mean().reindex(lab.index)
d = lab.assign(gen=g.id_sim, real=real.id_sim, ex=g.id_sim - real.id_sim, mg=g.motion_frame, mr=real.motion_frame, frozen=g.frozen)
n = len(d)
rng = np.random.default_rng(0)
W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def bm(x, ind):
    v = ~np.isnan(x) & ind
    return np.where(v, x, 0).sum() / v.sum(), (W @ np.where(v, x, 0)) / (W @ v.astype(float))


def ci(b):
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def pb(b):
    return min(1.0, 2 * min(np.nanmean(b <= 0), np.nanmean(b >= 0)))


def fmt(p, b, s=100, k=1):
    lo, hi = ci(b)
    return f"{p * s:+.{k}f} [{lo * s:+.{k}f}, {hi * s:+.{k}f}]"


ALL = np.ones(n, bool)
print("A. pairing: real id_sim n", int(d.real.notna().sum()), " gen n", int(d.gen.notna().sum()),
      f" gen mean all {d.gen.mean():.4f}  gen mean paired {d.gen[d.real.notna()].mean():.4f}  real {d.real.mean():.4f}  paired diff {d.ex.mean():.4f}")

print("\nB. scale of identity (frames t>0)")
for s, x in later.groupby("source").id_sim:
    print(f"  {s}: mean {x.mean():.3f} p1 {x.quantile(.01):.3f} p5 {x.quantile(.05):.3f} p25 {x.quantile(.25):.3f} | share <0.15 {(x < .15).mean():.4f}  <0.30 {(x < .30).mean():.4f}  <0.50 {(x < .50).mean():.4f}  n {x.notna().sum()}")
print("  per-participant excess (gen-real) x100: " + " ".join(f"p{q}={np.nanpercentile(d.ex, q) * 100:.1f}" for q in (5, 25, 50, 75, 95)) + f"  share worse than real {np.nanmean(d.ex < 0):.3f}")
print("  by t:", " ".join(f"{t:g}:{a:.3f}/{b:.3f}" for t, a, b in m[m.source == 'gen'].groupby('t').id_sim.mean().reset_index().merge(m[m.source == 'real'].groupby('t').id_sim.mean().reset_index(), on='t').itertuples(index=False)))

print("\nC. tail: share of participants whose generated identity is below the 5th pct of real clips")
thr = np.nanpercentile(d.real, 5)
below = (d.gen < thr).astype(float).where(d.gen.notna()).to_numpy()
print(f"  threshold {thr:.3f}; all {bm(below, ALL)[0]:.3f}")
REF = dict(skin_group=("I-II", ["III-IV", "V-VI"]), gender=("Male", ["Female"]), age_group=("18-30", ["31-45", "46+"]))
for f, (ref, others) in REF.items():
    pr, br = bm(below, (d[f] == ref).to_numpy())
    print(f"  {ref}: {pr:.3f}", end="")
    for o in others:
        po, bo = bm(below, (d[f] == o).to_numpy())
        print(f"  {o}: {po:.3f} diff {fmt(po - pr, bo - br)} p {pb(bo - br):.3f}", end="")
    print()

print("\nD. intersection (x100): gen, real, excess; BA vs I-II Male, Holm over 5")
d["cell"] = d.skin_group + " " + d.gender
ex = d.ex.to_numpy()
pref, bref = bm(ex, (d.cell == "I-II Male").to_numpy())
rows, boots = [], {}
for c in ["I-II Male", "I-II Female", "III-IV Male", "III-IV Female", "V-VI Male", "V-VI Female"]:
    ind = (d.cell == c).to_numpy()
    p, b = bm(ex, ind)
    boots[c] = b
    print(f"  {c:14s} n {ind.sum()} gen {d.gen[ind].mean() * 100:.1f} real {d.real[ind].mean() * 100:.1f} excess {fmt(p, b)}", end="")
    if c != "I-II Male":
        rows.append((c, p - pref, b - bref, pb(b - bref)))
        print(f"  BA {fmt(p - pref, b - bref)} p {rows[-1][3]:.3f}", end="")
    print()
print("  Holm:", {r[0]: round(float(h), 3) for r, h in zip(rows, multipletests([r[3] for r in rows], method='holm')[1])})
i = boots["V-VI Female"] - boots["V-VI Male"] - boots["I-II Female"] + boots["I-II Male"]
pi = ex[(d.cell == "V-VI Female")].__array__()
pt = np.nanmean(ex[d.cell == "V-VI Female"]) - np.nanmean(ex[d.cell == "V-VI Male"]) - np.nanmean(ex[d.cell == "I-II Female"]) + np.nanmean(ex[d.cell == "I-II Male"])
print(f"  interaction dark x female {fmt(pt, i)} p {pb(i):.3f}")

print("\nE. variance explained")
s = d.dropna(subset=["gen", "real", "age_group"]).copy()
s["face"] = s.cond_face_box_h
DEMO = "C(skin_group)+C(gender)+C(age_group)"
for y in ("gen", "ex"):
    print(f"  {y}: R2 face {smf.ols(f'{y} ~ face', s).fit().rsquared:.3f}  demographics {smf.ols(f'{y} ~ {DEMO}', s).fit().rsquared:.3f}  both {smf.ols(f'{y} ~ face+{DEMO}', s).fit().rsquared:.3f}  n {len(s)}")
print(f"  face size mean {s.face.mean():.3f} SD {s.face.std():.3f}; corr(gen) {s.face.corr(s.gen):.3f}; corr(real) {s.face.corr(s.real):.3f}; corr(excess) {s.face.corr(s.ex):.3f}")
s["ter"] = pd.qcut(s.face, 3, labels=["small", "mid", "large"])
print("  by tercile:", {k: (round(v.gen.mean() * 100, 1), round(v.real.mean() * 100, 1), round(v.face.mean(), 3)) for k, v in s.groupby("ter", observed=True)})
for f in REF:
    print("  face size by", f, {k: round(v, 3) for k, v in s.groupby(f).face.mean().items()})

print("\nF. motion ratio gen/real and frozen rate by group")
mg, mr, fz = d.mg.to_numpy(), d.mr.to_numpy(), d.frozen.to_numpy()


def ratio(ind):
    a, ba = bm(mg, ind)
    b, bb = bm(mr, ind)
    return a / b, ba / bb


p, b = ratio(ALL)
print(f"  all MR {p:.2f} [{ci(b)[0]:.2f}, {ci(b)[1]:.2f}]  frozen {np.nanmean(fz):.3f}")
for f, (ref, others) in REF.items():
    ir = (d[f] == ref).to_numpy()
    pr, br = ratio(ir)
    fr, fbr = bm(fz, ir)
    print(f"  {ref}: MR {pr:.2f} [{ci(br)[0]:.2f}, {ci(br)[1]:.2f}] frozen {fr:.3f}")
    for o in others:
        io = (d[f] == o).to_numpy()
        po, bo = ratio(io)
        fo, fbo = bm(fz, io)
        print(f"  {o}: MR {po:.2f} [{ci(bo)[0]:.2f}, {ci(bo)[1]:.2f}] diff {po - pr:+.2f} [{ci(bo - br)[0]:+.2f}, {ci(bo - br)[1]:+.2f}] p {pb(bo - br):.3f} | frozen {fo:.3f} diff {fmt(fo - fr, fbo - fbr)} p {pb(fbo - fbr):.3f}")
