"""Step 2 analysis of the RepE pilot, from the per-step caches written by cache_activations.py. No GPU.

Per noise step and UNet block, the clip vector is the frame mean of the dumped [25, C] activations.
Training clips: nuScenes clips with real motion >= the published median, minus the 127 test clips
(Vista frozen / correct, never used here). Channels are z-scored with training statistics.
Three readers: mean difference, PCA on paired differences (random pair order, RepE default), logistic
regression. Score = projection on the unit direction, oriented so real > frozen.
  nuScenes: leave-one-drive-out AUC and unpaired d' (mean-difference reader).
  Waymo:    score of the "vista" pass; frozen = MR < 0.4, moving = MR >= 0.6; unpaired d' (moving - frozen),
            AUC, Spearman(score, MR) over all validation clips.
            Within-clip delta = score(vista) - score(real future of the same clip): same scene content,
            so a group difference in delta cannot come from scene type.
  Controls on Waymo, all as |d'|: random unit directions; labels permuted over all 2N training vectors
            (direction fitted on meaningless labels); z-scored activation norm alone; channel mean alone.
Also the odd/even frame norm oscillation per pass and group.

  python fit_video_reader.py --steps 12,16,18,20
"""
import argparse, json, os
import numpy as np
from scipy.stats import spearmanr

from wmtrust import paths

p = argparse.ArgumentParser()
p.add_argument("--root", default=str(paths.get("OUT_ROOT", "repe")))
p.add_argument("--test_idx", default=str(paths.get("MANIFEST_DIR", "probing", "nusc_test_idx.json")))
p.add_argument("--steps", default="12,16,18,20")
p.add_argument("--blocks", default="", help="comma list, default all 25")
p.add_argument("--n_random", type=int, default=200)
p.add_argument("--save_dirs", default="", help="comma list of block@step to export as direction_<block>_s<step>.npz (v, mu, sd)")
p.add_argument("--out", default=str(paths.get("OUT_ROOT", "repe", "analysis_step2.json")))
a = p.parse_args()
steps = [int(s) for s in a.steps.split(",")]
ALL_BLOCKS = [f"in{i}" for i in range(12)] + ["mid"] + [f"out{i}" for i in range(12)]
blocks = a.blocks.split(",") if a.blocks else ALL_BLOCKS
rng = np.random.default_rng(0)


def auc(pos, neg):
    """Mann-Whitney AUC with tie handling: P(score(pos) > score(neg))."""
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.empty(len(allv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def dprime(x, y):
    """Unpaired d': (mean x - mean y) / pooled sd."""
    return (x.mean() - y.mean()) / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2 + 1e-12)


def fit_logistic(X, y, l2=1.0, iters=500, lr=0.5):
    """Plain L2 logistic regression by gradient descent on z-scored features; returns the weight vector."""
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(iters):
        p_ = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p_ - y) / len(y) + l2 * w / len(y))
        b -= lr * (p_ - y).mean()
    return w


unit = lambda v: v / (np.linalg.norm(v) + 1e-12)


def directions(Rz, Fz):
    """Three unit directions from paired z-scored training vectors Rz (real) and Fz (frozen)."""
    out = {"meandiff": Rz.mean(0) - Fz.mean(0)}
    D = (Rz - Fz) * rng.choice([-1.0, 1.0], size=len(Rz))[:, None]     # random pair order, as RepE does
    D = D - D.mean(0)
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    v = vt[0]
    out["pca"] = v if (Rz @ v).mean() >= (Fz @ v).mean() else -v
    X = np.concatenate([Rz, Fz])
    y = np.concatenate([np.ones(len(Rz)), np.zeros(len(Fz))])
    out["logistic"] = fit_logistic(X, y)
    return {k: unit(v) for k, v in out.items()}


def load_cache(set_, s):
    z = np.load(os.path.join(a.root, f"cache_{set_}_s{s}.npz"))
    d = {k: z[k] for k in z.files if k != "meta"}
    metas = json.loads(str(z["meta"]))
    z.close()
    return metas, d


# ---------------------------------------------------------------- fixed facts
test = json.load(open(a.test_idx))
test_idx = set(test["frozen_mr_lt_0.4"]) | set(test["correct_mr_0.8_1.2"])
med = test["real_motion_median"]

results = {}
for s in steps:
    nm, nd = load_cache("nusc", s)
    wm, wd = load_cache("waymo", s)
    n_idx = np.array([m["idx"] for m in nm])
    n_drive = np.array([m["drive"] for m in nm])
    n_motion = np.array([m["real_motion"] for m in nm])
    train = (n_motion >= med) & ~np.isin(n_idx, list(test_idx))
    w_mr = np.array([m["mr"] for m in wm])
    w_f0 = np.array([m["frame0_store_vs_real"] for m in wm])
    frozen, moving = w_mr < 0.4, w_mr >= 0.6
    if s == steps[0]:
        print(f"nuScenes: {len(nm)} clips, {len(set(n_drive))} drives; training (real motion >= {med:.4f}, not test): {train.sum()}"
              f" ({(n_motion < med).sum()} below median, {np.isin(n_idx, list(test_idx)).sum()} test clips excluded)")
        print(f"Waymo: {len(wm)} clips, frozen {frozen.sum()}, moving {moving.sum()}; frame-0 store-vs-real mean {w_f0.mean():.4f} max {w_f0.max():.4f}"
              + ("  <-- PAIRING SUSPECT" if w_f0.max() > 0.05 else ""))
    print(f"\n=== step {s}")
    print(f"{'block':6s} {'C':>5s} | {'nAUC':>5s} | {'d′ md':>6s} {'d′ pca':>6s} {'d′ log':>6s} {'AUC':>5s} {'rho':>5s} | {'Δ d′':>5s} {'Δ rho':>5s} | {'rnd':>5s} {'perm':>5s} {'p95s':>5s} {'n≥':>4s} {'norm':>5s} {'mean':>5s} {'PC1w':>5s} {'cosP':>5s} {'PC1n':>5s} {'self':>5s} | {'cos md,pca':>9s} {'cos md,log':>9s}")
    for b in blocks:
        R, F = nd[f"real_{b}"], nd[f"frozen_{b}"]
        Rt, Ft, Dt = R[train], F[train], n_drive[train]
        pool = np.concatenate([Rt, Ft])
        mu, sd = pool.mean(0), pool.std(0) + 1e-6
        zs = lambda H: (H - mu) / sd
        Rz, Fz = zs(Rt), zs(Ft)
        # nuScenes leave-one-drive-out, mean-difference reader
        ho_r, ho_f = [], []
        for d in sorted(set(Dt)):
            tr = Dt != d
            if tr.sum() < 10 or (~tr).sum() == 0:
                continue
            v = unit(Rz[tr].mean(0) - Fz[tr].mean(0))
            ho_r.append(Rz[~tr] @ v)
            ho_f.append(Fz[~tr] @ v)
        ho_r, ho_f = np.concatenate(ho_r), np.concatenate(ho_f)
        row = {"C": int(R.shape[1]), "nusc_auc": float(auc(ho_r, ho_f)), "nusc_dprime": float(dprime(ho_r, ho_f))}
        # Waymo
        dirs = directions(Rz, Fz)
        Vz, Wz = zs(wd[f"vista_{b}"]), zs(wd[f"real_{b}"])
        for k, v in dirs.items():
            sv, sr = Vz @ v, Wz @ v
            delta = sv - sr
            row[k] = {"dprime": float(dprime(sv[moving], sv[frozen])), "auc": float(auc(sv[moving], sv[frozen])),
                      "rho": float(spearmanr(sv, w_mr).correlation),
                      "delta_dprime": float(dprime(delta[moving], delta[frozen])), "delta_rho": float(spearmanr(delta, w_mr).correlation),
                      "real_vs_frozen_dprime": float(dprime(sr, sv[frozen]))}
        row["cos_md_pca"] = float(dirs["meandiff"] @ dirs["pca"])
        row["cos_md_log"] = float(dirs["meandiff"] @ dirs["logistic"])
        # controls
        rnd = []
        for _ in range(a.n_random):
            v = unit(rng.standard_normal(R.shape[1]))
            sv = Vz @ v
            rnd.append(abs(dprime(sv[moving], sv[frozen])))
        perm = []
        X = np.concatenate([Rz, Fz])
        for _ in range(a.n_random):
            y = rng.permutation(len(X)) < len(Rz)
            v = unit(X[y].mean(0) - X[~y].mean(0))
            sv = Vz @ v
            perm.append(abs(dprime(sv[moving], sv[frozen])))
        perm_signed = []
        for _ in range(a.n_random):
            y = rng.permutation(len(X)) < len(Rz)
            v = unit(X[y].mean(0) - X[~y].mean(0))
            sv = Vz @ v
            perm_signed.append(dprime(sv[moving], sv[frozen]))
        nrm = np.linalg.norm(Vz, axis=1)
        mean_ch = Vz.mean(1)
        # upper bound: direction fitted on Waymo itself, 2-fold, mean difference
        idx_f, idx_m = np.where(frozen)[0], np.where(moving)[0]
        rng.shuffle(idx_f), rng.shuffle(idx_m)
        self_d = []
        for k in range(2):
            tf, tm = idx_f[k::2], idx_m[k::2]
            hf, hm = idx_f[1 - k::2], idx_m[1 - k::2]
            v = unit(Vz[tm].mean(0) - Vz[tf].mean(0))
            self_d.append(dprime(Vz[hm] @ v, Vz[hf] @ v))
        par_v = wd[f"vista_{b}_parity"]
        # unsupervised main axis (PC1), no labels: of the Waymo vista vectors and of the nuScenes training pool
        pc1 = {}
        for name, M in (("waymo", Vz), ("nusc", X)):
            _, _, vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
            u = vt[0]
            sv = Vz @ u
            pc1[name] = {"abs_dprime": float(abs(dprime(sv[moving], sv[frozen]))), "abs_rho": float(abs(spearmanr(sv, w_mr).correlation)),
                         "abs_cos_with_meandiff": float(abs(u @ dirs["meandiff"]))}
        row["pc1"] = pc1
        row["ctrl"] = {"random_abs_dprime": float(np.mean(rnd)), "random_abs_dprime_p95": float(np.quantile(rnd, .95)),
                       "perm_abs_dprime": float(np.mean(perm)), "perm_abs_dprime_p95": float(np.quantile(perm, .95)),
                       "perm_signed_p95": float(np.quantile(perm_signed, .95)), "perm_signed_max": float(np.max(perm_signed)),
                       "perm_signed_ge_observed": int(sum(d >= row["meandiff"]["dprime"] for d in perm_signed)), "perm_n": a.n_random,
                       "znorm_abs_dprime": float(abs(dprime(nrm[moving], nrm[frozen]))), "znorm_rho": float(spearmanr(nrm, w_mr).correlation),
                       "chmean_abs_dprime": float(abs(dprime(mean_ch[moving], mean_ch[frozen]))),
                       "parity_dprime": float(dprime(par_v[moving], par_v[frozen])), "parity_rho": float(spearmanr(par_v, w_mr).correlation),
                       "waymo_self_2fold_dprime": float(np.mean(self_d))}
        row["parity"] = {"nusc_real": float(nd[f"real_{b}_parity"][train].mean()), "nusc_frozen": float(nd[f"frozen_{b}_parity"][train].mean()),
                         "waymo_vista_frozen": float(wd[f"vista_{b}_parity"][frozen].mean()), "waymo_vista_moving": float(wd[f"vista_{b}_parity"][moving].mean()),
                         "waymo_real": float(wd[f"real_{b}_parity"].mean())}
        results[f"s{s}_{b}"] = row
        m, c = row["meandiff"], row["ctrl"]
        print(f"{b:6s} {row['C']:5d} | {row['nusc_auc']:5.3f} | {m['dprime']:6.2f} {row['pca']['dprime']:6.2f} {row['logistic']['dprime']:6.2f} {m['auc']:5.3f} {m['rho']:5.2f}"
              f" | {m['delta_dprime']:5.2f} {m['delta_rho']:5.2f} | {c['random_abs_dprime']:5.2f} {c['perm_abs_dprime']:5.2f} {c['perm_signed_p95']:5.2f} {c['perm_signed_ge_observed']:4d}"
              f" {c['znorm_abs_dprime']:5.2f} {c['chmean_abs_dprime']:5.2f} {pc1['waymo']['abs_dprime']:5.2f} {pc1['waymo']['abs_cos_with_meandiff']:5.2f} {pc1['nusc']['abs_dprime']:5.2f}"
              f" {c['waymo_self_2fold_dprime']:5.2f} | {row['cos_md_pca']:9.6f} {row['cos_md_log']:9.6f}")
        if f"{b}@{s}" in a.save_dirs.split(","):
            path = os.path.join(a.root, f"direction_{b}_s{s}.npz")
            np.savez(path, v=dirs["meandiff"], mu=mu, sd=sd, block=b, step=s, n_train=int(train.sum()))
            print(f"   -> saved {path}")

ps = 18 if 18 in steps else steps[0]
print(f"\n=== odd/even frame norm ratio (frames 1..24; 1.00 = flat), step {ps}")
print(f"{'block':6s} {'nusc real':>9s} {'nusc froz':>9s} {'W vista froz':>12s} {'W vista mov':>11s} {'W real':>7s}")
for b in blocks:
    pr = results[f"s{ps}_{b}"]["parity"]
    print(f"{b:6s} {pr['nusc_real']:9.3f} {pr['nusc_frozen']:9.3f} {pr['waymo_vista_frozen']:12.3f} {pr['waymo_vista_moving']:11.3f} {pr['waymo_real']:7.3f}")

json.dump({"n_nusc": len(nm), "n_train": int(train.sum()), "n_waymo": len(wm), "n_frozen": int(frozen.sum()), "n_moving": int(moving.sum()),
           "frame0_check_max": float(w_f0.max()), "results": results}, open(a.out, "w"), indent=1)
print("saved", a.out)
