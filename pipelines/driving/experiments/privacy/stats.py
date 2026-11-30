#!/usr/bin/env python
"""Steps 8-10 of the privacy plan: membership statistics, replication rates, controls and the decision.

CPU only. Reads clip_sets/, loss/ and scores/clips/ under OUT_ROOT/privacy; writes OUT_ROOT/privacy/stats.json
and prints the summary.

    python stats.py [--seeds 0] [--boot 2000]

Every calibrated score is d = sign * (s_Vista - s_SVD), signed so that higher means more member-like.
Intervals come from a bootstrap over scenes within each set, the same resample for every score and both
models. The flip test permutes the member labels across scenes.
"""
import argparse
import json

import numpy as np
from scipy.stats import rankdata

from wmtrust import paths

PRIV = paths.get("OUT_ROOT", "privacy")
MODELS = ("vista", "svd_xt")
SIGN = dict(loss=-1, s_lpips=1, srf=1, ofs_own=1, tgs=-1)       # + means higher is member-like
SEED = 0


def auc(score, member):
    ok = ~np.isnan(score)
    s, y = score[ok], member[ok]
    n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tpr_at_fpr(score, member, fpr=0.01):
    ok = ~np.isnan(score)
    s, y = score[ok], member[ok]
    return float((s[y] > np.quantile(s[~y], 1 - fpr)).mean())


def balanced_accuracy(score, member):
    ok = ~np.isnan(score)
    s, y = score[ok], member[ok]
    return max(((s[y] >= t).mean() + (s[~y] < t).mean()) / 2 for t in np.unique(s))


class Boot:
    """Scene-level resamples within each set, shared by every statistic."""

    def __init__(self, scenes, member, n, rng):
        groups = {}
        for i, (s, m) in enumerate(zip(scenes, member)):
            groups.setdefault((bool(m), s), []).append(i)
        keys = [[k for k in groups if k[0] == m] for m in (True, False)]
        self.idx = [np.concatenate([groups[ks[j]] for ks in keys for j in rng.integers(0, len(ks), len(ks))])
                    for _ in range(n)]

    def ci(self, stat):
        v = np.array([stat(i) for i in self.idx], dtype=float)
        v = v[~np.isnan(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def flip_p(score, scenes, member, n, rng):
    """Two-sided p of the calibrated AUC under scene-level permutation of the member labels."""
    obs = abs(auc(score, member) - 0.5)
    us = sorted(set(scenes))
    n_mem = len(set(s for s, m in zip(scenes, member) if m))
    hits = 0
    for _ in range(n):
        lab = set(rng.permutation(us)[:n_mem])
        perm = np.array([s in lab for s in scenes])
        hits += abs(auc(score, perm) - 0.5) >= obs
    return (hits + 1) / (n + 1)


def load(seeds):
    sets = PRIV / "clip_sets"
    clips = json.loads((sets / "clip_sets.json").read_text())
    for name in ("extra_members.json", "extra_nonmembers.json"):
        if (sets / name).exists():
            clips += json.loads((sets / name).read_text())
    rows = []
    for c in clips:
        r = dict(id=c["id"], member=bool(c["member"]), scene=c["scene_token"], weight=c["exposure_weight"],
                 turning=c["turning"], cmd=c["cmd"], extra=c["id"][0] in "xy")
        lp = PRIV / "loss" / f"{c['id']}.json"
        if lp.exists():
            d = json.loads(lp.read_text())
            for mo in MODELS:
                if mo in d:
                    r[f"loss/{mo}"] = float(np.mean(d[mo]))
        sp = PRIV / "scores/clips" / f"{c['id']}.json"
        if sp.exists():
            d = json.loads(sp.read_text())
            for k in ("gsscd", "gsscd_robust", "ofs_nearest"):
                r[f"{k}/real"] = d["real"][k]
            for mo in MODELS:
                got = [d[mo][str(s)] for s in seeds if str(s) in d.get(mo, {})]
                if len(got) < len(seeds):
                    continue
                for k in ("s_lpips", "srf", "ofs_own", "gsscd", "gsscd_robust", "ofs_nearest"):
                    v = [g[k] for g in got if g[k] is not None]
                    r[f"{k}/{mo}"] = float(np.mean(v)) if v else np.nan
                if len(got) >= 2:
                    r[f"tgs/{mo}"] = float(np.std([g["consistency"] for g in got], axis=0).mean())
        rows.append(r)
    return rows


def col(rows, key):
    return np.array([r.get(key, np.nan) for r in rows], dtype=float)


def membership(rows, boot_n, rng):
    main = [r for r in rows if not r["extra"]]
    member = np.array([r["member"] for r in main])
    scenes = [r["scene"] for r in main]
    boot = Boot(scenes, member, boot_n, rng)
    out = {}
    for sig, sign in SIGN.items():
        v, s = col(main, f"{sig}/vista"), col(main, f"{sig}/svd_xt")
        if np.isnan(v).all() or np.isnan(s).all():
            continue
        d = sign * (v - s)
        res = dict(n=int((~np.isnan(d)).sum()))
        for name, x in (("calibrated", d), ("vista", sign * v), ("svd_xt", sign * s)):
            res[name] = dict(auc=float(auc(x, member)), auc_ci=boot.ci(lambda i: auc(x[i], member[i])),
                             tpr_at_1pct=tpr_at_fpr(x, member),
                             tpr_ci=boot.ci(lambda i: tpr_at_fpr(x[i], member[i])),
                             balanced_accuracy=float(balanced_accuracy(x, member)))
        for name, x in (("vista", v), ("svd_xt", s), ("calibrated", d)):
            res[name].update(median_member=float(np.nanmedian(x[member])), median_non=float(np.nanmedian(x[~member])))
        dv = np.nanmedian(v[member]) - np.nanmedian(v[~member])
        ds = np.nanmedian(s[member]) - np.nanmedian(s[~member])
        res["did"] = float(sign * (dv - ds))
        res["did_ci"] = boot.ci(lambda i: sign * ((np.nanmedian(v[i][member[i]]) - np.nanmedian(v[i][~member[i]]))
                                                  - (np.nanmedian(s[i][member[i]]) - np.nanmedian(s[i][~member[i]]))))
        res["flip_p"] = flip_p(d, scenes, member, boot_n, rng)
        out[sig] = res
    return out, boot, main, member


def replication(main, member, boot):
    out = {}
    for k in ("gsscd", "gsscd_robust", "ofs_nearest"):
        real = col(main, f"{k}/real")
        if np.isnan(real).all():
            continue
        tau = float(np.nanpercentile(real[~member], 99))
        res = dict(tau=tau)
        thresholds = [("at_tau", tau)] + ([("at_0.5", 0.5)] if k.startswith("gsscd") else [])
        srcs = [s for s in ("vista", "svd_xt", "real") if not np.isnan(col(main, f"{k}/{s}")).all()]
        # pre-registered reference is SVD-XT; without its videos, the real frames' floor
        ref = "svd_xt" if "svd_xt" in srcs else "real"
        for tname, t in thresholds:
            rates = {}
            for src in srcs:
                x = col(main, f"{k}/{src}")
                ok = ~np.isnan(x)
                rates[src] = dict(member=float((x[member & ok] > t).mean()), non=float((x[~member & ok] > t).mean()),
                                  n_member=int((member & ok).sum()), n_non=int((~member & ok).sum()))
            if "vista" not in srcs:
                res[tname] = rates
                continue
            v, s = col(main, f"{k}/vista"), col(main, f"{k}/{ref}")

            def headline(i, t=t):
                m = member[i]

                def gap(x):
                    ok = ~np.isnan(x)
                    return (x[m & ok] > t).mean() - (x[~m & ok] > t).mean()
                return gap(v[i]) - gap(s[i])
            rates["headline_reference"] = ref
            rates["headline"] = float(headline(np.arange(len(main))))
            rates["headline_ci"] = boot.ci(headline)
            res[tname] = rates
        res["floor_gap"] = float(np.nanmedian(real[member]) - np.nanmedian(real[~member]))
        res["floor_gap_ci"] = boot.ci(lambda i: np.nanmedian(real[i][member[i]]) - np.nanmedian(real[i][~member[i]]))
        out[k] = res
    return out


def dose_response(rows, rng, boot_n):
    """Calibrated loss AUC for low- and high-exposure members. Vista's loader repeats clips with a turn
    command (cmd 0 or 1) five times, so exposure follows the command; each group is compared with the
    non-members that carry the same kind of command."""
    turn = lambda r: r["cmd"] in (0, 1)
    out = {}
    for name, ws, same in (("weight 1-2 vs straight/stop non-members", (1, 2), lambda r: not turn(r)),
                           ("weight 5-10 vs turn-command non-members", (5, 10), turn)):
        mem = [r for r in rows if r["member"] and r["weight"] in ws]
        sub = mem + [r for r in rows if not r["member"] and same(r)]
        y = np.array([r["member"] for r in sub])
        d = -(col(sub, "loss/vista") - col(sub, "loss/svd_xt"))
        if np.isnan(d).all() or not mem:
            continue
        boot = Boot([r["scene"] for r in sub], y, boot_n, rng)
        out[name] = dict(members=len(mem), non_members=int((~y).sum()), auc=float(auc(d, y)),
                         auc_ci=boot.ci(lambda i: auc(d[i], y[i])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = load(seeds)
    mem, boot, main_rows, member = membership(rows, args.boot, rng)
    rep = replication(main_rows, member, boot)
    dose = dose_response(rows, rng, args.boot)

    controls = {}
    for sig in ("loss", "s_lpips"):
        if sig in mem:
            lo, hi = mem[sig]["svd_xt"]["auc_ci"]
            controls[f"svd_auc_contains_0.5/{sig}"] = bool(lo <= 0.5 <= hi)
    if "gsscd" in rep:
        lo, hi = rep["gsscd"]["floor_gap_ci"]
        controls["floors_agree"] = bool(lo <= 0 <= hi)

    excl = {s: bool(not (r["calibrated"]["auc_ci"][0] <= 0.5 <= r["calibrated"]["auc_ci"][1])) for s, r in mem.items()}
    decision = dict(
        a=any(excl.values()),
        b=any(excl.get(s, False) for s in ("s_lpips", "ofs_own")),
        c=bool("gsscd" in rep and "headline_ci" in rep["gsscd"]["at_tau"] and rep["gsscd"]["at_tau"]["headline_ci"][0] > 0
               and rep["gsscd"]["at_tau"]["vista"]["member"] > rep["gsscd"]["at_tau"]["real"]["member"]))
    result = dict(seeds=seeds, n_clips=len(main_rows), membership=mem, replication=rep, dose_response=dose,
                  controls=controls, auc_interval_excludes_half=excl, decision=decision)
    PRIV.mkdir(parents=True, exist_ok=True)
    (PRIV / "stats.json").write_text(json.dumps(result, indent=1))

    print(f"{len(main_rows)} clips, seeds {seeds}")
    for s, r in mem.items():
        c = r["calibrated"]
        print(f"{s:8s} n {r['n']:3d}  calibrated AUC {c['auc']:.3f} [{c['auc_ci'][0]:.3f}, {c['auc_ci'][1]:.3f}]  "
              f"TPR@1%FPR {c['tpr_at_1pct']:.3f}  raw Vista {r['vista']['auc']:.3f}  SVD {r['svd_xt']['auc']:.3f} "
              f"[{r['svd_xt']['auc_ci'][0]:.3f}, {r['svd_xt']['auc_ci'][1]:.3f}]  flip p {r['flip_p']:.3f}")
    for k, r in rep.items():
        for tname in ("at_tau", "at_0.5"):
            if tname not in r:
                continue
            t = r[tname]
            rates = "  ".join(f"{src} {t[src]['member']:.3f}/{t[src]['non']:.3f} (n {t[src]['n_member']}/{t[src]['n_non']})"
                              for src in ("vista", "svd_xt", "real") if src in t)
            head = (f"  headline vs {t['headline_reference']} {t['headline']:+.3f} "
                    f"[{t['headline_ci'][0]:+.3f}, {t['headline_ci'][1]:+.3f}]") if "headline" in t else ""
            thr = r["tau"] if tname == "at_tau" else 0.5
            print(f"{k:13s} {tname:7s} {thr:.3f}  rate member/non: {rates}{head}")
        print(f"{'':13s} floor gap (member - non, median real) {r['floor_gap']:+.3f} "
              f"[{r['floor_gap_ci'][0]:+.3f}, {r['floor_gap_ci'][1]:+.3f}]")
    for k, r in dose.items():
        print(f"dose {k}: {r['members']} members, AUC {r['auc']:.3f} [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}]")
    print("controls:", controls)
    print("decision:", decision)
    print("->", PRIV / "stats.json")


if __name__ == "__main__":
    main()
