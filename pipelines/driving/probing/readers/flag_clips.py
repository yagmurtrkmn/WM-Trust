"""Held-out restart rows. --stage flags: attempt-0 scores, thresholds (rule a / b), the clips that need
seeds 2 and 3. --stage rows: per-row choice of stored video per clip, restart rate and cost, written for score_heldout.py."""
import argparse, json, os, random, numpy as np

from wmtrust import paths
p = argparse.ArgumentParser(); p.add_argument("--set", required=True); p.add_argument("--stage", required=True, choices=["flags", "rows"])
a = p.parse_args()
H = str(paths.get("OUT_ROOT", "repe", "ho")); R = str(paths.get("OUT_ROOT", "repe"))
clips = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))[a.set]
RD = np.load(paths.get("READER_DIR", "readers.npz")); RJ = json.load(open(paths.get("READER_DIR", "readers.json")))
DIS = np.load(os.path.join(H, "readers_disap.npz")) if os.path.exists(os.path.join(H, "readers_disap.npz")) else None
dsc = np.load(paths.get("READER_DIR", "direction_mid_s12.npz")); theta, tau = float(RD["theta"]), float(RD["tau"])
SEEDS = ["s0", "s2", "s3"]
def scores(store, c):
    f = os.path.join(H, f"{a.set}_{store}", f"clip{c:05d}.npz")
    if not os.path.exists(f): return None
    z = np.load(f); m = json.loads(str(z["meta"]))
    out = {"s9": float(((z["t9_mid"].astype(np.float32).mean(0) - dsc["mu"]) / dsc["sd"]) @ dsc["v"]), "motion": m["gen_motion"], "mr": m["mr"], "n_obj": m["n_objects"]}
    for key, blk in (("frz", "out8"), ("diss", "out6")) + ((("disap", str(DIS["block"])),) if DIS is not None else ()):
        if m["n_objects"] == 0: out[key] = 0.0; out[key + "_m"] = -50.0; continue
        X = z["t9_" + blk].astype(np.float32).mean(1)
        if key == "disap": s = ((X - DIS["mu"]) / DIS["sd"]) @ DIS["v"] - float(DIS["thr"])
        else: s = ((X - RD[f"{key}_mu"]) / RD[f"{key}_sd"]) @ RD[f"{key}_v"] - float(RD[f"{key}_thr"])
        out[key] = float(np.mean(s > 0)); out[key + "_m"] = float(np.clip(np.mean(s), -50, 50))
    z.close(); return out
comp = lambda sc, k: sc[k] + 1e-4 * sc[k + "_m"]              # risk, ties broken by the mean object score (< half a risk step)
S0 = {c: scores("s0", c) for c in clips}
missing = [c for c in clips if S0[c] is None]
if missing: raise SystemExit(f"{len(missing)} attempt-0 clips missing, e.g. {missing[:5]}")
rates = RJ["rates_rule_b"]; readers = ["scene", "frz", "diss", "both", "motion"] + (["disap"] if DIS is not None else [])
def q_hi(vals, rate):                                         # threshold flagging the top `rate` fraction (flag if value > thr)
    v = np.sort(np.asarray(vals))[::-1]; k = int(round(rate * len(v))); return float(v[k]) if k < len(v) else -np.inf
thr = {"a": {"scene": theta, "frz": float(RD["frz_median_risk"]) + 0.005, "diss": float(RD["diss_median_risk"]) + 0.005, "motion": tau},
       "b": {"scene": float(np.sort([S0[c]["s9"] for c in clips])[int(round(rates["scene"] * len(clips)))]),
             "frz": q_hi([comp(S0[c], "frz") for c in clips], rates["frz"]), "diss": q_hi([comp(S0[c], "diss") for c in clips], rates["diss"]),
             "motion": float(np.sort([S0[c]["motion"] for c in clips])[int(round(rates["motion"] * len(clips)))])}}
if DIS is not None:
    thr["a"]["disap"] = float(DIS["median_risk"]) + 0.005; thr["b"]["disap"] = q_hi([comp(S0[c], "disap") for c in clips], rates["diss"])
# rule a for the object readers: flag if risk > nuScenes median (the +0.005 keeps clips exactly at the median unflagged, as on nuScenes)
fq = sorted(comp(S0[c], "frz") for c in clips); dq = sorted(comp(S0[c], "diss") for c in clips)
best_u = min(np.linspace(0, 1, 401), key=lambda u: abs(np.mean([(comp(S0[c], "frz") > np.quantile(fq, u)) or (comp(S0[c], "diss") > np.quantile(dq, u)) for c in clips]) - rates["both"]))
thr["b"]["both"] = (float(np.quantile(fq, best_u)), float(np.quantile(dq, best_u)))
thr["a"]["both"] = (thr["a"]["frz"], thr["a"]["diss"])
def flag(sc, reader, rule):
    t = thr[rule][reader]
    if reader == "scene": return sc["s9"] < t
    if reader == "motion": return sc["motion"] < t
    if reader == "both": return (comp(sc, "frz") > t[0]) or (comp(sc, "diss") > t[1]) if rule == "b" else (sc["frz"] > t[0]) or (sc["diss"] > t[1])
    return (comp(sc, reader) > t) if rule == "b" else (sc[reader] > t)
perm = clips[:]; random.Random(7).shuffle(perm); pick = {c: ("s2" if random.Random(8 + c).random() < 0.55 else "s3") for c in clips}
rnd_rate = {r: rates["diss"] if r == "disap" else rates[r] for r in readers}
if a.stage == "flags":
    need = set()
    for rule in ("a", "b"):
        for r in readers: need |= {c for c in clips if flag(S0[c], r, rule)}
    need |= set(perm[:int(round(max(rnd_rate.values()) * len(clips)))])
    fr = {f"{r}|{rule}": float(np.mean([flag(S0[c], r, rule) for c in clips])) for r in readers for rule in ("a", "b")}
    print(f"{a.set}: attempt-0 flag rates {json.dumps({k: round(v, 3) for k, v in fr.items()})}")
    print(f"{a.set}: {len(need)} of {len(clips)} clips need seeds 2 and 3")
    json.dump({"need": sorted(need), "flag_rates": fr, "thr": {r: {k: v for k, v in t.items()} for r, t in thr.items()}, "readers": readers}, open(os.path.join(H, f"{a.set}_need.json"), "w"), indent=1)
else:
    S = {(s, c): (S0[c] if s == "s0" else scores(s, c)) for s in SEEDS for c in clips}
    rows, info = {}, {}
    rows["single attempt"] = {c: "s0" for c in clips}; info["single attempt"] = {"restarted": 0.0, "cost": 1.0}
    for rule in ("a", "b"):
        for r in readers:
            ch, cost = {}, []
            for c in clips:
                k = next((i for i, s in enumerate(SEEDS) if S[(s, c)] is not None and not flag(S[(s, c)], r, rule)), None)
                if k is None:
                    av = [s for s in SEEDS if S[(s, c)] is not None]
                    key = (lambda s: -S[(s, c)]["s9"]) if r == "scene" else (lambda s: -S[(s, c)]["motion"]) if r == "motion" else \
                          (lambda s: comp(S[(s, c)], "frz") + comp(S[(s, c)], "diss")) if r == "both" else (lambda s: comp(S[(s, c)], r))
                    ch[c] = min(av, key=key); cost.append(len(av) if r == "motion" else 0.36 * len(av) + 0.64)
                else:
                    ch[c] = SEEDS[k]; cost.append(k + 1 if r == "motion" else 0.36 * k + 1.0)
            nm = f"{r} reader, rule {rule}"; rows[nm] = ch; info[nm] = {"restarted": float(np.mean([ch[c] != "s0" for c in clips])), "cost": float(np.mean(cost)),
                                                                           "flag_rate_attempt0": float(np.mean([flag(S0[c], r, rule) for c in clips]))}
    for r in readers:
        n = int(round(rnd_rate[r] * len(clips))); chosen = set(perm[:n])
        nm = f"random restart, {r} rate"
        rows[nm] = {c: (pick[c] if c in chosen and S[(pick[c], c)] is not None else "s0") for c in clips}
        info[nm] = {"restarted": float(np.mean([rows[nm][c] != "s0" for c in clips])), "cost": float(np.mean([1.0 if rows[nm][c] == "s0" else (1.36 if rows[nm][c] == "s2" else 1.72) for c in clips]))}
    miss = sum(1 for c in clips for s in ("s2", "s3") if S[(s, c)] is None)
    print(f"{a.set}: {len(rows)} rows; clip-seeds missing (not needed by any row): {miss}")
    for k, v in info.items(): print(f"  {k:48s} restarted {v['restarted']:.2f} cost {v['cost']:.2f}x")
    json.dump({"rows": {k: {str(c): s for c, s in v.items()} for k, v in rows.items()}, "info": info, "scores": {f"{s}|{c}": v for (s, c), v in S.items() if v is not None}},
              open(os.path.join(H, f"{a.set}_rows.json"), "w"), indent=1)
    print("wrote", os.path.join(H, f"{a.set}_rows.json"))
