"""Frozen readers for the held-out runs: freeze (out8) and dissolve (out6) directions trained on all 123
nuScenes test clips' attempt-0 tracker labels; nuScenes attempt-0 median clip risks (rule a); own-motion tau; scene reader constants."""
import glob, json, os, numpy as np

from wmtrust import paths
R = str(paths.get("OUT_ROOT", "repe"))
lab = {}
for f in sorted(glob.glob(os.path.join(R, "persist", "rep*.json"))):
    for r in json.load(open(f)):
        if r.get("n_objects", 0) == 0 or "videos" not in r: continue
        real, g = r["videos"]["real"], r["videos"]["attempt0"]
        for oid, rv in real.items():
            if oid.startswith("_") or len(rv["alive"]) < 13 or oid not in g: continue
            o = g[oid]; stay = 24 in rv["alive"]; diss = bool(stay and not o["survived"])
            frz = bool(o["path"] / rv["path"] < 0.4) if (rv["path"] > 1.0 and not diss) else None
            lab[(r["idx"], int(oid) - 1)] = {"diss": diss if stay else None, "frz": frz}
feat, nobj = {}, {}
for f in sorted(glob.glob(os.path.join(R, "objdump", "clip*.npz"))):
    z = np.load(f); m = json.loads(str(z["meta"]))
    if m.get("n_objects", 0) == 0: z.close(); continue
    nobj[m["idx"]] = m["n_objects"]
    for b in ("out6", "out8"):
        a = z["t9_" + b].astype(np.float32).mean(1)
        for j in range(a.shape[0]): feat[(b, m["idx"], j)] = a[j]
    z.close()
out = {}
for b, key in (("out8", "frz"), ("out6", "diss")):
    X, Y = [], []
    for (c, j), L in lab.items():
        if L[key] is None or (b, c, j) not in feat: continue
        X.append(feat[(b, c, j)]); Y.append(L[key])
    X = np.array(X); Y = np.array(Y, bool); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
    v = Z[Y].mean(0) - Z[~Y].mean(0); v /= np.linalg.norm(v); thr = float(((Z[Y] @ v).mean() + (Z[~Y] @ v).mean()) / 2)
    risk = []
    for c in sorted(nobj):
        s = [float(((feat[(b, c, j)] - mu) / sd) @ v) - thr for j in range(nobj[c]) if (b, c, j) in feat]
        risk.append(float(np.mean([x > 0 for x in s])) if s else 0.0)
    out[key] = {"block": b, "v": v, "mu": mu, "sd": sd, "thr": thr, "median_risk": float(np.median(risk)), "n_train": int(len(Y)), "n_pos": int(Y.sum()), "risks_nusc": risk}
    print(f"{key} reader ({b}): trained on {len(Y)} objects ({int(Y.sum())} positive), nuScenes attempt-0 median clip risk {np.median(risk):.3f}, risk > median in {np.mean(np.array(risk) > np.median(risk)):.2f} of {len(risk)} clips")
fr, di = np.array(out["frz"]["risks_nusc"]), np.array(out["diss"]["risks_nusc"])
print(f"freeze + dissolve rule (a): restart unless both <= median -> {np.mean((fr > out['frz']['median_risk']) | (di > out['diss']['median_risk'])):.2f} of clips flagged at attempt 0")
gm = [json.loads(str(np.load(f)["meta"]))["gen_motion"] for f in sorted(glob.glob(os.path.join(R, "gen_nusc", "clip*.npz")))]
tau = float(np.median(gm)); C = json.load(open(str(paths.get("MANIFEST_DIR", "probing", "pilot_constants.json"))))
print(f"own-motion tau = median gen motion of {len(gm)} nuScenes attempt-0 videos = {tau:.5f}; scene theta {C['theta_step9']:.3f}")
np.savez(os.path.join(R, "ho", "readers.npz"), **{f"{k}_{f}": np.asarray(out[k][f]) for k in out for f in ("v", "mu", "sd", "thr", "median_risk")},
         tau=tau, theta=C["theta_step9"])
json.dump({"frz": {k: out["frz"][k] for k in ("block", "thr", "median_risk", "n_train", "n_pos")}, "diss": {k: out["diss"][k] for k in ("block", "thr", "median_risk", "n_train", "n_pos")},
           "tau": tau, "theta": C["theta_step9"], "rates_rule_b": {"scene": 0.21, "frz": 0.26, "diss": 0.24, "both": 0.34, "motion": 0.50}}, open(os.path.join(R, "ho", "readers.json"), "w"), indent=1)
print("wrote ho/readers.npz and ho/readers.json")
