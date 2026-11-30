"""Waymo held-out: frozen object readers' AUC on attempt 0 (labels from the SAM 3 tracker on real + s0, same rules as
object_reader_auc_nuscenes.py; readers from ho/readers.npz, never refit). Writes ho/waymo_tracker.json."""
import glob, json, os, numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
recs = {}
for f in sorted(glob.glob(os.path.join(H, "wtrk_part*.json"))):
    for r in json.load(open(f)):
        if r.get("n_objects", 0) and "videos" in r: recs[r["idx"]] = r
RD = np.load(paths.get("READER_DIR", "readers.npz")); auc = {}; rates = {"real": [], "s0": []}
for r in recs.values():
    real = r["videos"]["real"]
    for name in ("real", "s0"):
        g = r["videos"].get(name)
        if not g: continue
        gated = [o for o in real if not o.startswith("_") and len(real[o]["alive"]) >= 13 and o in g]
        stay = [o for o in gated if 24 in real[o]["alive"]]
        diss = {o: (o in stay and not g[o]["survived"]) for o in gated}
        mov = [o for o in gated if real[o]["path"] > 1.0]
        rates[name].append((sum(diss[o] for o in stay), len(stay), sum(g[o]["path"] / real[o]["path"] < 0.4 for o in mov if not diss[o]), len([o for o in mov if not diss[o]])))
for key, blk in (("frz", "out8"), ("diss", "out6")):
    s_, y_ = [], []
    for c, r in recs.items():
        z = np.load(os.path.join(H, "waymo_s0", "clip%05d.npz" % c)); m = json.loads(str(z["meta"]))
        if m["n_objects"] == 0: z.close(); continue
        X = z["t9_" + blk].astype(np.float32).mean(1); z.close()
        sc = ((X - RD[f"{key}_mu"]) / RD[f"{key}_sd"]) @ RD[f"{key}_v"]
        real, g = r["videos"]["real"], r["videos"].get("s0", {})
        for oid, rv in real.items():
            if oid.startswith("_") or len(rv["alive"]) < 13 or oid not in g: continue
            j = int(oid) - 1; o = g[oid]; stay = 24 in rv["alive"]; dz = bool(stay and not o["survived"])
            lab = (dz if stay else None) if key == "diss" else ((o["path"] / rv["path"] < 0.4) if (rv["path"] > 1.0 and not dz) else None)
            if lab is None or j >= len(sc): continue
            s_.append(float(sc[j])); y_.append(bool(lab))
    s_, y_ = np.array(s_), np.array(y_); p, n = s_[y_], s_[~y_]
    auc[key] = {"auc": float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n])) if len(p) and len(n) else None, "n": int(len(y_)), "pos": int(y_.sum())}
    print(f"Waymo held-out, frozen {key} reader ({blk}) AUC on attempt 0: {auc[key]['auc']} ({auc[key]['pos']} positive of {auc[key]['n']})")
out = {"auc": auc, "n_clips": len(recs)}
for name, v in rates.items():
    if v:
        d, ds, f, fs = (sum(x[i] for x in v) for i in range(4))
        out[name] = {"dissolved": d / max(ds, 1), "frozen": f / max(fs, 1)}; print(f"  {name}: dissolved {d / max(ds, 1):.3f}, frozen {f / max(fs, 1):.3f}")
json.dump(out, open(os.path.join(H, "waymo_tracker.json"), "w"), indent=1); print("wrote waymo_tracker.json")
