"""nuScenes held-out tracker columns per restart row and the frozen object readers' held-out AUC
on attempt 0 (labels from the tracker on s0, features from nusc_s0, readers from ho/readers.npz, never refit)."""
import glob, json, os, numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
T = {}
merged = {}
for f in sorted(glob.glob(os.path.join(H, "trk_part*.json"))) + sorted(glob.glob(os.path.join(H, "trk23_part*.json"))):
    for r in json.load(open(f)):
        if r.get("n_objects", 0) == 0 or "videos" not in r: continue
        if r["idx"] in merged: merged[r["idx"]]["videos"].update({k: v for k, v in r["videos"].items() if k != "real"})
        else: merged[r["idx"]] = r
recs = [merged[i] for i in sorted(merged)]
def tracker(real, g):
    gated = [o for o in real if not o.startswith("_") and len(real[o]["alive"]) >= 13 and o in g]
    if not gated: return None
    stay = [o for o in gated if 24 in real[o]["alive"]]; leave = [o for o in gated if real[o]["left"]]
    diss = {o: (o in stay and not g[o]["survived"]) for o in gated}; mov = [o for o in gated if real[o]["path"] > 1.0]
    frz = [g[o]["path"] / real[o]["path"] < 0.4 for o in mov if not diss[o]]
    return {"frz": np.mean(frz) if frz else np.nan, "dis": np.mean([diss[o] for o in stay]) if stay else np.nan,
            "lb": np.mean([24 in g[o]["alive"] for o in leave]) if leave else np.nan, "surv": np.mean([len(g[o]["alive"]) / 25 for o in gated])}
for r in recs:
    for s in ("real", "s0", "s2", "s3"):
        if s in r["videos"]: T[(s, r["idx"])] = tracker(r["videos"]["real"], r["videos"][s])
RW = json.load(open(os.path.join(H, "nusc_rows.json")))
out = {}
for k, v in RW["rows"].items():
    tv = [T[(s, int(c))] for c, s in v.items() if T.get((s, int(c)))]
    out[k] = {q: float(np.nanmean([x[q] for x in tv])) for q in ("frz", "dis", "lb", "surv")}; out[k]["n_clips"] = len(tv)
tv = [T[("real", r["idx"])] for r in recs if T.get(("real", r["idx"]))]
out["real video"] = {q: float(np.nanmean([x[q] for x in tv])) for q in ("frz", "dis", "lb", "surv")}
RD = np.load(paths.get("READER_DIR", "readers.npz")); auc = {}
for key, blk in (("frz", "out8"), ("diss", "out6")):
    s_, y_ = [], []
    for r in recs:
        f = os.path.join(H, "nusc_s0", "clip%05d.npz" % r["idx"])
        z = np.load(f); m = json.loads(str(z["meta"]))
        if m["n_objects"] == 0: z.close(); continue
        X = z["t9_" + blk].astype(np.float32).mean(1); z.close()
        sc = ((X - RD[f"{key}_mu"]) / RD[f"{key}_sd"]) @ RD[f"{key}_v"]
        real, g = r["videos"]["real"], r["videos"]["s0"]
        for oid, rv in real.items():
            if oid.startswith("_") or len(rv["alive"]) < 13 or oid not in g: continue
            j = int(oid) - 1; o = g[oid]; stay = 24 in rv["alive"]; diss = bool(stay and not o["survived"])
            lab = (diss if stay else None) if key == "diss" else ((o["path"] / rv["path"] < 0.4) if (rv["path"] > 1.0 and not diss) else None)
            if lab is None or j >= len(sc): continue
            s_.append(float(sc[j])); y_.append(bool(lab))
    s_, y_ = np.array(s_), np.array(y_); p, n = s_[y_], s_[~y_]
    auc[key] = {"auc": float(np.mean([(a > b) + 0.5 * (a == b) for a in p for b in n])) if len(p) and len(n) else None, "n": int(len(y_)), "pos": int(y_.sum())}
    print(f"held-out nuScenes, frozen {key} reader ({blk}) AUC on attempt 0: {auc[key]['auc']:.3f} ({auc[key]['pos']} positive of {auc[key]['n']})")
for k, v in out.items(): print(f"  {k:48s} frozen {v['frz']:.3f} dissolved {v['dis']:.3f} left-behind {v['lb']:.3f} survival {v['surv']:.3f}")
json.dump({"rows": out, "auc": auc}, open(os.path.join(H, "nusc_tracker.json"), "w"), indent=1)
