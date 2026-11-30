"""The held-out scene push table. Tracker columns from ho/trk_steer/part*.json with object_reader_auc_nuscenes.py's
definitions (per clip, then mean over clips); pixel, MR, recall and FVD columns from ho/nusc_steer_score.json; the none row is
checked against the existing held-out tables (nusc_score.json, nusc_tracker.json, row 'single attempt')."""
import glob, json, os
import numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho")); ARM = {"single attempt": "s0", "push (reader direction, alpha 5)": "steer_a5", "random push, same size": "steer_rnd5"}


def tracker(real, g):
    gated = [o for o in real if not o.startswith("_") and len(real[o]["alive"]) >= 13 and o in g]
    if not gated: return None
    stay = [o for o in gated if 24 in real[o]["alive"]]; diss = {o: (o in stay and not g[o]["survived"]) for o in gated}
    mov = [o for o in gated if real[o]["path"] > 1.0]; frz = [g[o]["path"] / real[o]["path"] < 0.4 for o in mov if not diss[o]]
    return {"frz": np.mean(frz) if frz else np.nan, "dis": np.mean([diss[o] for o in stay]) if stay else np.nan}


recs = [r for f in sorted(glob.glob(os.path.join(H, "trk_steer", "part*.json"))) for r in json.load(open(f)) if r.get("n_objects") and "videos" in r]
TR = {}
for k, s in ARM.items():
    tv = [tracker(r["videos"]["real"], r["videos"][s]) for r in recs if s in r["videos"]]; tv = [x for x in tv if x]
    TR[k] = {q: 100 * float(np.nanmean([x[q] for x in tv])) for q in ("frz", "dis")}; TR[k]["n_clips"] = len(tv)
SC = json.load(open(os.path.join(H, "nusc_steer_score.json")))
rows = {}
for k in ARM:
    m = SC["rows"][k]
    rows[k] = {"low_motion_clips_%": 100 * m["mr_frozen"], "MR": m["mr"], "frozen_objects_%": TR[k]["frz"], "dissolved_%": TR[k]["dis"], "recall_%": 100 * m["recall"],
               "LPIPS": m["lpips"], "FVD": m["fvd"], "PSNR": m["psnr"], "n_clips": SC["n"], "n_tracked": TR[k]["n_clips"]}
print(f"held-out nuScenes, {SC['n']} clips: low-motion clips (MR < 0.4) | MR | frozen objects | dissolved | recall | LPIPS | FVD | PSNR")
for k, r in rows.items():
    print(f"  {k:36s} {r['low_motion_clips_%']:5.1f} | {r['MR']:.3f} | {r['frozen_objects_%']:5.1f} | {r['dissolved_%']:5.1f} | {r['recall_%']:5.1f} | {r['LPIPS']:.3f} | {r['FVD']:6.1f} | {r['PSNR']:.2f}  (tracked {r['n_tracked']})")
old = json.load(open(os.path.join(H, "nusc_score.json")))["rows"]["single attempt"]; oldt = json.load(open(os.path.join(H, "nusc_tracker.json")))["rows"]["single attempt"]
chk = {"MR": (rows["single attempt"]["MR"], old["mr"]), "recall": (rows["single attempt"]["recall_%"] / 100, old["recall"]), "FVD": (rows["single attempt"]["FVD"], old["fvd"]),
       "LPIPS": (rows["single attempt"]["LPIPS"], old["lpips"]), "frozen objects": (rows["single attempt"]["frozen_objects_%"] / 100, oldt["frz"]), "dissolved": (rows["single attempt"]["dissolved_%"] / 100, oldt["dis"])}
print("none row vs the existing held-out tables (new / old):", {k: (round(a, 4), round(b, 4)) for k, (a, b) in chk.items()})
json.dump({"rows": rows, "none_row_check": chk}, open(os.path.join(H, "steer17_table.json"), "w"), indent=1)
