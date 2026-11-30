"""Flagged CLIP push table: none, gated U-Net, gated CLIP 2x / 3x on the 150 held-out clips. Pixel, MR, recall, FVD from
ho/nusc_steer26_score.json; tracker columns per clip (as in table_push_every_clip.py): flagged clips from ho/trk26/part*.json, the rest
from the every-clip run's s0 records (ho/trk_steer/part[0-3].json); still clips > 2x real motion from the stored metas."""
import glob, json
import numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho")); O = str(paths.get("OUT_ROOT", "repe", "inpush19"))
RW = json.load(open(f"{H}/steer26_rows.json"))["rows"]; clips = sorted(int(c) for c in RW["single attempt"])
gate = {int(c) for c, s in RW["flagged CLIP 3x"].items() if s != "s0"}


def tracker(real, g):
    gated = [o for o in real if not o.startswith("_") and len(real[o]["alive"]) >= 13 and o in g]
    if not gated: return None
    stay = [o for o in gated if 24 in real[o]["alive"]]; diss = {o: (o in stay and not g[o]["survived"]) for o in gated}
    mov = [o for o in gated if real[o]["path"] > 1.0]; frz = [g[o]["path"] / real[o]["path"] < 0.4 for o in mov if not diss[o]]
    return {"frz": np.mean(frz) if frz else np.nan, "dis": np.mean([diss[o] for o in stay]) if stay else np.nan}


old = {r["idx"]: r for f in sorted(glob.glob(f"{H}/trk_steer/part[0-3].json")) for r in json.load(open(f)) if r.get("n_objects") and "videos" in r}
new = {r["idx"]: r for f in sorted(glob.glob(f"{H}/trk26/part*.json")) for r in json.load(open(f)) if r.get("n_objects") and "videos" in r}
ARM = {"single attempt": None, "flagged push, rule b": ("old", "steer_a5"), "flagged CLIP 2x": ("new", "clip2"), "flagged CLIP 3x": ("new", "clip3")}
SC = json.load(open(f"{H}/nusc_steer26_score.json"))


def meta(store, c):
    p = f"{H}/{store}/clip{c:05d}.npz"; z = np.load(p); m = json.loads(str(z["meta"])); z.close(); return m


ids = clips; q = float(np.percentile([meta("nusc_s0", c)["real_motion"] for c in ids], 25)); still = [c for c in ids if meta("nusc_s0", c)["real_motion"] < q]
out = {}
print(f"150 held-out clips, gate opens on {len(gate)}; still clips {len(still)} (real motion < {q:.4f})")
print("row | low-motion % | MR | frozen obj % | dissolved % | recall % | LPIPS | FVD | PSNR | still > 2x real")
for k, how in ARM.items():
    tv = []
    for c in clips:
        if how is None or c not in gate: rec, arm = old.get(c), "s0"
        else: rec, arm = (old.get(c), how[1]) if how[0] == "old" else (new.get(c), how[1])
        if rec and arm in rec["videos"]: tv.append(tracker(rec["videos"]["real"], rec["videos"][arm]))
    tv = [x for x in tv if x]
    s = RW[k]; ms = {c: meta(f"nusc_{s[str(c)]}" if s[str(c)] != "s0" else "nusc_s0", c) for c in still}
    m = SC["rows"][k]
    out[k] = {"lowmot": 100 * m["mr_frozen"], "MR": m["mr"], "frz": 100 * float(np.nanmean([x["frz"] for x in tv])), "dis": 100 * float(np.nanmean([x["dis"] for x in tv])),
              "recall": 100 * m["recall"], "lpips": m["lpips"], "fvd": m["fvd"], "psnr": m["psnr"], "still_over2": sum(ms[c]["mr"] > 2 for c in still), "n_tracked": len(tv)}
    x = out[k]
    print(f"{k:22s} {x['lowmot']:5.1f} | {x['MR']:.3f} | {x['frz']:5.1f} | {x['dis']:5.1f} | {x['recall']:5.1f} | {x['lpips']:.3f} | {x['fvd']:6.1f} | {x['psnr']:.2f} | {x['still_over2']}/{len(still)}  (tracked {x['n_tracked']})")
print("check vs section 18 gated U-Net: low-motion 1.3, FVD 348.5, frozen 26.9, dissolved 22.9; none: 14.7, 285.4, 33.6, 20.4")
json.dump(out, open(f"{H}/steer26_table.json", "w"), indent=1)
