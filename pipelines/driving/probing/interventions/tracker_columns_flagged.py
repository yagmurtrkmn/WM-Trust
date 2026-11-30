"""Missing columns for the steering table: tracker frozen/dissolved for the flagged rows and still clips > 2x real
for the gated and restart rows; same definitions as table_flagged_clip_push.py (CPU, stored files only)."""
import glob, json
import numpy as np

from wmtrust import paths
H = str(paths.get("OUT_ROOT", "repe", "ho"))
old = {r["idx"]: r for f in sorted(glob.glob(f"{H}/trk_steer/part[0-3].json")) for r in json.load(open(f)) if r.get("n_objects") and "videos" in r}


def tracker(real, g):
    gated = [o for o in real if not o.startswith("_") and len(real[o]["alive"]) >= 13 and o in g]
    if not gated: return None
    stay = [o for o in gated if 24 in real[o]["alive"]]; diss = {o: (o in stay and not g[o]["survived"]) for o in gated}
    mov = [o for o in gated if real[o]["path"] > 1.0]; frz = [g[o]["path"] / real[o]["path"] < 0.4 for o in mov if not diss[o]]
    return {"frz": np.mean(frz) if frz else np.nan, "dis": np.mean([diss[o] for o in stay]) if stay else np.nan}


def meta(store, c):
    z = np.load(f"{H}/{store}/clip{c:05d}.npz"); m = json.loads(str(z["meta"])); z.close(); return m


g17 = json.load(open(f"{H}/steer17g_rows.json"))["rows"]; clips = sorted(int(c) for c in g17["single attempt"])
q = float(np.percentile([meta("nusc_s0", c)["real_motion"] for c in clips], 25)); still = [c for c in clips if meta("nusc_s0", c)["real_motion"] < q]
print(f"still clips {len(still)} (real motion < {q:.4f})")
for k, s in g17.items():
    tv = [tracker(old[c]["videos"]["real"], old[c]["videos"][s[str(c)]]) for c in clips if c in old and s[str(c)] in old[c]["videos"]]
    tv = [x for x in tv if x]
    st = sum(meta("nusc_s0" if s[str(c)] == "s0" else f"nusc_{s[str(c)]}", c)["mr"] > 2 for c in still)
    print(f"{k:32s} frozen {100*np.nanmean([x['frz'] for x in tv]):5.1f} dissolved {100*np.nanmean([x['dis'] for x in tv]):5.1f} still>2x {st}/{len(still)} (tracked {len(tv)})")
rr = json.load(open(f"{H}/nusc_rows.json"))
rows = rr["rows"] if "rows" in rr else rr
for k in ("single attempt", "scene reader, rule b", "random restart, scene rate"):
    s = rows[k]; st = 0
    for c in still:
        v = s[str(c)] if str(c) in s else s[c]
        st += meta("nusc_s0" if v in ("s0", 0, "0") else (f"nusc_{v}" if isinstance(v, str) else f"nusc_s{v}"), c)["mr"] > 2
    print(f"{k:42s} still>2x {st}/{len(still)}  (stores {sorted(set(map(str, s.values())))})")
