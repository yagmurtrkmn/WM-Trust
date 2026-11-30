"""FVD and motion ratio for the nuScenes clear arms: one nfvd24_<arm>.json per arm, and the
nmotion_<family>_s*.json shards pooled as a ratio of sums over clips (Eq. A.20), clips counted once."""
import collections, glob, json, os

from wmtrust import paths

RES = str(paths.get("OUT_ROOT", "results"))
print("== FVD (24 predicted frames, I3D)")
for f in sorted(glob.glob(RES + "/nfvd24_*.json")):
    r = json.load(open(f))
    print("  %-14s %-44s n %4d  fvd %7.1f" % (os.path.basename(f)[7:-5], r["arm"], r["n_clips"], r["fvd"]["fvd_i3d"]))
print("== motion ratio (ratio of sums) and dynamic degree (mean), by family")
for fam in ("natk", "nnz", "nbot", "nmm", "ndf"):
    seen = {}
    for f in sorted(glob.glob(RES + "/nmotion_%s_s*.json" % fam)):
        for c in json.load(open(f))["clips"]:
            seen.setdefault(c["idx"], c["v"])
    if not seen:
        print("  %-5s (none)" % fam); continue
    arms = collections.OrderedDict()
    for v in seen.values():
        for a, m in v.items():
            r = arms.setdefault(a, {"m": 0.0, "dd": []})
            r["m"] += m["motion"]; r["dd"].append(m["dynamic_degree"])
    real = arms["real"]["m"]
    print("  %-5s %4d clips" % (fam, len(seen)))
    for a, r in arms.items():
        print("     %-44s MR %.3f  DD %.2f" % (a, r["m"] / real, sum(r["dd"]) / len(r["dd"])))
