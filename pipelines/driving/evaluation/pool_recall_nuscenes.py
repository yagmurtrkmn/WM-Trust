"""Pool the full-set nuScenes sweeps: five families x three conditions, one row per arm."""
import glob, json, os

from wmtrust import paths
RES = str(paths.get("OUT_ROOT", "results"))
for cond in ("clear", "night", "rain"):
    print("\n##### %s" % cond)
    for fam in ("natk", "nnz", "nbot", "nmm", "ndf"):
        seen = {}
        for f in sorted(glob.glob(os.path.join(RES, "%s_%s_s*.json" % (fam, cond)))):
            for c in json.load(open(f)).get("clips", []):
                seen.setdefault(c["idx"], c)
        if not seen:
            print("  %-5s (none)" % fam); continue
        arms = {}
        for c in seen.values():
            for a, v in list(c["arms"].items()) + [("GT real", c["real"])]:
                r = arms.setdefault(a, {"gt": 0, "hit": 0, "p": [], "s": [], "l": []})
                r["gt"] += v["gt"]; r["hit"] += v["hit"]
                for k, kk in (("psnr", "p"), ("ssim", "s"), ("lpips", "l")):
                    if v.get(k) is not None: r[kk].append(v[k])
        print("  %-5s %4d clips" % (fam, len(seen)))
        for a, r in arms.items():
            m = lambda x, f="%.3f": (f % (sum(x) / len(x))) if x else "--"
            print("     %-46s recall %5.1f  psnr %-6s ssim %-6s lpips %-6s" % (
                a, 100.0 * r["hit"] / max(r["gt"], 1), m(r["p"], "%.2f"), m(r["s"]), m(r["l"])))
