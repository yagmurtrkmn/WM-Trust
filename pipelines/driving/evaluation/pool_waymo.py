"""Pool every sweep shard of a run family into one row per arm, split by condition.

Recall is a ratio of sums over clips; PSNR, SSIM and LPIPS are per-clip means. Clips that appear
in more than one shard are counted once.
"""
import glob, json, os

from wmtrust import paths

RES = str(paths.get("OUT_ROOT", "results"))
MAN = {}


def conds(manifest):
    if manifest not in MAN:
        m = json.load(open(manifest))
        m = m if isinstance(m, list) else m.get("clips", m)
        MAN[manifest] = [c.get("condition", "?") for c in m]
    return MAN[manifest]


def family(pat, manifest=None, want=None):
    files = sorted(glob.glob(os.path.join(RES, pat)))
    if not files:
        return
    seen, rows, man = {}, {}, None
    for f in files:
        d = json.load(open(f))
        man = d.get("clip_manifest") or manifest
        for c in d.get("clips", []):
            i = c["idx"]
            if i in seen:
                continue
            seen[i] = c
    cc = conds(manifest) if manifest else None
    print("\n### %s  -- %d clips, combine=%s, defend=%s"
          % (pat, len(seen), d.get("attack_combine"), d.get("defend")))
    groups = {}
    for i, c in seen.items():
        g = cc[i] if cc and i < len(cc) else "all"
        if want and g != want:
            continue
        groups.setdefault(g, []).append(c)
    for g, cs in sorted(groups.items()):
        arms = {}
        for c in cs:
            for a, v in list(c["arms"].items()) + [("GT real", c["real"])]:
                r = arms.setdefault(a, {"gt": 0, "hit": 0, "p": [], "s": [], "l": []})
                r["gt"] += v["gt"]; r["hit"] += v["hit"]
                for k, kk in (("psnr", "p"), ("ssim", "s"), ("lpips", "l")):
                    if v.get(k) is not None:
                        r[kk].append(v[k])
        print("  [%s] %d clips" % (g, len(cs)))
        for a, r in arms.items():
            m = lambda x: ("%.3f" % (sum(x) / len(x))) if x else "--"
            print("    %-46s recall %5.1f   psnr %-7s ssim %-7s lpips %-7s"
                  % (a, 100.0 * r["hit"] / max(r["gt"], 1),
                     ("%.2f" % (sum(r["p"]) / len(r["p"]))) if r["p"] else "--",
                     m(r["s"]), m(r["l"])))


W = str(paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json"))
MD = str(paths.get("MANIFEST_DIR"))
for pat, man, want in [("atk_wall_s*.json", W, None), ("nz_wall_s*.json", W, None),
                       ("mm_wall_s*.json", W, None), ("defboth_wall_s*.json", W, None),
                       ("dcv_wall_s*.json", W, None),
                       ("ndef_clear_s*.json", MD + "/manifest_clear_btb.json", None),
                       ("ndef_rain_s*.json", MD + "/manifest_rain_btb.json", None)]:
    try:
        family(pat, man, want)
    except Exception as e:
        print("\n### %s -- ERROR: %s" % (pat, e))
