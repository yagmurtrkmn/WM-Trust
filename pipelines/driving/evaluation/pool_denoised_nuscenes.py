"""Unrounded values and deltas from clean input for the nuScenes clean/CLIP/VAE + denoising rows."""
import glob, json

from wmtrust import paths
N = str(paths.get("OUT_ROOT", "nusc_results"))
R = str(paths.get("OUT_ROOT", "results"))
c = [x for f in sorted(glob.glob(f"{N}/ndcv_clear_s[0-7].json")) for x in json.load(open(f))["clips"]]
kk = {}
for f in sorted(glob.glob(f"{R}/natk_clear_s*.json"), key=lambda f: f.endswith("s308.json")):   # s308 = regenerated clip 308, read last
    for x in json.load(open(f))["clips"]:
        kk[x["idx"]] = x
k = list(kk.values())
def stats(rows, a):
    g = sum(x["arms"][a].get("gt", 0) for x in rows); h = sum(x["arms"][a].get("hit", 0) for x in rows)
    m = lambda q: sum(x["arms"][a][q] for x in rows) / len(rows)
    return {"recall": 100 * h / g, "psnr": m("psnr"), "ssim": m("ssim"), "lpips": m("lpips")}
print("natk arms:", sorted(k[0]["arms"]), len(k))
ref = stats(k, "clean"); ref["fvd"] = json.load(open(f"{R}/nfvd24_clean_959.json"))["fvd"]["fvd_i3d"]
print("published clean (natk):", {q: round(v, 4) for q, v in ref.items()})
print("ndcv clean:            ", {q: round(v, 4) for q, v in stats(c, "clean").items()})
arms = {"clean + den": ("clip attack, both defence: clean + N 1, sigma 0.1, denoiser", "clean_def"),
        "CLIP + den": ("clip attack, both defence: attacked + N 1, sigma 0.1, denoiser", "clip_def"),
        "VAE + den": ("vae attack, both defence: attacked + N 1, sigma 0.1, denoiser", "vae_def")}
for name, (a, f) in arms.items():
    s = stats(c, a); s["fvd"] = json.load(open(f"{R}/nfvd24_{f}.json"))["fvd"]["fvd_i3d"]
    print(name, " ".join(f"{q} {s[q]:.6f} (d {s[q] - ref[q]:+.6f})" for q in ("recall", "psnr", "ssim", "lpips", "fvd")))
