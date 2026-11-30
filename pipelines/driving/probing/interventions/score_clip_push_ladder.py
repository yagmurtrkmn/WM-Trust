"""Scoring of the CLIP push strengths and dose ladder: per arm, (A) frozen clips unfrozen (MR >= 0.4) and MR ratio of sums, (B) nearly still clips with
generated motion > 2x real and generated/real ratio of sums, (C) mean |MR change| vs none; all clips: LPIPS, PSNR vs real (frames
1-24) and FVD (I3D cd-fvd, frames 1-24, reported only). Gated CLIP row: clip1 on the clips flagged by rule b, none elsewhere.
  python score_clip_push_ladder.py
"""
import io, json, os, sys, time
import numpy as np
from PIL import Image

from wmtrust import paths
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = str(paths.get("OUT_ROOT", "repe")); O = f"{R}/inpush19"
sys.path.insert(0, D); sys.path.insert(0, os.path.join(D, "core"))
import torch
from dataset_adapters import load_vista_frame
from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve
from wmtrust.metrics.video import CDFVD_MODELS, cdfvd_scores_batched, fvd_batch
ARMS = ["none", "clip1", "clip2", "clip3", "clip5", "cliprnd", "cliprnd5", "vae025", "vae05", "vae1", "vae3", "vaernd05", "vaernd"]
RND = {"clip1": "cliprnd", "clip2": "cliprnd", "clip3": "cliprnd", "clip5": "cliprnd5", "vae025": "vaernd05", "vae05": "vaernd05", "vae1": "vaernd", "vae3": "vaernd"}
C = json.load(open(f"{O}/choice.json")); clips = C["clips"]; SA, SB, SC = C["A"], C["B"], C["C"]
gate = {int(c) for c, s in json.load(open(f"{R}/ho/steer17g_rows.json"))["rows"]["flagged push, rule b"].items() if s != "s0"}
man = json.load(open(str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))))


def gen(arm, c):
    z = np.load(f"{O}/{arm}/clip{c:05d}.npz"); m = json.loads(str(z["meta"]))
    f = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)]); z.close(); return f, m


def real(c): return np.stack([np.asarray(load_vista_frame(os.path.join(str(paths.get("DATA_ROOT", "nuscenes")), f))) for f in man[c]["frames"][:25]])


lp = lpips_model(); M, PX = {}, {}; t0 = time.time()
for c in clips:
    rv = real(c)
    for arm in ARMS:
        v, m = gen(arm, c); M[(arm, c)] = m
        PX[(arm, c)] = {"lpips": float(np.mean(lpips_curve(lp, rv[1:], v[1:]))), "psnr": float(np.mean(psnr_curve(rv[1:], v[1:])))}
print(f"pixels done, {time.time() - t0:.0f} s", flush=True)
A0 = {c: M[("none", c)]["mr"] for c in clips}
print("none reproduces stored s0 MR: max |diff|", round(max(abs(M[("none", c)]["mr"] - M[("none", c)]["s0_mr"]) for c in clips), 4), flush=True)
rows = {arm: {c: arm for c in clips} for arm in ARMS}; rows["clip1 flagged (rule b)"] = {c: "clip1" if c in gate else "none" for c in clips}
models = tuple(m for m in CDFVD_MODELS if m[0] == "i3d"); dev = "cuda" if torch.cuda.is_available() else "cpu"


def side(get):
    def factory():
        for s in range(0, len(clips), 8): yield fvd_batch([get(c)[1:25] for c in clips[s:s + 8]])
    return factory


out = {}
print(f"{len(clips)} clips: A frozen {len(SA)}, B nearly still {len(SB)}, C good {len(SC)}; gate opens on {len(gate & set(clips))} of them")
print("row | A unfrozen (MR>=0.4) | A MR | B >2x real | B gen/real | C mean |dMR| | LPIPS | PSNR | FVD")
for k, ch in rows.items():
    mm = lambda c: M[(ch[c], c)]
    r = {"A_unfrozen": sum(mm(c)["mr"] >= 0.4 for c in SA), "A_mr": sum(mm(c)["gen_motion"] for c in SA) / sum(mm(c)["real_motion"] for c in SA),
         "B_over2": sum(mm(c)["mr"] > 2 for c in SB), "B_ratio": sum(mm(c)["gen_motion"] for c in SB) / sum(mm(c)["real_motion"] for c in SB),
         "C_dmr": float(np.mean([abs(mm(c)["mr"] - A0[c]) for c in SC])),
         "lpips": float(np.mean([PX[(ch[c], c)]["lpips"] for c in clips])), "psnr": float(np.mean([PX[(ch[c], c)]["psnr"] for c in clips]))}
    r["fvd"] = float(cdfvd_scores_batched(side(real), side(lambda c, ch=ch: gen(ch[c], c)[0]), n_real=len(clips), n_fake=len(clips), device=dev, models=models)["fvd_i3d"])
    out[k] = r
    print(f"{k:24s} {r['A_unfrozen']:2d}/{len(SA)} | {r['A_mr']:.3f} | {r['B_over2']:2d}/{len(SB)} | {r['B_ratio']:.2f} | {r['C_dmr']:.3f} | {r['lpips']:.3f} | {r['psnr']:.2f} | {r['fvd']:.1f}", flush=True)
bar = {}
for arm, rn in RND.items():
    x, rr, n = out[arm], out[rn], out["none"]
    bar[arm] = bool(x["A_unfrozen"] >= rr["A_unfrozen"] + 5 and x["B_over2"] <= rr["B_over2"] + 2 and x["C_dmr"] <= 0.10 and x["lpips"] <= n["lpips"] + 0.01)
    print(f"bar {arm} vs {rn}: {'MET' if bar[arm] else 'not met'}")
out["bar"] = bar
json.dump(out, open(f"{O}/score22.json", "w"), indent=1); print("wrote", f"{O}/score22.json")
