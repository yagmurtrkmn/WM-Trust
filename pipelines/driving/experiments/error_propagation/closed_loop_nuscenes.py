"""Closed-loop error propagation on nuScenes clear scenes, the counterpart of closed_loop_waymo.py (Waymo).

Rounds are cut by frame index, not by seconds: the camera runs at 12 Hz and Vista treats it as 10 Hz, as in the
published runs, so a round is 25 consecutive CAM_FRONT frames (2.0 s of real time) and round h+1 starts at
frame 24h. Frames come from the devkit's sample_data `next` chain, which stays inside the scene. A scene is used
only if (i) its first manifest clip is exactly the first 25 frames of the chain (the published clip), (ii) the
chain holds 24*R+1 frames, (iii) every round's 24 steps span at most 2.4 s, the range of the published clips (2.00-2.40 s); single
steps alternate 0.05/0.1 s, so they are not checked one by one), (iv) every frame is on disk. Boxes exist on
keyframes only, so recall is scored on the keyframes of each round. Open-loop rounds that coincide with a
published clip use its seed and are checked against its stored video.

  python closed_loop_nuscenes.py --rounds 5 --start 0 --limit 14 --save_frames DIR --out shard.json   (--dry: selection only)
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (D, os.path.join(D, "core"), os.path.join(D, "defence")):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse, io, json, time
import numpy as np

from wmtrust import paths

MAN = str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))
ROOT = str(paths.get("DATA_ROOT", "nuscenes"))
PUB = str(paths.get("OUT_ROOT", "nusc_results", "natk_frames_clear", "clean"))
MAX_SPAN = 2.4

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--nuscenes_version", default="v1.0-trainval")
ap.add_argument("--vista_dir", default=str(paths.get("VISTA_DIR")))
ap.add_argument("--save_frames", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
R, NF = a.rounds, 24 * a.rounds + 1

import eval_pipeline as ep
ep._NUSC_VERSION = a.nuscenes_version
man = ep.use_manifest(MAN)
nusc = ep.get_nusc(ROOT)
cf = {sd["filename"]: sd for sd in nusc.sample_data if sd["channel"] == "CAM_FRONT"}
missing = sum(1 for c in man if c["frames"][0] not in cf)
assert missing == 0, f"{missing} manifest clips not in {a.nuscenes_version}: wrong version?"


def scene_of(sd):
    return nusc.get("sample", sd["sample_token"])["scene_token"]


first = {}
for i, c in enumerate(man):
    sd = cf[c["frames"][0]]
    sc = scene_of(sd)
    if sc not in first or sd["timestamp"] < cf[man[first[sc]]["frames"][0]]["timestamp"]:
        first[sc] = i
reasons, scenes = {"short": 0, "misaligned": 0, "span": 0, "missing": 0}, []
for sc, i in sorted(first.items(), key=lambda kv: kv[1]):
    ch = [cf[man[i]["frames"][0]]]
    while len(ch) < NF and ch[-1]["next"]:
        ch.append(nusc.get("sample_data", ch[-1]["next"]))
    if len(ch) < NF:
        reasons["short"] += 1; continue
    if [s["filename"] for s in ch[:25]] != man[i]["frames"][:25]:
        reasons["misaligned"] += 1; continue
    ts = [s["timestamp"] for s in ch]
    span = [(ts[24 * h + 24] - ts[24 * h]) / 1e6 for h in range(R)]
    if max(span) > MAX_SPAN:
        reasons["span"] += 1; continue
    if not all(os.path.exists(os.path.join(ROOT, s["filename"])) for s in ch):
        reasons["missing"] += 1; continue
    scenes.append({"scene": sc, "clip": i, "frames": [s["filename"] for s in ch], "span_s": span})
print(f"{len(scenes)} of {len(first)} clear scenes usable for {R} rounds; dropped {reasons}", flush=True)
fidx = {tuple(c["frames"][:25]): j for j, c in enumerate(man)}
sel = list(enumerate(scenes))[a.start:]
if a.limit:
    sel = sel[:a.limit]
if a.dry:
    for slot, s in sel[:3]:
        rr = [s["frames"][24 * h:24 * h + 25] for h in range(R)]
        print(f"slot {slot} clip {s['clip']}: rounds matching a published clip {[fidx.get(tuple(r)) for r in rr]}")
    sys.exit()
assert a.save_frames and a.out

import torch
from PIL import Image
from metrics import _sam3_detect_batch
from smooth_generate import load_img
from wmtrust.metrics.detection import match_ctr
from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

model, sampler = ep.init_vista(a.vista_dir, False)
lp = lpips_model()


def u8(v):
    return (v.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def to_cond(img):
    return (torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).cuda()


def save(arm, k, frames):
    d = os.path.join(a.save_frames, arm); os.makedirs(d, exist_ok=True)
    blob = {}
    for t, f in enumerate(frames):
        b = io.BytesIO(); Image.fromarray(f).save(b, format="PNG")      # lossless; readers open it through PIL as before
        blob["f%02d" % t] = np.frombuffer(b.getvalue(), dtype=np.uint8)
    np.savez(os.path.join(d, "clip%05d.npz" % k), **blob)


def stats(real, pred):
    r, p = real.astype(np.float64), pred.astype(np.float64)
    return {"mse": float(np.mean((r - p) ** 2)), "psnr": float(np.mean(psnr_curve(real, pred))),
            "ssim": float(np.mean(ssim_curve(real, pred))), "lpips": float(np.mean(lpips_curve(lp, real, pred)))}


out = {"rounds": R, "manifest": MAN, "version": a.nuscenes_version, "scenes_usable": len(scenes), "dropped": reasons, "clips": []}
for slot, s in sel:
    t0 = time.time()
    rf = [s["frames"][24 * h:24 * h + 25] for h in range(R)]
    pubj = [fidx.get(tuple(r)) for r in rf]                   # published clip index of each round, if any
    seeds = [1000 + j if j is not None else 1000 + s["clip"] + 100000 * h for h, j in enumerate(pubj)]
    real = [u8(torch.stack([(load_img(os.path.join(ROOT, p), device="cpu") + 1) / 2 for p in r])) for r in rf]
    closed, opened = [], [None]
    for h in range(R):
        cond = to_cond(real[0][0]) if h == 0 else to_cond(closed[h - 1][24])
        closed.append(u8(ep.run_vista_one_round(model, sampler, a.vista_dir, cond, sample_seed=seeds[h]).cpu()))
        save(f"closed_r{h + 1}", slot * R + h, closed[h])
        if h:
            opened.append(u8(ep.run_vista_one_round(model, sampler, a.vista_dir, to_cond(real[h][0]), sample_seed=seeds[h]).cpu()))
            save(f"open_r{h + 1}", slot * R + h, opened[h])
    opened[0] = closed[0]
    torch.cuda.empty_cache()

    gt = [ep.get_aligned_real_gt(nusc, r, 1024, 576) for r in rf]
    kf = [[t for t in sorted(g) if t > 0] for g in gt]
    batch, tag = [], []
    for h in range(R):
        for t in kf[h]:
            for name, v in (("real", real[h]), ("closed", closed[h]), ("open", opened[h])):
                if name == "open" and h == 0:
                    continue
                batch.append(v[t]); tag.append((name, h, t))
        batch.append(real[h][0]); tag.append(("start", h, 0))
    dets = _sam3_detect_batch(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0,
                              conf=0.5, nms_iou=0.5, timeout=21600)
    det = dict(zip(tag, dets))
    rounds = []
    for h in range(R):
        arms = {"closed": closed[h], "open": opened[h], "frozen_x0": np.repeat(real[0][:1], 25, axis=0),
                "frozen_start": np.repeat(real[h][:1], 25, axis=0)}
        row = {"round": h + 1, "frames": rf[h], "span_s": s["span_s"][h], "published_clip": pubj[h], "seed": seeds[h],
               "keyframes": kf[h], "arms": {}}
        for name, v in arms.items():
            src = {"closed": "closed", "open": "closed" if h == 0 else "open"}.get(name)
            g = hit = 0
            for t in kf[h]:
                boxes = det[(src, h, t)] if src else det[("start", 0 if name == "frozen_x0" else h, 0)]
                g += len(gt[h][t]); hit += match_ctr(gt[h][t], boxes)
            row["arms"][name] = {**stats(real[h][1:], v[1:]), "gt": g, "hit": hit}
        row["arms"]["real"] = {"gt": sum(len(gt[h][t]) for t in kf[h]),
                               "hit": sum(match_ctr(gt[h][t], det[("real", h, t)]) for t in kf[h])}
        if h:
            row["cond_psnr"] = float(psnr_curve(real[h][:1], closed[h - 1][24:25])[0])
        if pubj[h] is not None and os.path.exists(os.path.join(PUB, "clip%05d.npz" % pubj[h])):
            z = np.load(os.path.join(PUB, "clip%05d.npz" % pubj[h]))
            pv = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)])
            row["repro_psnr"] = float(np.mean(psnr_curve(pv[1:], opened[h][1:])))
        rounds.append(row)
    out["clips"].append({"slot": slot, "scene": s["scene"], "clip": s["clip"], "rounds": rounds, "seconds": round(time.time() - t0)})
    json.dump(out, open(a.out, "w"), indent=1)
    rr = " ".join(f"r{r['round']} {100 * r['arms']['closed']['hit'] / max(r['arms']['closed']['gt'], 1):.0f}/"
                  f"{100 * r['arms']['open']['hit'] / max(r['arms']['open']['gt'], 1):.0f}" for r in rounds)
    print(f"  slot {slot} clip {s['clip']}: recall closed/open {rr}; keyframes {[len(k) for k in kf]}; "
          f"published {pubj}; repro {[round(r.get('repro_psnr', 0), 1) for r in rounds]} dB; {time.time() - t0:.0f} s", flush=True)
print("wrote", a.out)
