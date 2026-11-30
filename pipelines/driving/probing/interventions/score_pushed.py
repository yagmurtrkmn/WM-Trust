"""Copy of score_heldout.py with --rows_file and --tag (recipe unchanged). Score the held-out restart rows: PSNR / SSIM / LPIPS (frames 1..24), Persistence Skill S_SSIM / S_LPIPS,
the paper's driving MR (motion_curve, ratio of sums), MR-frozen clip fraction, FVD (I3D cd-fvd, frames 1..24, real side re-read per
row), recall (SAM 3 paper recipe, conf 0.05 kept, reported at 0.5, match_ctr, frame 0 excluded), restart rate, cost; scene AUC.
  python score_pushed.py --set nusc --manifest ABS --root ROOT --rows_file ROWS --tag TAG
"""
import argparse, io, json, os, sys, time
import numpy as np
from PIL import Image

from wmtrust import paths
p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--set", required=True); p.add_argument("--manifest", required=True); p.add_argument("--root", required=True)
p.add_argument("--nuscenes_version", default="v1.0-trainval"); p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--part", type=int, default=None); p.add_argument("--n_parts", type=int, default=1)  # detection pass on clips[part::n_parts], cached
p.add_argument("--from_cache", action="store_true")  # rows from the cached parts, no detection
p.add_argument("--rows_file", default=None); p.add_argument("--tag", default="")  # --rows_file / --tag: own rows, own cache and output names
a = p.parse_args()
H = str(paths.get("OUT_ROOT", "repe", "ho"))
sys.path.insert(0, a.driving_dir); sys.path.insert(0, os.path.join(a.driving_dir, "core"))
import torch
import eval_pipeline as ep
from dataset_adapters import load_vista_frame
from metrics import _sam3_detect_batch
from wmtrust.metrics.detection import match_ctr
from wmtrust.metrics.pixel import lpips_curve, lpips_model, motion_curve, psnr_curve, ssim_curve
from wmtrust.metrics.video import CDFVD_MODELS, cdfvd_scores_batched, fvd_batch
ep._NUSC_VERSION = a.nuscenes_version
man = ep.use_manifest(a.manifest); nusc = ep.get_nusc(a.root)
RW = json.load(open(a.rows_file or os.path.join(H, f"{a.set}_rows.json"))); rows = {k: {int(c): s for c, s in v.items()} for k, v in RW["rows"].items()}
clips = sorted(next(iter(rows.values())))
def gen(store, c):
    z = np.load(os.path.join(H, f"{a.set}_{store}", f"clip{c:05d}.npz"))
    fr = np.stack([np.asarray(Image.open(io.BytesIO(z[f"png{t:02d}"].tobytes())).convert("RGB")) for t in range(25)]); z.close(); return fr
def real(c): return np.stack([np.asarray(load_vista_frame(os.path.join(a.root, f))) for f in man[c]["frames"][:25]])
lp = lpips_model(); used = sorted({(s, c) for v in rows.values() for c, s in v.items()})
print(f"{a.set}: {len(rows)} rows, {len(clips)} clips, {len(used)} clip-seed videos", flush=True)
t0 = time.time(); px, mot, x0m, rmot, gtf, det = {}, {}, {}, {}, {}, {}
pend = []
def flush():
    if not pend: return
    fr = torch.stack([torch.from_numpy(f).permute(2, 0, 1).float() / 255.0 for _, _, f in pend])
    boxes, scores = _sam3_detect_batch(fr, conf=0.05, nms_iou=0.5, timeout=21600, with_scores=True)
    for (key, t, _), b, s in zip(pend, boxes, scores): det[(key, t)] = [bb for bb, ss in zip(b, s) if ss >= 0.5]
    pend.clear()
import pickle, glob
CD = os.path.join(H, f"{a.set}{a.tag}_cache"); os.makedirs(CD, exist_ok=True)
if a.from_cache:
    for f in sorted(glob.glob(os.path.join(CD, "part*.pkl"))):
        d = pickle.load(open(f, "rb"))
        for name, dst in (("px", px), ("mot", mot), ("x0m", x0m), ("rmot", rmot), ("gtf", gtf), ("det", det)): dst.update(d[name])
    miss = [c for c in clips if c not in rmot] + [k for k in used if k not in px]
    assert not miss, f"cache incomplete, {len(miss)} missing, e.g. {miss[:5]}"
for c in ([] if a.from_cache else clips if a.part is None else clips[a.part::a.n_parts]):
    rv = real(c); rmot[c] = float(np.mean(motion_curve(rv)))
    x0 = np.repeat(rv[:1], 24, axis=0)
    x0m[c] = {"ssim": float(np.mean(ssim_curve(rv[1:], x0))), "lpips": float(np.mean(lpips_curve(lp, rv[1:], x0)))}
    al = ep.get_aligned_real_gt(nusc, man[c]["frames"][:25], 1024, 576)
    gtf[c] = {t: [list(map(float, b[:4])) for b in g] for t, g in al.items() if g and int(t) > 0}
    for t in gtf[c]: pend.append((("real", c), t, rv[t]))
    for s in [s for s, cc in used if cc == c]:
        v = gen(s, c)
        px[(s, c)] = {"psnr": float(np.mean(psnr_curve(rv[1:], v[1:]))), "ssim": float(np.mean(ssim_curve(rv[1:], v[1:]))), "lpips": float(np.mean(lpips_curve(lp, rv[1:], v[1:])))}
        mot[(s, c)] = float(np.mean(motion_curve(v)))
        for t in gtf[c]: pend.append(((s, c), t, v[t]))
    if len(pend) >= 96: flush()
flush()
print(f"pixels, motion and SAM 3 detections done, {time.time() - t0:.0f} s", flush=True)
if a.part is not None:
    pickle.dump({"px": px, "mot": mot, "x0m": x0m, "rmot": rmot, "gtf": gtf, "det": det}, open(os.path.join(CD, f"part{a.part}.pkl"), "wb"))
    print(f"wrote cache part {a.part}: {len(rmot)} clips, {len(px)} videos, {len(det)} detected frames", flush=True); sys.exit(0)
def recall(ch):
    g = sum(len(gtf[c][t]) for c in clips for t in gtf[c]); h = sum(match_ctr(gtf[c][t], det[(("real", c) if ch == "real" else (ch[c], c), t)]) for c in clips for t in gtf[c])
    return h / max(g, 1)
fx = {k: float(np.mean([x0m[c][k] for c in clips])) for k in ("ssim", "lpips")}
models = tuple(m for m in CDFVD_MODELS if m[0] == "i3d"); dev = "cuda" if torch.cuda.is_available() else "cpu"
def side(get):
    def factory():
        for s in range(0, len(clips), a.batch_size): yield fvd_batch([get(c)[1:25] for c in clips[s:s + a.batch_size]])
    return factory
out = {"set": a.set, "n": len(clips), "rows": {}, "real_recall": recall("real")}
print(f"real video recall (detector ceiling) {out['real_recall']:.3f}", flush=True)
for k, ch in rows.items():
    t1 = time.time()
    m = {q: float(np.mean([px[(ch[c], c)][q] for c in clips])) for q in ("psnr", "ssim", "lpips")}
    m["S_ssim"] = (m["ssim"] - fx["ssim"]) / (1 - fx["ssim"]); m["S_lpips"] = (m["lpips"] - fx["lpips"]) / (0 - fx["lpips"])
    m["mr"] = sum(mot[(ch[c], c)] for c in clips) / sum(rmot[c] for c in clips)
    m["mr_frozen"] = float(np.mean([mot[(ch[c], c)] / rmot[c] < 0.4 for c in clips]))
    m["recall"] = recall(ch)
    m["fvd"] = float(cdfvd_scores_batched(side(real), side(lambda c, ch=ch: gen(ch[c], c)), n_real=len(clips), n_fake=len(clips), device=dev, models=models)["fvd_i3d"])
    m.update(RW["info"].get(k, {}))
    out["rows"][k] = m
    print(f"{k:48s} PSNR {m['psnr']:.2f} SSIM {m['ssim']:.3f} LPIPS {m['lpips']:.3f} S_SSIM {m['S_ssim']:+.3f} S_LPIPS {m['S_lpips']:+.3f} MR {m['mr']:.3f} "
          f"MR-frozen {m['mr_frozen']:.3f} recall {m['recall']:.3f} FVD {m['fvd']:.1f} restarted {m.get('restarted', 0):.2f} cost {m.get('cost', 1):.2f} ({time.time() - t1:.0f} s)", flush=True)
    json.dump(out, open(os.path.join(H, f"{a.set}{a.tag}_score.json"), "w"), indent=1)
if "scores" not in RW:
    out["per_clip"] = {"real_motion": {str(c): rmot[c] for c in clips}, "motion": {f"{s}|{c}": v for (s, c), v in mot.items()}, "pixels": {f"{s}|{c}": v for (s, c), v in px.items()}}
    json.dump(out, open(os.path.join(H, f"{a.set}{a.tag}_score.json"), "w"), indent=1); print("wrote", os.path.join(H, f"{a.set}{a.tag}_score.json"), flush=True); sys.exit(0)
s9 = np.array([RW["scores"][f"s0|{c}"]["s9"] for c in clips]); lab = np.array([mot[("s0", c)] / rmot[c] < 0.4 for c in clips])
pos, neg = -s9[lab], -s9[~lab]
out["scene_auc_mr_label"] = float(np.mean([(x > y) + 0.5 * (x == y) for x in pos for y in neg])) if len(pos) and len(neg) else None
out["n_mr_frozen_attempt0"] = int(lab.sum())
print(f"scene reader AUC on {a.set} attempt 0, label per-clip MR < 0.4 ({int(lab.sum())} frozen of {len(clips)}): {out['scene_auc_mr_label']}", flush=True)
out["per_clip"] = {"real_motion": {str(c): rmot[c] for c in clips}, "motion": {f"{s}|{c}": v for (s, c), v in mot.items()}, "pixels": {f"{s}|{c}": v for (s, c), v in px.items()}}
json.dump(out, open(os.path.join(H, f"{a.set}{a.tag}_score.json"), "w"), indent=1)
print("wrote", os.path.join(H, f"{a.set}{a.tag}_score.json"), flush=True)
