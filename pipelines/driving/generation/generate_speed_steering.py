"""Clean Vista generation with its own action input (steer mode: speed and steering angle) on nuScenes clips.

Everything else matches the published clean runs: one condition frame, seed 1000 + clip, same scoring (SAM 3 on the
annotated predicted frames, centre rule; MSE/PSNR/SSIM/LPIPS over frames 1..24). Speed and angle come from Vista's own
annos/nuScenes_val.json, fed exactly as its sample.py does in steer mode (values 1..4, angle / 780).
--check also generates the action-free video with the same seed and compares it with the stored clean one.

  python defence/generate_speed_steering.py --vista_dir Vista --nuscenes_root NUSC --clip_manifest MAN --clips 0,1 \
      --save_frames DIR --out out.json [--check DIR_OF_STORED_CLEAN_VIDEOS]
"""
import os as _os, sys as _sys
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here), _os.path.join(_os.path.dirname(_here), "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
_sys.path.insert(0, _os.path.join(_os.path.dirname(_here), "defence"))

import argparse, io, json, time
import numpy as np
import torch
from PIL import Image
from wmtrust import paths as wm_paths

SLUG = "action_steer"


def to_u8(v):
    return (v.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista_dir", default=str(wm_paths.get("VISTA_DIR")))
    ap.add_argument("--nuscenes_root", required=True)
    ap.add_argument("--clip_manifest", required=True)
    ap.add_argument("--nuscenes_version", default="v1.0-trainval")
    ap.add_argument("--annos", default=None, help="Vista annos/nuScenes_val.json (default: under --vista_dir)")
    ap.add_argument("--clips", required=True, help="comma list of manifest indices")
    ap.add_argument("--check", default=None, help="stored clean videos to compare the action-free video with")
    ap.add_argument("--save_frames", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import eval_pipeline as ep
    from metrics import _sam3_detect_batch
    from smooth_generate import load_img
    from wmtrust.metrics.detection import match_ctr
    from wmtrust.metrics.pixel import lpips_curve, lpips_model, psnr_curve, ssim_curve

    ep._NUSC_VERSION = args.nuscenes_version
    manifest = ep.use_manifest(args.clip_manifest)
    nusc = ep.get_nusc(args.nuscenes_root)
    annos = json.load(open(args.annos or _os.path.join(args.vista_dir, "annos", "nuScenes_val.json")))
    by_first = {a["frames"][0].split("/")[-1]: a for a in annos}
    model, sampler = ep.init_vista(args.vista_dir, True)
    lp = lpips_model()

    def save(idx, v):
        d = _os.path.join(args.save_frames, SLUG); _os.makedirs(d, exist_ok=True)
        blob = {}
        for t, f in enumerate(v):
            b = io.BytesIO(); Image.fromarray(f).save(b, format="JPEG", quality=95)   # as the action-free clean store
            blob["f%02d" % t] = np.frombuffer(b.getvalue(), dtype=np.uint8)
        np.savez(_os.path.join(d, "clip%05d.npz" % idx), **blob)

    out = {"arm": SLUG, "annos": args.annos or "Vista/annos/nuScenes_val.json", "clips": []}
    for idx in [int(c) for c in args.clips.split(",") if c]:
        t0, seed = time.time(), 1000 + idx
        frames = manifest[idx]["frames"][:25]
        a = by_first[frames[0].split("/")[-1]]
        assert [p.split("/")[-1] for p in a["frames"][:25]] == [p.split("/")[-1] for p in frames], f"clip {idx}: annotation frames differ"
        act = {"speed": torch.tensor(a["speed"][1:]), "angle": torch.tensor(a["angle"][1:]) / 780}
        paths = [_os.path.join(args.nuscenes_root, p) for p in frames]
        gt = to_u8(torch.stack([(load_img(p) + 1) / 2 for p in paths]).cpu())
        x = load_img(paths[0]).unsqueeze(0)
        v = to_u8(ep.run_vista_one_round(model, sampler, args.vista_dir, x, sample_seed=seed, extra_cond=act).cpu())
        save(idx, v)
        rec = {"idx": idx, "speed_kmh": a["speed"], "angle": a["angle"], "cmd": a["cmd"]}
        if args.check:
            vf = to_u8(ep.run_vista_one_round(model, sampler, args.vista_dir, x, sample_seed=seed).cpu())
            z = np.load(_os.path.join(args.check, "clip%05d.npz" % idx))
            st = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)])
            rec["free_repro_psnr"] = float(np.mean(psnr_curve(st[1:], vf[1:])))
            rec["action_vs_free_psnr"] = float(np.mean(psnr_curve(vf[1:], v[1:])))
        aligned = ep.get_aligned_real_gt(nusc, frames, 1024, 576)
        ts = [t for t in sorted(aligned) if aligned[t] and t > 0]
        g = hit = 0
        if ts:
            boxes = _sam3_detect_batch(torch.stack([torch.from_numpy(v[t]).permute(2, 0, 1).float() / 255.0 for t in ts]),
                                       conf=0.5, nms_iou=0.5, timeout=21600)
            for t, bx in zip(ts, boxes):
                g += len(aligned[t]); hit += match_ctr(aligned[t], bx)
        r, p = gt[1:].astype(np.float64), v[1:].astype(np.float64)
        rec.update({"mse": float(np.mean((r - p) ** 2)), "psnr": float(np.mean(psnr_curve(gt[1:], v[1:]))),
                    "ssim": float(np.mean(ssim_curve(gt[1:], v[1:]))), "lpips": float(np.mean(lpips_curve(lp, gt[1:], v[1:]))),
                    "gt": g, "hit": hit, "seconds": round(time.time() - t0)})
        out["clips"].append(rec)
        print(f"clip {idx}: speed {a['speed'][1:]} recall {100 * hit / max(g, 1):.1f} PSNR {rec['psnr']:.2f} | free repro "
              f"{rec.get('free_repro_psnr', float('nan')):.1f} dB | action vs free {rec.get('action_vs_free_psnr', float('nan')):.1f} dB | {rec['seconds']} s", flush=True)
        _os.makedirs(_os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
        torch.cuda.empty_cache()
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
