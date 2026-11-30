"""Held-out RQ2 generations (nuScenes clips outside every RepE set, Waymo day clips): full video with seed = idx + offset, one npz
per clip with the PNG frames and the step-9 reads: t9_mid [25,1280] (cond-half spatial mean, the scene reader's input, same as
repe_gen_pilot.py) and t9_out6 / t9_out8 [n_obj,25,C] pooled over the largest 12 frame-0 GT boxes (the object readers' input,
same as dump_object_activations.py). --check_store: stretch check, the real frame 0 must match frame 0 of the stored clean video (>= 25 dB).
  python generate_heldout.py --manifest ABS --root ROOT --clips ho/ho_clips.json --set waymo --seed_offset 0 --part 0/4 --out ho/waymo_s0
"""
import argparse, io, json, os, sys, time
import numpy as np
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--manifest", required=True)
p.add_argument("--root", required=True)
p.add_argument("--nuscenes_version", default="v1.0-trainval")
p.add_argument("--clips", required=True)
p.add_argument("--set", required=True, choices=["nusc", "waymo"])
p.add_argument("--only", default=None, help="comma list of clip idx (restart rounds)")
p.add_argument("--seed_offset", type=int, default=0)
p.add_argument("--part", default="0/1")
p.add_argument("--max_objects", type=int, default=12)
p.add_argument("--check_store", default=None, help="dir of stored clean videos (f00..f24 JPEG) for the stretch check")
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.driving_dir); sys.path.insert(0, os.path.join(a.driving_dir, "core"))
import torch
import eval_pipeline as ep
from dataset_adapters import load_vista_frame
from eval_pipeline import init_vista, run_vista_one_round
from wmtrust.metrics.pixel import motion_curve
from wmtrust import paths as wm_paths
ep._NUSC_VERSION = a.nuscenes_version                     # btb manifests are trainval; the default (mini) would silently fail
clips = ep.use_manifest(a.manifest)
nusc = ep.get_nusc(a.root)
todo_all = [int(x) for x in a.only.split(",")] if a.only else json.load(open(a.clips))[a.set]
k, n = (int(x) for x in a.part.split("/")); todo = todo_all[k::n]
W, H = 1024, 576
print(f"set {a.set}, clips {len(todo_all)}, this part {len(todo)}, seed offset {a.seed_offset}, manifest {a.manifest}", flush=True)
vista_dir = str(wm_paths.get("VISTA_DIR"))
model, sampler = init_vista(vista_dir, low_vram=False)
unet = model.model.diffusion_model
calls, rec, boxes_now = {"n": 0}, {}, []
def pool_boxes(o, boxes):
    _, C, h, w = o.shape
    out = torch.empty(len(boxes), 25, C, dtype=torch.float16)
    for j, (x1, y1, x2, y2) in enumerate(boxes):
        c1, c2 = int(np.floor(x1 / W * w)), max(int(np.ceil(x2 / W * w)), int(np.floor(x1 / W * w)) + 1)
        r1, r2 = int(np.floor(y1 / H * h)), max(int(np.ceil(y2 / H * h)), int(np.floor(y1 / H * h)) + 1)
        c1, r1 = max(c1, 0), max(r1, 0); c2, r2 = min(c2, w), min(r2, h)
        out[j] = o[:, :, r1:r2, c1:c2].float().mean(dim=(2, 3)).to(torch.float16).cpu()
    return out.numpy()
def hook_mid(mod, inp, out):
    if calls["n"] in (9, 12):
        o = out.detach()[25:]; assert out.shape[0] == 50, out.shape
        rec[f"t{calls['n']}_mid"] = o.float().mean(dim=(2, 3)).to(torch.float16).cpu().numpy()
def make_obj_hook(name):
    def hook(mod, inp, out):
        if calls["n"] == 9 and boxes_now:
            rec[f"t9_{name}"] = pool_boxes(out.detach()[25:], boxes_now)
    return hook
unet.middle_block.register_forward_hook(hook_mid)
for nm in ("out6", "out8"):
    unet.output_blocks[int(nm[3:])].register_forward_hook(make_obj_hook(nm))
unet.register_forward_hook(lambda mod, inp, out: calls.__setitem__("n", calls["n"] + 1))
to_t = lambda im: torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1.0
def png_bytes(f01):
    b = io.BytesIO(); Image.fromarray((f01.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(b, format="PNG", compress_level=6)
    return np.frombuffer(b.getvalue(), dtype=np.uint8)
def psnr(x, y):
    m = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2); return 10 * np.log10(255.0 ** 2 / max(m, 1e-9))
checked = 0
for ci, idx in enumerate(todo):
    out_path = os.path.join(a.out, f"clip{idx:05d}.npz")
    if os.path.exists(out_path): continue
    t0 = time.time()
    paths = [os.path.join(a.root, f) for f in clips[idx]["frames"][:25]]
    real_ims = [load_vista_frame(q) for q in paths]
    real_u8 = np.stack([np.asarray(im) for im in real_ims])
    aligned = ep.get_aligned_real_gt(nusc, clips[idx]["frames"][:25], W, H)
    gt0 = sorted(aligned.get(0, []) or [], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:a.max_objects]
    boxes_now = [list(map(float, b[:4])) for b in gt0]
    cond = to_t(real_ims[0])[None].to("cuda")
    calls["n"] = 0; rec.clear()
    seed = int(idx) + a.seed_offset
    pred = run_vista_one_round(model, sampler, vista_dir, cond, sample_seed=seed)
    assert calls["n"] == 25, calls["n"]
    gen_u8 = (pred.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    rm, gm = float(np.mean(motion_curve(real_u8))), float(np.mean(motion_curve(gen_u8)))
    chk = None
    if a.check_store and checked < 3:
        sf = os.path.join(a.check_store, f"clip{idx:05d}.npz")
        if os.path.exists(sf):
            z = np.load(sf); f00 = np.asarray(Image.open(io.BytesIO(z["f00"].tobytes())).convert("RGB")); z.close()
            chk = {"real0_vs_stored_f00_db": psnr(real_u8[0], f00), "gen0_vs_stored_f00_db": psnr(gen_u8[0], f00)}
            print(f"  stretch check clip {idx}: real frame 0 vs stored clean f00 {chk['real0_vs_stored_f00_db']:.1f} dB, our frame 0 vs stored f00 {chk['gen0_vs_stored_f00_db']:.1f} dB", flush=True)
            checked += 1
            if chk["real0_vs_stored_f00_db"] < 25: raise SystemExit("stretch check failed: the real frame 0 does not match the stored clean video")
    meta = {"idx": idx, "set": a.set, "seed": seed, "seed_offset": a.seed_offset, "frame0": os.path.basename(paths[0]), "drive": os.path.basename(paths[0]).split("__")[0],
            "real_motion": rm, "gen_motion": gm, "mr": gm / max(rm, 1e-9), "n_objects": len(boxes_now), "boxes": boxes_now, "stretch_check": chk,
            "gt_frames": sorted(int(t) for t, g in aligned.items() if g)}
    saved = {"meta": json.dumps(meta), **rec}
    for f in range(25): saved[f"png{f:02d}"] = png_bytes(pred[f])
    np.savez(out_path, **saved)
    print(f"[{ci + 1}/{len(todo)}] clip {idx} seed {seed}: {len(boxes_now)} objects, mr {meta['mr']:.2f}, {time.time() - t0:.0f} s", flush=True)
print("Done", flush=True)
