"""Object-anchored activations: regenerate the 127 test clips (seed = idx, the attempt-0 generation) and, at sampler steps
--steps, pool every U-Net block's conditional output over the region of each real frame-0 GT box (the objects the
persistence tracker is seeded on), per frame. Output per clip: for each recorded step and block an array [n_obj, 25, C]
(float16), the boxes, and the frame-diff MR of this regeneration. Labels (object survived / dissolved / left) come from the
tracker run on the attempt-0 store (same seed), so nothing here depends on the detector.
  python dump_object_activations.py --part 0/4 --out OUT_ROOT/repe/objdump
"""
import argparse, json, os, sys, time
import numpy as np

from wmtrust import paths as wm_paths

p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--root", default=str(wm_paths.get("DATA_ROOT", "nuscenes")))
p.add_argument("--test_idx", default=str(wm_paths.get("MANIFEST_DIR", "probing", "nusc_test_idx.json")))
p.add_argument("--vista_dir", default=None)
p.add_argument("--part", default="0/1")
p.add_argument("--steps", default="9,12")
p.add_argument("--blocks", default="in4,in5,in6,in7,in8,in9,in10,in11,mid,out0,out1,out2,out3,out4,out5,out6,out7,out8", help="deep band by default")
p.add_argument("--max_objects", type=int, default=12)
p.add_argument("--seed_offset", type=int, default=0, help="0 = attempt 0 (seed idx); 2000 / 3000 = the other fresh seeds")
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.driving_dir)
sys.path.insert(0, os.path.join(a.driving_dir, "core"))
import torch
import eval_pipeline as ep
from dataset_adapters import load_vista_frame
from eval_pipeline import init_vista, run_vista_one_round, use_manifest
from wmtrust.metrics.pixel import motion_curve

ep._NUSC_VERSION = "v1.0-trainval"
vista_dir = a.vista_dir or os.path.join(a.driving_dir, "Vista")
clips = use_manifest(str(wm_paths.get("MANIFEST_DIR", "manifest_clear_btb.json")))
nusc = ep.get_nusc(a.root)
test = json.load(open(a.test_idx))
todo_all = sorted(test["frozen_mr_lt_0.4"] + test["correct_mr_0.8_1.2"])
k, n = (int(x) for x in a.part.split("/"))
todo = todo_all[k::n]
steps = set(int(x) for x in a.steps.split(","))
want = a.blocks.split(",")
W, H = 1024, 576
print(f"clips {len(todo_all)}, this part {len(todo)}; steps {sorted(steps)}; blocks {want}", flush=True)

model, sampler = init_vista(vista_dir, low_vram=False)
unet = model.model.diffusion_model
dev = "cuda"
blocks = {f"in{i}": m for i, m in enumerate(unet.input_blocks)}
blocks["mid"] = unet.middle_block
blocks.update({f"out{i}": m for i, m in enumerate(unet.output_blocks)})
calls, rec, boxes_now = {"n": 0}, {}, []


def pool_boxes(o, boxes):
    """o: [25, C, h, w] conditional half; boxes in 1024x576 pixels -> [n_obj, 25, C] mean over the box cells (>= 1 cell)."""
    _, C, h, w = o.shape
    out = torch.empty(len(boxes), 25, C, dtype=torch.float16)
    for j, (x1, y1, x2, y2) in enumerate(boxes):
        c1, c2 = int(np.floor(x1 / W * w)), max(int(np.ceil(x2 / W * w)), int(np.floor(x1 / W * w)) + 1)
        r1, r2 = int(np.floor(y1 / H * h)), max(int(np.ceil(y2 / H * h)), int(np.floor(y1 / H * h)) + 1)
        c1, r1 = max(c1, 0), max(r1, 0); c2, r2 = min(c2, w), min(r2, h)
        out[j] = o[:, :, r1:r2, c1:c2].float().mean(dim=(2, 3)).to(torch.float16).cpu()
    return out.numpy()


def make_hook(name):
    def hook(mod, inp, out):
        step = calls["n"]
        if step in steps and boxes_now:
            o = out.detach()[25:]                                   # conditional half (uncond first, cond second)
            rec[f"t{step}_{name}"] = pool_boxes(o, boxes_now)
            if name == "mid":
                rec[f"t{step}_mid_global"] = o.float().mean(dim=(2, 3)).to(torch.float16).cpu().numpy()
    return hook


for name in want:
    blocks[name].register_forward_hook(make_hook(name))
unet.register_forward_hook(lambda mod, inp, out: calls.__setitem__("n", calls["n"] + 1))
to_t = lambda im: torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1.0

for ci, idx in enumerate(todo):
    out_path = os.path.join(a.out, f"clip{idx:05d}.npz")
    if os.path.exists(out_path):
        continue
    t0 = time.time()
    aligned = ep.get_aligned_real_gt(nusc, clips[idx]["frames"][:25], W, H)
    gt0 = sorted(aligned.get(0, []), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:a.max_objects]
    if not gt0:
        np.savez(out_path, meta=json.dumps({"idx": idx, "n_objects": 0}))
        print(f"[{ci + 1}/{len(todo)}] clip {idx}: no frame-0 GT objects", flush=True)
        continue
    boxes_now = [list(map(float, b)) for b in gt0]
    paths = [os.path.join(a.root, f) for f in clips[idx]["frames"][:25]]
    real_ims = [load_vista_frame(q) for q in paths]
    real_u8 = np.stack([np.asarray(im) for im in real_ims])
    cond = to_t(real_ims[0])[None].to(dev)
    calls["n"] = 0
    rec.clear()
    pred = run_vista_one_round(model, sampler, vista_dir, cond, sample_seed=int(idx) + a.seed_offset)
    assert calls["n"] == 25, calls["n"]
    gen_u8 = (pred.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    mr = float(np.mean(motion_curve(gen_u8)) / max(np.mean(motion_curve(real_u8)), 1e-9))
    meta = {"idx": idx, "n_objects": len(boxes_now), "boxes": boxes_now, "seed": int(idx) + a.seed_offset, "seed_offset": a.seed_offset, "mr": mr, "steps": sorted(steps), "blocks": want,
            "pooling": "mean over the frame-0 GT box region at each block's resolution, conditional half, per frame"}
    np.savez(out_path, meta=json.dumps(meta), **rec)
    print(f"[{ci + 1}/{len(todo)}] clip {idx}: {len(boxes_now)} objects, mr {mr:.2f}, {len(rec)} arrays, {time.time() - t0:.0f} s", flush=True)
print("done", flush=True)
