"""Step 3 of the RepE pilot: read the UNet DURING generation. Regenerates the 127 nuScenes test clips
(Vista frozen / correct in the stored clean run) with the real 25-step sampler (VanillaCFG 2.5, as the
published runs) and records, at every denoiser call, the spatial mean of every block's output for the
conditional half of the CFG batch (VanillaCFG.prepare_inputs puts uncond first, cond second).

Saved per clip (one npz): all 25 blocks at sampler steps 12/16/18/20, the mid block at all 25 steps
([25 frames, C] float16 each), the 25 generated frames as PNG bytes, real and generated motion
(wmtrust motion_curve), the new MR, the stored run's MR, and meta. Labels for the test come from the
NEW generation's MR; scoring is done offline against direction_mid_s12/s16.npz.

  python generate_dev_clips.py --part 0/8
"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
from PIL import Image

from wmtrust import paths as wm_paths

p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.getcwd())
p.add_argument("--clip_manifest", default=None)
p.add_argument("--root", default=str(wm_paths.get("DATA_ROOT", "nuscenes")))
p.add_argument("--test_idx", default=str(wm_paths.get("MANIFEST_DIR", "probing", "nusc_test_idx.json")))
p.add_argument("--part", default="0/1")
p.add_argument("--all_block_steps", default="12,16,18,20")
p.add_argument("--out", default=str(wm_paths.get("OUT_ROOT", "repe", "gen_nusc")))
a = p.parse_args()
all_steps = [int(s) for s in a.all_block_steps.split(",")]

vista_dir = os.path.join(a.driving_dir, "Vista")
for q in (os.path.join(a.driving_dir, "core"), vista_dir, a.driving_dir):
    sys.path.insert(0, q)
from core.eval_pipeline import init_vista, run_vista_one_round
from core.dataset_adapters import load_vista_frame
from wmtrust.metrics.pixel import motion_curve

manifest = a.clip_manifest or str(wm_paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))
clips = json.load(open(manifest))
test = json.load(open(a.test_idx))
todo_all = sorted(test["frozen_mr_lt_0.4"] + test["correct_mr_0.8_1.2"])
k, n = (int(x) for x in a.part.split("/"))
todo = todo_all[k::n]
os.makedirs(a.out, exist_ok=True)
print(f"test clips {len(todo_all)} (frozen {len(test['frozen_mr_lt_0.4'])}, correct {len(test['correct_mr_0.8_1.2'])}); this part {len(todo)}")

dev = "cuda"
model, sampler = init_vista(vista_dir, low_vram=False)
unet = model.model.diffusion_model
blocks = ([(f"in{i}", m) for i, m in enumerate(unet.input_blocks)] + [("mid", unet.middle_block)]
          + [(f"out{i}", m) for i, m in enumerate(unet.output_blocks)])
calls = {"n": 0}
rec = {}


def make_hook(name):
    def hook(mod, inp, out):
        o = out.detach().float().mean(dim=(2, 3))          # [50, C]: uncond 25, cond 25
        assert o.shape[0] == 50, o.shape
        step = calls["n"]
        if name == "mid" or step in all_steps:
            rec[f"t{step}_{name}"] = o[25:].to(torch.float16).cpu().numpy()
    return hook


for name, m in blocks:
    m.register_forward_hook(make_hook(name))
# the call counter advances when the whole UNet forward is done, so every block of one call sees the same step index
unet.register_forward_hook(lambda mod, inp, out: calls.__setitem__("n", calls["n"] + 1))
to_t = lambda im: torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1.0


def png_bytes(frame01):
    im = Image.fromarray((frame01.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    b = io.BytesIO()
    im.save(b, format="PNG", compress_level=6)
    return np.frombuffer(b.getvalue(), dtype=np.uint8)


for ci, idx in enumerate(todo):
    out_path = os.path.join(a.out, f"clip{idx:05d}.npz")
    if os.path.exists(out_path):
        continue
    t0 = time.time()
    paths = [os.path.join(a.root, f) for f in clips[idx]["frames"][:25]]
    real_ims = [load_vista_frame(q) for q in paths]
    real_u8 = np.stack([np.asarray(im) for im in real_ims])
    cond = to_t(real_ims[0])[None].to(dev)                      # [1, 3, 576, 1024] in [-1, 1]
    calls["n"] = 0
    rec.clear()
    pred = run_vista_one_round(model, sampler, vista_dir, cond, sample_seed=int(idx))   # [25, 3, H, W] in [0, 1], CPU
    assert calls["n"] == 25, f"expected 25 denoiser calls, got {calls['n']}"
    gen_u8 = (pred.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    real_m = float(np.mean(motion_curve(real_u8)))
    gen_m = float(np.mean(motion_curve(gen_u8)))
    meta = {"idx": idx, "frame0": os.path.basename(paths[0]), "drive": os.path.basename(paths[0]).split("__")[0],
            "real_motion": real_m, "gen_motion": gen_m, "mr": gen_m / real_m,
            "stored_mr": test["clean_mr"][str(idx)], "stored_label": "frozen" if idx in test["frozen_mr_lt_0.4"] else "correct",
            "seed": int(idx), "cfg_half": "cond", "steps_all_blocks": all_steps}
    saved = {"meta": json.dumps(meta)}
    saved.update(rec)
    for f in range(25):
        saved[f"png{f:02d}"] = png_bytes(pred[f])
    np.savez(out_path, **saved)
    print(f"[{ci + 1}/{len(todo)}] clip {idx} {time.time() - t0:.0f}s stored {meta['stored_label']} mr {meta['stored_mr']:.2f} -> new mr {meta['mr']:.2f} "
          f"({len([k for k in saved if k.startswith('t')])} act arrays)", flush=True)
print("Done")
