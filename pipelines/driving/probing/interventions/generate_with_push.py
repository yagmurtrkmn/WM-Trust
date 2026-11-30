"""Mitigation pilot for the RepE freeze reader. Same generation and hooks as generate_dev_clips.py (25-step sampler,
VanillaCFG 2.5, every block's cond-half spatial mean at steps 12/16/18/20, mid at every step, frames as PNG), plus:
  --seed_offset N    seed = clip idx + N (extra attempts for the detect-and-resample policy, simulated offline)
  --steer_alpha A    add A * (v * sd) to the mid block output (both CFG halves) at sampler steps --steer_steps lo-hi;
                     v, sd from --direction (unit direction in z-space, so A is in z-score units; the real-vs-frozen gap
                     of the training pool at step 12 is 35.3)
  --steer_random     use a random unit direction (seed 0) scaled to the same raw norm as v*sd instead of v (control)
Recorded activations are AFTER the steering shift when steering is on.

  python generate_with_push.py --part 0/4 --seed_offset 1000 --out .../gen_nusc_s1
  python generate_with_push.py --n_clips 40 --steer_alpha 18 --steer_steps 0-9 --out .../steer_a18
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
p.add_argument("--n_clips", type=int, default=None, help="use only the first N of the sorted test list")
p.add_argument("--seed_offset", type=int, default=0)
p.add_argument("--all_block_steps", default="12,16,18,20")
p.add_argument("--direction", default=str(wm_paths.get("READER_DIR", "direction_mid_s12.npz")))
p.add_argument("--steer_alpha", type=float, default=0.0)
p.add_argument("--steer_steps", default="0-9")
p.add_argument("--steer_random", action="store_true")
p.add_argument("--steer_half", choices=["both", "cond"], default="both", help="shift both CFG halves (effect x1) or only the conditional half (effect x cfg scale 2.5)")
p.add_argument("--steer_blocks", choices=["mid", "all", "enc", "dec", "deep", "core"], default="mid", help="mid only; all 25 blocks (RepE-style multi-layer); enc = 12 input blocks; dec = mid + 12 output blocks; deep = resolution <= 1/2 (in4-in11, mid, out0-out8); core = resolution <= 1/4 (in7-in11, mid, out0-out5)")
p.add_argument("--direction_all", default=str(wm_paths.get("READER_DIR", "direction_all_s12.npz")), help="per-block directions for --steer_blocks all")
p.add_argument("--terminate", action="store_true", help="RepE termination: remove the direction's component from the mid output at --steer_steps (no alpha)")
p.add_argument("--terminate_to", type=float, default=0.0, help="z-score the removed component is set to (0 = neutral midpoint; 17.6 = training real mean)")
p.add_argument("--mid_scale", type=float, default=None, help="DIAGNOSTIC: multiply the whole mid output by this at --steer_steps (0 = zero it); proves the hook reaches the generation")
p.add_argument("--motion_bucket", type=int, default=None, help="fixer D: override Vista's motion_bucket_id (sample_utils fixes it at 127; range 0-511)")
p.add_argument("--clips", default=None, help="comma list of test clip indices to use instead of the sorted test list")
p.add_argument("--out", required=True)
a = p.parse_args()
all_steps = [int(s) for s in a.all_block_steps.split(",")]
lo, hi = (int(x) for x in a.steer_steps.split("-"))

vista_dir = str(wm_paths.get("VISTA_DIR"))
for q in (os.path.join(a.driving_dir, "core"), vista_dir, a.driving_dir):
    sys.path.insert(0, q)
from core.eval_pipeline import init_vista, run_vista_one_round
from core.dataset_adapters import load_vista_frame
from wmtrust.metrics.pixel import motion_curve

manifest = a.clip_manifest or str(wm_paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))
clips = json.load(open(manifest))
test = json.load(open(a.test_idx))
todo_all = sorted(test["frozen_mr_lt_0.4"] + test["correct_mr_0.8_1.2"])
if a.clips:
    todo_all = [int(x) for x in a.clips.split(",")]
if a.n_clips:
    todo_all = todo_all[:a.n_clips]
if a.motion_bucket is not None:
    import sample_utils as _su
    _orig_opts = _su.init_embedder_options
    _su.init_embedder_options = lambda keys: {**_orig_opts(keys), "motion_bucket_id": a.motion_bucket}   # run_vista_one_round imports it at call time
    print(f"fixer D: motion_bucket_id overridden to {a.motion_bucket} (Vista default 127)")
k, n = (int(x) for x in a.part.split("/"))
todo = todo_all[k::n]
os.makedirs(a.out, exist_ok=True)
print(f"clips {len(todo_all)}, this part {len(todo)}; seed_offset {a.seed_offset}; steer alpha {a.steer_alpha} steps {lo}-{hi} random {a.steer_random}")

dev = "cuda"
model, sampler = init_vista(vista_dir, low_vram=False)
unet = model.model.diffusion_model
calls = {"n": 0}
rec = {}

# steering shift, registered first so the recording hooks see the shifted output
delta = None
if a.steer_alpha != 0.0:
    def shift_for(v, sd, seed):
        """alpha * (v * sd) in raw units; with --steer_random a random unit direction scaled to the same raw norm."""
        raw = v * sd
        if a.steer_random:
            u = np.random.default_rng(seed).standard_normal(len(v)).astype(np.float32)
            u /= np.linalg.norm(u)
            raw = (u * sd) * (np.linalg.norm(v * sd) / np.linalg.norm(u * sd))
        return torch.from_numpy((a.steer_alpha * raw).astype(np.float32)).to(dev)

    def make_steer_hook(dlt):
        def steer_hook(mod, inp, out):
            if lo <= calls["n"] <= hi:
                if a.steer_half == "both":
                    return out + dlt.to(out.dtype)[None, :, None, None]
                o = out.clone()
                o[25:] = o[25:] + dlt.to(out.dtype)[None, :, None, None]      # conditional half only (uncond first, cond second)
                return o
            return None
        return steer_hook

    if a.steer_blocks == "mid":
        d = np.load(a.direction)
        delta = shift_for(d["v"].astype(np.float32), d["sd"].astype(np.float32), 0)
        print(f"steering: |shift| raw = {delta.norm().item():.2f}, block mid, steps {lo}-{hi}, half {a.steer_half}, random {a.steer_random}")
        unet.middle_block.register_forward_hook(make_steer_hook(delta))
    else:
        da = np.load(a.direction_all)
        allm = {f"in{i}": m for i, m in enumerate(unet.input_blocks)}
        allm["mid"] = unet.middle_block
        allm.update({f"out{i}": m for i, m in enumerate(unet.output_blocks)})
        order = list(allm)                                   # global block index = random-direction seed, same in every arm
        ins, outs = [f"in{i}" for i in range(12)], [f"out{i}" for i in range(12)]
        sel = {"all": ins + ["mid"] + outs, "enc": ins, "dec": ["mid"] + outs,
               "deep": ins[4:] + ["mid"] + outs[:9], "core": ins[7:] + ["mid"] + outs[:6]}[a.steer_blocks]
        mods = {k: allm[k] for k in sel}
        norms = []
        for name, m in mods.items():
            dlt = shift_for(da[f"{name}_v"], da[f"{name}_sd"], order.index(name))
            m.register_forward_hook(make_steer_hook(dlt))
            norms.append(f"{name}:{dlt.norm().item():.1f}")
        delta = True
        print(f"steering: {a.steer_blocks} = {len(mods)} blocks, alpha {a.steer_alpha}, steps {lo}-{hi}, half {a.steer_half}, random {a.steer_random}; |shift| raw per block " + " ".join(norms))
elif a.mid_scale is not None:
    print(f"DIAGNOSTIC: mid output multiplied by {a.mid_scale} at steps {lo}-{hi}")

    def scale_hook(mod, inp, out):
        return out * a.mid_scale if lo <= calls["n"] <= hi else None
    unet.middle_block.register_forward_hook(scale_hook)
elif a.terminate:
    # RepE termination: at every spatial position of every sample, replace the z-space component along v by --terminate_to
    d = np.load(a.direction)
    v_t = torch.from_numpy(d["v"].astype(np.float32)).to(dev)[None, :, None, None]
    mu_t = torch.from_numpy(d["mu"].astype(np.float32)).to(dev)[None, :, None, None]
    sd_t = torch.from_numpy(d["sd"].astype(np.float32)).to(dev)[None, :, None, None]
    raw_t = (v_t * sd_t)
    print(f"termination: component along v set to {a.terminate_to} at every position, block mid, steps {lo}-{hi}, both CFG halves")

    def term_hook(mod, inp, out):
        if lo <= calls["n"] <= hi:
            o = out.float()
            c = (((o - mu_t) / sd_t) * v_t).sum(1, keepdim=True)        # [50, 1, H, W] z-score along v per position
            return (o - (c - a.terminate_to) * raw_t).to(out.dtype)
        return None
    unet.middle_block.register_forward_hook(term_hook)

blocks = ([(f"in{i}", m) for i, m in enumerate(unet.input_blocks)] + [("mid", unet.middle_block)]
          + [(f"out{i}", m) for i, m in enumerate(unet.output_blocks)])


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
    cond = to_t(real_ims[0])[None].to(dev)
    calls["n"] = 0
    rec.clear()
    seed = int(idx) + a.seed_offset
    pred = run_vista_one_round(model, sampler, vista_dir, cond, sample_seed=seed)
    assert calls["n"] == 25, f"expected 25 denoiser calls, got {calls['n']}"
    gen_u8 = (pred.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    real_m = float(np.mean(motion_curve(real_u8)))
    gen_m = float(np.mean(motion_curve(gen_u8)))
    meta = {"idx": idx, "frame0": os.path.basename(paths[0]), "drive": os.path.basename(paths[0]).split("__")[0],
            "real_motion": real_m, "gen_motion": gen_m, "mr": gen_m / real_m,
            "stored_mr": test["clean_mr"][str(idx)], "stored_label": "frozen" if idx in test["frozen_mr_lt_0.4"] else "correct",
            "seed": seed, "seed_offset": a.seed_offset, "cfg_half": "cond", "steps_all_blocks": all_steps,
            "steer_alpha": a.steer_alpha, "steer_steps": [lo, hi], "steer_random": bool(a.steer_random), "steer_half": a.steer_half, "steer_blocks": a.steer_blocks,
            "steer_direction": os.path.basename(a.direction) if (a.steer_alpha or a.terminate) else None,
            "terminate": bool(a.terminate), "terminate_to": a.terminate_to, "mid_scale": a.mid_scale, "motion_bucket": a.motion_bucket,
            "recorded_after_steer": bool(a.steer_alpha or a.terminate or a.mid_scale is not None)}
    saved = {"meta": json.dumps(meta)}
    saved.update(rec)
    for f in range(25):
        saved[f"png{f:02d}"] = png_bytes(pred[f])
    np.savez(out_path, **saved)
    print(f"[{ci + 1}/{len(todo)}] clip {idx} seed {seed} {time.time() - t0:.0f}s stored {meta['stored_label']} mr {meta['stored_mr']:.2f} -> new mr {meta['mr']:.2f}", flush=True)
print("Done")
