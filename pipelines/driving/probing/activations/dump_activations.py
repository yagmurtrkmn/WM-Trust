"""Step 2 of the RepE pilot: dump per-block UNet activations for many clips, single passes, no sampling.

Two modes, same hooks and noise levels:
  nusc   direction-finding set. nuScenes real clips from a manifest; passes "real" (true future) and
         "frozen" (frame 0 repeated). Saves the clip's real frame-difference motion and its drive id.
  waymo  validation set. Vista's own clean Waymo generations from the packed JPEG store, passes
         "vista" (the generation) and "real" (the true future of the same clip). Clips are the day
         clips of the moving half (real motion >= median) whose Vista motion ratio is < 0.4 (frozen)
         or >= 0.6 (moving); the ratio comes from the published motion file. Saves MR and a
         frame-0 check (store frame 0 vs real frame 0, must be JPEG-small or the pairing is wrong).

One npz per clip: keys s{step}_{pass}_{block} -> float16 [25 frames, C] (mean over space), plus meta.
Same noise eps for every pass of a clip (seeded by clip idx), frame 0 kept clean.

  python dump_activations.py --mode nusc  --clip_manifest results/manifest_clear_btb.json --start 0 --end 959 --stride 3
  python dump_activations.py --mode waymo --part 0/4
"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
from torch import autocast
from PIL import Image

from wmtrust import paths as wm_paths

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["nusc", "waymo"], required=True)
p.add_argument("--driving_dir", default=os.getcwd(), help="pipelines/driving: holds core/ and Vista/")
p.add_argument("--clip_manifest", default=None)
p.add_argument("--root", default=None, help="frame root (nuScenes or Waymo)")
p.add_argument("--start", type=int, default=0)
p.add_argument("--end", type=int, default=None)
p.add_argument("--stride", type=int, default=1)
p.add_argument("--part", default="0/1", help="waymo: k/n slice of the validation list")
p.add_argument("--store", default=str(wm_paths.get("OUT_ROOT", "waymo_results", "wall_frames", "clean")))
p.add_argument("--motion_json", default=None, help="waymo: per-clip motion file with real and clean arms")
p.add_argument("--steps", default="12,16,18,20")
p.add_argument("--out", default=str(wm_paths.get("OUT_ROOT", "repe")))
a = p.parse_args()
steps = [int(s) for s in a.steps.split(",")]

vista_dir = os.path.join(a.driving_dir, "Vista")
for q in (os.path.join(a.driving_dir, "core"), vista_dir, a.driving_dir):
    sys.path.insert(0, q)
from core.eval_pipeline import init_vista
from core.dataset_adapters import load_vista_frame
from sample_utils import init_embedder_options, get_condition, load_model
from wmtrust.metrics.pixel import motion_curve

if a.mode == "nusc":
    manifest = a.clip_manifest or str(wm_paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))
    root = a.root or str(wm_paths.get("DATA_ROOT", "nuscenes"))
    clips = json.load(open(manifest))
    end = a.end if a.end is not None else len(clips)
    todo = list(range(a.start, min(end, len(clips)), a.stride))
    out_dir = os.path.join(a.out, "dump_nusc")
else:
    manifest = a.clip_manifest or str(wm_paths.get("MANIFEST_DIR", "manifest_waymo_all_full.json"))
    root = a.root or str(wm_paths.get("DATA_ROOT", "waymo_vista"))
    motion_json = a.motion_json or str(wm_paths.get("OUT_ROOT", "results", "motion_wall_frames_full.json"))
    clips = json.load(open(manifest))["clips"]
    mot = json.load(open(motion_json))["clips"]
    assert all(m["idx"] == i for i, m in enumerate(mot)) and len(mot) == len(clips)
    day = [m for m in mot if m["condition"] == "day"]
    real_m = np.array([m["v"]["real"]["motion"] for m in day])
    med = float(np.median(real_m))
    val = []
    for m in day:
        r, c = m["v"]["real"]["motion"], m["v"]["clean"]["motion"]
        if r >= med and (c / r < 0.4 or c / r >= 0.6):
            val.append((m["idx"], r, c / r))
    k, n = (int(x) for x in a.part.split("/"))
    todo = [idx for idx, _, _ in val][k::n]
    meta_w = {idx: (r, mr) for idx, r, mr in val}
    out_dir = os.path.join(a.out, "dump_waymo")
    os.makedirs(out_dir, exist_ok=True)
    if k == 0:
        json.dump({"real_motion_median_day": med, "clips": [{"idx": i, "real_motion": r, "mr": mr} for i, r, mr in val]},
                  open(os.path.join(out_dir, "val_list.json"), "w"))
    print(f"waymo validation list: {len(val)} clips (frozen {sum(mr < .4 for _, _, mr in val)}, moving {sum(mr >= .6 for _, _, mr in val)}), this part {len(todo)}")
os.makedirs(out_dir, exist_ok=True)
print(f"mode {a.mode}: {len(todo)} clips, steps {steps}, out {out_dir}")

dev = "cuda"
model, sampler = init_vista(vista_dir, low_vram=False)
unet = model.model.diffusion_model
blocks = ([(f"in{i}", m) for i, m in enumerate(unet.input_blocks)] + [("mid", unet.middle_block)]
          + [(f"out{i}", m) for i, m in enumerate(unet.output_blocks)])
names = [n for n, _ in blocks]
acts = {}
for name, m in blocks:   # spatial mean inside the hook so the full maps never pile up on the GPU
    m.register_forward_hook(lambda mod, inp, out, name=name: acts.__setitem__(name, out.detach().float().mean(dim=(2, 3))))

to_t = lambda im: torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1.0


def store_frames(idx):
    z = np.load(os.path.join(a.store, f"clip{idx:05d}.npz"))
    try:
        ims = [Image.open(io.BytesIO(z[k].tobytes())).convert("RGB") for k in sorted(z.files)]
    finally:
        z.close()
    assert len(ims) == 25 and ims[0].size == (1024, 576), (idx, len(ims), ims[0].size)
    return ims


keys = set(x.input_key for x in model.conditioner.embedders)
uc_keys = ["cond_frames", "cond_frames_without_noise", "command", "trajectory", "speed", "angle", "goal"]
sigmas = sampler.discretization(25, device=dev)
cond_mask = torch.zeros(25, device=dev)
cond_mask[0] = 1
t_load = time.time()
with torch.no_grad(), autocast(dev), model.ema_scope("dump"):
    for m in (model.first_stage_model, model.denoiser, model.model):
        load_model(m)
    print(f"model ready ({time.time() - t_load:.0f}s)")
    for ci, idx in enumerate(todo):
        out_path = os.path.join(out_dir, f"clip{idx:05d}.npz")
        if os.path.exists(out_path):
            continue
        t0 = time.time()
        clip = clips[idx]
        paths = [os.path.join(root, f) for f in clip["frames"][:25]]
        assert len(paths) == 25, (idx, len(paths))
        real_ims = [load_vista_frame(q) for q in paths]
        real = torch.stack([to_t(im) for im in real_ims]).to(dev)          # [25, 3, 576, 1024] in [-1, 1]
        meta = {"idx": idx, "mode": a.mode, "frame0": os.path.basename(paths[0])}
        if a.mode == "nusc":
            videos = {"real": real, "frozen": real[:1].expand(25, -1, -1, -1).contiguous()}
            meta["drive"] = os.path.basename(paths[0]).split("__")[0]
            meta["real_motion"] = float(np.mean(motion_curve(np.stack([np.asarray(im) for im in real_ims]))))
        else:
            vis_ims = store_frames(idx)
            vista = torch.stack([to_t(im) for im in vis_ims]).to(dev)
            videos = {"vista": vista, "real": real}
            meta["real_motion"], meta["mr"] = meta_w[idx]
            meta["condition"] = clip.get("condition")
            meta["frame0_store_vs_real"] = (vista[0] - real[0]).abs().mean().item() / 2   # in [0,1] units
        cond = real[:1]   # conditioning frame is the same for every pass of the clip
        vd = init_embedder_options(keys)
        vd["cond_frames_without_noise"] = cond
        vd["cond_aug"] = 0.0
        vd["cond_frames"] = cond
        c, _ = get_condition(model, vd, 25, uc_keys, dev)
        z = {k: model.encode_first_stage(v) for k, v in videos.items()}
        eps = torch.randn(z["real"].shape, generator=torch.Generator(device=dev).manual_seed(int(idx)), device=dev)
        saved = {}
        for step in steps:
            sigma = sigmas[step]
            for tag, zz in z.items():
                x = zz + sigma * eps
                x[0] = zz[0]
                acts.clear()
                model.denoiser(model.model, x, torch.full((25,), sigma.item(), device=dev), c, cond_mask)
                for n in names:
                    saved[f"s{step}_{tag}_{n}"] = acts[n].cpu().numpy().astype(np.float16)
        np.savez_compressed(out_path, meta=json.dumps(meta), **saved)
        extra = f"motion {meta['real_motion']:.4f}" + (f" mr {meta['mr']:.2f} f0diff {meta['frame0_store_vs_real']:.4f}" if a.mode == "waymo" else f" drive {meta['drive']}")
        print(f"[{ci + 1}/{len(todo)}] clip {idx} {time.time() - t0:.1f}s {extra}", flush=True)
print("Done")
