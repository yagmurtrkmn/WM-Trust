"""VAE reading: Vista's own VAE encoder on the conditioning frame, the development clips, labels and
protocol. Scene: latent posterior mean (what the U-Net receives, cond_aug 0) on a 9x16 grid (primary), the encoder's last
mid-block output (spatial mean) and, recomputed here, the CLIP embedding. Objects: the same VAE features under each
frame-0 GT box of the dev objdump, written in the objdump format (t0_vaelat, t0_vaeenc, t0_mid_global) for an object reader.
  python clip_vae_scene_features.py --out OUT_ROOT/repe/vaedir
"""
import argparse, glob, json, os, sys
import numpy as np

from wmtrust import paths
p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--root", default=str(paths.get("DATA_ROOT", "nuscenes")))
p.add_argument("--repe", default=str(paths.get("OUT_ROOT", "repe")))
p.add_argument("--out", required=True)
a = p.parse_args(); os.makedirs(os.path.join(a.out, "objdump"), exist_ok=True)
R = a.repe; W, H = 1024, 576


def meta(path):
    z = np.load(path); m = json.loads(str(z["meta"])); z.close(); return m


dev = sorted(int(os.path.basename(f)[4:9]) for f in glob.glob(os.path.join(R, "gen_nusc", "clip*.npz")))
ho = [int(c) for c in json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))["nusc"]]
assert not set(dev) & set(ho)
SETS = {"dev": (dev, ["gen_nusc", "gen_nusc_s2", "gen_nusc_s3"]), "ho": (ho, ["ho/nusc_s0", "ho/nusc_s2", "ho/nusc_s3"])}
info = {}; skipped = []
for name, (ids, dirs) in SETS.items():
    for c in ids:
        if not all(os.path.exists(os.path.join(R, d, "clip%05d.npz" % c)) for d in dirs):
            skipped.append(c); continue                             # no three-seed label possible (not in the restart need list)
        ms = [meta(os.path.join(R, d, "clip%05d.npz" % c)) for d in dirs]
        assert len({m["seed"] for m in ms}) == 3 and ms[0]["seed"] == c
        info[c] = {"set": name, "drive": ms[0]["drive"], "real": ms[0]["real_motion"], "mr": [m["mr"] for m in ms]}
od = {}
for f in sorted(glob.glob(os.path.join(R, "objdump", "clip*.npz"))):
    m = meta(f)
    if m.get("n_objects", 0):
        assert len(m["boxes"]) == m["n_objects"], (f, len(m["boxes"]), m["n_objects"]); od[m["idx"]] = m
assert set(od) <= set(dev), sorted(set(od) - set(dev))[:5]
ho = [c for c in ho if c in info]
print(f"dev {len(dev)}, held-out {len(ho)}, skipped without three seeds {skipped}, dev clips with objdump boxes {len(od)}", flush=True)
sys.path.insert(0, a.driving_dir); sys.path.insert(0, os.path.join(a.driving_dir, "core"))
import torch
import torch.nn.functional as Fn
from core.eval_pipeline import init_vista
from dataset_adapters import load_vista_frame
model, sampler = init_vista(os.path.join(a.driving_dir, "Vista"), low_vram=False)
fs = model.first_stage_model; enc = fs.encoder; qc = getattr(fs, "quant_conv", None); dt = next(enc.parameters()).dtype
print("first stage", type(fs).__name__, "| encoder", [n for n, _ in enc.named_children()], "| quant_conv", qc is not None, "| dtype", dt, flush=True)
grab = {}
enc.mid.block_2.register_forward_hook(lambda mod, i, o: grab.__setitem__("mid", o))
emb = [e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames_without_noise"]
assert len(emb) == 1; emb = emb[0]
man = json.load(open(str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))))
to_t = lambda im: torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1.0
FE = {"vae_lat_grid": {}, "vae_enc_mean": {}, "clip": {}}


def cells(b, h, w):
    """frame-0 GT box (1024x576 pixels) -> latent cell range, at least one cell."""
    x1, y1, x2, y2 = b
    gx1 = min(max(int(np.floor(x1 / W * w)), 0), w - 1); gy1 = min(max(int(np.floor(y1 / H * h)), 0), h - 1)
    return gy1, max(min(int(np.ceil(y2 / H * h)), h), gy1 + 1), gx1, max(min(int(np.ceil(x2 / W * w)), w), gx1 + 1)


with torch.no_grad():
    for c in sorted(info):
        x = to_t(load_vista_frame(os.path.join(a.root, man[c]["frames"][0])))[None].to("cuda")
        h = enc(x.to(dt))
        if qc is not None: h = qc(h)
        assert h.shape[1] == 8, h.shape
        lat = h[0, :4].float(); mid = grab["mid"][0].float()
        if c == min(info): print("latent", tuple(lat.shape), "mid block", tuple(mid.shape), flush=True)
        FE["vae_lat_grid"][c] = Fn.adaptive_avg_pool2d(lat[None], (9, 16))[0].flatten().cpu().numpy()
        FE["vae_enc_mean"][c] = mid.mean((1, 2)).cpu().numpy()
        try: z = emb(x, no_dropout=True)
        except TypeError: z = emb(x)
        FE["clip"][c] = z.float().reshape(-1, z.shape[-1])[0].cpu().numpy()
        if c in od:
            vl, ve = [], []
            for b in od[c]["boxes"]:
                y1, y2, x1, x2 = cells(b, lat.shape[1], lat.shape[2])
                vl.append(Fn.adaptive_avg_pool2d(lat[None, :, y1:y2, x1:x2], (4, 4))[0].flatten().cpu().numpy())
                ve.append(mid[:, y1:y2, x1:x2].mean((1, 2)).cpu().numpy())
            m = od[c]
            np.savez(os.path.join(a.out, "objdump", "clip%05d.npz" % c),
                     meta=json.dumps({"idx": c, "n_objects": m["n_objects"], "boxes": m["boxes"], "seed": m["seed"], "mr": m["mr"], "steps": [0], "blocks": ["vaelat", "vaeenc"],
                                      "pooling": "frame 0 only (the conditioning frame): VAE latent mean on a 4x4 grid inside the box; encoder mid-block mean inside the box"}),
                     t0_vaelat=np.stack(vl)[:, None].astype(np.float32), t0_vaeenc=np.stack(ve)[:, None].astype(np.float32),
                     t0_mid_global=FE["vae_enc_mean"][c][None].astype(np.float32))
print(f"encoded {len(info)} conditioning frames; object files {len(od)}", flush=True)
np.savez(os.path.join(a.out, "scene_feats.npz"), ids=np.array(sorted(info)), **{k: np.stack([v[c] for c in sorted(info)]) for k, v in FE.items()})
thr = float(np.percentile([info[c]["real"] for c in dev], 25))
lab = lambda c: None if info[c]["real"] < thr else (True if min(info[c]["mr"]) >= 0.4 else False if max(info[c]["mr"]) < 0.4 else None)


def fit(ids, E):
    X = np.stack([E[c] for c in ids]); Y = np.array([lab(c) for c in ids])
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd; v = Z[Y].mean(0) - Z[~Y].mean(0); return mu, sd, v / np.linalg.norm(v)


def auc(s, y):
    s, y = np.array(s), np.array(y, bool); pos, neg = s[y], s[~y]
    return float(np.mean([(x > w) + 0.5 * (x == w) for x in pos for w in neg])) if len(pos) and len(neg) else float("nan")


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def lodo(E, L):
    s_, y_ = [], []
    for d in sorted({info[c]["drive"] for c in dl}):
        tr = [c for c in dl if info[c]["drive"] != d]; te = [c for c in dl if info[c]["drive"] == d]
        Y = np.array([L[c] for c in tr])
        if Y.all() or not Y.any(): continue
        X = np.stack([E[c] for c in tr]); m_, s0 = X.mean(0), X.std(0) + 1e-6; Z = (X - m_) / s0; w = Z[Y].mean(0) - Z[~Y].mean(0)
        s_ += [float(((E[c] - m_) / s0) @ w) for c in te]; y_ += [L[c] for c in te]
    return auc(s_, y_)


dl = [c for c in dev if lab(c) is not None]; hl = [c for c in ho if lab(c) is not None]; hm = [c for c in ho if info[c]["real"] >= thr]
print(f"dev: {len(dl)} labelled ({sum(lab(c) for c in dl)} always moving), held-out {len(hl)} labelled ({sum(not lab(c) for c in hl)} always frozen), real-motion threshold {thr:.4f}", flush=True)
res = {"real_motion_threshold": thr, "n_dev": len(dl), "n_ho": len(hl), "n_ho_frozen": sum(not lab(c) for c in hl)}
r = np.random.default_rng(0)
for name, E in FE.items():
    out = {"dim": len(next(iter(E.values()))), "auc_dev_lodo": lodo(E, {c: lab(c) for c in dl})}
    out["perm95_dev_lodo"] = float(np.percentile([lodo(E, dict(zip(dl, r.permutation([lab(c) for c in dl])))) for _ in range(200)], 95))
    mu, sd, v = fit(dl, E); score = {c: float(((E[c] - mu) / sd) @ v) for c in info}
    out["auc_ho"] = auc([score[c] for c in hl], [lab(c) for c in hl])
    out["spearman_ho_meanMR"] = spearman([score[c] for c in hm], [np.mean(info[c]["mr"]) for c in hm])
    out["spearman_ho_real_motion"] = spearman([score[c] for c in ho], [info[c]["real"] for c in ho])
    out["spearman_dev_real_motion"] = spearman([score[c] for c in dev], [info[c]["real"] for c in dev])
    res[name] = out; print(name, json.dumps(out), flush=True)
json.dump(res, open(os.path.join(a.out, "vae_scene.json"), "w"), indent=1)
