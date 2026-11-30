"""CLIP and VAE dose ladder (copy of push_clip_embedding.py, same clips, same store, new arms). Held-out clips: (A) frozen (s0 MR < 0.4), (B) nearly still (real
motion in the held-out lowest quarter), (C) 5 good clips. CLIP on the conditioning-frame embedding (1x = dev gap, 3x,
random at 3x). VAE on the latent the U-Net receives: the vae_lat_grid direction upsampled to 72x128, added to the
cond_frames embedder output and to encode_first_stage, |delta| = 0.26 / 0.78 of that latent's norm (CLIP's relative size).
Store layout of track_objects.py (PNG f00..f24 + meta); one GIF per clip.
  python push_clip_embedding_ladder.py --part 0/4 --out OUT_ROOT/repe/inpush19
"""
import argparse, glob, io, json, os, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wmtrust import paths
p = argparse.ArgumentParser()
p.add_argument("--driving_dir", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
p.add_argument("--root", default=str(paths.get("DATA_ROOT", "nuscenes")))
p.add_argument("--repe", default=str(paths.get("OUT_ROOT", "repe")))
p.add_argument("--part", default="0/1"); p.add_argument("--out", required=True)
a = p.parse_args(); R = a.repe
ARMS = ["none", "clip1", "clip2", "clip3", "clip5", "cliprnd5", "vae025", "vae05", "vaernd05"]   # existing arms are loaded from the store
SCALE = {"clip1": 1.0, "clip2": 2.0, "clip3": 3.0, "clip5": 5.0, "cliprnd5": 5.0, "vae025": 0.25, "vae05": 0.5, "vaernd05": 0.5}
for arm in ARMS + ["gifs22"]: os.makedirs(os.path.join(a.out, arm), exist_ok=True)
FONT = ImageFont.truetype(str(paths.get("FONT_FILE")), 15)


def meta(path):
    z = np.load(path); m = json.loads(str(z["meta"])); z.close(); return m


# direction fit: dev clips with three seeds, real-motion threshold = dev 25th percentile
dev = sorted(int(os.path.basename(f)[4:9]) for f in glob.glob(os.path.join(R, "gen_nusc", "clip*.npz")))
info = {}
for c in dev:
    dirs = ["gen_nusc", "gen_nusc_s2", "gen_nusc_s3"]
    if all(os.path.exists(os.path.join(R, d, "clip%05d.npz" % c)) for d in dirs):
        ms = [meta(os.path.join(R, d, "clip%05d.npz" % c)) for d in dirs]; info[c] = {"real": ms[0]["real_motion"], "mr": [m["mr"] for m in ms]}
thr = float(np.percentile([info[c]["real"] for c in dev], 25))
lab = lambda c: None if info[c]["real"] < thr else (True if min(info[c]["mr"]) >= 0.4 else False if max(info[c]["mr"]) < 0.4 else None)
S = np.load(os.path.join(R, "vaedir", "scene_feats.npz")); row = {int(c): i for i, c in enumerate(S["ids"])}
dl = [c for c in dev if c in info and lab(c) is not None]; Y = np.array([lab(c) for c in dl])
DIR = {}
for key, name in (("clip", "clip"), ("vae", "vae_lat_grid")):
    X = np.stack([S[name][row[c]] for c in dl]); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
    v = Z[Y].mean(0) - Z[~Y].mean(0); v /= np.linalg.norm(v); gap = float((Z[Y] @ v).mean() - (Z[~Y] @ v).mean())
    DIR[key] = {"v": v, "sd": sd, "gap": gap, "feat_norm": float(np.linalg.norm(X, axis=1).mean())}
REL = np.linalg.norm(DIR["clip"]["gap"] * DIR["clip"]["v"] * DIR["clip"]["sd"]) / DIR["clip"]["feat_norm"]     # CLIP 1x relative size
print(f"dev {len(dl)} labelled ({int(Y.sum())} moving); CLIP 1x = {REL:.3f} of the mean embedding norm; VAE 1x/3x set to {REL:.3f}/{3 * REL:.3f} of the latent norm", flush=True)
# held-out clip sets from the stored seed-idx videos
ho = [int(c) for c in json.load(open(str(paths.get("MANIFEST_DIR", "probing", "ho_clips.json"))))["nusc"]]
hm = {c: meta(os.path.join(R, "ho", "nusc_s0", "clip%05d.npz" % c)) for c in ho if os.path.exists(os.path.join(R, "ho", "nusc_s0", "clip%05d.npz" % c))}
q = float(np.percentile([hm[c]["real_motion"] for c in hm], 25))
SA = sorted(c for c in hm if hm[c]["mr"] < 0.4); SB = sorted(c for c in hm if hm[c]["real_motion"] < q)
good = [c for c in hm if 0.8 <= hm[c]["mr"] <= 1.2 and hm[c]["real_motion"] >= q]; med = float(np.median([hm[c]["real_motion"] for c in good]))
SC = sorted(sorted(good, key=lambda c: abs(hm[c]["real_motion"] - med))[:5])
clips = sorted(set(SA) | set(SB) | set(SC))
k, K = (int(x) for x in a.part.split("/"))
print(f"held-out {len(hm)}: A frozen {len(SA)}, B nearly still {len(SB)} (real < {q:.4f}), C good {SC}; union {len(clips)} | this part {len(clips[k::K])}", flush=True)
assert json.load(open(os.path.join(a.out, "choice.json")))["clips"] == clips          # same clips as push_clip_embedding.py
sys.path.insert(0, a.driving_dir); sys.path.insert(0, os.path.join(a.driving_dir, "core"))
import torch
from core.eval_pipeline import init_vista, run_vista_one_round
from dataset_adapters import load_vista_frame
from wmtrust.metrics.pixel import motion_curve
model, sampler = init_vista(os.path.join(a.driving_dir, "Vista"), low_vram=False)
st = {"clip": None, "vae": None, "n_clip": 0, "n_emb": 0, "n_efs": 0, "vae_norm": 0.0, "lat_norm": 0.0}
embc = [e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames_without_noise"]; assert len(embc) == 1
embv = [e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames"]; assert len(embv) == 1


def clip_hook(mod, inp, out):
    if st["clip"] is None: return None
    st["n_clip"] += 1; return out + st["clip"].to(out.device, out.dtype)


def vae_add(z, tag):
    """z: [N, 4, 72, 128] scaled latents (identical copies of the conditioning frame); same relative push on every copy."""
    assert torch.is_tensor(z) and z.shape[1:] == (4, 72, 128), (tag, getattr(z, "shape", type(z)))
    n0 = float(z[0].float().norm()); d = st["vae"]["u"].to(z.device) * (st["vae"]["r"] * n0)
    st["vae_norm"], st["lat_norm"] = float(d.norm()), n0; st[tag] += 1
    return (z.float() + d[None]).to(z.dtype)


embc[0].register_forward_hook(clip_hook)
embv[0].register_forward_hook(lambda mod, inp, out: None if st["vae"] is None else vae_add(out, "n_emb"))
_efs = model.encode_first_stage
model.encode_first_stage = lambda x: _efs(x) if st["vae"] is None else vae_add(_efs(x), "n_efs")
man = json.load(open(str(paths.get("MANIFEST_DIR", "manifest_clear_btb.json"))))
to_t = lambda im: torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1.0


def setup(arm, idx):
    st.update(clip=None, vae=None, n_clip=0, n_emb=0, n_efs=0, vae_norm=0.0, lat_norm=0.0)
    if arm == "none": return
    s = SCALE[arm]; rnd = "rnd" in arm; rng = np.random.default_rng(idx)
    if arm.startswith("clip"):
        d = DIR["clip"]; raw = s * d["gap"] * d["v"] * d["sd"]
        if rnd: r = rng.standard_normal(len(raw)) * d["sd"]; raw = r / np.linalg.norm(r) * np.linalg.norm(raw)
        st["clip"] = torch.tensor(raw, dtype=torch.float32, device="cuda")
    else:
        d = DIR["vae"]; g = (rng.standard_normal(len(d["v"])) if rnd else d["v"]) * d["sd"]
        u = np.kron(g.reshape(4, 9, 16), np.ones((8, 8))); u /= np.linalg.norm(u)
        st["vae"] = {"u": torch.tensor(u, dtype=torch.float32), "r": s * REL}


def png(u8):
    bf = io.BytesIO(); Image.fromarray(u8).save(bf, format="PNG", compress_level=6); return np.frombuffer(bf.getvalue(), dtype=np.uint8)


def load(path):
    z = np.load(path); m = json.loads(str(z["meta"])); f = np.stack([np.asarray(Image.open(io.BytesIO(z["f%02d" % t].tobytes())).convert("RGB")) for t in range(25)]); z.close(); return f, m


LB = {"none": "no push", "clip1": "CLIP 1x", "clip2": "CLIP 2x", "clip3": "CLIP 3x", "clip5": "CLIP 5x", "cliprnd5": "CLIP random direction (5x size)",
      "vae025": "VAE 0.25x", "vae05": "VAE 0.5x", "vaernd05": "VAE random direction (0.5x size)"}
for idx in clips[k::K]:
    real = np.stack([np.asarray(load_vista_frame(os.path.join(a.root, f))) for f in man[idx]["frames"][:25]])
    rm = float(np.mean(motion_curve(real))); cond = to_t(real[0])[None].to("cuda"); V, M = {}, {}
    grp = "".join(g for g, s_ in (("A", SA), ("B", SB), ("C", SC)) if idx in s_)
    for arm in ARMS:
        outp = os.path.join(a.out, arm, f"clip{idx:05d}.npz")
        if os.path.exists(outp):
            V[arm], m = load(outp); M[arm] = m["mr"]; continue
        t0 = time.time(); setup(arm, idx)
        pred = run_vista_one_round(model, sampler, os.path.join(a.driving_dir, "Vista"), cond, sample_seed=idx)
        calls = {"clip": st["n_clip"], "emb": st["n_emb"], "efs": st["n_efs"]}; vn, ln = st["vae_norm"], st["lat_norm"]
        cn = float(st["clip"].norm()) if st["clip"] is not None else 0.0; st.update(clip=None, vae=None)
        if arm.startswith("clip"): assert calls["clip"] > 0, (arm, calls)
        if arm.startswith("vae"): assert calls["emb"] > 0 and calls["efs"] > 0, (arm, calls)
        gu8 = (pred.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8); gm = float(np.mean(motion_curve(gu8))); mr = gm / max(rm, 1e-9)
        blob = {"meta": json.dumps({"idx": idx, "arm": arm, "group": grp, "mr": mr, "gen_motion": gm, "real_motion": rm, "seed": idx, "s0_mr": hm[idx]["mr"],
                                    "clip_push_norm": cn, "vae_push_norm": vn, "latent_norm": ln, "hook_calls": calls})}
        for t in range(25): blob[f"f{t:02d}"] = png(gu8[t])
        np.savez(outp, **blob); V[arm], M[arm] = gu8, mr
        print(f"clip {idx} [{grp}] {arm}: mr {mr:.2f} (stored s0 {hm[idx]['mr']:.2f}), clip push {cn:.2f}, vae push {vn:.1f} / latent {ln:.1f}, calls {calls}, {time.time() - t0:.0f} s", flush=True)
    panels = [("real", real)] + [(f"{LB[arm]}   MR {M[arm]:.2f}", V[arm]) for arm in ARMS]
    Wp, Hp = 400, 225; out = []
    for t in range(25):
        cv = Image.new("RGB", (3 * Wp + 12, 4 * (Hp + 22) + 26), "white"); dr = ImageDraw.Draw(cv)
        dr.text((6, 5), f"clip {idx} [{grp}]: CLIP and VAE dose ladder, 'moving scene' direction, frame {t:02d}/24", fill="black", font=FONT)
        for j, (lb, f) in enumerate(panels):
            x, y = (j % 3) * (Wp + 6), 26 + (j // 3) * (Hp + 22)
            cv.paste(Image.fromarray(f[t]).resize((Wp, Hp), Image.LANCZOS), (x, y + 20)); dr.text((x + 4, y + 2), lb, fill="black", font=FONT)
        out.append(cv.convert("P", palette=Image.ADAPTIVE, colors=200))
    out[0].save(os.path.join(a.out, "gifs22", f"clip{idx}.gif"), save_all=True, append_images=out[1:], duration=200, loop=0, optimize=True)
    print("gif", idx, flush=True)
print("done", flush=True)
