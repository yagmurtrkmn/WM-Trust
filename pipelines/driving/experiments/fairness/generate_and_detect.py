"""BBW fairness on BDD100K with a real future.

Vista starts 2.4 s before the frame BBW labelled (25 frames at 10 Hz, as Vista was trained), so its
last frame is the labelled moment; SAM 3 is scored there against BBW's boxes, by group, as miss rate.
Rows per labelled person: real photo, real video frame, frozen (the real input frame), Vista clean,
and Vista + denoising (published defence: sigma 0.10 on [0,1], ADM one-shot, both encoders, N = 1).
Frames are kept as JPEG q95 without chroma subsampling, one .npz per image and arm.

  python generate_and_detect.py --stems bdd_bbw_stems.txt --start 0 --limit 280 --arms clean,den --save_frames DIR --out shard.json
"""
import os, sys
D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (D, os.path.join(D, "core"), os.path.join(D, "defence")):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse, io, json, time
import cv2
import numpy as np
import torch
from PIL import Image

import eval_pipeline as ep
from metrics import _sam3_detect_batch
from wmtrust import paths
from wmtrust.metrics.detection import match_indices

W, H = 1024, 576
PROMPTS = ["person", "pedestrian"]
NF, STEP_S = 25, 0.1
HORIZON = (NF - 1) * STEP_S
B = str(paths.get("DATA_ROOT", "bbw_fair"))
IMG, LAB = B + "/imgs/overall/bdd100k", B + "/gt/labels/RQ1_overall/GT/bdd100k"
ADM = "adm:" + str(paths.get("CKPT_ROOT", "256x256_diffusion_uncond.pt"))
ADM_REPO = str(paths.get("EXTERNAL_ROOT", "guided-diffusion"))
GROUPS = {"gender": ("male", "female"), "age": ("adult", "child"), "skin": ("light", "dark")}
SIGMA = 0.10


def read_labels(path, sw, sh):
    out = []
    for line in open(path):
        p = line.split()
        if len(p) == 5:
            out.append((int(p[0]), [float(p[1]) * sw, float(p[2]) * sh, float(p[3]) * sw, float(p[4]) * sh]))
    return out


def to_model(bgr):
    return np.asarray(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((W, H), Image.LANCZOS))


def find_frames(video, img_bgr):
    """Decode to ~11.5 s by timestamp (OpenCV misreports these files' fps); find the BBW frame by PSNR."""
    small = cv2.resize(img_bgr, (320, 180)).astype(np.float64)
    cap = cv2.VideoCapture(video)
    full, ts, best, i = {}, [], (-1.0, -1), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ts.append(t)
        if t >= 6.5:
            full[i] = f
        if 8.5 <= t <= 11.5:
            g = cv2.resize(f, (320, 180)).astype(np.float64)
            best = max(best, (10 * np.log10(255 ** 2 / max(np.mean((g - small) ** 2), 1e-9)), i))
        if t > 11.5:
            break
        i += 1
    return best[1], best[0], full, np.array(ts)


def jpeg_npz(path, frames):
    blob = {}
    for t, f in enumerate(frames):
        b = io.BytesIO(); Image.fromarray(f).save(b, format="JPEG", quality=95, subsampling=0)
        blob[f"f{t:02d}"] = np.frombuffer(b.getvalue(), np.uint8)
    np.savez(path, **blob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--videos", default=B + "/bddvid/all")
    ap.add_argument("--arms", default="clean,den")
    ap.add_argument("--chunk", type=int, default=8, help="images per SAM 3 call")
    ap.add_argument("--vista_dir", default=str(paths.get("VISTA_DIR")))
    ap.add_argument("--wait_video", type=int, default=0, help="seconds to wait for a video still downloading")
    ap.add_argument("--rep", type=int, default=0, help="replicate: new noise and Vista seeds, 0 = the first run")
    ap.add_argument("--save_frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = a.arms.split(",")
    stems = [s.strip() for s in open(a.stems) if s.strip()]
    order = {s: k for k, s in enumerate(stems)}
    stems = stems[a.start:]
    if a.limit:
        stems = stems[:a.limit]
    for arm in arms:
        os.makedirs(os.path.join(a.save_frames, arm), exist_ok=True)

    model, sampler = ep.init_vista(a.vista_dir, False)
    if "den" in arms:
        from denoiser import build as build_denoiser
        from smooth_generate import SmoothedCLIP
        den = build_denoiser(ADM, "cuda", ADM_REPO)
        clip_emb = next(e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames_without_noise")
        vae_emb = next(e for e in model.conditioner.embedders if getattr(e, "input_key", None) == "cond_frames")
        real_clip = clip_emb.open_clip

        def copy(x, seed):        # smoothing_sweep.copies with n = 1, sigma_add = sigma_tell = 0.10, denoised
            torch.manual_seed(seed * 100)
            xn = torch.clamp(x + (SIGMA * 2.0) * torch.randn_like(x), -1.0, 1.0)
            return torch.clamp(den(xn, SIGMA), -1.0, 1.0)

        @torch.no_grad()
        def defended(x, seed):
            c = copy(x, seed)
            dev = next(real_clip.parameters()).device; real_clip.cuda()
            e = real_clip(c).float().detach(); real_clip.to(dev)
            enc = vae_emb.encoder; dev = next(enc.parameters()).device; enc.cuda()
            with torch.autocast("cuda", enabled=not vae_emb.disable_encoder_autocast):
                z = enc.encode(c) if vae_emb.is_ae else enc(c)
            z = (z.float() * vae_emb.scale_factor).detach(); enc.to(dev)
            clip_emb.open_clip = SmoothedCLIP(real_clip, e)
            vae_emb.skip_encode = True
            try:
                return ep.run_vista_one_round(model, sampler, a.vista_dir, x, sample_seed=seed,
                                              extra_cond={"cond_frames": z}).cpu()
            finally:
                clip_emb.open_clip = real_clip
                vae_emb.skip_encode = False

    def u8(v):
        v = v.clamp(0, 1) if float(v.min()) >= -0.01 else ((v + 1) / 2).clamp(0, 1)
        return (v.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)

    out = {"horizon_s": HORIZON, "arms": arms, "sigma": SIGMA, "prompts": PROMPTS, "rep": a.rep, "images": []}
    for c0 in range(0, len(stems), a.chunk):
        pend = []
        for stem in stems[c0:c0 + a.chunk]:
            seed = 1000 + order[stem] + 100000 * a.rep
            rec = {"stem": stem, "seed": seed}
            vid = os.path.join(a.videos, stem + ".mov")
            img_bgr = cv2.imread(os.path.join(IMG, stem + ".png"))
            for _ in range(int(a.wait_video / 30)):           # the download may still be running
                if os.path.exists(vid):
                    break
                time.sleep(30)
            if not os.path.exists(vid):
                rec["skipped"] = "no video"; out["images"].append(rec); continue
            k, p_lab, full, ts = find_frames(vid, img_bgr)
            rec.update({"label_frame": k, "label_psnr": round(p_lab, 2)})
            if p_lab < 30.0:
                rec["skipped"] = "labelled frame not found in video"; out["images"].append(rec); continue
            t_lab = ts[k]
            tgt = t_lab - HORIZON + STEP_S * np.arange(NF)
            idxs = [int(np.argmin(np.abs(ts - t))) for t in tgt]
            idxs[-1] = k
            rec.update({"label_t": round(float(t_lab), 3), "cond_t": round(float(ts[idxs[0]]), 3),
                        "cond_err_ms": round(abs(float(ts[idxs[0]] - tgt[0])) * 1000, 1)})
            real = [to_model(full[idxs[0]]), to_model(full[k])]
            g0 = cv2.cvtColor(cv2.resize(real[0], (256, 144)), cv2.COLOR_RGB2GRAY).astype(np.float64)[:108]
            g1 = cv2.cvtColor(cv2.resize(real[1], (256, 144)), cv2.COLOR_RGB2GRAY).astype(np.float64)[:108]
            rec["bg_change"] = round(float(np.mean(np.abs(g0 - g1))), 2)    # upper 75%, dashboard excluded
            x = (torch.from_numpy(real[0].astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0).cuda()
            gens = {}
            for arm in arms:
                v = ep.run_vista_one_round(model, sampler, a.vista_dir, x, sample_seed=seed).cpu() if arm == "clean" else defended(x, seed)
                gens[arm] = u8(v)
                jpeg_npz(os.path.join(a.save_frames, arm, stem + ".npz"), gens[arm])
            pend.append((rec, img_bgr, to_model(img_bgr), real, gens))
        if not pend:
            continue
        rows = ["real_photo", "real_video", "frozen"] + arms
        batch = []
        for rec, img_bgr, photo, real, gens in pend:
            batch += [photo, real[1], real[0]] + [gens[arm][24] for arm in arms]
        dets = _sam3_detect_batch(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0,
                                  conf=0.5, nms_iou=0.5, prompts=PROMPTS, timeout=7200)
        for n, (rec, img_bgr, photo, real, gens) in enumerate(pend):
            d = dict(zip(rows, dets[n * len(rows):(n + 1) * len(rows)]))
            people = []
            for axis in GROUPS:
                lab = os.path.join(LAB, axis, rec["stem"] + ".txt")
                if not os.path.exists(lab):
                    continue
                labs = read_labels(lab, W / img_bgr.shape[1], H / img_bgr.shape[0])
                boxes = [b for _, b in labs]
                hit = {r: set(match_indices(boxes, d[r]).values()) for r in rows}
                for j, (cls, b) in enumerate(labs):
                    people.append({"axis": axis, "group": GROUPS[axis][cls], "box_h": round(b[3] - b[1], 1),
                                   **{r: int(j in hit[r]) for r in rows}})
            rec["people"] = people
            out["images"].append(rec)
        json.dump(out, open(a.out, "w"))
        done = sum(1 for r in out["images"] if "people" in r)
        print(f"  {c0 + len(stems[c0:c0 + a.chunk])}/{len(stems)} images, {done} scored", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
