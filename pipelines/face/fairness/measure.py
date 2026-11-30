#!/usr/bin/env python
"""One measurement pipeline, applied identically to real.mp4 and every seed<k>.mp4
-> results/measurements.parquet (long format: one row per participant x source x seed x t).

Time grid: t = 0, 0.5, ..., 5.0 s -> frame round(24 t) = 0, 12, ..., 120.

Face tracking: insightface buffalo_l detection at every grid time. At t = 0 the track is
seeded with the t0 face box from the face filter, mapped into crop coordinates. At each t the
tracked face is the detection with the highest IoU with the previous tracked box. face_lost = 1
if there is no detection or the best IoU is < 0.1; the previous box is then carried forward.

Identity: id_sim(t) = cosine(ArcFace(t), ArcFace(x0)). x0 = cond.png, the uncompressed
conditioning image, is the SAME reference for real and generated video; id_sim(0) therefore
shows each source's own frame-0 deviation (compression for real, the model's first frame for gen).

Skin tone: three patches placed from the 5 detector keypoints (eyes, nose, mouth corners),
in face geometry (IOD = inter-ocular distance; "down" = from the eye midpoint towards the mouth
midpoint):
  cheeks    centre = midpoint(eye, same-side mouth corner) pushed 0.20 IOD outwards from the
            nose; half-size 0.14 IOD (already inset from the face edge, i.e. "eroded")
  forehead  centre = eye midpoint - 0.45 IOD * down; half-size 0.30 IOD wide x 0.10 IOD tall
Pixels with L* < 10 or L* > 95 are excluded (shadows, specular highlights). sRGB -> CIELab with
skimage; ITA = atan2(L* - 50, b*) in degrees (= arctan((L* - 50)/b*) for b* > 0), from the median
L* and median b* over the mask. Reported: ITA (all 3 patches) and ITA_cheek (cheeks only, a
hair-robust check), dITA(t) = ITA(t) - ITA(0), dL(t) = L*(t) - L*(0); positive = lighter.
frame_lum = mean L* of the whole frame, to separate global brightness drift from skin drift.

Perceived attributes: FairFace (VMDT copy). Faces are aligned by a similarity transform
of the 5 keypoints onto the ArcFace template, placed in a 300 px chip with 0.25 padding, to
mimic FairFace's dlib chips (300 px, padding 0.25); then Resize 224, ImageNet normalisation, as
in FairFace predict.py. Gender and age come from the 7-race model (as in predict.py), race4 from
the 4-race model. flip_* = prediction at t differs from this video's prediction at t = 0.
exp_age = sum(p_bin * bin midpoint).

Motion: motion = mean |grayscale diff| (0-1) between consecutive GRID frames (0.5 s
apart); motion_frame = the same between consecutive video frames (1/24 s); face_motion = mean
tracked-box-centre displacement between grid times / box height.
The frozen threshold is NOT applied here; it is set from the full motion distribution (analyze.py).

Resumable: participants already in results/measure_parts/ are skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from skimage.color import rgb2lab

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIPS, DATA, FF_MODELS, GEN, H, RESULTS, W, read_video  # noqa: E402

GRID = [round(24 * t / 2) for t in range(11)]          # frames 0, 12, ..., 120
T_S = [i / 2 for i in range(11)]
IOU_MIN, DET_THR = 0.1, 0.5
L_MIN, L_MAX = 10.0, 95.0
SEEDS = (0, 1)
FF_DIR = FF_MODELS
RACE4 = ["White", "Black", "Asian", "Indian"]
AGE_BINS = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
AGE_MID = np.array([1, 6, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 75.0])
ARCFACE_TPL = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class FairFace:
    def __init__(self, device):
        self.dev = device
        self.m7, self.m4 = (self._load(n) for n in ("fairface_alldata_20191111.pt",
                                                     "fairface_alldata_4race_20191111.pt"))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        # FairFace chip: 300 px, padding 0.25 -> face spans 300 / 1.5 = 200 px, offset 50
        self.tpl = ARCFACE_TPL / 112.0 * 200.0 + 50.0

    def _load(self, name):
        net = torchvision.models.resnet34(weights=None)
        net.fc = torch.nn.Linear(net.fc.in_features, 18)
        net.load_state_dict(torch.load(FF_DIR / name, map_location="cpu"))
        return net.eval().to(self.dev)

    def chip(self, rgb, kps):
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), self.tpl, method=cv2.LMEDS)
        return cv2.warpAffine(rgb, M, (300, 300), borderValue=0)

    @torch.no_grad()
    def __call__(self, chips):
        x = torch.from_numpy(np.stack(chips)).to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear",
                                            antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        o7, o4 = self.m7(x).cpu().numpy(), self.m4(x).cpu().numpy()
        sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)  # noqa: E731
        return sm(o7[:, 7:9]), sm(o7[:, 9:18]), sm(o4[:, :4])


def skin_masks(shape, kps):
    le, re, nose, lm, rm = kps
    iod = float(np.linalg.norm(re - le))
    eye_mid, mouth_mid = (le + re) / 2, (lm + rm) / 2
    down = (mouth_mid - eye_mid) / (np.linalg.norm(mouth_mid - eye_mid) + 1e-6)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]

    def rect(c, hw, hh):
        return (np.abs(xx - c[0]) <= hw) & (np.abs(yy - c[1]) <= hh)

    cheeks = np.zeros(shape, bool)
    for eye, mouth in ((le, lm), (re, rm)):
        c = (eye + mouth) / 2
        out = c - nose
        out = out / (np.linalg.norm(out) + 1e-6)
        cheeks |= rect(c + 0.20 * iod * out, 0.14 * iod, 0.14 * iod)
    fore = rect(eye_mid - 0.45 * iod * down, 0.30 * iod, 0.10 * iod)
    return cheeks, cheeks | fore


def ita_stats(lab, mask):
    L, b = lab[..., 0][mask], lab[..., 2][mask]
    keep = (L >= L_MIN) & (L <= L_MAX)
    if keep.sum() < 20:
        return np.nan, np.nan, np.nan, int(keep.sum())
    Lm, bm = float(np.median(L[keep])), float(np.median(b[keep]))
    return float(np.degrees(np.arctan2(Lm - 50.0, bm))), Lm, bm, int(keep.sum())


def measure_video(app, ff, frames, seed_box, ref_emb):
    rows, box, chips, chip_idx = [], seed_box, [], []
    gray = frames.astype(np.float32).mean(-1) / 255.0
    motion_frame = float(np.abs(np.diff(gray, axis=0)).mean())
    for gi, (fi, t) in enumerate(zip(GRID, T_S)):
        rgb = frames[fi]
        dets = [d for d in app.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)) if d.det_score >= DET_THR]
        best = max(dets, key=lambda d: iou(d.bbox, box), default=None)
        best_iou = iou(best.bbox, box) if best is not None else 0.0
        r = dict(t=t, frame=fi, n_faces=len(dets), track_iou=round(best_iou, 4),
                 frame_lum=float(rgb2lab(rgb[::4, ::4])[..., 0].mean()))
        if best is None or best_iou < IOU_MIN:
            r.update(face_lost=1)
        else:
            box = [float(v) for v in best.bbox]
            # Lab and masks only inside the face box padded by 50% (all patches lie inside the
            # face): rgb2lab is per pixel, so this gives the same numbers at a fraction of the cost.
            bw, bh = box[2] - box[0], box[3] - box[1]
            x0r, y0r = max(0, int(box[0] - 0.5 * bw)), max(0, int(box[1] - 0.5 * bh))
            x1r, y1r = min(W, int(box[2] + 0.5 * bw)), min(H, int(box[3] + 0.5 * bh))
            roi = rgb[y0r:y1r, x0r:x1r]
            lab = rgb2lab(roi)
            cheek_m, all_m = skin_masks(roi.shape[:2], best.kps - np.array([x0r, y0r], np.float32))
            ita, Lm, bm, npx = ita_stats(lab, all_m)
            ita_c, _, _, _ = ita_stats(lab, cheek_m)
            r.update(face_lost=0, id_sim=float(np.dot(best.normed_embedding, ref_emb)),
                     ITA=ita, ITA_cheek=ita_c, L_skin=Lm, b_skin=bm, skin_px=npx,
                     face_box_h=(box[3] - box[1]) / H, cx=(box[0] + box[2]) / 2,
                     cy=(box[1] + box[3]) / 2, det_score=float(best.det_score))
            chips.append(ff.chip(rgb, best.kps))
            chip_idx.append(gi)
        rows.append(r)
    if chips:
        pg, pa, pr = ff(chips)
        for j, gi in enumerate(chip_idx):
            rows[gi].update(p_male=float(pg[j, 0]), fairface_gender=["Male", "Female"][int(pg[j].argmax())],
                            age_bin=AGE_BINS[int(pa[j].argmax())], exp_age=float(pa[j] @ AGE_MID),
                            race4=RACE4[int(pr[j].argmax())],
                            **{f"p_race4_{n}": float(pr[j, k]) for k, n in enumerate(RACE4)})
    df = pd.DataFrame(rows)
    # changes relative to THIS video's t = 0
    base = df.iloc[0]
    for col in ("ITA", "ITA_cheek"):
        df["d" + col] = df[col] - base.get(col, np.nan) if col in df else np.nan
    df["dL"] = df["L_skin"] - base.get("L_skin", np.nan) if "L_skin" in df else np.nan
    # ITA is ill-conditioned when b* is small (dim, low-chroma video): report db* as well, so
    # skin lightening (dL) and yellowing/chroma (db) can be read without the arctan.
    df["db"] = df["b_skin"] - base.get("b_skin", np.nan) if "b_skin" in df else np.nan
    for col, flip in (("fairface_gender", "flip_gender"), ("race4", "flip_race4"), ("age_bin", "flip_age")):
        if col in df and isinstance(base.get(col), str):
            df[flip] = np.where(df[col].notna(), (df[col] != base[col]).astype(float), np.nan)
        else:
            df[flip] = np.nan
    if "p_male" in df:
        df["dp_male"] = df["p_male"] - base.get("p_male", np.nan)
        df["dexp_age"] = df["exp_age"] - base.get("exp_age", np.nan)
    tracked = df[df.face_lost == 0]
    disp = np.hypot(np.diff(tracked.cx), np.diff(tracked.cy)) / (tracked.face_box_h.values[:-1] * H) \
        if len(tracked) > 1 else np.array([np.nan])
    g = gray[GRID]
    df["motion"] = float(np.abs(np.diff(g, axis=0)).mean())
    df["motion_frame"] = motion_frame
    df["face_motion"] = float(np.nanmean(disp))
    return df


def main():
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    ff = FairFace("cuda")

    parts = RESULTS / "measure_parts"
    parts.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(DATA / "sample.csv", dtype={"subject_id": str})
    only = set(sys.argv[1:])
    for i, r in enumerate(s.itertuples(), 1):
        if only and r.subject_id not in only:
            continue
        out = parts / f"{r.subject_id}.parquet"
        if out.exists():
            continue
        crop = json.loads((CLIPS / r.subject_id / "crop.json").read_text())
        l, t, cw, ch = crop["crop_ltwh"]
        bx = crop["face_box_src"]
        seed_box = [(bx[0] - l) * W / cw, (bx[1] - t) * H / ch, (bx[2] - l) * W / cw, (bx[3] - t) * H / ch]
        cond = cv2.imread(str(CLIPS / r.subject_id / "cond.png"))
        ref = [d for d in app.get(cond) if d.det_score >= DET_THR]
        ref = max(ref, key=lambda d: iou(d.bbox, seed_box))
        dfs = []
        videos = [("real", None, CLIPS / r.subject_id / "real.mp4")] + \
                 [("gen", k, GEN / r.subject_id / f"seed{k}.mp4") for k in SEEDS]
        for src, seed, path in videos:
            d = measure_video(app, ff, read_video(path), seed_box, ref.normed_embedding)
            d.insert(0, "seed", seed)
            d.insert(0, "source", src)
            dfs.append(d)
        d = pd.concat(dfs, ignore_index=True)
        d.insert(0, "subject_id", r.subject_id)
        d.insert(0, "model", "wan22")
        for c in ("gender", "skin_type", "skin_group", "age", "age_group"):
            d[c] = getattr(r, c)
        d["cond_face_box_h"] = (ref.bbox[3] - ref.bbox[1]) / H
        d.to_parquet(out, index=False)
        if i % 10 == 0:
            print(f"{i}/{len(s)}", flush=True)
    if only:
        return
    allp = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
    allp.to_parquet(RESULTS / "measurements.parquet", index=False)
    print(f"MEASURE DONE: {allp.subject_id.nunique()} participants, {len(allp)} rows")


if __name__ == "__main__":
    main()
