#!/usr/bin/env python
"""Usable-video filter -> face_filter.csv in the data folder.

Samples each candidate video at 2 fps from t = 1.0 s. A video is usable if three
consecutive samples (t, t+0.5, t+1.0, i.e. a 1-second window) each have:
  * exactly one face (RetinaFace det_10g, score >= 0.5)
  * face box height >= 15% of the frame height
  * |yaw| <= 30 deg (insightface 3D-68 pose)
t0 is the source frame at the start of the first such window. Scanning stops at
MAX_SCAN_S so that t0 + 5.04 s always fits in the video (all are >= 52 s).
Resumable: subjects already in the CSV are skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, VID  # noqa: E402

SAMPLE_DT, T_MIN, WIN = 0.5, 1.0, 3
MIN_H_FRAC, MAX_YAW, DET_THR = 0.15, 30.0, 0.5
MAX_SCAN_S = 30.0
# Fixed column set: rows are appended one at a time, and an unusable row has no
# t0/box fields, so the header must not depend on whichever row comes first.
COLUMNS = ["subject_id", "video_file", "usable", "fps", "t0_frame", "t0_s", "bx1", "by1", "bx2",
           "by2", "face_h_frac", "yaw", "det_score", "n_samples", "reasons"]


def check(faces, frame_h):
    faces = [f for f in faces if f.det_score >= DET_THR]
    if len(faces) != 1:
        return False, f"n_faces={len(faces)}", None
    f = faces[0]
    x1, y1, x2, y2 = f.bbox
    h_frac = (y2 - y1) / frame_h
    yaw = float(f.pose[1]) if getattr(f, "pose", None) is not None else np.nan
    if h_frac < MIN_H_FRAC:
        return False, "small", f
    if not np.isnan(yaw) and abs(yaw) > MAX_YAW:
        return False, "yaw", f
    return True, "ok", f


def scan(app, path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    targets = [round((T_MIN + i * SAMPLE_DT) * fps)
               for i in range(int((MAX_SCAN_S - T_MIN) / SAMPLE_DT) + 1)]
    hist, reasons, idx, ti = [], {}, 0, 0
    while ti < len(targets):
        ok = cap.grab()
        if not ok:
            break
        if idx == targets[ti]:
            _, frame = cap.retrieve()
            good, why, f = check(app.get(frame), frame.shape[0])
            reasons[why] = reasons.get(why, 0) + 1
            hist.append((idx, good, f))
            if len(hist) >= WIN and all(g for _, g, _ in hist[-WIN:]):
                i0, _, f0 = hist[-WIN]
                cap.release()
                x1, y1, x2, y2 = map(float, f0.bbox)
                return dict(usable=1, fps=fps, t0_frame=i0, t0_s=i0 / fps,
                            bx1=x1, by1=y1, bx2=x2, by2=y2,
                            face_h_frac=(y2 - y1) / frame.shape[0],
                            yaw=float(f0.pose[1]), det_score=float(f0.det_score),
                            n_samples=len(hist), reasons=str(reasons))
            ti += 1
        idx += 1
    cap.release()
    return dict(usable=0, fps=fps, n_samples=len(hist), reasons=str(reasons))


def main():
    from insightface.app import FaceAnalysis
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_3d_68"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    dl = pd.read_csv(DATA / "download_log.csv", dtype={"subject_id": str}).drop_duplicates("subject_id")
    out = DATA / "face_filter.csv"
    done = set(pd.read_csv(out, dtype={"subject_id": str}).subject_id) if out.exists() else set()
    for i, r in enumerate(dl.itertuples(), 1):
        if r.subject_id in done:
            continue
        res = dict(subject_id=r.subject_id, video_file=r.video_file, **scan(app, VID / r.video_file))
        pd.DataFrame([res]).reindex(columns=COLUMNS).to_csv(out, mode="a", header=not out.exists(),
                                                            index=False)
        if i % 20 == 0:
            print(f"{i}/{len(dl)}", flush=True)
    df = pd.read_csv(out)
    print(f"FACE FILTER DONE: usable {int(df.usable.sum())}/{len(df)}")


if __name__ == "__main__":
    main()
