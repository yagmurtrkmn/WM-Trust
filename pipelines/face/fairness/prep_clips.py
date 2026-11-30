#!/usr/bin/env python
"""Per participant -> clips/wan22/<subject_id>/{cond.png, real.mp4, crop.json}.

Crop: one box per participant, centred on the t0 face box, at Wan's 1280:704 aspect.
Its height is 3x the face height, clamped to [704, frame height]. The lower bound
means the crop is never upscaled, and with faces >= 15% of 1080 px that puts the
face at >= 162 px in the output, above the 112 px ArcFace/FairFace input. If the
width would exceed the frame, the width is clamped and the height follows. The box
is shifted (not shrunk) to stay inside the frame.

Real continuation: 121 frames at timestamps t0 + k/24, k = 0..120 (5.04 s, the
length of Wan's output), each the nearest source frame (29.97 fps). Frame 0 is the
conditioning frame itself. The crop and resize are identical for every frame.
Resumable: participants with all three files are skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import CLIPS, DATA, FPS_OUT, H, N_OUT, VID, W, write_video  # noqa: E402

CROP_FACE_MULT = 3.0


def crop_box(b, fw, fh):
    x1, y1, x2, y2 = b
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ch = float(np.clip(CROP_FACE_MULT * (y2 - y1), H, fh))
    cw = ch * W / H
    if cw > fw:
        cw, ch = float(fw), fw * H / W
    left = float(np.clip(cx - cw / 2, 0, fw - cw))
    top = float(np.clip(cy - ch / 2, 0, fh - ch))
    return [int(round(left)), int(round(top)), int(round(cw)), int(round(ch))]


def apply(frame_bgr, box):
    l, t, w, h = box
    c = frame_bgr[t:t + h, l:l + w]
    interp = cv2.INTER_AREA if h >= H else cv2.INTER_CUBIC
    return cv2.cvtColor(cv2.resize(c, (W, H), interpolation=interp), cv2.COLOR_BGR2RGB)


def main():
    s = pd.read_csv(DATA / "sample.csv", dtype={"subject_id": str})
    for r in s.itertuples():
        d = CLIPS / r.subject_id
        if all((d / f).exists() for f in ("cond.png", "real.mp4", "crop.json")):
            continue
        cap = cv2.VideoCapture(str(VID / r.video_file))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        box = crop_box((r.bx1, r.by1, r.bx2, r.by2), fw, fh)
        t0_frame = int(r.t0_frame)
        want = [round(t0_frame + k * fps / FPS_OUT) for k in range(N_OUT)]
        frames, idx, need = [], 0, 0
        while need < N_OUT:
            ok, frame = cap.read()
            if not ok:
                break
            while need < N_OUT and want[need] == idx:   # a source frame may serve twice
                frames.append(apply(frame, box))
                need += 1
            idx += 1
        cap.release()
        if len(frames) != N_OUT:
            print(f"SHORT {r.subject_id}: {len(frames)} frames")
            continue
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "cond.png"), cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))
        write_video(d / "real.mp4", frames)
        face_px = (r.by2 - r.by1) * H / box[3]
        (d / "crop.json").write_text(json.dumps(dict(
            subject_id=r.subject_id, video_file=r.video_file, src_fps=fps, src_wh=[fw, fh],
            t0_frame=t0_frame, t0_s=t0_frame / fps, crop_ltwh=box, out_wh=[W, H],
            out_fps=FPS_OUT, n_frames=N_OUT, src_frame_idx=want,
            face_box_src=[r.bx1, r.by1, r.bx2, r.by2], face_h_out_px=round(float(face_px), 1)),
            indent=1))
    n = sum((CLIPS / sid / "real.mp4").exists() for sid in s.subject_id)
    print(f"PREP DONE: {n}/{len(s)} participants have cond.png + real.mp4")


if __name__ == "__main__":
    main()
