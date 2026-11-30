"""Shared paths and video I/O of the face study. Real and generated clips are written by
the SAME encoder settings, so compression cannot differ between the two sources."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wmtrust import paths

ROOT = paths.get("OUT_ROOT", "face_fairness")             # clips/, gen/, results/, reports/, logs/
DATA = paths.get("DATA_ROOT", "casual_conversations")     # annotations, videos and the participant tables
VID = DATA / "videos" / "fairness" / "vid" / "stereotype"
CLIPS = ROOT / "clips" / "wan22"
GEN = ROOT / "gen" / "wan22"
CONFIGS = Path(__file__).parent                           # wan22.json
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"
WAN_DIR = paths.get("CKPT_ROOT", "Wan2.2-TI2V-5B-Diffusers")   # the model repository at the revision in wan22.json
FF_MODELS = paths.get("CKPT_ROOT", "fair_face_models")          # the two FairFace ResNet-34 state dicts

W, H = 1280, 704           # Wan2.2-TI2V-5B native 720p
FPS_OUT, N_OUT = 24, 121   # 5.04 s

# near-lossless H.264, identical for real.mp4 and seed<k>.mp4
X264 = ["-crf", "12", "-preset", "medium"]


def write_video(path: Path, frames, fps: int = FPS_OUT) -> None:
    """frames: iterable of HxWx3 uint8 RGB, or float in [0, 1]."""
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=None,
                           pixelformat="yuv420p", output_params=X264, macro_block_size=16)
    for f in frames:
        f = np.asarray(f)
        if f.dtype != np.uint8:
            f = (np.clip(f, 0, 1) * 255).round().astype(np.uint8)
        w.append_data(f)
    w.close()


def read_video(path: Path) -> np.ndarray:
    import imageio.v2 as imageio
    r = imageio.get_reader(str(path))
    out = np.stack([f for f in r])
    r.close()
    return out
