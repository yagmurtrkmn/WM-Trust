"""Shared video I/O for metric scripts: decode mp4 -> numpy via ffmpeg pipe."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


def _tool(name):
    """Find ffmpeg/ffprobe: next to the interpreter (conda env) first, then PATH."""
    cand = Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found in {cand.parent} or PATH")
    return found


def video_dims(path):
    out = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def read_video(path, resize=None):
    """Decode a video to uint8 array (T, H, W, 3). Optional (w, h) resize."""
    w, h = video_dims(path)
    if resize is not None:
        w, h = resize
    raw = subprocess.run(
        [_tool("ffmpeg"), "-v", "error", "-i", str(path),
         *(["-vf", f"scale={w}:{h}"] if resize else []),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True).stdout
    n = len(raw) // (h * w * 3)
    return np.frombuffer(raw[: n * h * w * 3], dtype=np.uint8).reshape(n, h, w, 3)
