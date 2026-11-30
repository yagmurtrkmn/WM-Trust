"""Video decode and encode through ffmpeg pipes.

ffmpeg and ffprobe are taken from the interpreter's own bin/ folder first (the conda env ships
them), then from PATH.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

JPEG_QUALITY = 2  # ffmpeg -q:v for the JPEG frame folders SAM 2 reads


def tool(name: str) -> str:
    """Path of ``ffmpeg`` / ``ffprobe``: next to the interpreter (conda env) first, then PATH."""
    cand = Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found in {cand.parent} or PATH")
    return found


def ffmpeg(args: Sequence[str | os.PathLike]) -> None:
    """Run ``ffmpeg -hide_banner -loglevel error -y <args>`` and raise if it fails."""
    subprocess.run([tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def video_dims(path: str | os.PathLike) -> tuple[int, int]:
    """(width, height) of the first video stream."""
    out = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    s = json.loads(out)["streams"][0]
    return s["width"], s["height"]


def read_video(path: str | os.PathLike, resize: tuple[int, int] | None = None) -> np.ndarray:
    """Decode a video to a uint8 array (T, H, W, 3), RGB.

    ``resize=(w, h)`` scales in ffmpeg (its default bicubic ``scale`` filter), as the FVD sets of
    compute_fvd / evaluate_stage2_full did; frames resized with OpenCV are in surgwm.metrics.fvd.
    """
    w, h = video_dims(path)
    if resize is not None:
        w, h = resize
    raw = subprocess.run(
        [tool("ffmpeg"), "-v", "error", "-i", str(path),
         *(["-vf", f"scale={w}:{h}"] if resize else []),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    n = len(raw) // (h * w * 3)
    return np.frombuffer(raw[: n * h * w * 3], dtype=np.uint8).reshape(n, h, w, 3)


def extract_jpegs(video: str | os.PathLike, out_dir: str | os.PathLike, quality: int = JPEG_QUALITY) -> int:
    """Write every frame as ``out_dir/00001.jpg ...`` (the folder layout SAM 2 reads); returns the count."""
    out_dir = Path(out_dir)
    subprocess.run(
        [tool("ffmpeg"), "-v", "error", "-y", "-i", str(video), "-q:v", str(quality), f"{out_dir}/%05d.jpg"],
        check=True,
    )
    return len(list(out_dir.glob("*.jpg")))


def encode_jpegs(
    frame_dir: str | os.PathLike,
    dst: str | os.PathLike,
    fps: int = 16,
    crf: int = 20,
    pattern: str = "%05d.jpg",
) -> None:
    """Encode a numbered JPEG folder to H.264 mp4 (yuv420p), as the track overlays were made."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [tool("ffmpeg"), "-v", "error", "-y", "-framerate", str(fps), "-i", f"{frame_dir}/{pattern}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), str(dst)],
        check=True,
    )  # fmt: skip
