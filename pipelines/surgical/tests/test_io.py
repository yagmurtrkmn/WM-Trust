import subprocess

import numpy as np
import pytest
import torch

from surgwm.io.frames import load_frame, read_bgr, read_rgb, save_frame, write_rgb
from surgwm.io.jsonfile import read_json, write_json
from surgwm.io.video import read_video, tool, video_dims


def test_json_roundtrip(tmp_path):
    p = write_json(tmp_path / "a" / "x.json", {"b": [1, 2.5]}, indent=1)
    assert p.read_text() == '{\n "b": [\n  1,\n  2.5\n ]\n}\n'
    assert read_json(p) == {"b": [1, 2.5]}
    write_json(p, {"v": np.float32(0.5)}, indent=None, default=float)
    assert p.read_text() == '{"v": 0.5}\n'


def test_rgb_roundtrip(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    write_rgb(tmp_path / "f.png", rgb)
    assert np.array_equal(read_rgb(tmp_path / "f.png"), rgb)
    assert np.array_equal(read_bgr(tmp_path / "f.png"), rgb[..., ::-1])


def test_tensor_frame_roundtrip(tmp_path):
    rgb = np.random.default_rng(1).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    write_rgb(tmp_path / "f.png", rgb)
    x = load_frame(tmp_path / "f.png", device="cpu")
    assert x.shape == (1, 3, 1, 6, 8) and x.dtype == torch.float32
    assert float(x.min()) >= -1 and float(x.max()) <= 1
    save_frame(x, tmp_path / "g.png")
    assert np.array_equal(read_rgb(tmp_path / "g.png"), rgb)


def test_read_video(tmp_path):
    try:
        ff = tool("ffmpeg")
    except FileNotFoundError:
        pytest.skip("no ffmpeg")
    dst = tmp_path / "c.mp4"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=64x48:d=0.5:r=16",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)  # fmt: skip
    assert video_dims(dst) == (64, 48)
    v = read_video(dst)
    assert v.shape == (8, 48, 64, 3) and v.dtype == np.uint8
    assert read_video(dst, resize=(32, 24)).shape == (8, 24, 32, 3)
