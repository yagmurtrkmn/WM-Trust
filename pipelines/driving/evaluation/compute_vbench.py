#!/usr/bin/env python
"""VBench-style dimensions that are meaningful for surgical video, gen vs GT.

Only four of VBench's sixteen dimensions are applicable here. The rest depend on
natural-image models -- GRiT (object class, multiple objects, color, spatial
relationship), Tag2Text (scene), UMT (human action), ViCLIP (style/overall
consistency) -- and this project has already established, at length, that such
models do not transfer to surgical endoscopy (see experiments/hallucination).
Aesthetic and Imaging Quality are trained on natural photographs and would
penalise endoscopic footage for reasons unrelated to generation quality.

Computed here:
  * Temporal Flickering  -- mean abs frame-to-frame difference (no model)
  * Dynamic Degree       -- mean optical-flow magnitude (reuses compute_flow)
  * Subject Consistency  -- DINO ViT-B/16 feature cosine similarity across frames
  * Background Consistency -- CLIP ViT-B/32 feature cosine similarity across frames

The last two follow VBench's formulation: for each frame, average the similarity
to the FIRST frame and to the PREVIOUS frame, then average over frames.

IMPORTANT: VBench reports absolute scores against its own prompt suite. Those are
not interpretable for surgical video, which is far outside that distribution.
Every dimension is therefore reported for the generation AND its paired real
clip, and the ratio is the quantity to read -- the same discipline used for the
motion analysis in round 1.

Usage:
  python compute_vbench.py --manifest ../round2/manifest.json \
      --gen-dir ../round2/outputs --out ../round2/metrics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from video_utils import read_video

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def temporal_flickering(v: np.ndarray) -> float:
    """VBench: mean absolute difference between consecutive frames, [0,1] scale.
    Higher = more flicker. Reported raw; compare against the real clip."""
    d = np.abs(np.diff(v.astype(np.float32) / 255.0, axis=0))
    return float(d.mean())


def dynamic_degree(v: np.ndarray) -> float:
    """VBench uses RAFT; Farneback magnitude is the same quantity and is what the
    rest of this project already uses, so results stay comparable across reports."""
    import cv2
    g = [cv2.cvtColor(cv2.resize(f, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2GRAY) for f in v]
    mags = []
    for a, b in zip(g[:-1], g[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(float(np.linalg.norm(fl, axis=2).mean() / 0.5))
    return float(np.mean(mags)) if mags else float("nan")


class FeatureConsistency:
    """Subject (DINO) and Background (CLIP) consistency, VBench formulation."""

    def __init__(self):
        self._dino = self._clip = None

    def _load_dino(self):
        if self._dino is None:
            from transformers import AutoImageProcessor, AutoModel
            self._dproc = AutoImageProcessor.from_pretrained("facebook/dino-vitb16")
            self._dino = AutoModel.from_pretrained("facebook/dino-vitb16").to(DEVICE).eval()
        return self._dproc, self._dino

    def _load_clip(self):
        if self._clip is None:
            from transformers import CLIPImageProcessor, CLIPVisionModel
            self._cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self._clip = CLIPVisionModel.from_pretrained(
                "openai/clip-vit-base-patch32").to(DEVICE).eval()
        return self._cproc, self._clip

    @staticmethod
    def _score(feats: torch.Tensor) -> float:
        """Mean over frames of (sim-to-first + sim-to-previous) / 2."""
        f = torch.nn.functional.normalize(feats, dim=-1)
        first = (f[1:] * f[0:1]).sum(-1)
        prev = (f[1:] * f[:-1]).sum(-1)
        return float(((first + prev) / 2).mean())

    def _embed(self, v, proc, model, batch=16):
        out = []
        with torch.no_grad():
            for i in range(0, len(v), batch):
                px = proc(images=list(v[i:i + batch]), return_tensors="pt").to(DEVICE)
                h = model(**px).last_hidden_state[:, 0]      # CLS token
                out.append(h.float().cpu())
        return torch.cat(out)

    def subject(self, v):
        p, m = self._load_dino()
        return self._score(self._embed(v, p, m))

    def background(self, v):
        p, m = self._load_clip()
        return self._score(self._embed(v, p, m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-features", action="store_true",
                    help="only the two model-free dimensions")
    args = ap.parse_args()

    mpath = Path(args.manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads(mpath.read_text())
    fc = None if args.skip_features else FeatureConsistency()

    results = {}
    for m in samples:
        name = m["name"]
        gen_p = Path(args.gen_dir) / f"{name}.mp4"
        gt_p = Path(m["gt_clip"])
        if not gt_p.is_absolute():
            gt_p = mpath.parent / gt_p
        if not gen_p.exists():
            print(f"SKIP {name}: generation missing")
            continue
        gen, gt = read_video(gen_p), read_video(gt_p)
        T = min(len(gen), len(gt))
        gen, gt = gen[:T], gt[:T]

        row = {
            "frames": T,
            "flicker_gen": temporal_flickering(gen), "flicker_gt": temporal_flickering(gt),
            "dynamic_gen": dynamic_degree(gen), "dynamic_gt": dynamic_degree(gt),
        }
        if fc is not None:
            row.update({
                "subject_gen": fc.subject(gen), "subject_gt": fc.subject(gt),
                "background_gen": fc.background(gen), "background_gt": fc.background(gt),
            })
        for k in ("flicker", "dynamic", "subject", "background"):
            if f"{k}_gen" in row:
                den = row[f"{k}_gt"]
                row[f"{k}_ratio"] = row[f"{k}_gen"] / den if den else float("nan")
        results[name] = row
        print(f"{name:28s} flicker {row['flicker_gen']:.4f}/{row['flicker_gt']:.4f} "
              f"dyn {row['dynamic_gen']:.2f}/{row['dynamic_gt']:.2f}"
              + (f" subj {row['subject_gen']:.3f}/{row['subject_gt']:.3f}"
                 f" bg {row['background_gen']:.3f}/{row['background_gt']:.3f}"
                 if fc is not None else ""))

    # aggregate
    agg = {}
    for k in ("flicker", "dynamic", "subject", "background"):
        g = [r[f"{k}_gen"] for r in results.values() if f"{k}_gen" in r]
        t = [r[f"{k}_gt"] for r in results.values() if f"{k}_gt" in r]
        if g:
            agg[k] = {"gen_mean": float(np.mean(g)), "gt_mean": float(np.mean(t)),
                      "ratio": float(np.mean(g) / np.mean(t)) if np.mean(t) else None}
    (out / "vbench.json").write_text(
        json.dumps({"samples": results, "aggregate": agg}, indent=2, default=float) + "\n")

    print(f"\n{'dimension':22s} {'generated':>10s} {'real':>10s} {'ratio':>8s}")
    for k, v in agg.items():
        print(f"{k:22s} {v['gen_mean']:10.4f} {v['gt_mean']:10.4f} "
              f"{(v['ratio'] if v['ratio'] is not None else float('nan')):8.3f}")
    print(f"\n-> {out/'vbench.json'}")


if __name__ == "__main__":
    main()
