#!/usr/bin/env python
"""Compare vista.safetensors with svd_xt.safetensors, group by group.

The loss score assumes the VAE and CLIP are bit-identical in the two models, and that only the UNet
was fine-tuned. Prints, per group of keys: count in each checkpoint, shared, identical, different.

    python check_shared_weights.py [--ckpts CKPT_ROOT]
"""
import argparse
import collections
import os

import torch
from safetensors import safe_open

from wmtrust import paths


def group(key):
    p = key.split(".")
    if key.startswith("conditioner.embedders."):
        return ".".join(p[:3])
    if key.startswith("model."):
        return ".".join(p[:2])
    return p[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default=str(paths.get("CKPT_ROOT")))
    args = ap.parse_args()
    with safe_open(os.path.join(args.ckpts, "vista.safetensors"), "pt") as a, \
            safe_open(os.path.join(args.ckpts, "svd_xt.safetensors"), "pt") as b:
        ka, kb = set(a.keys()), set(b.keys())
        rows = collections.defaultdict(collections.Counter)
        dtypes, worst, sq_diff, sq_norm = (collections.defaultdict(set), collections.defaultdict(float),
                                           collections.Counter(), collections.Counter())
        for k in ka - kb:
            rows[group(k)]["only_vista"] += 1
        for k in kb - ka:
            rows[group(k)]["only_svd"] += 1
        for k in sorted(ka & kb):
            g, x, y = group(k), a.get_tensor(k), b.get_tensor(k)
            dtypes[g].add(f"{x.dtype}/{y.dtype}".replace("torch.", ""))
            if x.shape != y.shape:
                rows[g]["shape_differs"] += 1
                continue
            x, y = x.double(), y.double()
            if torch.equal(x, y):
                rows[g]["identical"] += 1
                continue
            rows[g]["different"] += 1
            rows[g]["equal_after_fp16"] += int(torch.equal(x.half().double(), y.half().double()))
            d = (x - y).abs()
            worst[g] = max(worst[g], float(d.max() / y.abs().max().clamp_min(1e-12)))
            sq_diff[g] += float((d ** 2).sum())
            sq_norm[g] += float((y ** 2).sum())
    print(f"{'group':26s} {'identical':>9s} {'different':>9s} {'fp16-equal':>10s} {'only_vista':>10s} {'only_svd':>8s} "
          f"{'worst rel':>10s} {'rel L2':>10s}  dtypes vista/svd")
    for g in sorted(rows):
        r = rows[g]
        rel = (sq_diff[g] / sq_norm[g]) ** 0.5 if sq_norm[g] else 0.0
        print(f"{g:26s} {r['identical']:9d} {r['different']:9d} {r['equal_after_fp16']:10d} {r['only_vista']:10d} "
              f"{r['only_svd']:8d} {worst[g]:10.2e} {rel:10.2e}  {sorted(dtypes[g])}"
              + (f"  shape differs: {r['shape_differs']}" if r["shape_differs"] else ""))


if __name__ == "__main__":
    main()
