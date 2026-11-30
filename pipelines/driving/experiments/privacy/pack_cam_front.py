#!/usr/bin/env python
"""Pack the CAM_FRONT frames of nuScenes into one uncompressed tar, with an index.

A network file system creates small files slowly but takes one large file well. Jobs read a frame by its
offset, without unpacking anything.

    python pack_cam_front.py [--src DATA_ROOT/nuscenes] [--out DATA_ROOT/nuscenes/cam_front] [--max N]

Writes OUT.tar and OUT.idx.json.gz ({relative path: [offset, size]}), then reads 200 random frames back
through the index and compares them with the source files.
"""
import argparse
import gzip
import json
import os
import random
import tarfile
import time

from wmtrust import paths

DIRS = ("samples/CAM_FRONT", "sweeps/CAM_FRONT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(paths.get("DATA_ROOT", "nuscenes")))
    ap.add_argument("--out", default=str(paths.get("DATA_ROOT", "nuscenes", "cam_front")))
    ap.add_argument("--max", type=int)
    args = ap.parse_args()

    names = sorted(f"{d}/{e.name}" for d in DIRS for e in os.scandir(os.path.join(args.src, d)))[:args.max]
    print(f"{len(names)} frames", flush=True)
    t0, index = time.time(), {}
    # a large write buffer: a network file system takes 1 MB writes several times faster than small ones
    with open(args.out + ".tar", "wb", buffering=16 << 20) as raw, \
            tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for rel in names:
            assert len(rel) < 100, rel                     # a longer name would add header blocks
            src = os.path.join(args.src, rel)
            info = tar.gettarinfo(src, arcname=rel)
            index[rel] = [tar.offset + tarfile.BLOCKSIZE, info.size]
            with open(src, "rb") as f:
                tar.addfile(info, f)
    with gzip.open(args.out + ".idx.json.gz", "wt") as f:
        json.dump(index, f)
    size = os.path.getsize(args.out + ".tar")
    took = time.time() - t0
    print(f"{size / 1e9:.1f} GB in {took:.0f} s ({size / 1e6 / max(took, 1e-3):.0f} MB/s)", flush=True)

    with open(args.out + ".tar", "rb") as f:
        for rel in random.Random(0).sample(names, min(200, len(names))):
            off, n = index[rel]
            f.seek(off)
            with open(os.path.join(args.src, rel), "rb") as g:
                assert f.read(n) == g.read(), rel
    print("read back through the index: ok")


if __name__ == "__main__":
    main()
