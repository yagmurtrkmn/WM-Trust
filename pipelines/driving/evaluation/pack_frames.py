"""Pack a frame store's 25-JPEG-per-clip directories into one file per clip.

Scratch here is limited by inode count, not bytes: 25 files per clip-arm exhausts the million-file
quota long before the terabytes run out. The pack holds the *same* JPEG bytes in one npz, so the
pixels are identical and only the file count drops, by 25x.

Nothing is deleted until the pack has been read back and every byte compared, so an interrupted
run leaves the store readable either way.

  python pack_frames.py --store DIR            # pack, keep originals
  python pack_frames.py --store DIR --delete   # pack, verify, unlink
"""
import argparse
import glob
import os
import sys

import numpy as np


def pack_clip(clip_dir, out_path):
    """Write one npz holding every fNN.jpg in clip_dir, verbatim."""
    jpgs = sorted(glob.glob(os.path.join(clip_dir, "f*.jpg")))
    if not jpgs:
        return None
    blob = {os.path.splitext(os.path.basename(p))[0]: np.frombuffer(open(p, "rb").read(),
                                                                    dtype=np.uint8)
            for p in jpgs}
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, **blob)
    os.replace(tmp, out_path)
    return jpgs


def verify(out_path, jpgs):
    """Every original byte must come back out of the pack."""
    z = np.load(out_path)
    try:
        if len(z.files) != len(jpgs):
            return False
        for p in jpgs:
            k = os.path.splitext(os.path.basename(p))[0]
            if k not in z.files or z[k].tobytes() != open(p, "rb").read():
                return False
        return True
    finally:
        z.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True, help="directory holding <slug>/clipNNNNN/fNN.jpg")
    ap.add_argument("--delete", action="store_true", help="unlink the jpgs once the pack verifies")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many clips (0 = all)")
    args = ap.parse_args()

    clips = sorted(glob.glob(os.path.join(args.store, "*", "clip*")))
    clips = [c for c in clips if os.path.isdir(c)]
    if args.limit:
        clips = clips[:args.limit]
    print("%d clip directories under %s" % (len(clips), args.store), flush=True)

    packed = freed = skipped = failed = 0
    for i, c in enumerate(clips):
        out = c + ".npz"
        if os.path.exists(out) and not glob.glob(os.path.join(c, "f*.jpg")):
            skipped += 1
            continue
        jpgs = pack_clip(c, out)
        if jpgs is None:
            skipped += 1
            continue
        if not verify(out, jpgs):
            print("  VERIFY FAILED, leaving originals: %s" % c, flush=True)
            os.remove(out)
            failed += 1
            continue
        packed += 1
        if args.delete:
            for p in jpgs:
                os.remove(p)
            os.rmdir(c)
            freed += len(jpgs) - 1
        if (i + 1) % 500 == 0:
            print("  %d/%d packed=%d freed_inodes=%d failed=%d"
                  % (i + 1, len(clips), packed, freed, failed), flush=True)

    print("done: packed %d, skipped %d, failed %d, inodes freed %d"
          % (packed, skipped, failed, freed), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
