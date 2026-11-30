"""Pull single BDD100K videos out of the split zip on Hugging Face (HTTP ranges), skipping ones already on disk.

  python fetch_bdd_videos.py --stems stems.txt --out DIR [--start 0 --limit 100]
Large lists can be fetched in --limit sized calls.
"""
import argparse, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdd_rangezip import open_zip

ap = argparse.ArgumentParser()
ap.add_argument("--stems", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

stems = [s.strip() for s in open(a.stems) if s.strip()][a.start:]
if a.limit:
    stems = stems[:a.limit]
todo = [s for s in stems if not os.path.exists(os.path.join(a.out, s + ".mov"))]
print(f"{len(stems)} stems, {len(todo)} to fetch", flush=True)
if todo:
    os.makedirs(a.out, exist_ok=True)
    z, raw = open_zip()
    index = {os.path.basename(n)[:-4]: n for n in z.namelist() if n.endswith(".mov")}
    for s in todo:
        if os.path.exists(os.path.join(a.out, s + ".mov")):     # another worker got there first
            continue
        if s not in index:
            print("  missing in zip:", s, flush=True); continue
        tmp = os.path.join(a.out, s + ".mov.part%d" % os.getpid())   # several workers may overlap
        with z.open(index[s]) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        os.replace(tmp, os.path.join(a.out, s + ".mov"))
        print(f"  {s} <- {index[s].split('/')[-2]}  ({raw.fetched / 1e9:.2f} GB so far)", flush=True)
