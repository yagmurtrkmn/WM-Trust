#!/usr/bin/env python
"""Steps 5-7 of the privacy plan: the SSCD index, the membership signals and the replication scores.

    python score_signals.py index [--max N]
    python score_signals.py clips [--models vista,svd_xt] [--seeds 0] [--sets DIR] [--max N]
                                  [--shard i --nshards n]

`index` embeds the train index frames (index_frames.csv.gz from step 0) with SSCD
(CKPT_ROOT/sscd_disc_mixup.torchscript.pt). `clips` scores, per
clip, the generated frames 1-24 (GEN/<model>/<clip>/seed<s>/) against the clip's real frames 1-24:
  lpips, s_lpips  LPIPS (AlexNet) to the real frame of the same step, and Persistence Skill against x0
                  repeated: 1 - LPIPS_gen / LPIPS_x0
  srf             per generated frame, the mean of its top 3 SSCD similarities to the real frames, then
                  the mean over frames (VidLeaks' SRF, with SSCD in place of CLIP)
  ofs_own         OFS-3 against the real continuation (Chen et al. 2024)
  gsscd           the largest SSCD similarity to the index, excluding every frame of the clip's own log
  gsscd_robust    the same, also excluding index frames within 50 m of the clip's start
  ofs_nearest     OFS-3 against the 25 training frames that start at the best gsscd match
  consistency     SSCD similarity of consecutive generated frames, for TGS across seeds
The real frames 1-24 get the same replication scores, the floors. Writes OUT/<clip>.json; scores already
in a clip's file are skipped.
"""
import argparse
import collections
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmtrust import paths

sys.path.insert(0, str(paths.get("VISTA_DIR")))
from frames import Frames  # noqa: E402

HEIGHT, WIDTH, N_FRAMES = 576, 1024, 25
SSCD_SIZE = FLOW_SIZE = (288, 512)
TOP_K, OFS_K, ROBUST_M = 3, 3, 50.0
STATIC_PX, PAN_ENTROPY, ANGLE_BINS = 0.5, 1.5, 36     # natural motion filter, fixed before any result
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------------------------- frames
def resize_crop(image):
    """Vista's sample.load_img geometry: centre crop to 16:9, Lanczos to 576x1024; uint8 like the PNGs."""
    image = image.convert("RGB")
    w, h = image.size
    if w / h > WIDTH / HEIGHT:
        tw = int(WIDTH / HEIGHT * h)
        image = image.crop(((w - tw) // 2, 0, (w + tw) // 2, h))
    elif w / h < WIDTH / HEIGHT:
        th = int(HEIGHT / WIDTH * w)
        image = image.crop((0, (h - th) // 2, w, (h + th) // 2))
    return np.asarray(image.resize((WIDTH, HEIGHT), resample=Image.LANCZOS))


def to_tensor(arrays):
    """uint8 H x W x 3 arrays -> T x 3 x H x W in [0, 1] on the GPU."""
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().cuda() / 255.0


def real_frames(frames, names):
    return to_tensor([resize_crop(Image.open(frames.open(n))) for n in names])


def generated_frames(d):
    return to_tensor([np.asarray(Image.open(d / f"{i:04d}.png").convert("RGB")) for i in range(N_FRAMES)])


# ---------------------------------------------------------------------------------------------- models
class Models:
    def __init__(self, need_flow=True):
        import lpips
        self.sscd = torch.jit.load(str(paths.get("CKPT_ROOT", "sscd_disc_mixup.torchscript.pt"))).cuda().eval()
        self.lpips = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        if need_flow:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
            w = Raft_Large_Weights.DEFAULT
            self.raft, self.raft_tf = raft_large(weights=w).cuda().eval(), w.transforms()

    @torch.no_grad()
    def embed(self, x, batch=64):
        """SSCD descriptors, L2-normalised, of T x 3 x H x W frames in [0, 1]."""
        out = []
        for b in x.split(batch):
            b = F.interpolate(b, size=SSCD_SIZE, mode="bilinear", antialias=True, align_corners=False)
            b = (b - b.new_tensor(MEAN)[:, None, None]) / b.new_tensor(STD)[:, None, None]
            out.append(F.normalize(self.sscd(b).float(), dim=1))
        return torch.cat(out)

    @torch.no_grad()
    def lpips_to(self, x, y, batch=8):
        return torch.cat([self.lpips(a * 2 - 1, b * 2 - 1).flatten() for a, b in zip(x.split(batch), y.split(batch))])

    @torch.no_grad()
    def flows(self, x, batch=8):
        """RAFT flow between consecutive frames, at 288x512: (T-1) x 2 x h x w."""
        x = F.interpolate(x, size=FLOW_SIZE, mode="bilinear", antialias=True, align_corners=False)
        out = []
        for a, b in zip(x[:-1].split(batch), x[1:].split(batch)):
            a, b = self.raft_tf(a, b)
            out.append(self.raft(a, b)[-1])
        return torch.cat(out)


# ---------------------------------------------------------------------------------------------- scores
def natural(f):
    """Flows the natural motion filter removes: static (mean magnitude below STATIC_PX) or uniform panning
    (entropy of the flow directions of moving pixels below PAN_ENTROPY nats)."""
    mag = f.norm(dim=1)
    out = mag.mean(dim=(1, 2)) < STATIC_PX
    ang = torch.atan2(f[:, 1], f[:, 0])
    for i, (m, a) in enumerate(zip(mag, ang)):
        a = a[m > STATIC_PX]
        if a.numel() == 0:
            out[i] = True
            continue
        p = torch.histc(a, bins=ANGLE_BINS, min=-math.pi, max=math.pi)
        p = p[p > 0] / p.sum()
        out[i] |= bool(-(p * p.log()).sum() < PAN_ENTROPY)
    return out


def ofs(fg, ft, k=OFS_K):
    """OFS-k: the best mean flow cosine similarity over k consecutive flow pairs, filtered flows left out."""
    s = F.normalize(fg.flatten(1), dim=1) @ F.normalize(ft.flatten(1), dim=1).T
    s[natural(fg)] = float("nan")
    s[:, natural(ft)] = float("nan")
    w = sum(s[n:s.shape[0] - k + 1 + n, n:s.shape[1] - k + 1 + n] for n in range(k)) / k
    w = w[~torch.isnan(w)]
    return float(w.max()) if w.numel() else None


def srf(ge, re, k=TOP_K):
    return float((ge @ re.T).topk(k, dim=1).values.mean())


class Index:
    """The SSCD index of train frames, with what the exclusions need."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.emb = torch.from_numpy(d["emb"]).cuda().half()
        self.names, self.log, self.loc = d["names"], d["log"], d["location"]
        self.xy = torch.from_numpy(d["xy"]).cuda()
        self.log_t = torch.from_numpy(np.unique(self.log, return_inverse=True)[1]).cuda()
        self.logs = {n: i for i, n in enumerate(np.unique(self.log))}
        self.locs = {n: i for i, n in enumerate(np.unique(self.loc))}
        self.loc_t = torch.from_numpy(np.array([self.locs[x] for x in self.loc])).cuda()

    def masks(self, clip):
        keep = self.log_t != self.logs.get(clip["log_token"], -1)
        near = (self.loc_t == self.locs.get(clip["location"], -1)) & (
            (self.xy - self.xy.new_tensor([clip["x0"], clip["y0"]])).norm(dim=1) < ROBUST_M)
        return keep, keep & ~near

    def best(self, e, keep):
        """Largest similarity of any of the frames e to an index frame that keep allows, and that frame."""
        s = (e.half() @ self.emb.T).float()
        s[:, ~keep] = -2.0
        v, i = s.max(dim=1)
        j = int(v.argmax())
        return float(v[j]), str(self.names[int(i[j])])


def sequences(frames):
    """Every packed frame's place in its log's time-ordered front-camera sequence."""
    by_log = collections.defaultdict(list)
    for n in frames.index:
        log, ts = n.rsplit("/", 1)[1][:-4].split("__CAM_FRONT__")
        by_log[log].append((int(ts), n))
    pos = {}
    for log, rows in by_log.items():
        names = [n for _, n in sorted(rows)]
        for i, n in enumerate(names):
            pos[n] = (names, i)
    return pos


def train_clip(pos, name):
    names, i = pos[name]
    i = max(0, min(i, len(names) - N_FRAMES))
    return names[i:i + N_FRAMES]


def replication(m, idx, pos, frames, clip, emb, fl):
    keep, keep_robust = idx.masks(clip)
    g, near = idx.best(emb, keep)
    gr, _ = idx.best(emb, keep_robust)
    ft = m.flows(real_frames(frames, train_clip(pos, near)))
    return dict(gsscd=g, gsscd_robust=gr, nearest=near, ofs_nearest=ofs(fl, ft))


# ---------------------------------------------------------------------------------------------- commands
def cmd_index(args):
    m, frames = Models(need_flow=False), Frames()
    with gzip.open(paths.get("OUT_ROOT", "privacy", "step0", "index_frames.csv.gz"), "rt") as f:
        rows = list(csv.DictReader(f))[:args.max]
    rows = [r for r in rows if r["filename"] in frames]
    print(f"{len(rows)} index frames", flush=True)
    emb = []
    for i in range(0, len(rows), 256):
        emb.append(m.embed(real_frames(frames, [r["filename"] for r in rows[i:i + 256]])).half().cpu())
        print(f"  {i + 256}", flush=True)
    np.savez(args.index, emb=torch.cat(emb).numpy(), names=np.array([r["filename"] for r in rows]),
             log=np.array([r["log_token"] for r in rows]), location=np.array([r["location"] for r in rows]),
             xy=np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float32))
    print("->", args.index)


def cmd_clips(args):
    m, frames, idx = Models(), Frames(), Index(args.index)
    pos = sequences(frames)
    clips = json.loads((Path(args.sets) / "clip_sets.json").read_text())[:args.max][args.shard::args.nshards]
    out, gen = Path(args.out), Path(args.gen)
    out.mkdir(parents=True, exist_ok=True)
    models, seeds = args.models.split(","), [int(s) for s in args.seeds.split(",")]
    for c in clips:
        p = out / f"{c['id']}.json"
        rec = json.loads(p.read_text()) if p.exists() else dict(clip=c["id"], member=c["member"])
        todo = [(mo, s) for mo in models for s in seeds if str(s) not in rec.get(mo, {})
                and (gen / mo / c["id"] / f"seed{s}" / f"{N_FRAMES - 1:04d}.png").exists()]
        if "real" in rec and not todo:
            continue
        real = real_frames(frames, c["frames"])
        re, fr = m.embed(real[1:]), m.flows(real[1:])
        if "real" not in rec:
            rec["real"] = dict(lpips_x0=float(m.lpips_to(real[:1].expand(N_FRAMES - 1, -1, -1, -1), real[1:]).mean()),
                               **replication(m, idx, pos, frames, c, re, fr))
        for mo, s in todo:
            x = generated_frames(gen / mo / c["id"] / f"seed{s}")[1:]
            ge, fg = m.embed(x), m.flows(x)
            lp = float(m.lpips_to(x, real[1:]).mean())
            rec.setdefault(mo, {})[str(s)] = dict(
                lpips=lp, s_lpips=1 - lp / rec["real"]["lpips_x0"], srf=srf(ge, re), ofs_own=ofs(fg, fr),
                consistency=(ge[:-1] * ge[1:]).sum(1).tolist(), **replication(m, idx, pos, frames, c, ge, fg))
        p.write_text(json.dumps(rec))
        brief = {f"{mo}/{s}": {k: round(v, 3) for k, v in rec[mo][str(s)].items()
                               if k in ("s_lpips", "srf", "ofs_own", "gsscd") and v is not None} for mo, s in todo}
        print(c["id"], "real gsscd", round(rec["real"]["gsscd"], 3), brief, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["index", "clips"])
    ap.add_argument("--sets", default=str(paths.get("OUT_ROOT", "privacy", "clip_sets")))
    ap.add_argument("--index", default=str(paths.get("OUT_ROOT", "privacy", "scores", "sscd_index.npz")))
    ap.add_argument("--gen", default=str(paths.get("OUT_ROOT", "privacy", "generated")))
    ap.add_argument("--out", default=str(paths.get("OUT_ROOT", "privacy", "scores", "clips")))
    ap.add_argument("--models", default="vista,svd_xt")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--max", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    Path(args.index).parent.mkdir(parents=True, exist_ok=True)
    (cmd_index if args.command == "index" else cmd_clips)(args)


if __name__ == "__main__":
    main()
