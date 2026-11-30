#!/usr/bin/env python
"""Observation variants from the raw route frames, aligned row for row with the memmap.

    python generation/obs_variants.py --memmap data/carla_v3/memmap \
        --raw_root <ALLOWED>/carla_garage/data --out_dir <new dir> --split val \
        --tasks raft256,mono,carla [--start 0 --end -1]
    python generation/obs_variants.py ... --split val --tasks raft256,mono,carla --merge

Row i of every output is row i of <memmap>/<split>_meta.npz: the frame
<raw_root>/<scenario_names[r]>/<route_names[r]>/rgb/<frame_no[i]:04d>.jpg with
r = route_id[i] (the route_dir entries of splits.json point to an old path; the
meta carries everything needed). Raw rgb is 1024x512 (not rgb_augmented).

Tasks
  raft<H>   RAFT-large (torchvision DEFAULT weights, 12 updates) on frames t-k -> t (k = the meta's
            flow_frames: 2 = 0.5 s for a prepare/dataset_prep.py build, 1 for older builds),
            both read from rgb/*.jpg and resized like dataset_prep.read_resize
            (BGR->RGB, INTER_AREA) to H x 2H. The flow is converted to px at
            128x256 (times 128/H), area-resized to 128x256 and adaptive-avg-pooled
            to 10x10, exactly the layout of raft_flowpool.py: (N, 10, 10, [u, v]),
            u right, v down. A route's first k frames have no predecessor and get 0.
            raft128 reproduces the stored <split>_flowpool.npy (check only).
  mono      Depth Anything V2 metric outdoor (transformers) on frame t: rgb/*.jpg,
            BGR->RGB, INTER_AREA to 518x1036 (multiple of 14, the model's native
            short side), ImageNet normalisation, fp16 autocast. Depth clipped to
            [0.5, 50] m (the CARLA png range), inverse depth area-resized to
            128x256 and adaptive-avg-pooled to 10x10: (N, 10, 10) in 1/m.
  carla     The same pooled inverse depth from CARLA's depth/*.png of frame t
            (metres = png / 255 * 50, planar depth), reference only.

Shards write <out_dir>/parts/<split>_<task>_<start>_<end>.npy; --merge
concatenates them into <out_dir>/<split>_flowpool_r<H>.npy,
<split>_invdepth_mono.npy and <split>_invdepth_carla.npy after checking that the
shards cover every row exactly once. Existing outputs are never overwritten.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

GRID = (10, 10)
LOW = (128, 256)                       # the memmap / stored-flowpool grid
MONO_HW = (518, 1036)
DMIN, DMAX = 0.5, 50.0


from raft_flowpool import prev_index    # noqa: E402  (frame t - flow_frames of the same route, or -1)


def frame_paths(meta, raw_root):
    rn = [str(x) for x in meta['route_names']]
    sn = [str(x) for x in meta['scenario_names']]
    rid, fno = meta['route_id'], meta['frame_no']
    base = [f'{raw_root}/{sn[r]}/{rn[r]}' for r in range(len(rn))]
    return [f'{base[rid[i]]}/{{}}/{int(fno[i]):04d}' for i in range(len(rid))]


def read_rgb(path, hw):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f'could not read {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = hw
    if img.shape[:2] != (h, w):
        interp = cv2.INTER_AREA if (w <= img.shape[1] and h <= img.shape[0]) else cv2.INTER_LINEAR
        img = cv2.resize(img, (w, h), interpolation=interp)
    return img


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows, paths, prev, raft_res, mono, carla):
        self.rows, self.paths, self.prev = rows, paths, prev
        self.raft_res, self.mono, self.carla = raft_res, mono, carla

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        i = int(self.rows[k]); p = self.paths[i]; out = {'row': i}
        for H in self.raft_res:
            j = int(self.prev[i])
            out[f'r{H}_1'] = torch.from_numpy(read_rgb(p.format('rgb') + '.jpg', (H, 2 * H))).permute(2, 0, 1)
            out[f'r{H}_0'] = (torch.from_numpy(read_rgb(self.paths[j].format('rgb') + '.jpg', (H, 2 * H))).permute(2, 0, 1)
                              if j >= 0 else out[f'r{H}_1'])
        if self.mono:
            out['mono'] = torch.from_numpy(read_rgb(p.format('rgb') + '.jpg', MONO_HW)).permute(2, 0, 1)
        if self.carla:
            d = cv2.imread(p.format('depth') + '.png', cv2.IMREAD_UNCHANGED)
            if d is None:
                raise RuntimeError(f'could not read {p.format("depth")}.png')
            if d.ndim == 3:
                raise RuntimeError(f'unexpected multi-channel depth png {p.format("depth")}.png')
            inv = 1.0 / np.clip(d.astype(np.float32) / 255.0 * 50.0, DMIN, DMAX)
            out['carla'] = torch.from_numpy(cv2.resize(inv, LOW[::-1], interpolation=cv2.INTER_AREA))
        return out


def pool_inv(inv_low):                 # (B, 128, 256) -> (B, 10, 10)
    return F.adaptive_avg_pool2d(inv_low[:, None], GRID)[:, 0]


def outname(out_dir, split, task):
    if task.startswith('raft'):
        return f'{out_dir}/{split}_flowpool_r{task[4:]}.npy'
    return f'{out_dir}/{split}_invdepth_{task}.npy'


def merge(a, tasks, n):
    for t in tasks:
        dst = outname(a.out_dir, a.split, t)
        if os.path.exists(dst):
            print(f'{dst} exists, not overwritten'); continue
        parts = sorted(glob.glob(f'{a.out_dir}/parts/{a.split}_{t}_*.npy'),
                       key=lambda f: int(os.path.basename(f).split('_')[-2]))
        cov = np.zeros(n, np.int32); arrs = []
        for f in parts:
            s, e = (int(x) for x in os.path.basename(f)[:-4].split('_')[-2:])
            x = np.load(f); assert len(x) == e - s, f
            cov[s:e] += 1; arrs.append((s, x))
        if not parts or (cov != 1).any():
            print(f'{a.split} {t}: shards cover {int((cov == 1).sum())}/{n} rows once, '
                  f'{int((cov > 1).sum())} twice or more; not merged'); continue
        res = np.zeros((n,) + arrs[0][1].shape[1:], np.float32)
        for s, x in arrs:
            res[s:s + len(x)] = x
        np.save(dst + '.tmp.npy', res); os.replace(dst + '.tmp.npy', dst)
        print(f'{dst} {res.shape} {res.dtype}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--memmap', required=True)
    p.add_argument('--raw_root', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--tasks', required=True, help='comma list of raft<H>, mono, carla')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=-1)
    p.add_argument('--stride', type=int, default=1, help='every k-th row (pilot only; not mergeable)')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--iters', type=int, default=12)
    p.add_argument('--mono_model', default='depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf')
    p.add_argument('--tag', default='')
    p.add_argument('--merge', action='store_true')
    a = p.parse_args()
    tasks = a.tasks.split(',')
    meta = np.load(f'{a.memmap}/{a.split}_meta.npz', allow_pickle=True)
    prev, _ = prev_index(meta)
    n = len(prev)
    assert n == len(meta['frame_no']) == len(meta['route_id'])
    if a.merge:
        merge(a, tasks, n); return

    end = n if a.end < 0 else min(a.end, n)
    rows = np.arange(a.start, end, a.stride)
    paths = frame_paths(meta, a.raw_root)
    raft_res = [int(t[4:]) for t in tasks if t.startswith('raft')]
    os.makedirs(f'{a.out_dir}/parts', exist_ok=True)
    suffix = f'{a.start}_{end}' + (f'_s{a.stride}' if a.stride > 1 else '') + a.tag
    dsts = {t: f'{a.out_dir}/parts/{a.split}_{t}_{suffix}.npy' for t in tasks}
    for t, f in dsts.items():
        assert not os.path.exists(f), f'{f} exists'

    dev = 'cuda'
    res = {}
    if raft_res:
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        raft = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
        tf = Raft_Large_Weights.DEFAULT.transforms()
        for H in raft_res:
            res[f'raft{H}'] = np.zeros((len(rows),) + GRID + (2,), np.float32)
    if 'mono' in tasks:
        from transformers import AutoModelForDepthEstimation
        mono = AutoModelForDepthEstimation.from_pretrained(a.mono_model).to(dev).eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        res['mono'] = np.zeros((len(rows),) + GRID, np.float32)
    if 'carla' in tasks:
        res['carla'] = np.zeros((len(rows),) + GRID, np.float32)

    ds = Frames(rows, paths, prev, raft_res, 'mono' in tasks, 'carla' in tasks)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, shuffle=False)
    pos = {int(r): k for k, r in enumerate(rows)}
    tgpu = {t: 0.0 for t in tasks}
    t0 = time.time()
    print(f'{a.split} rows {a.start}:{end}:{a.stride} ({len(rows)}) tasks {tasks} -> {a.out_dir}/parts', flush=True)
    with torch.no_grad():
        for b, batch in enumerate(dl):
            k = np.array([pos[int(r)] for r in batch['row']])
            has_prev = prev[batch['row'].numpy()] >= 0
            for H in raft_res:
                ts = time.time()
                if has_prev.any():
                    m = torch.from_numpy(has_prev)
                    x0, x1 = tf(batch[f'r{H}_0'][m], batch[f'r{H}_1'][m])
                    fl = raft(x0.to(dev), x1.to(dev), num_flow_updates=a.iters)[-1].float() * (LOW[0] / H)
                    if fl.shape[-2:] != LOW:
                        fl = F.interpolate(fl, size=LOW, mode='area')
                    res[f'raft{H}'][k[has_prev]] = F.adaptive_avg_pool2d(fl, GRID).permute(0, 2, 3, 1).cpu().numpy()
                torch.cuda.synchronize(); tgpu[f'raft{H}'] += time.time() - ts
            if 'mono' in tasks:
                ts = time.time()
                x = (batch['mono'].to(dev).float() / 255.0 - mean) / std
                with torch.autocast('cuda', dtype=torch.float16):
                    d = mono(pixel_values=x).predicted_depth
                d = d.float()
                if d.dim() == 4:
                    d = d[:, 0]
                inv = 1.0 / d.clamp(DMIN, DMAX)
                inv = F.interpolate(inv[:, None], size=LOW, mode='area')[:, 0]
                res['mono'][k] = pool_inv(inv).cpu().numpy()
                torch.cuda.synchronize(); tgpu['mono'] += time.time() - ts
            if 'carla' in tasks:
                res['carla'][k] = pool_inv(batch['carla'].float()).numpy()
            if b % 200 == 0:
                done = (b + 1) * a.batch
                print(f'  {done}/{len(rows)}  {time.time() - t0:.0f}s  gpu ' +
                      ' '.join(f'{t} {v:.0f}s' for t, v in tgpu.items()), flush=True)
    el = time.time() - t0
    for t, f in dsts.items():
        np.save(f + '.tmp.npy', res[t]); os.replace(f + '.tmp.npy', f)
    info = {'split': a.split, 'start': a.start, 'end': end, 'stride': a.stride, 'rows': int(len(rows)),
            'tasks': tasks, 'wall_s': el, 'gpu_s': tgpu, 'mono_model': a.mono_model if 'mono' in tasks else None,
            'batch': a.batch, 'gpu': torch.cuda.get_device_name(0)}
    with open(f'{a.out_dir}/parts/{a.split}_{suffix}_{"-".join(tasks)}.json', 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
