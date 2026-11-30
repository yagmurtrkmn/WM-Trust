#!/usr/bin/env python
"""Pooled RAFT optical flow as an observation (CarlaDataset obs='flowpool').

    python generation/raft_flowpool.py --memmap data/carla_v3/memmap \
        --out_ckpt outputs/ae/raft_large_pool10x10.ckpt

For every frame of train / val / test_indep: RAFT-large (torchvision weights,
12 refinement steps, native 128x256) flow from frame t - flow_frames of the same
route to frame t (flow_frames from the meta, see prev_index), average-pooled to
--grid (gh, gw). A route's first flow_frames frames have no predecessor and get 0.

Writes <memmap>/<split>_flowpool.npy, (N, gh, gw, 2) float32 in px/frame
(u = horizontal, v = vertical), and the FlowPoolAE checkpoint
(models/ae/flowpool.py): per-dimension mean/std of the flattened (2, gh, gw) grid
over the train frames that have a predecessor, and the clip for standardized
values. Prints a ridge probe of ego speed / yaw rate from the standardized
encoding on test_indep (train/test split by route) as a sanity check.

--stats_only (CPU, no RAFT): only the standardization step, on the <split>_flowpool.npy files
already in --memmap, e.g. a new data directory whose files hold another flow variant (RAFT on
256x512 frames) or extra stacked channels after u, v (prepare/stack_obs.py: u, v, inverse
depth). The channel count C is read from the file; a checkpoint with C != 2 records 'c_in': C.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights

SPLITS = ('train', 'val', 'test_indep')


def prev_index(meta):
    """(prev, route): the row each frame's flow starts from (-1 = none, its flow is 0) and the route of every row.

    The flow spans meta['flow_frames'] saved frames: 2 (frame t-2 -> t, the 0.5 s model step) for a
    prepare/dataset_prep.py build, 1 (t-1 -> t) for builds without the key. The first flow_frames frames of a
    route have no predecessor."""
    k = int(meta['flow_frames']) if 'flow_frames' in meta.files else 1
    n = int(np.sum(meta['boundaries_len']))
    route = np.zeros(n, np.int64)
    pos = np.zeros(n, np.int64)
    for i, (st, ln) in enumerate(zip(meta['boundaries_start'], meta['boundaries_len'])):
        route[st:st + ln] = i
        pos[st:st + ln] = np.arange(ln)
    prev = np.where(pos >= k, np.arange(n) - k, -1)
    return prev, route


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--memmap', required=True)
    p.add_argument('--out_ckpt', required=True)
    p.add_argument('--grid', type=int, nargs=2, default=[10, 10])
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--iters', type=int, default=12)
    p.add_argument('--clip', type=float, default=6.0)
    p.add_argument('--stats_only', action='store_true',
                   help='skip RAFT: standardization stats of the existing <split>_flowpool.npy files (CPU)')
    a = p.parse_args()
    gh, gw = a.grid

    if not a.stats_only:
        model = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
        tf = Raft_Large_Weights.DEFAULT.transforms()
    for sp in (() if a.stats_only else SPLITS):
        out = f'{a.memmap}/{sp}_flowpool.npy'
        if os.path.exists(out):
            print(f'{sp}: exists, skipped', flush=True)
            continue
        im = np.load(f'{a.memmap}/{sp}_images.npy', mmap_mode='r')
        prev, _ = prev_index(np.load(f'{a.memmap}/{sp}_meta.npz', allow_pickle=True))
        assert len(prev) == len(im), (sp, len(prev), len(im))
        res = np.zeros((len(im), gh, gw, 2), np.float32)
        valid = np.where(prev >= 0)[0]
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(valid), a.batch):
                idx = valid[s:s + a.batch]
                x0 = torch.from_numpy(np.asarray(im[prev[idx]])).permute(0, 3, 1, 2)
                x1 = torch.from_numpy(np.asarray(im[idx])).permute(0, 3, 1, 2)
                x0, x1 = tf(x0, x1)
                fl = model(x0.cuda(), x1.cuda(), num_flow_updates=a.iters)[-1]          # (B, 2, H, W)
                res[idx] = F.adaptive_avg_pool2d(fl, (gh, gw)).permute(0, 2, 3, 1).cpu().numpy()
                if s % (100 * a.batch) == 0:
                    print(f'  {sp}: {s}/{len(valid)}  {time.time() - t0:.0f}s', flush=True)
        np.save(out + '.tmp.npy', res)
        os.replace(out + '.tmp.npy', out)
        print(f'{sp}: {len(im)} frames ({len(valid)} with a predecessor) in {time.time() - t0:.0f}s -> {out}', flush=True)

    # standardization from train frames with a predecessor, flattened as (C, gh, gw), C = 2 (u, v) or more
    tr = np.load(f'{a.memmap}/train_flowpool.npy')
    prev, _ = prev_index(np.load(f'{a.memmap}/train_meta.npz', allow_pickle=True))
    assert len(prev) == len(tr) and tuple(tr.shape[1:3]) == (gh, gw), (tr.shape, len(prev), (gh, gw))
    n_ch = int(tr.shape[3])
    X = np.moveaxis(tr[prev >= 0], -1, 1).reshape(int((prev >= 0).sum()), -1).astype(np.float64)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Zs = (X - mean) / std
    stats = {'n_train': int(len(X)), 'clip_frac': float((np.abs(Zs) > a.clip).mean()),
             'u_abs_mean': float(np.abs(X[:, :gh * gw]).mean()), 'v_abs_mean': float(np.abs(X[:, gh * gw:2 * gh * gw]).mean()),
             'u_abs_p99': float(np.quantile(np.abs(X[:, :gh * gw]), 0.99))}
    for c in range(2, n_ch):
        stats[f'ch{c}_mean'] = float(X[:, c * gh * gw:(c + 1) * gh * gw].mean())
        stats[f'ch{c}_abs_p99'] = float(np.quantile(np.abs(X[:, c * gh * gw:(c + 1) * gh * gw]), 0.99))
    stats['channels'] = n_ch

    # sanity probe on test_indep
    meta = np.load(f'{a.memmap}/test_indep_meta.npz', allow_pickle=True)
    keys = [str(k) for k in meta['keys_causal']]
    v, w = meta['causal_vars'][:, keys.index('ego_speed')], meta['causal_vars'][:, keys.index('ego_yaw_rate')]
    prev, route = prev_index(meta)
    te_x = np.moveaxis(np.load(f'{a.memmap}/test_indep_flowpool.npy'), -1, 1).reshape(len(prev), -1)
    Zt = np.clip((te_x - mean) / std, -a.clip, a.clip)
    rng = np.random.default_rng(0)
    routes = np.unique(route); rng.shuffle(routes)
    trr = set(routes[:int(0.7 * len(routes))].tolist())
    valid = np.where(prev >= 0)[0]
    i_tr = np.array([i for i in valid if route[i] in trr]); i_te = np.array([i for i in valid if route[i] not in trr])
    Xs = np.c_[Zt, np.ones(len(Zt))]
    probe = {}
    for name, y in (('ego_speed', v), ('ego_yaw_rate', w)):
        wgt = np.linalg.solve(Xs[i_tr].T @ Xs[i_tr] + 10 * np.eye(Xs.shape[1]), Xs[i_tr].T @ y[i_tr])
        pr = Xs[i_te] @ wgt
        probe[name] = float(1 - ((y[i_te] - pr) ** 2).sum() / ((y[i_te] - y[i_te].mean()) ** 2).sum())
    stats['test_probe_r2'] = probe

    os.makedirs(os.path.dirname(os.path.abspath(a.out_ckpt)), exist_ok=True)
    source = (f'RAFT-large torchvision DEFAULT weights, {a.iters} updates, 128x256, '
              f'flow t-1 -> t adaptive-avg-pooled to {gh}x{gw}; memmap {a.memmap}')
    if a.stats_only:
        source = (f'--stats_only on {a.memmap}/train_flowpool.npy -> '
                  f'{os.path.realpath(os.path.join(a.memmap, "train_flowpool.npy"))}, {n_ch} channels, grid {gh}x{gw}')
    ck = {'flowpool': True, 'grid': [gh, gw], 'mean': torch.tensor(mean, dtype=torch.float32),
          'std': torch.tensor(std, dtype=torch.float32), 'clip': a.clip, 'noise_level': 0.04,
          'source': source, 'stats': stats}
    if n_ch != 2:
        ck['c_in'] = n_ch
    if a.stats_only and os.path.exists(a.out_ckpt):
        raise SystemExit(f'{a.out_ckpt} exists; refusing to overwrite')
    torch.save(ck, a.out_ckpt)
    print(json.dumps(stats, indent=1))
    print('written', a.out_ckpt, flush=True)


if __name__ == '__main__':
    main()
