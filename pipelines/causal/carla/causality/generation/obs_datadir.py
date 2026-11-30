#!/usr/bin/env python
"""Build a NEW CarlaDataset data directory whose obs='flowpool' file is an observation variant and/or whose
ego_yaw_rate label is taken over a longer window.

    python generation/obs_datadir.py --src_data data/carla_v3 --out <new dir, name containing "carla" (core/experiments/utils.py picks the dataset class from the path)> \
        [--flow '<obs_variants>/{split}_flowpool_r256.npy' [--extra '<obs_variants>/{split}_invdepth_mono.npy']] [--yaw_step 2]

Nothing under --src_data is written. The new directory gets:
  memmap/<every other file of src memmap>   symlinks to the originals (images, diff, norm/chan stats; read-only use)
  memmap/<split>_flowpool.npy   without --flow: a symlink to the src flowpool file;
                                with --flow, without --extra: a symlink to --flow (N, gh, gw, 2);
                                with --extra: a new float32 file (N, gh, gw, 2 + E) = [u, v, extra...],
                                extra (N, gh, gw) or (N, gh, gw, E) stacked after u, v (written read-only)
  memmap/<split>_meta.npz       without --yaw_step: a symlink to the src meta;
                                with --yaw_step K: a new file (read-only) whose ego_yaw_rate is the backward rate over K
                                saved frames, wrap(theta_t - theta_{t-K}) / (K dt) (K = 2: the 0.5 s step of the held-pair
                                models), see yaw_rate_k. The src 1-frame rate is kept as the extra key ego_yaw_rate_1frame.
  <every other top-level entry of src_data>                symlinks (splits.json, motion_features; a src
                                obs_manifest.json is copied into the new manifest as src_manifest)
  obs_manifest.json             sources, shapes, md5 of every observation / meta file, row checks
Row checks per split: same row count as <split>_images.npy / meta, finite values, and the flow of every
route's first flow_frames frames is 0 (raft_flowpool.prev_index). Refuses to touch an existing file.
"""
import argparse
import hashlib
import json
import os

import numpy as np

from raft_flowpool import prev_index

SPLITS = ('train', 'val', 'test_indep')


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def first_rows(meta):
    return np.asarray(meta['boundaries_start'], np.int64)


def wrap(a):
    """(-pi, pi], as dataset_prep.wrap_angle."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_rate_k(meta, k):
    """ego_yaw_rate over k saved frames, (rate, valid), from the stored 1-frame backward rate w.

    dataset_prep stores w_t = wrap(theta_t - theta_{t-1}) / dt, so dt * w_t is the wrapped heading step into frame t
    and wrap(sum of the last k steps) = wrap(theta_t - theta_{t-k}): the rate below is exactly
    wrap(theta_t - theta_{t-k}) / (k dt), with no access to the raw theta needed.
    A frame with j < k predecessors in its route gets the rate over its j steps (0 on the route's first frame, as
    the src) and valid 0. Otherwise valid = all k one-step rates valid (a heading jump in any of them, |w| > 2.5
    rad/s in dataset_prep, invalidates the window; its value is kept, as the src keeps it)."""
    keys = [str(x) for x in meta['keys_causal']]
    cv = meta['causal_vars']
    dt = float(meta['dt'])
    w = cv[:, keys.index('ego_yaw_rate')].astype(np.float64)
    # a 0.25 s step is a real rotation unless the heading jumped (|w| > 2.5 rad/s, as prepare/dataset_prep.py);
    # older builds flag only the route starts, so the jump test is applied here too
    v1 = (cv[:, keys.index('ego_yaw_rate_valid')] > 0.5) & (np.abs(w) <= 2.5)
    rate = np.zeros(len(w), np.float64)
    valid = np.zeros(len(w), bool)
    for s, l in zip(np.asarray(meta['boundaries_start'], np.int64), np.asarray(meta['boundaries_len'], np.int64)):
        j = np.arange(l)
        lag = np.minimum(j, k)
        head = np.cumsum(dt * w[s:s + l])                  # heading relative to the route's first frame (step 0 = 0)
        rate[s:s + l] = np.where(lag > 0, wrap(head - head[j - lag]) / (np.maximum(lag, 1) * dt), 0.0)
        ok = lag == k
        for i in range(k):                                 # the k one-step rates of the window
            ok &= v1[s:s + l][np.maximum(j - i, 0)]
        valid[s:s + l] = ok
    return rate.astype(np.float32), valid


def write_meta_yaw(src, dst, k):
    """src meta with ego_yaw_rate / ego_yaw_rate_valid over k frames (ego_yaw_rate_fwd stays the 1-frame forward
    rate; nothing reads it). Returns the manifest entry."""
    meta = np.load(src, allow_pickle=False)
    keys = [str(x) for x in meta['keys_causal']]
    rate, valid = yaw_rate_k(meta, k)
    cv = np.array(meta['causal_vars'], copy=True)
    w1 = cv[:, keys.index('ego_yaw_rate')].copy()
    cv[:, keys.index('ego_yaw_rate')] = rate
    cv[:, keys.index('ego_yaw_rate_valid')] = valid.astype(cv.dtype)
    out = {f: meta[f] for f in meta.files}
    out.update(causal_vars=cv, ego_yaw_rate_1frame=w1, yaw_rate_frames=np.int64(k))
    assert not os.path.lexists(dst), f'{dst} exists'
    tmp = dst + '.tmp.npz'
    np.savez(tmp, **out)
    os.replace(tmp, dst)
    os.chmod(dst, 0o444)
    y = np.load(dst, allow_pickle=False)                   # every other entry and column is the src one
    others = [c for c in range(cv.shape[1]) if keys[c] not in ('ego_yaw_rate', 'ego_yaw_rate_valid')]
    assert all(np.array_equal(y[f], meta[f]) for f in meta.files if f != 'causal_vars')
    assert np.array_equal(y['causal_vars'][:, others], meta['causal_vars'][:, others])
    first = first_rows(meta)
    return {'meta_src': os.path.realpath(src), 'meta_md5': md5(dst), 'yaw_rate_frames': k,
            'yaw_dt_s': k * float(meta['dt']), 'valid_frames': int(valid.sum()),
            'valid_1frame': int((meta['causal_vars'][:, keys.index('ego_yaw_rate_valid')] > 0.5).sum()),
            'route_first_zero': bool(np.all(rate[first] == 0)),
            'mean_abs_yaw': float(np.abs(rate[valid]).mean()), 'mean_abs_yaw_1frame': float(np.abs(w1[valid]).mean()),
            'mean_abs_change_vs_1frame': float(np.abs(rate - w1)[valid].mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src_data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--flow', default=None, help="path pattern with {split}, (N, gh, gw, 2) float32; default: the src flowpool")
    p.add_argument('--extra', default=None, help="optional path pattern with {split}, (N, gh, gw[, E]) channels")
    p.add_argument('--yaw_step', type=int, default=1,
                   help='saved frames per ego_yaw_rate difference (1 = the src label; 2 = 0.5 s, the held-pair step)')
    a = p.parse_args()
    assert a.extra is None or a.flow is not None, '--extra needs --flow'
    assert a.yaw_step >= 1
    src_mm = os.path.join(a.src_data, 'memmap')
    out_mm = os.path.join(a.out, 'memmap')
    os.makedirs(out_mm, exist_ok=True)

    def link(src, dst):
        if os.path.lexists(dst):
            assert os.path.islink(dst) and os.path.realpath(dst) == os.path.realpath(src), f'{dst} exists'
            return
        os.symlink(os.path.realpath(src), dst)

    src_man = os.path.join(a.src_data, 'obs_manifest.json')
    for name in sorted(os.listdir(a.src_data)):
        if name not in ('memmap', 'obs_manifest.json'):
            link(os.path.join(a.src_data, name), os.path.join(a.out, name))
    for name in sorted(os.listdir(src_mm)):
        if not ((a.flow is not None and name.endswith('_flowpool.npy')) or (a.yaw_step > 1 and name.endswith('_meta.npz'))):
            link(os.path.join(src_mm, name), os.path.join(out_mm, name))

    man = {'src_data': os.path.realpath(a.src_data), 'flow': a.flow, 'extra': a.extra, 'yaw_step': a.yaw_step,
           'src_manifest': json.load(open(src_man)) if os.path.exists(src_man) else None, 'splits': {}}
    for sp in SPLITS:
        meta = np.load(os.path.join(src_mm, f'{sp}_meta.npz'), allow_pickle=False)
        n = int(np.sum(meta['boundaries_len']))
        n_img = np.load(os.path.join(src_mm, f'{sp}_images.npy'), mmap_mode='r').shape[0]
        info = {'rows': n}
        if a.yaw_step > 1:
            info.update(write_meta_yaw(os.path.join(src_mm, f'{sp}_meta.npz'), os.path.join(out_mm, f'{sp}_meta.npz'), a.yaw_step))
        if a.flow is None:
            man['splits'][sp] = info
            print(sp, json.dumps(info), flush=True)
            continue
        fl_path = a.flow.format(split=sp)
        fl = np.load(fl_path, mmap_mode='r')
        assert fl.ndim == 4 and fl.shape[3] == 2 and fl.shape[0] == n == n_img, (sp, fl.shape, n, n_img)
        dst = os.path.join(out_mm, f'{sp}_flowpool.npy')
        info.update({'flow_src': os.path.realpath(fl_path), 'flow_md5': md5(fl_path)})
        if a.extra is None:
            link(fl_path, dst)
            x = fl
        else:
            ex_path = a.extra.format(split=sp)
            ex = np.load(ex_path, mmap_mode='r')
            if ex.ndim == 3:
                ex = ex[..., None]
            assert ex.shape[:3] == fl.shape[:3], (sp, ex.shape, fl.shape)
            x = np.concatenate([np.asarray(fl, np.float32), np.asarray(ex, np.float32)], axis=-1)
            assert not os.path.lexists(dst), f'{dst} exists'
            np.save(dst + '.tmp.npy', x)
            os.replace(dst + '.tmp.npy', dst)
            os.chmod(dst, 0o444)
            info.update(extra_src=os.path.realpath(ex_path), extra_md5=md5(ex_path))
            # the stacked file reproduces both sources exactly
            y = np.load(dst, mmap_mode='r')
            assert np.array_equal(y[..., :2], fl) and np.array_equal(y[..., 2:], ex), sp
        fr = np.flatnonzero(prev_index(meta)[0] < 0)          # rows without a flow predecessor
        info.update(shape=list(x.shape), dtype=str(x.dtype), md5=md5(dst),
                    finite=bool(np.isfinite(x).all()),
                    route_first_flow_zero=bool(np.all(np.asarray(x[fr, ..., :2]) == 0)),
                    mean_abs_per_channel=[float(np.abs(np.asarray(x[..., c], np.float64)).mean())
                                          for c in range(x.shape[3])])
        assert info['finite'], sp
        man['splits'][sp] = info
        print(sp, json.dumps(info), flush=True)
    mp = os.path.join(a.out, 'obs_manifest.json')
    assert not os.path.exists(mp), f'{mp} exists'
    json.dump(man, open(mp, 'w'), indent=1)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
