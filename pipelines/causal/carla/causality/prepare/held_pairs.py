#!/usr/bin/env python
"""
0.5 s HELD pairs for BISCUIT-NF: the applied brake of every frame and the held window starts.

    python prepare/held_pairs.py [--data_dir data/carla_v3] [--out_dir data/carla_v3_held05]

Reads the raw carla_garage measurements of every memmap frame (row i of <split>_meta.npz is
measurements/<frame_no>.json.gz of its route) and writes, per split, <split>_held.npz:

  applied_brake [N]  brake the car received: brake | control_brake | (throttle == 0 & speed < 0.5)
                     (autopilot.py: control.brake = brake or control_brake, plus the anti-roll
                     brake). The memmap stores only `brake`, which misses 7.1% of train frames.
  steer, throttle [N] raw controls, checked against the memmap actions (row alignment)
  starts [M]         window starts t: frames t, t+2 (0.5 s) in one route, t not among the route's first
                     flow_frames frames (they have no flow), every 0.25 s heading step in t..t+2 a real
                     rotation (no compass glitch: the yaw-rate validity flag of dataset_prep.py), and both
                     actions a_t, a_t+1 in the same category ("held")
  category [M]       index into CATS of each start

Category of a window: speed at t decides moving (> 0.5 m/s) or stopped, the action decides the
rest, and the window is held when that category's action condition is true on both steps:
  moving   brake | steer right (> +0.05, no brake) | steer left (< -0.05, no brake)
           | throttle > 0.5 | light throttle (0.05, 0.5] | coast (<= 0.05)   [straight, no brake]
  stopped  steer (brake, |steer| > 0.05, same side) | brake (straight) | throttle (> 0.05, no brake)
           | other (no brake, throttle <= 0.05)
Same definition as the action-hold analysis (outputs/action_hold).
"""

import argparse
import gzip
import json
import os
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
CARLA = os.path.dirname(_HERE)
RAW = os.path.join(os.path.dirname(os.path.dirname(CARLA)), 'carla_garage', 'data')   # <repo>/../carla_garage/data
SPLITS = ['train', 'val', 'test_indep']
STEP = 2
CATS = ['moving brake', 'moving steer right', 'moving steer left', 'moving throttle', 'moving light throttle',
        'moving coast', 'stopped brake', 'stopped steer', 'stopped throttle', 'other']


def read_route(args):
    path, frames = args
    out = []
    for f in frames:
        d = json.load(gzip.open(f'{path}/measurements/{f:04d}.json.gz'))
        out.append((d['steer'], d['throttle'], float(d['brake']), float(d['control_brake']), d['speed']))
    return np.array(out, np.float64)


def conditions(st, thr, brake):
    """Action condition of each category, per step (speed not used)."""
    R, L = st > 0.05, st < -0.05
    S = ~R & ~L
    nb = ~brake
    cond = {'moving brake': brake, 'moving steer right': nb & R, 'moving steer left': nb & L,
            'moving throttle': nb & S & (thr > 0.5), 'moving light throttle': nb & S & (thr > 0.05) & (thr <= 0.5),
            'moving coast': nb & S & (thr <= 0.05), 'stopped brake': brake & S,
            'stopped steer': brake & ~S, 'stopped throttle': nb & (thr > 0.05), 'other': nb & (thr <= 0.05)}
    return cond, np.sign(st) * ~S


def build(split, data_dir, raw_root, workers, step=STEP, reuse_dir=None):
    m = np.load(os.path.join(data_dir, 'memmap', f'{split}_meta.npz'))
    keys = [str(k) for k in m['keys_causal']]
    bs, bl = m['boundaries_start'], m['boundaries_len']
    jobs = [(os.path.join(raw_root, str(m['scenario_names'][r]), str(m['route_names'][r])),
             m['frame_no'][s:s + l].tolist()) for r, (s, l) in enumerate(zip(bs, bl))]
    act = m['actions'].astype(np.float64)
    brk = act[:, 2]
    if reuse_dir:
        # per-frame controls and applied brake do not depend on the step: take them from an
        # earlier output instead of reading the raw measurements again
        z = np.load(os.path.join(reuse_dir, f'{split}_held.npz'))
        # stored as float32: round back to the raw float64 values (0.05 must stay 0.05 for the
        # strict thresholds below, not float32's 0.0500000007)
        st, thr = (np.round(z[k].astype(np.float64), 6) for k in ('steer', 'throttle'))
        applied = z['applied_brake'] > 0
        assert np.allclose(act[:, 0], st, atol=1e-5) and np.allclose(act[:, 1], thr, atol=1e-5), \
            f'{split}: {reuse_dir} is not row-aligned with the memmap'
    else:
        with Pool(workers) as p:
            st, thr, brk, cbrk, spd = np.concatenate(p.map(read_route, jobs, chunksize=4)).T
        assert np.allclose(act[:, 0], st, atol=1e-5) and np.allclose(act[:, 1], thr, atol=1e-5) \
            and (act[:, 2] == brk).all(), f'{split}: memmap actions differ from the raw measurements'
        applied = (brk > 0) | (cbrk > 0) | ((thr == 0) & (spd < 0.5))

    n = len(st)
    pos = np.zeros(n, np.int64)                               # position of every row in its route
    for s, l in zip(bs, bl):
        pos[s:s + l] = np.arange(l)
    F = int(m['flow_frames']) if 'flow_frames' in m.files else 1   # the first F frames of a route have no flow
    end = np.zeros(n, np.int64)
    for s, l in zip(bs, bl):
        end[s:s + l] = s + l - 1
    v = m['causal_vars'][:, keys.index('ego_speed')].astype(np.float64)
    if 'yaw_rate_frames' in m.files:
        # dataset_prep.py build: the label over K frames is valid at f when the 0.25 s steps into f-K+1 .. f are
        # real rotations, so validity on t+K-1 .. t+step covers every step into t .. t+step
        K = int(m['yaw_rate_frames'])
        ok = m['causal_vars'][:, keys.index('ego_yaw_rate_valid')] > 0.5
    else:
        # older builds: a 1-frame rate whose validity flag marks route starts only, so test the rate itself
        K = 1
        ok = np.abs(m['causal_vars'][:, keys.index('ego_yaw_rate')]) < 2.5

    cond, side = conditions(st, thr, applied)
    mov = v > 0.5
    c = np.full(n, CATS.index('other'))
    for name in reversed(CATS[:6]):                         # earlier names win
        c[mov & cond[name]] = CATS.index(name)
    for name in ('other', 'stopped throttle', 'stopped brake', 'stopped steer'):
        c[~mov & cond[name]] = CATS.index(name)

    t = np.arange(n)
    t = t[(pos[t] >= F) & (t + step <= end)]
    t = t[ok[t[:, None] + np.arange(K - 1, step + 1)[None]].all(1)]
    a = t[:, None] + np.arange(step)[None]
    C = np.stack([cond[k] for k in CATS], 1)
    held = C[a, c[t][:, None]].all(1)
    ss = c[t] == CATS.index('stopped steer')
    held[ss] &= (side[a[ss]] == side[a[ss, :1]]).all(1)
    starts, cat = t[held], c[t[held]]
    summary = dict(frames=int(n), windows=int(len(t)), held=int(len(starts)),
                   recorded_vs_applied_brake_disagree_pct=float(100 * (applied != (brk > 0)).mean()),
                   per_category={k: int((cat == i).sum()) for i, k in enumerate(CATS)})
    return dict(applied_brake=applied.astype(np.float32), steer=st.astype(np.float32),
                throttle=thr.astype(np.float32), starts=starts.astype(np.int64),
                category=cat.astype(np.int16), step=np.int64(step), cats=np.array(CATS)), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', default=os.path.join(CARLA, 'data', 'carla_v3'), help='dataset_prep.py output')
    ap.add_argument('--out_dir', default=os.path.join(CARLA, 'data', 'carla_v3_held05'))
    ap.add_argument('--raw_root', default=RAW)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--step', type=int, default=STEP, help='frames per window (2 = 0.5 s, 1 = 0.25 s)')
    ap.add_argument('--reuse_dir', default=None,
                    help='take applied brake, steer and throttle from an earlier output instead of the raw data')
    cfg = ap.parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)
    summary = {}
    for split in SPLITS:
        arrs, summary[split] = build(split, cfg.data_dir, cfg.raw_root, cfg.workers, cfg.step, cfg.reuse_dir)
        np.savez(os.path.join(cfg.out_dir, f'{split}_held.npz'), **arrs)
        s = summary[split]
        print(f"[{split}] {s['frames']} frames, {s['windows']} windows of {0.25 * cfg.step:g} s, held {s['held']} "
              f"({100 * s['held'] / s['windows']:.1f}%); brake disagree {s['recorded_vs_applied_brake_disagree_pct']:.1f}%")
        for k, x in s['per_category'].items():
            print(f'    {k:<24}{x:8d}')
    with open(os.path.join(cfg.out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(f'written to {cfg.out_dir}')


if __name__ == '__main__':
    main()
