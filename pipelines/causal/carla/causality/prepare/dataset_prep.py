"""
dataset_prep.py
===============
Build the dataset memmap from the raw carla_garage route output.

    data/<Scenario>/<route>/{rgb, measurements, boxes}   ->   <out_dir>/memmap/

Per frame it stores the camera image and the two causal variables the models are evaluated on,
both from the logged measurements:
    ego_speed      |velocity| of the ego vehicle (m/s), measurements['speed']
    ego_yaw_rate   wrap(theta_t - theta_{t-2}) / 0.5 s (rad/s), the heading change over the 0.5 s model
                   step; theta = measurements['theta'], the compass heading. ego_yaw_rate_valid is 0 on a
                   route's first two frames and where the heading jumped (compass glitch, see YAW_RATE_MAX).
and the logged control [steer, throttle, brake].

Frames
------
carla_garage saves every 5th frame at 20 FPS, so saved frames are DT_SECONDS = 0.25 s apart; the models
step two saved frames (0.5 s), and the optical-flow observation built from this dataset
(generation/obs_variants.py) spans the same step, frame t-2 -> t (FLOW_FRAMES, stored in the meta as
flow_frames); a route's first two frames have no such flow. A frame is kept when its rgb, measurements and boxes files all exist (the
boxes are not read; the condition keeps the frame set of the original build, so every row stays aligned
with the flow, held-pair and label files built from it). One memmap sequence is one route.

Actions
-------
measurements[t] holds the control applied at frame t, which drives t -> t+1. Actions are stored
unshifted and the meta records action_convention = 't_drives_t_to_t+1'.

Split
-----
80 / 10 / 10 over ROUTES, stratified within each scenario, so near-identical frames of a route never
land on both sides.

Output
------
    <out_dir>/memmap/<split>_images.npy   (N, H, W, 3) uint8, the camera resized to 128x256 (INTER_AREA)
    <out_dir>/memmap/<split>_meta.npz     causal_vars, actions, route boundaries, frame index, split names
    <out_dir>/memmap/norm_stats.json      per-variable [lo, hi] = 0.1% / 99.9% train quantiles, which
                                          CarlaDataset uses to scale the variables to [0, 1]
    <out_dir>/splits.json                 the route list of every split

Usage
-----
    python prepare/dataset_prep.py --out_dir data/carla_v3                      # build + verify
    python prepare/dataset_prep.py --limit_routes 2 --out_dir /tmp/carla_smoke  # smoke test
    python prepare/dataset_prep.py --out_dir data/carla_v3 --verify_only
"""

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


# =============================================================================
# Constants
# =============================================================================

DT_SECONDS = 0.25          # spacing of the saved frames (every 5th frame at 20 FPS)
YAW_FRAMES = 2             # the yaw rate is taken over 2 saved frames = 0.5 s, the model step
FLOW_FRAMES = 2            # the flow observation pairs frame t with t-2 (read from the meta by generation/)

YAW_RATE_MAX = 2.5
NORM_QUANTILE = 0.001
ACTION_CONVENTION = 't_drives_t_to_t+1'
CAUSAL_KEYS = ['ego_speed', 'ego_yaw_rate', 'ego_yaw_rate_valid']

DEFAULT_SCENARIOS = [
    'OppositeVehicleRunningRedLight',
    'SignalizedJunctionLeftTurn',
    'SignalizedJunctionRightTurn',
    'PedestrianCrossing',
    'DynamicObjectCrossing',
    'NonSignalizedJunctionLeftTurn',
    'NonSignalizedJunctionRightTurn',
    'StaticCutIn',
    'ParkedObstacle',
    'Accident',
    'VehicleTurningRoutePedestrian',
]


# =============================================================================
# IO helpers
# =============================================================================

def load_gz_json(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def frame_index(dir_path, pattern):
    """{frame_no: path}, keyed by the number in the filename, so a gap in one folder cannot shift it."""
    out = {}
    for p in glob(os.path.join(dir_path, pattern)):
        try:
            out[int(os.path.basename(p).split('.')[0])] = p
        except ValueError:
            continue
    return out


def route_frames(route_dir):
    """Frames where rgb, measurements and boxes all exist."""
    rgb = frame_index(os.path.join(route_dir, 'rgb'), '*.jpg')
    meas = frame_index(os.path.join(route_dir, 'measurements'), '*.json.gz')
    boxes = frame_index(os.path.join(route_dir, 'boxes'), '*.json.gz')
    return sorted(set(rgb) & set(meas) & set(boxes)), rgb, meas


def wrap_angle(a):
    """Wrap to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# =============================================================================
# measurements -> speed, heading, action
# =============================================================================

def parse_measurement(m):
    """ego speed (m/s), the control [steer, throttle, brake] and the compass heading theta (rad)."""
    action = np.array([float(m['steer']), float(m['throttle']), float(bool(m['brake']))], dtype=np.float32)
    return float(m['speed']), action, float(m['theta'])


def yaw_rate_series(theta, k=YAW_FRAMES):
    """Backward yaw rate of one route over k saved frames, and its validity.

    rate[t] = wrap(theta[t] - theta[t-k]) / (k * DT_SECONDS): the rotation that already happened, so it is
    a property of the state at t. A frame with j < k predecessors in its route gets the rate over its j
    steps (0 on the first frame) and valid 0. valid[t] also needs every 0.25 s step in the window to be a
    real rotation (|step| / DT_SECONDS <= YAW_RATE_MAX).
    """
    theta = np.asarray(theta, dtype=np.float64)
    T = len(theta)
    j = np.arange(T)
    lag = np.minimum(j, k)
    rate = np.where(lag > 0, wrap_angle(theta - theta[j - lag]) / (np.maximum(lag, 1) * DT_SECONDS), 0.0)
    step_ok = np.ones(T, dtype=bool)
    step_ok[0] = False                                        # the first frame has no predecessor
    if T >= 2:
        step_ok[1:] = np.abs(wrap_angle(np.diff(theta))) / DT_SECONDS <= YAW_RATE_MAX
    valid = lag == k
    for i in range(k):
        valid &= step_ok[np.maximum(j - i, 0)]
    return rate.astype(np.float32), valid.astype(np.float32)


# =============================================================================
# Route discovery and split assignment
# =============================================================================

def discover_routes(data_root, scenarios, limit_routes=None):
    routes = []
    for s_idx, scenario in enumerate(scenarios):
        sdir = os.path.join(data_root, scenario)
        if not os.path.isdir(sdir):
            print(f'[!] no such scenario folder, skipping: {sdir}')
            continue
        found = sorted(glob(os.path.join(sdir, '*/')))
        if limit_routes:
            found = found[:limit_routes]
        n_ok = 0
        for r in found:
            r = r.rstrip('/')
            common, _, _ = route_frames(r)
            if len(common) < 2:                 # a single frame has no transition
                continue
            routes.append({'scenario': scenario, 'scenario_id': s_idx, 'route_dir': r,
                           'route_name': os.path.basename(r), 'n_frames': len(common)})
            n_ok += 1
        print(f'  {scenario:35s} {n_ok:4d} routes')
    return routes


def assign_splits(routes, val_frac, test_frac, seed):
    """80/10/10 over ROUTES, stratified within each scenario (a seed per scenario name, so a rerun
    reproduces it); a scenario with >= 3 routes keeps at least one route in val and in test."""
    splits = {'train': [], 'val': [], 'test_indep': []}
    by_scenario = OrderedDict()
    for r in routes:
        by_scenario.setdefault(r['scenario'], []).append(r)
    for scenario, rs in by_scenario.items():
        rs = sorted(rs, key=lambda x: x['route_name'])
        name_hash = int(np.frombuffer(scenario.encode(), dtype=np.uint8).sum())
        rng = np.random.default_rng(seed * 100003 + name_hash)
        order = rng.permutation(len(rs))
        n_val = int(round(len(rs) * val_frac))
        n_test = int(round(len(rs) * test_frac))
        if len(rs) >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        for pos, i in enumerate(order):
            if pos < n_val:
                splits['val'].append(rs[i])
            elif pos < n_val + n_test:
                splits['test_indep'].append(rs[i])
            else:
                splits['train'].append(rs[i])
    for k in splits:
        splits[k].sort(key=lambda x: (x['scenario_id'], x['route_name']))
    seen = [r['route_dir'] for v in splits.values() for r in v]
    assert len(seen) == len(set(seen)), 'route assigned to more than one split'
    return splits


# =============================================================================
# Split writer
# =============================================================================

def read_resize(path, target_hw):
    img = cv2.imread(path)                                  # BGR
    if img is None:
        raise RuntimeError(f'could not read {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    th, tw = target_hw
    h, w = img.shape[:2]
    if (h, w) != (th, tw):
        # INTER_AREA averages over the source area when shrinking; INTER_LINEAR erases thin poles and people.
        interp = cv2.INTER_AREA if (tw <= w and th <= h) else cv2.INTER_LINEAR
        img = cv2.resize(img, (tw, th), interpolation=interp)
    return img


def build_split(split, routes, out_dir, target_hw, workers, block=64, force=False):
    images_path = os.path.join(out_dir, f'{split}_images.npy')
    meta_path = os.path.join(out_dir, f'{split}_meta.npz')
    done_path = os.path.join(out_dir, f'.{split}.done')
    if os.path.isfile(done_path) and not force:
        print(f'[{split}] already complete, skipping (--force to rewrite)')
        return True
    if not routes:
        print(f'[{split}] no routes assigned, nothing to write')   # possible with a small --limit_routes
        return True

    total = sum(r['n_frames'] for r in routes)
    th, tw = target_hw
    print(f'[{split}] {len(routes)} routes, {total} frames, target {th}x{tw}')
    imgs = np.lib.format.open_memmap(images_path, mode='w+', dtype=np.uint8, shape=(total, th, tw, 3))
    causal = np.zeros((total, len(CAUSAL_KEYS)), dtype=np.float32)
    actions = np.zeros((total, 3), dtype=np.float32)
    b_start = np.zeros((len(routes),), dtype=np.int64)
    b_len = np.zeros((len(routes),), dtype=np.int64)
    route_id = np.zeros((total,), dtype=np.int32)
    scenario_id = np.zeros((total,), dtype=np.int16)
    frame_no = np.zeros((total,), dtype=np.int32)
    col = {k: i for i, k in enumerate(CAUSAL_KEYS)}

    cursor, t0 = 0, time.time()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for ri, r in enumerate(routes):
            common, rgb_idx, meas_idx = route_frames(r['route_dir'])
            T = len(common)
            assert T == r['n_frames'], f"{r['route_name']}: frame count changed ({T} != {r['n_frames']})"
            b_start[ri], b_len[ri] = cursor, T
            route_id[cursor:cursor + T] = ri
            scenario_id[cursor:cursor + T] = r['scenario_id']
            frame_no[cursor:cursor + T] = np.asarray(common, dtype=np.int32)

            thetas = np.zeros(T, dtype=np.float64)
            for t, fno in enumerate(common):
                speed, act, theta = parse_measurement(load_gz_json(meas_idx[fno]))
                causal[cursor + t, col['ego_speed']] = speed
                actions[cursor + t] = act
                thetas[t] = theta
            rate, valid = yaw_rate_series(thetas)           # a difference: needs the whole route
            causal[cursor:cursor + T, col['ego_yaw_rate']] = rate
            causal[cursor:cursor + T, col['ego_yaw_rate_valid']] = valid

            for s in range(0, T, block):                     # images in blocks: routes reach 2395 frames
                e = min(s + block, T)
                paths = [rgb_idx[common[t]] for t in range(s, e)]
                imgs[cursor + s:cursor + e] = np.stack(list(pool.map(lambda p: read_resize(p, target_hw), paths)))
            cursor += T
            if (ri + 1) % 100 == 0 or ri == len(routes) - 1:
                el = time.time() - t0
                print(f'    {ri+1}/{len(routes)} routes, {cursor}/{total} frames, {el/60:.1f} min elapsed, '
                      f'~{el / max(cursor, 1) * (total - cursor) / 60:.1f} min left', flush=True)
    finally:
        pool.shutdown()
    imgs.flush(); del imgs
    assert cursor == total, f'{split}: wrote {cursor} != expected {total}'

    np.savez_compressed(
        meta_path, keys_causal=np.array(CAUSAL_KEYS), causal_vars=causal, actions=actions,
        boundaries_start=b_start, boundaries_len=b_len, route_id=route_id, scenario_id=scenario_id,
        frame_no=frame_no, route_names=np.array([r['route_name'] for r in routes]),
        scenario_names=np.array([r['scenario'] for r in routes]), dt=np.float32(DT_SECONDS),
        yaw_rate_frames=np.int64(YAW_FRAMES), flow_frames=np.int64(FLOW_FRAMES), action_convention=np.array(ACTION_CONVENTION))
    with open(done_path, 'w') as f:
        json.dump({'split': split, 'frames': int(total), 'routes': len(routes), 'height': int(th),
                   'width': int(tw), 'dt': DT_SECONDS, 'yaw_rate_frames': YAW_FRAMES,
                   'flow_frames': FLOW_FRAMES}, f)
    print(f'[{split}] done -> {images_path} ({total} frames, {os.path.getsize(images_path) / 1e9:.2f} GB)')
    return True


def write_norm_stats(mm_dir, q=NORM_QUANTILE):
    """[lo, hi] per variable from the train split: the q / 1-q quantiles (a few extreme frames must not
    squeeze the real range into a sliver of [0, 1]); CarlaDataset reads memmap/norm_stats.json."""
    m = np.load(os.path.join(mm_dir, 'train_meta.npz'))
    keys = [str(k) for k in m['keys_causal']]
    stats = {}
    for i, k in enumerate(keys):
        c = m['causal_vars'][:, i].astype(np.float64)
        lo, hi = float(np.percentile(c, 100 * q)), float(np.percentile(c, 100 * (1 - q)))
        stats[k] = [lo, hi if hi - lo > 1e-8 else lo + 1.0]
    path = os.path.join(mm_dir, 'norm_stats.json')
    with open(path, 'w') as f:
        json.dump(stats, f, indent=1)
    print(f'[norm] {path}: ' + ', '.join(f'{k} [{a:.3f}, {b:.3f}]' for k, (a, b) in stats.items()))


# =============================================================================
# Verification
# =============================================================================

def verify(out_dir, splits_json, n_samples=40, seed=0):
    """Boundaries contiguous, labels at random frames and the yaw rate of one route recomputed from the raw
    files, no adjacent pair across a route, every route in exactly one split."""
    mm = os.path.join(out_dir, 'memmap')
    with open(splits_json) as f:
        assign = json.load(f)
    rng = np.random.default_rng(seed)
    ok = True
    for split in ['train', 'val', 'test_indep']:
        meta_path = os.path.join(mm, f'{split}_meta.npz')
        if not os.path.isfile(meta_path):
            print(f'[{split}] no meta, skipping')
            continue
        meta = np.load(meta_path, allow_pickle=False)
        ci = {str(k): i for i, k in enumerate(meta['keys_causal'])}
        cv, act = meta['causal_vars'], meta['actions']
        bs, bl = meta['boundaries_start'], meta['boundaries_len']
        rid, fno = meta['route_id'], meta['frame_no']
        names = [str(x) for x in meta['route_names']]
        n_img = np.load(os.path.join(mm, f'{split}_images.npy'), mmap_mode='r').shape[0]
        dir_of = {r['route_name']: r['route_dir'] for r in assign[split]}
        print(f'\n[{split}] {len(bl)} routes, {len(cv)} frames, length min/med/max '
              f'{bl.min()}/{int(np.median(bl))}/{bl.max()}')
        checks = []
        checks.append(('boundaries contiguous, total matches',
                       not (bs[1:] - (bs[:-1] + bl[:-1])).any() and int(bs[-1] + bl[-1]) == len(cv)))
        checks.append(('image and label counts agree', n_img == len(cv)))
        first2 = np.zeros(len(cv), dtype=bool)
        for s, l in zip(bs, bl):
            first2[s:s + min(YAW_FRAMES, l)] = True
        checks.append(('ego_yaw_rate_valid is 0 on the first two frames of every route',
                       not cv[first2, ci['ego_yaw_rate_valid']].any()))
        bad = 0
        for i in rng.choice(len(cv), size=min(n_samples, len(cv)), replace=False):
            rdir = dir_of[names[int(rid[i])]]
            speed, a, _ = parse_measurement(load_gz_json(os.path.join(rdir, 'measurements', f'{int(fno[i]):04d}.json.gz')))
            bad += not math.isclose(float(cv[i, ci['ego_speed']]), speed, rel_tol=1e-4, abs_tol=1e-4)
            bad += not np.allclose(act[i], a, atol=1e-6)
        checks.append((f'speed and actions of {min(n_samples, len(cv))} random frames match the raw files', bad == 0))
        i0, l0 = int(bs[0]), int(bl[0])
        rdir = dir_of[names[int(rid[i0])]]
        th = [load_gz_json(os.path.join(rdir, 'measurements', f'{int(f):04d}.json.gz'))['theta'] for f in fno[i0:i0 + l0]]
        checks.append((f'ego_yaw_rate of route 0 ({l0} frames) = wrap(theta_t - theta_t-2) / 0.5 s',
                       np.allclose(cv[i0:i0 + l0, ci['ego_yaw_rate']], yaw_rate_series(th)[0], atol=1e-5)))
        st = np.concatenate([np.arange(int(s), int(s) + int(l) - 1) for s, l in zip(bs, bl) if l >= 2])
        checks.append(('no adjacent pair crosses a route', not (rid[st] != rid[st + 1]).any()))
        for name, passed in checks:
            print(f"  [{'ok' if passed else '!'}] {name}")
            ok &= passed
    where = {}
    for split, rs in assign.items():
        for r in rs:
            where.setdefault(r['route_dir'], []).append(split)
    dupes = sum(len(v) > 1 for v in where.values())
    print(f"\n[{'ok' if not dupes else '!'}] {len(where)} routes, {dupes} in more than one split")
    ok &= not dupes
    print('VERIFICATION PASSED' if ok else 'VERIFICATION FAILED')
    return ok


# =============================================================================
# main
# =============================================================================

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description='raw carla_garage routes -> dataset memmap')
    p.add_argument('--data_root', default='carla_garage/data')
    p.add_argument('--scenarios', nargs='+', default=DEFAULT_SCENARIOS)
    p.add_argument('--out_dir', default=os.path.abspath(os.path.join(here, '..', 'data', 'carla_v3')))
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'test_indep'])
    p.add_argument('--resize_to', nargs=2, type=int, default=[128, 256], metavar=('H', 'W'))
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--test_frac', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=8, help='jpeg decode threads')
    p.add_argument('--limit_routes', type=int, default=None, help='at most N routes per scenario (smoke test)')
    p.add_argument('--force', action='store_true')
    p.add_argument('--verify_only', action='store_true')
    args = p.parse_args()
    if cv2 is None:
        print('[!] opencv (cv2) is required')
        return 1
    mm_dir = os.path.join(args.out_dir, 'memmap')
    splits_json = os.path.join(args.out_dir, 'splits.json')
    if args.verify_only:
        return 0 if verify(args.out_dir, splits_json) else 1

    os.makedirs(mm_dir, exist_ok=True)
    print(f'[info] raw data {args.data_root} -> {args.out_dir}; frames {DT_SECONDS} s apart, yaw rate over '
          f'{YAW_FRAMES} frames ({YAW_FRAMES * DT_SECONDS:g} s), actions {ACTION_CONVENTION}')
    print('\n=== route discovery ===')
    routes = discover_routes(args.data_root, args.scenarios, args.limit_routes)
    if not routes:
        print('[!] no routes found')
        return 1
    lens = np.array([r['n_frames'] for r in routes])
    print(f'  TOTAL {len(routes)} routes, {lens.sum()} frames (length min/med/max {lens.min()}/'
          f'{int(np.median(lens))}/{lens.max()})')
    splits = assign_splits(routes, args.val_frac, args.test_frac, args.seed)
    with open(splits_json, 'w') as f:
        json.dump(splits, f, indent=1)
    for k, v in splits.items():
        print(f'  {k:11s} {len(v):4d} routes, {sum(r["n_frames"] for r in v):7d} frames')

    t0, ok = time.time(), True
    for split in args.splits:
        print()
        ok &= build_split(split, splits.get(split, []), mm_dir, tuple(args.resize_to), args.workers, force=args.force)
    print(f'\n[info] total time: {(time.time() - t0) / 60:.1f} min')
    if ok and os.path.isfile(os.path.join(mm_dir, 'train_meta.npz')):
        write_norm_stats(mm_dir)
    if ok:
        print('\n=== verification ===')
        ok = verify(args.out_dir, splits_json)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
