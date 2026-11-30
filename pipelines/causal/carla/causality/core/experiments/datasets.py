"""
CarlaDataset: the CARLA driving data (memmap written by prepare/dataset_prep.py; observation = the pooled optical
flow, causal variables = ego speed and yaw rate).
"""

import json
import os
from collections import OrderedDict

import numpy as np
import torch
import torch.utils.data as data


class CarlaDataset(data.Dataset):
    """CARLA driving data, read lazily from the memmap written by
    prepare/dataset_prep.py.

    The prep stores every variable raw and unnormalized and makes no choices.
    Every choice is made here: which variables to use (`causal_subset`), their
    type strings (VAR_INFO), the normalization, and the interventions.

    Action convention
    -----------------
    The prep stores `actions[t]` unshifted: it is the control applied at frame
    t, which drives the transition t -> t+1 (meta['action_convention'] ==
    't_drives_t_to_t+1'). __getitem__ therefore pairs the window (i, i+1) with
    the action at **i**. This is corrected in exactly one place -- here -- so
    do not also shift in the prep.

    Held 0.5 s pairs (held_dir, written by prepare/held_pairs.py): the brake channel becomes the APPLIED
    brake (brake | control_brake | anti-roll brake; the memmap stores only the planner's brake) on every
    split; on the sequence splits a window is frames (t, t+k) at the held starts only (both 0.25 s actions
    in the same category), its action the mean of a_t .. a_{t+k-1}, and the clean masks are recomputed from
    the applied brake and the pair action. Single-image splits keep every frame.
    """

    # Types for every variable the prep can produce. A subset is selected at
    # construction time; VAR_INFO is then rebuilt to match that subset.
    #
    # `angle` is continuous_1, NOT the circular 'angle' type: it never wraps
    # and spans only about +-0.3 rad, so treating it as circular distorts the
    # correlation metric.
    _DEFAULT_VAR_INFO = OrderedDict({
        # measurements
        'ego_speed':                     'continuous_1',
        'target_speed':                  'continuous_1',
        'junction':                      'categ_2',
        'light_hazard':                  'categ_2',
        'vehicle_hazard':                'categ_2',
        'walker_hazard':                 'categ_2',
        'stop_sign_hazard':              'categ_2',
        'speed_reduced_by_obj_distance': 'continuous_1',
        'angle':                         'continuous_1',
        # ego dynamics
        'speed_reduced_by_obj_present':  'categ_2',
        'ego_yaw_rate':                  'continuous_1',
        'ego_yaw_rate_valid':            'categ_2',
        'ego_yaw_rate_fwd':              'continuous_1',
        # boxes
        'lead_gap':                      'continuous_1',
        'lead_present':                  'categ_2',
        'lead_rel_speed':                'continuous_1',
        'lead_ttc':                      'continuous_1',
        'walker_min_dist':               'continuous_1',
        'walker_present':                'categ_2',
        'walker_in_path':                'categ_2',
        'light_red':                     'categ_2',
        'light_dist':                    'continuous_1',
        'light_present':                 'categ_2',
        'stop_sign_dist':                'continuous_1',
        'stop_sign_present':             'categ_2',
        'n_vehicles_40m':                'continuous_1',
        'n_vehicles_fwd_40m':            'continuous_1',
        'n_walkers_40m':                 'continuous_1',
        'obstacle_gap':                  'continuous_1',
        'obstacle_present':              'categ_2',
    })
    VAR_INFO = OrderedDict(_DEFAULT_VAR_INFO)

    DEFAULT_SUBSET = ['ego_speed', 'ego_yaw_rate']      # the variables prepare/dataset_prep.py stores

    THROTTLE_THRESHOLD = 0.05
    BRAKE_THRESHOLD = 0.5
    STEER_THRESHOLD = 0.05

    def __init__(self,
                 data_folder,
                 split='train',
                 single_image=False,
                 return_robot_state=True,
                 return_targets=False,
                 return_latents=False,
                 triplet=False,
                 seq_len=2,
                 cluster=False,
                 causal_vars=None,
                 causal_subset=None,
                 subsample_percentage=1.0,
                 memmap_dir=None,
                 use_diff=False,
                 obs='rgb',
                 norm_stats_file=None,
                 norm_quantile=0.0,
                 chan_norm='asinh',
                 chan_stats_file=None,
                 diff_a=20.0,
                 norm_k=3.0,
                 throttle_tau=None,
                 brake_tau=None,
                 steer_tau=None,
                 split_steer=False,
                 regime_dir=None,
                 intv_mode='action',
                 regime_action=False,
                 sparse_index=None,
                 tau_long=0.95,
                 tau_steer=0.02,
                 v_min_yaw=0.0,
                 held_dir=None,
                 **kwargs):
        super().__init__()
        self.cluster = cluster
        self.held_dir = held_dir
        self.pair_step = 1                   
        self.throttle_tau = (self.THROTTLE_THRESHOLD if throttle_tau is None
                             else float(throttle_tau))
        self.brake_tau = (self.BRAKE_THRESHOLD if brake_tau is None
                          else float(brake_tau))
        self.steer_tau = (self.STEER_THRESHOLD if steer_tau is None
                          else float(steer_tau))
        self.split_steer = bool(split_steer)
        # ------------------------------------------------------------------
        # Intervention masks and the optional regime file.
        #
        #   intv_mode='clean'    I[ego_speed]    |throttle-brake| > tau_long
        #                        I[ego_yaw_rate] |steer| > tau_steer and speed > v_min_yaw
        #                        (both from this memmap's controls and speed)
        #                        I[light_red]    object_slot == traffic_light (needs regime_dir)
        #
        # regime_dir (optional; checkpoints of the earlier context-regime runs record one) points at a
        # carla_context_regime_* folder of <split>_regime.npz files, row-aligned with the memmap (asserted
        # below). Only the light_red mask and regime_action read its constraining-object slot.
        #   regime_action=True   append the object-slot one-hot to the action,
        #                        making R the 8-dim regime representation
        #   sparse_index         restrict TRAIN window starts to the saved
        #                        sparse subset. Ignored on any other split, so
        #                        val/test always stay unfiltered.
        # ------------------------------------------------------------------
        self.regime_dir = regime_dir
        self.intv_mode = str(intv_mode)
        self.regime_action = bool(regime_action)
        self.sparse_index = sparse_index
        self.tau_long = float(tau_long)
        self.tau_steer = float(tau_steer)
        # Minimum speed (m/s) for I[ego_yaw_rate] to count as an intervention.
        # 0.0 applies no speed threshold.
        self.v_min_yaw = float(v_min_yaw)
        assert self.intv_mode in ('action', 'clean'), \
            f'intv_mode must be action|clean, got {self.intv_mode!r}'
        if self.regime_action and not regime_dir:
            raise ValueError(
                'regime_action=True needs --regime_dir (a carla_context_regime_* '
                'directory holding <split>_regime.npz with the object slots).')
        # 0.0 = bounds from the true min/max. A small value (e.g. 0.001) takes
        # them from percentiles instead, which matters when a couple of glitched
        # frames would otherwise set the scale for everything.
        self.norm_quantile = float(norm_quantile)
        self.return_robot_state = return_robot_state
        self.return_targets = return_targets
        self.return_latents = return_latents
        self.triplet = triplet
        self.single_image = single_image
        self.encodings_active = False
        self.seq_len = 1 if (single_image or triplet) else seq_len
        self.obs = str(obs)
        assert self.obs in ('rgb', 'flowpool', 'gt'), f"obs must be 'rgb', 'flowpool' or 'gt', got {obs!r}"
        if self.obs in ('flowpool', 'gt') and use_diff:
            print(f"[CarlaDataset] obs='{self.obs}': ignoring use_diff")
            use_diff = False
        self.use_diff = use_diff

        mm_dir = memmap_dir or os.path.join(data_folder, 'memmap')
        self.mm_dir = mm_dir
        self.chan_norm_mode = str(chan_norm)
        self.diff_a = float(diff_a)
        self.norm_k = float(norm_k)
        self.chan_stats_file = chan_stats_file or os.path.join(
            mm_dir, 'chan_stats.npz')
        if self.obs == 'rgb':
            # The camera-frame observation needs the convolutional autoencoder's input normalization
            # (ChanNorm), which is not part of this code: only the optical-flow observation is.
            raise NotImplementedError("obs='rgb' (camera frames through the convolutional autoencoder) is not "
                                      "supported here; use obs='flowpool' (the pooled RAFT flow, observation C)")
        # The flowpool observation is standardized by its own FlowPoolAE (models/ae/flowpool.py); no channel norm.
        self.chan_norm_mode = self.obs
        self.chan_norm = None

        
        fallbacks = {
            'train':      ['train'],
            'val':        ['val', 'test_indep'],
            'val_indep':  ['val', 'test_indep'],
            'test':       ['test_indep', 'val'],
            'test_indep': ['test_indep', 'val'],
        }
        requested = split
        images_path = meta_path = None
        for cand in fallbacks.get(split, [split]):
            ip = os.path.join(mm_dir, f'{cand}_images.npy')
            mp = os.path.join(mm_dir, f'{cand}_meta.npz')
            if os.path.isfile(ip) and os.path.isfile(mp):
                images_path, meta_path, split = ip, mp, cand
                break
        assert images_path is not None, (
            f"no memmap for '{requested}' (tried {fallbacks.get(requested)}) in "
            f"{mm_dir}. Build it with prepare/dataset_prep.py")
        if split != requested:
            print(f"[CarlaDataset] '{requested}' not present, using '{split}'")
        self.split_name = requested
        self.resolved_split = split
        self.images_path = images_path
        self.diff_path = images_path.replace('_images.npy', '_diff.npy')
        self.flowpool_path = images_path.replace('_images.npy', '_flowpool.npy')

        probe = np.load(images_path, mmap_mode='r')
        self.n_frames, self.img_h, self.img_w = probe.shape[:3]
        del probe
        if self.obs == 'flowpool':
            assert os.path.isfile(self.flowpool_path), (
                f"obs='flowpool' but {self.flowpool_path} is missing "
                f"(generation/raft_flowpool.py)")
            fp = np.load(self.flowpool_path, mmap_mode='r')
            assert len(fp) == self.n_frames, (
                f'{self.flowpool_path}: {len(fp)} rows vs {self.n_frames} images')
            self.img_h, self.img_w = fp.shape[1:3]
            self.flow_channels = int(fp.shape[3])
            del fp
        self._imgs = None
        self._diffs = None
        self._flows = None
        self._handle_pid = None
        if use_diff:
            assert os.path.isfile(self.diff_path), (
                f'use_diff=True but {self.diff_path} is missing')

        meta = np.load(meta_path, allow_pickle=False)
        all_keys = [str(k) for k in meta['keys_causal']]
        causal_all = meta['causal_vars'].astype(np.float32)
        actions_arr = meta['actions'].astype(np.float32)
        # raw ego speed (m/s) of every frame: the clean masks and the held-pair launchers gate steering on it
        self.ego_speed = causal_all[:, all_keys.index('ego_speed')].astype(np.float32)
        b_start = meta['boundaries_start']
        b_len = meta['boundaries_len']
        self.seq_boundaries = list(zip(b_start.tolist(), b_len.tolist()))
        self.dt = float(meta['dt']) if 'dt' in meta.files else 0.25
        # frames between the two images of the flow observation (prepare/dataset_prep.py: 2 = 0.5 s; 1 before)
        self.flow_frames = int(meta['flow_frames']) if 'flow_frames' in meta.files else 1
        self.action_convention = (str(meta['action_convention'])
                                  if 'action_convention' in meta.files else None)
        N = causal_all.shape[0]

        # ------------------------------------------------------------------
        # Regime file (optional). Alignment is asserted, never assumed: the
        # clean masks and the object one-hot are indexed by memmap row, so a
        # half-frame offset would silently mislabel every intervention.
        # ------------------------------------------------------------------
        self.regime = None
        if self.regime_dir is not None:
            rpath = os.path.join(self.regime_dir, f'{split}_regime.npz')
            assert os.path.isfile(rpath), (
                f'regime_dir={self.regime_dir} has no {split}_regime.npz. '
                f'(the context-regime files of the earlier runs)')
            rz = np.load(rpath, allow_pickle=False)
            self.regime = {k: rz[k] for k in rz.files}
            assert len(self.regime['ego_speed']) == N, (
                f'regime file has {len(self.regime["ego_speed"])} rows but the '
                f'memmap split has {N}; they are not the same frames')
            _ref = causal_all[:, all_keys.index('ego_speed')]
            assert np.allclose(self.regime['ego_speed'], _ref, atol=1e-4), (
                f'{rpath} is not row-aligned with {meta_path}: ego_speed '
                f'differs. Refusing to build interventions from mismatched '
                f'frames.')
            self.object_slots = [str(x) for x in self.regime['object_slots']]
            if not cluster:
                print(f'[CarlaDataset:{self.split_name}] regime aligned '
                      f'({N} rows), slots={self.object_slots}')

        # ------------------------------------------------------------------
        # Variable selection. keys_causal, num_vars, target_names and VAR_INFO
        # all follow from this one list.
        # ------------------------------------------------------------------
        subset = causal_subset or causal_vars or CarlaDataset.DEFAULT_SUBSET
        missing = [k for k in subset if k not in all_keys]
        assert not missing, (
            f'causal_subset entries {missing} are not in the memmap. '
            f'Available: {all_keys}')
        self.keys_causal = list(subset)
        CarlaDataset.VAR_INFO = OrderedDict(
            (k, CarlaDataset._DEFAULT_VAR_INFO.get(k, 'continuous_1'))
            for k in self.keys_causal)
        self.var_info = OrderedDict(CarlaDataset.VAR_INFO)
        cols = [all_keys.index(k) for k in self.keys_causal]
        latents = causal_all[:, cols]

        self.norm_stats_file = norm_stats_file or os.path.join(
            mm_dir, 'norm_stats.json')
        stats = self._load_or_build_norm_stats(all_keys)
        self.norm_stats = {k: stats[k] for k in self.keys_causal if k in stats}
        latents, clip_report = self._normalize(latents, self.keys_causal, stats)
        if clip_report and not cluster:
            print(f'[CarlaDataset:{self.split_name}] clipped to [0,1]:')
            for k, (lo, hi, n) in clip_report.items():
                print(f'    {k:28s} {n:7d} values ({100*n/max(N,1):5.2f}%) '
                      f'outside [{lo:.3f}, {hi:.3f}]')
        self.latent_state = torch.from_numpy(latents)
        if self.obs == 'gt':
            self.img_h = self.img_w = 1

        # ------------------------------------------------------------------
        # R^t: the applied control.
        # ------------------------------------------------------------------
        steer = actions_arr[:, 0]
        throttle = actions_arr[:, 1]
        brake = (actions_arr[:, 2] > self.brake_tau).astype(np.float32)
        if self.split_steer:
            # max(-steer,0) and max(steer,0): each channel is zero whenever the
            # wheel is turned the other way, so left and right are separate
            # inputs rather than two signs of one. action_size becomes 4.
            steer_left = np.maximum(-steer, 0.0)
            steer_right = np.maximum(steer, 0.0)
            self.robot_state = torch.from_numpy(np.stack([
                steer_left, steer_right, throttle, brake,
            ], axis=-1).astype(np.float32))
            self.action_names = ['steer_left', 'steer_right', 'throttle', 'brake']
        else:
            self.robot_state = torch.from_numpy(np.stack([
                steer, throttle, brake,
            ], axis=-1).astype(np.float32))
            self.action_names = ['steer', 'throttle', 'brake']

        if self.regime_action:
            # R = [controls] || one-hot(constraining object). The object block
            # is state-derived CONTEXT, not an exogenous action: it says which
            # mechanism is currently in play. That is the whole question this
            # setting exists to ask, so it is documented as context in the
            # report rather than described as an intervention.
            slot = self.regime['object_slot'].astype(np.int64)
            onehot = np.zeros((N, len(self.object_slots)), dtype=np.float32)
            onehot[np.arange(N), slot] = 1.0
            self.robot_state = torch.cat(
                [self.robot_state, torch.from_numpy(onehot)], dim=-1)
            self.action_names = self.action_names + [
                f'obj_{o}' for o in self.object_slots]

        # ------------------------------------------------------------------
        # Interventions, derived from the action (B5). Binary, one column per
        # selected causal variable, in the same order as keys_causal.
        # ------------------------------------------------------------------
        intv = np.zeros((N, len(self.keys_causal)), dtype=np.float32)
        if self.intv_mode == 'clean':
            r_thr, r_brk, r_str = actions_arr[:, 1], actions_arr[:, 2], actions_arr[:, 0]
            long_active = (np.abs(r_thr - r_brk) > self.tau_long).astype(np.float32)
            r_spd = self.ego_speed
            steer_active = ((np.abs(r_str) > self.tau_steer)
                            & (r_spd > self.v_min_yaw)).astype(np.float32)
            clean_map = {'ego_speed': long_active,
                         'ego_yaw_rate': steer_active}
            if 'light_red' in self.keys_causal:
                assert self.regime is not None, 'the light_red mask needs the object slot of a --regime_dir'
                slot = self.regime['object_slot'].astype(np.int64)
                clean_map['light_red'] = (slot == self.object_slots.index('traffic_light')).astype(np.float32)
            unmapped = [k for k in self.keys_causal if k not in clean_map]
            assert not unmapped, (
                f'intv_mode="clean" defines masks for {sorted(clean_map)} only, '
                f'but causal_subset also asks for {unmapped}. Either drop them '
                f'or define their mask explicitly -- silently leaving a column '
                f'at zero would read as "never intervened".')
            for j, k in enumerate(self.keys_causal):
                intv[:, j] = clean_map[k]
            self.targets = torch.from_numpy(intv)
            assert set(np.unique(intv)).issubset({0.0, 1.0}), \
                'intervention targets must be binary'
            self._log_intv_rates(intv, f'clean (tau_long={self.tau_long:g}, '
                                       f'tau_steer={self.tau_steer:g})')
            self._finalize_indices(use_diff, subsample_percentage, split)
            self._apply_held()
            return

        speed_driven = ((throttle > self.throttle_tau) |
                        (brake > 0.5)).astype(np.float32)
        yaw_driven = (np.abs(steer) > self.steer_tau).astype(np.float32)
        for j, k in enumerate(self.keys_causal):
            if k == 'ego_speed':
                intv[:, j] = speed_driven
            elif k in ('ego_yaw_rate', 'angle'):
                intv[:, j] = yaw_driven
        self.targets = torch.from_numpy(intv)
        assert set(np.unique(intv)).issubset({0.0, 1.0}), \
            'intervention targets must be binary'
        self._log_intv_rates(
            intv, f'action (throttle_tau={self.throttle_tau:g}, '
                  f'brake_tau={self.brake_tau:g}, steer_tau={self.steer_tau:g})')
        self._finalize_indices(use_diff, subsample_percentage, split)
        self._apply_held()

    # ------------------------------------------------------------------ held 0.5 s pairs
    def _clean_targets(self, steer, thr, brk, base):
        """The intv_mode='clean' masks on the given controls (raw speed from the memmap)."""
        out = base.clone()
        long_active = torch.from_numpy((np.abs(thr - brk) > self.tau_long).astype(np.float32))
        steer_active = torch.from_numpy(((np.abs(steer) > self.tau_steer)
                                         & (self.ego_speed > self.v_min_yaw)).astype(np.float32))
        for j, k in enumerate(self.keys_causal):
            if k == 'ego_speed':
                out[:, j] = long_active
            elif k == 'ego_yaw_rate':
                out[:, j] = steer_active
        return out

    def _controls(self, rs):
        names = self.action_names
        steer = (rs[:, names.index('steer_right')] - rs[:, names.index('steer_left')] if self.split_steer
                 else rs[:, names.index('steer')])
        return steer.numpy(), rs[:, names.index('throttle')].numpy(), rs[:, names.index('brake')].numpy()

    def _apply_held(self):
        """Held pairs from held_dir (see the class docstring); nothing without held_dir."""
        if not self.held_dir:
            return
        z = np.load(os.path.join(self.held_dir, f'{self.resolved_split}_held.npz'))
        N = self.robot_state.shape[0]
        assert len(z['applied_brake']) == N, \
            f'{self.held_dir}: {self.resolved_split} has {len(z["applied_brake"])} rows, memmap {N}'
        thr_col = self.robot_state[:, self.action_names.index('throttle')].numpy()
        assert np.allclose(thr_col, z['throttle'], atol=1e-5), 'held file is not row-aligned with the memmap'
        self.robot_state[:, self.action_names.index('brake')] = torch.from_numpy(z['applied_brake'])
        if self.intv_mode == 'clean':
            self.targets = self._clean_targets(*self._controls(self.robot_state), self.targets)
        if self.single_image or self.seq_len != 2:
            print(f'[held:{self.split_name}] applied brake on {int(z["applied_brake"].sum())}/{N} frames; '
                  f'single-image split keeps all frames', flush=True)
            return
        k = int(z['step'])
        pair = self.robot_state.clone()
        pair[:N - k + 1] = sum(self.robot_state[i:N - k + 1 + i] for i in range(k)) / k   # k = 1: the frame's own action
        starts = z['starts'].astype(np.int64)
        legal = np.isin(starts, self.indices)
        assert legal.all(), f'{(~legal).sum()} held starts are not legal window starts'
        assert (starts + k < N).all()
        before = len(self.indices)
        self.indices = starts
        self.held_category = z['category'].astype(np.int64)
        self.held_cats = [str(c) for c in z['cats']]
        self.robot_state_pair = pair
        self.targets_pair = (self._clean_targets(*self._controls(pair), self.targets)
                             if self.intv_mode == 'clean' else self.targets)
        self.pair_step = k
        rates = self.targets_pair[starts].mean(0).tolist()
        print(f'[held:{self.split_name}] {before} windows of 0.25 s -> {len(starts)} held windows of '
              f'{k * self.dt:g} s; intervention rate on them '
              + ', '.join(f'{n} {100 * r:.1f}%' for n, r in zip(self.keys_causal, rates)), flush=True)

    def _held_item(self, idx):
        k = self.pair_step
        i = int(self.indices[idx])
        img = (self.imgs[[i, i + k]] if self.encodings_active
               else torch.stack([self._prepare_imgs(self._read_frames(i)),
                                 self._prepare_imgs(self._read_frames(i + k))]))
        returns = [img]
        if self.return_robot_state:
            returns += [self.robot_state_pair[i:i + 1]]
        if self.return_targets:
            returns += [self.targets_pair[i:i + 1]]
        if self.return_latents:
            returns += [self.latent_state[[i, i + k]]]
        return tuple(returns) if len(returns) > 1 else returns[0]

    # ------------------------------------------------------------------ setup
    def _log_intv_rates(self, intv, how):
        """Always logged, on the cluster too, and every variable including the
        zeros. Under intv_mode='action', ego_speed fires on ~93% of frames
        because throttle>tau (55%) and brake>tau (38%) are disjoint here, so
        their union is near-constant; an interaction-F1 against a 93%-on mask
        is ~0.96 for a constant predictor and means nothing. That is accepted,
        but it must be visible in the run log rather than mistaken later for a
        real result. See carla/preflight_report.md, section
        "V5 -- INTERVENTION MASK IS BINARY".
        """
        self.intv_rates = OrderedDict(
            (k, float(r)) for k, r in zip(self.keys_causal, intv.mean(axis=0)))
        print(f'[CarlaDataset:{self.split_name}] intervention mask '
              f'[{how}], realized fire rate per variable:')
        for k, r in self.intv_rates.items():
            flag = ''
            if r >= 0.90:
                flag = '   <-- near-constant: F1 against this is uninformative'
            elif r == 0.0:
                flag = '   (never intervened, as designed)'
            print(f'    {k:28s} {100 * r:6.2f}%{flag}')

    def _finalize_indices(self, use_diff, subsample_percentage, split):
        """Sliding-window starts, then the optional sparse restriction.

        Routes have different lengths, so windows are built per boundary and no
        window may span two routes. With use_diff the first frame of a route is
        dropped: it has no predecessor, so its diff is zero and would read as
        "not moving". The same holds for obs='flowpool', whose first flow_frames
        frames of a route have no flow (set to 0).
        """
        skip = (self.flow_frames if self.obs == 'flowpool'
                else 1 if (use_diff or self.obs == 'gt') else 0)
        idxs = []
        for (start, length) in self.seq_boundaries:
            first = start + skip
            last = start + length - self.seq_len
            if last >= first:
                idxs.append(np.arange(first, last + 1, dtype=np.int64))
        self.indices = (np.concatenate(idxs) if idxs
                        else np.zeros((0,), dtype=np.int64))

        # Sparse subset: TRAIN ONLY, by design. Filtering validation or test
        # would change what the comparison is measured on, and the whole point
        # is that both arms are scored on the SAME unfiltered route-split test
        # set. Guarded on the resolved split so passing the flag globally
        # cannot leak the filter into an eval set.
        self.sparse_applied = False
        if self.sparse_index and split == 'train':
            sz = np.load(self.sparse_index)
            kept = np.asarray(sz['kept_start_frames'], dtype=np.int64)
            before = len(self.indices)
            # Intersect rather than replace: a kept start frame still has to be
            # a legal window start (route boundary, seq_len, use_diff skip).
            self.indices = np.intersect1d(self.indices, kept, assume_unique=False)
            self.sparse_applied = True
            print(f'[CarlaDataset:{self.split_name}] sparse subset '
                  f'{os.path.basename(self.sparse_index)}: {before} -> '
                  f'{len(self.indices)} windows '
                  f'({100.0 * len(self.indices) / max(before, 1):.1f}%), '
                  f'{len(kept)} in the index file')
            assert len(self.indices) > 0, 'sparse index left no usable windows'
        elif self.sparse_index:
            print(f'[CarlaDataset:{self.split_name}] sparse index ignored on '
                  f'split {split!r} (train only, by design)')

        if subsample_percentage is not None and subsample_percentage < 1.0:
            keep = max(1, int(len(self.indices) * subsample_percentage))
            self.indices = self.indices[:keep]

    # ---------------------------------------------------------------- norm
    def _load_or_build_norm_stats(self, all_keys):
        """Per-variable min/max, computed once on train and frozen."""
        if os.path.isfile(self.norm_stats_file):
            with open(self.norm_stats_file, 'r') as f:
                return json.load(f)

        train_meta = os.path.join(self.mm_dir, 'train_meta.npz')
        if not os.path.isfile(train_meta):
            # No train split available (e.g. a split-only smoke build): fall
            # back to this split, and say so, rather than silently rescaling.
            print(f'[CarlaDataset] no train_meta.npz in {self.mm_dir}; '
                  f'deriving normalization from {self.resolved_split} instead')
            train_meta = os.path.join(self.mm_dir,
                                      f'{self.resolved_split}_meta.npz')
        m = np.load(train_meta, allow_pickle=False)
        keys = [str(k) for k in m['keys_causal']]
        arr = m['causal_vars'].astype(np.float64)
        stats = {}
        squashed = []
        for i, k in enumerate(keys):
            c = arr[:, i]
            if self.norm_quantile > 0.0:
                lo = float(np.percentile(c, 100 * self.norm_quantile))
                hi = float(np.percentile(c, 100 * (1 - self.norm_quantile)))
            else:
                lo, hi = float(c.min()), float(c.max())
            if hi - lo < 1e-8:      # constant column: map it to 0.0, not NaN
                hi = lo + 1.0
            stats[k] = [lo, hi]
            # A handful of extreme frames can set min/max and leave the real
            # signal occupying a sliver of [0, 1]. That is silent damage, so
            # measure it and say so rather than letting it through.
            p1, p99 = np.percentile(c, [1, 99])
            frac = (p99 - p1) / (hi - lo) if hi > lo else 1.0
            if frac < 0.25:
                squashed.append((k, lo, hi, p1, p99, frac))
        if squashed:
            print('[CarlaDataset] WARNING: outliers dominate the range of '
                  f'{len(squashed)} variable(s); after min-max scaling the '
                  'p1..p99 core occupies only a fraction of [0, 1]:')
            for k, lo, hi, p1, p99, frac in squashed:
                print(f'    {k:28s} range [{lo:.3f}, {hi:.3f}] but p1..p99 = '
                      f'[{p1:.3f}, {p99:.3f}] -> {100*frac:.1f}% of [0,1]')
            print('    Pass norm_quantile=0.001 (or larger) to set the bounds '
                  'from percentiles instead of the extremes.')
        try:
            with open(self.norm_stats_file, 'w') as f:
                json.dump(stats, f, indent=1)
            print(f'[CarlaDataset] wrote normalization stats -> '
                  f'{self.norm_stats_file}')
        except OSError:
            print('[CarlaDataset] could not write normalization stats '
                  '(read-only dir); using them in memory only')
        return stats

    def _normalize(self, arr, keys, stats):
        """Continuous variables -> [0,1]; categorical left as 0/1."""
        out = arr.copy()
        report = {}
        for j, k in enumerate(keys):
            if not CarlaDataset._DEFAULT_VAR_INFO.get(k, 'continuous_1' ).startswith('continuous'):
                continue
            lo, hi = stats.get(k, [0.0, 1.0])
            scaled = (out[:, j] - lo) / (hi - lo)
            n_out = int(((scaled < 0.0) | (scaled > 1.0)).sum())
            if n_out:
                report[k] = (lo, hi, n_out)
            out[:, j] = np.clip(scaled, 0.0, 1.0)
        return out, report

    # -------------------------------------------------------------- memmap
    def _handles(self):
        """Open the memmaps lazily, once per process.

        A memmap created in __init__ and then inherited by a forked DataLoader
        worker shares file offsets and page cache state across processes; each
        worker opens its own instead.
        """
        pid = os.getpid()
        if self._handle_pid != pid or self._imgs is None:
            self._imgs = np.load(self.images_path, mmap_mode='r')
            self._diffs = (np.load(self.diff_path, mmap_mode='r')
                           if self.use_diff else None)
            self._flows = (np.load(self.flowpool_path, mmap_mode='r')
                           if self.obs == 'flowpool' else None)
            self._handle_pid = pid
        return self._imgs, self._diffs

    def _read_frames(self, i_slice):
        """(C,H,W) or (T,C,H,W), float32: the observation as the FlowPoolAE reads it.

        obs='flowpool': the pooled flow (u, v) of each frame, channels first; the FlowPoolAE standardizes it.
        obs='gt': the normalized ground-truth variables as a (num_vars, 1, 1) map.
        """
        if self.obs == 'gt':
            x = self.latent_state[i_slice].float()                    # (..., num_vars)
            return x.reshape(tuple(x.shape) + (1, 1)).contiguous()      # (..., num_vars, 1, 1)
        self._handles()
        x = np.asarray(self._flows[i_slice]).astype(np.float32)       # (...,gh,gw,2)
        return torch.from_numpy(np.ascontiguousarray(np.moveaxis(x, -1, -3)))

    def _prepare_imgs(self, imgs):
        """Identity. Normalization moved into _read_frames (see above).

        Kept as a call site because encode_dataset and __getitem__ both go
        through it, and because it must short-circuit once encodings replace
        the images.
        """
        return imgs

    # ------------------------------------------------------------ encoding
    def encode_dataset(self, encode_func, batch_size=512):
        encodings = None
        for idx in range(0, self.n_frames, batch_size):
            batch = self._prepare_imgs(
                self._read_frames(slice(idx, idx + batch_size)))
            with torch.no_grad():
                batch = encode_func(batch)
            if encodings is None:
                encodings = np.zeros((self.n_frames,) + tuple(batch.shape[1:]),
                                     dtype=np.float32)
            encodings[idx:idx + batch_size] = batch.cpu().numpy()
        self.imgs = torch.from_numpy(encodings)
        self.encodings_active = True
        return encodings

    def load_encodings(self, filename):
        # weights_only=False: older caches hold a pickled numpy array, which torch >= 2.6 refuses by default
        self.imgs = torch.as_tensor(torch.load(filename, weights_only=False))
        self.encodings_active = True

    # -------------------------------------------------------------- interface
    def action_size(self):
        return self.robot_state.shape[-1]

    def num_labels(self):
        return -1

    def num_vars(self):
        return len(self.keys_causal)

    def target_names(self):
        return self.keys_causal

    def get_img_width(self):
        return self.imgs.shape[-1] if self.encodings_active else self.img_w

    def get_img_height(self):
        return self.imgs.shape[-1] if self.encodings_active else self.img_h

    def get_inp_channels(self):
        if self.encodings_active:
            return self.imgs.shape[-1]
        if self.obs == 'flowpool':
            return getattr(self, 'flow_channels', 2)
        if self.obs == 'gt':
            return self.num_vars()
        return 4 if self.use_diff else 3

    def get_causal_var_info(self):
        return self.var_info

    def get_adj_matrix(self):
        return np.zeros((self.num_vars(), self.num_vars()), dtype=np.float32)

    def get_temporal_adj_matrix(self):
        return np.eye(self.num_vars(), dtype=np.float32)

    def __len__(self):
        return self.indices.shape[0]

    def __getitem__(self, idx):
        if self.pair_step > 1:
            return self._held_item(idx)
        i = int(self.indices[idx])
        if self.single_image:
            img = (self.imgs[i] if self.encodings_active
                   else self._prepare_imgs(self._read_frames(i)))
            rob = self.robot_state[i]
            lat = self.latent_state[i]
            target = self.targets[i]
        else:
            img = (self.imgs[i:i + self.seq_len] if self.encodings_active
                   else self._prepare_imgs(
                       self._read_frames(slice(i, i + self.seq_len))))
            # actions[i] is the control applied at frame i, which drives the
            # transition i -> i+1 shown in this window. Indexing from i (not
            # i+1) is the whole point; see the class docstring. The targets are
            # derived from the same action, so they are sliced identically.
            rob = self.robot_state[i:i + self.seq_len - 1]
            target = self.targets[i:i + self.seq_len - 1]
            # Latents are per-frame state values, not transition properties,
            # so they keep the full window.
            lat = self.latent_state[i:i + self.seq_len]

        returns = [img]
        if self.return_robot_state:
            returns += [rob]
        if self.return_targets:
            returns += [target]
        if self.return_latents:
            returns += [lat]
        return tuple(returns) if len(returns) > 1 else returns[0]


# ---------------------------------------------------------------------- balanced training draws
# Training windows drawn with equal shares per held category (balance='category') or per action-strength
# class (balance='strength', capped at STRENGTH_CAP x the natural share); val and test keep the natural mix.
MIN_BALANCE = 100
STRENGTH_CAP = 5.0
STRENGTH_CLASSES = ['moving brake', 'steer right gentle', 'steer right sharp', 'steer left gentle',
                    'steer left sharp', 'throttle light', 'throttle medium', 'throttle strong',
                    'stopped brake', 'stopped steer', 'stopped throttle']


def strength_classes(ds):
    """Strength class of every held training window (index into STRENGTH_CLASSES, -1 = left out)."""
    cats, c = ds.held_cats, ds.held_category
    rs = ds.robot_state_pair[ds.indices]
    names = ds.action_names
    steer = (rs[:, names.index('steer_right')] - rs[:, names.index('steer_left')]).abs().numpy()
    thr = rs[:, names.index('throttle')].numpy()
    out = np.full(len(c), -1)
    S = STRENGTH_CLASSES.index
    for side in ('right', 'left'):
        m = c == cats.index(f'moving steer {side}')
        out[m & (steer <= 0.2)] = S(f'steer {side} gentle')
        out[m & (steer > 0.2)] = S(f'steer {side} sharp')
    m = (c == cats.index('moving throttle')) | (c == cats.index('moving light throttle'))
    out[m & (thr <= 0.3)] = S('throttle light')
    out[m & (thr > 0.3) & (thr <= 0.6)] = S('throttle medium')
    out[m & (thr > 0.6)] = S('throttle strong')
    for k in ('moving brake', 'stopped brake', 'stopped steer', 'stopped throttle'):
        out[c == cats.index(k)] = S(k)
    return out


def capped_equal_shares(n, cap):
    """Equal shares over the classes with data, no class above cap x its natural share; the mass a capped
    class cannot take is spread equally over the rest (water filling)."""
    natural = n / n.sum()
    target = np.where(n > 0, 1.0, 0.0)
    target /= target.sum()
    fixed = np.zeros(len(n), bool)
    for _ in range(len(n)):
        over = (target > cap * natural) & ~fixed
        if not over.any():
            break
        fixed |= over
        target[fixed] = cap * natural[fixed]
        free = (n > 0) & ~fixed
        target[free] = (1 - target[fixed].sum()) / free.sum()
    return target


def held_class_weights(ds, balance):
    """Per-window sampling weights that give every class its target share."""
    if balance == 'strength':
        lab, names = strength_classes(ds), STRENGTH_CLASSES
        cat = np.where(lab >= 0, lab, len(names))           # left-out windows: an extra, empty-share class
        n = np.bincount(cat, minlength=len(names) + 1)[:len(names)]
        target = np.append(capped_equal_shares(n, STRENGTH_CAP), 0.0)
        n = np.append(n, (lab < 0).sum())
        names = names + ['(left out)']
    else:
        cat, names = ds.held_category, ds.held_cats
        n = np.bincount(cat, minlength=len(names))
        use = n >= MIN_BALANCE
        target = use / use.sum()
    weights = torch.as_tensor(np.where(target > 0, target / np.maximum(n, 1), 0.0)[cat], dtype=torch.double)
    return weights, cat, names, n, target


def balanced_train_loader(loader, ds, balance, seed):
    """The train loader with balanced shares over held categories or strength classes; one epoch still
    draws len(ds) windows, so the schedules are unchanged."""
    assert balance in ('category', 'strength'), balance
    weights, cat, names, n, target = held_class_weights(ds, balance)
    sampler = data.WeightedRandomSampler(weights, num_samples=len(ds), replacement=True,
                                         generator=torch.Generator().manual_seed(seed))
    check = torch.multinomial(weights, len(ds), replacement=True,
                              generator=torch.Generator().manual_seed(seed + 1)).numpy()
    realized = np.bincount(cat[check], minlength=len(n)) / len(check)
    natural = n / n.sum()
    print(f'[balance:{balance}] held windows per class: count | natural share -> target share '
          '(oversampling) | realized in one drawn epoch', flush=True)
    for name, cnt, a, b, r in zip(names, n, natural, target, realized):
        factor = b / a if a > 0 else float('nan')
        print(f'    {name:22s} {cnt:7d} | {100 * a:5.1f}% -> {100 * b:5.1f}% (x{factor:.2f}) | {100 * r:5.1f}%',
              flush=True)
    new = data.DataLoader(ds, batch_size=loader.batch_size, sampler=sampler, pin_memory=loader.pin_memory,
                          drop_last=loader.drop_last, num_workers=loader.num_workers)
    assert len(new) == len(loader), (len(new), len(loader))
    print(f'[balance] train loader: {len(new)} batches per epoch (unchanged); val/test loaders untouched',
          flush=True)
    return new
