#!/usr/bin/env python
"""
rollout_eval.py -- the evaluation experiments of the CWM / NCWM world models, in one script:

    python evaluation/rollout_eval.py rules   <flags>   rule-consistency rollouts: state prediction (speed / yaw-rate
                                                        MAE) and rule violations (M_RV) of logged-action rollouts,
                                                        plus counterfactual policies
    python evaluation/rollout_eval.py horizon <flags>   horizon experiment: rollout vs persistence at every step

    python evaluation/rollout_eval.py rules --help      (the flags and protocol of each experiment)

Shared by both: the start transitions of a route (build_transitions), encoding of the real frames (encode_frames),
the mapper read-outs (Mapper, DenseDecoder, MaskedDecoder) and the prior step. `rules --start_z` rolls out
from given start latents (e.g. of attacked frames) instead of the encoded ones.
"""
import argparse
import itertools
import json
import os
import sys
import time
import warnings
from collections import OrderedDict

import numpy as np
import torch

# Repo root on the path so the existing helpers can be reused rather than
# re-implemented: model loading (which dispatches NF vs VAE), dataset
# construction with the checkpoint's own chan_norm, and the MLP definitions the
# saved mappers were pickled against.
_HERE = os.path.dirname(os.path.abspath(__file__))
_CARLA = os.path.dirname(_HERE)                                   # causality/
for _p in (os.path.join(_CARLA, 'mappers'), os.path.join(_CARLA, 'core'), os.path.join(_CARLA, 'core', 'experiments')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import causal_mappers_all as CMA
from causal_mappers_all import MLP, MultiHeadMLP  # noqa: F401  (unpickling)

# The saved mapper files were pickled from a __main__ that defined MLP, so the
# class has to be reachable under that name to load them back.
sys.modules['__main__'].MLP = MLP
sys.modules['__main__'].MultiHeadMLP = MultiHeadMLP

RULES_DOC = """
Rule consistency and compounding error of open-loop rollouts (CARLA, BISCUIT-NF).

    python evaluation/rollout_eval.py rules --model_ckpt <ckpt>         --mapper_dir <causal_mappers_all.py output for that ckpt> --horizon 20

ROLLOUT  (same convention and helpers as the horizon experiment)
    z^t       = encode(image^t)                                deterministic
    z^{t+h}   = prior_t1.sample(z^{t+h-1}, a^{t+h-1})          mean of --num_samples draws
    actions[f] drives f -> f+1 (meta action_convention t_drives_t_to_t+1).

DECODER
    The DENSE mapper of causal_mappers_all.py (MultiHeadMLP on all latents:
    baseline_model_carla.pt + normalization_stats_subsample_1.0_carla.pt), not
    the masked per-variable mappers. For the current models no latent is
    assigned to yaw, so the masked yaw mapper is a constant and the turn rules
    would be vacuous. Outputs are mapped to m/s and rad/s with the dataset's
    norm_stats. --masked_thr T reads each variable from its assigned latents
    instead (causal_encoders_carla_thr<T>.pt, the CWM read-out by design).

RULES  (controls a at t are raw: steer = steer_right - steer_left, brake in {0,1})
    speed_up    throttle > 0.5 and brake = 0     =>  v[t+1] - v[t] >= -0.25 m/s
    slow_down   brake = 1 and v[t] > 0.5 m/s     =>  v[t+1] - v[t] <= +0.01 m/s
    turn_right  steer > +0.05 and v[t] >= 1 m/s  =>  yaw_rate[t+1] >= 0
    turn_left   steer < -0.05 and v[t] >= 1 m/s  =>  yaw_rate[t+1] <= 0
  yaw_rate[t+1] is the yaw over t -> t+1 (the label is backward-looking), i.e.
  the yaw the action at t produces. The speed conditions use each level's own
  v[t] (a rollout's own predicted speed). slow_down needs a MOVING car
  (--brake_v_min, 0.5 m/s): 93.5% of braking frames are a stopped car whose
  speed sensor jitters at ~1e-4 m/s, so a literal "speed > 0" still keeps 98%
  of them, while any threshold in 0.1-1 m/s keeps the same ~560 real braking-
  while-moving transitions of test_indep. The decoder reads truly stopped cars
  at a median 0.007 m/s and puts 7% of them above 0.5 m/s (moving cars: 97%).
  On real test_indep the rule holds 93.1%; the 0.01 m/s tolerance no longer
  matters there (strict <= 0 also gives 93.1%).
  STRICT SPEED RULES (--thr_min 0.6 --tol_speed_up=-1e-6 --tol_slow_down=-1e-6):
    speed_up  throttle > 0.6 => v[t+1] > v[t];  slow_down  brake => v[t+1] < v[t].
  Throttle <= 0.3 lowers speed on most real steps and 0.3-0.6 holds it, so only
  throttle > 0.6 is a reliable "speed up". With --held_premise --premise_speed real
  the real test_indep data violates them on 2.7% / 0.3% of checks, and a model that
  predicts no change violates both on every check (the default tolerances let it pass).

LEVELS  (every rule is reported at every level)
    data      real labels at t and t+1                      ceiling of the rule
    decoder   decoder(true z^t), decoder(true z^{t+1})      ceiling of representation + decoder
    one_step  decoder(true z^t), decoder(prior(true z^t))   teacher-forced transition
    rollout   step h of the autoregressive rollout          the world model, per h
    frozen    z^{t+h} = z^t                                 a model that predicts no change
  The speed rules are inequalities that "no change" satisfies (dv = 0), so a
  frozen model passes them by construction. Rule rates are therefore read next
  to the frozen row and next to the CONTRAST metrics below, which a model that
  ignores the action cannot pass.

COUNTERFACTUAL POLICIES  (each held for the whole horizon, from the same starts)
    speed_up    throttle = median throttle of real frames with throttle > 0.5, brake 0
    slow_down   brake 1, throttle 0
    turn_right  steer = +median steer of real moving frames with steer > 0.05,
                throttle = median throttle of real moving steering frames
    turn_left   steer = -median |steer| of real moving frames with steer < -0.05, same throttle
  Values come from the evaluated split's own actions and are printed. Turn
  policies start only from states whose real speed is >= 1 m/s. Arms that are
  compared share the start states and the prior's noise draws (seed + h before
  every step), so their difference is the action alone.
  CONTRAST: P(v under speed_up > v under slow_down) and P(yaw under turn_right >
  yaw under turn_left) per start state at each h (ties count 1/2; chance 0.5).

VIOLATIONS PER ROLLOUT  (headline)
  Every step of a rollout is checked against all four rules (premise and
  conclusion as above); the violations are counted per rollout and averaged
  over rollouts. A step can break at most one speed rule and one turn rule.
  Reported with the mean number of checks (premise firings) per rollout, the
  share of rollouts without any violation, the per-rule means, and the
  cumulative mean after h steps. Levels on the same starts and logged actions:
  data (the real trajectory), decoder (decoded real frames: the noise floor),
  one_step (each step restarted from the true frame: no compounding), rollout,
  frozen. Counterfactual policies are counted the same way (a turn policy at
  throttle 1.0 is also checked against speed_up).

WINDOW RULES  (the same four rules over k steps instead of one)
  One 0.25 s step changes speed by a fraction of a m/s while the decoder misreads
  speed by ~1.5 m/s, so per-step checks mostly measure decoder noise. Over a
  window the real effect is far larger (real test_indep, action held 5 steps:
  throttle +6.2 m/s, right steering while moving +53 deg heading). For a window
  [t, t+k] with the action held on all k steps:
    speed_up / slow_down   v[t+k] - v[t] against the same tolerances
    turn_right / turn_left heading change dt * sum_{j=1..k} yaw_rate[t+j] >= 0 / <= 0
  Logged: windows where the REAL logged action was held on all k steps (turns:
  real speed >= 1 m/s throughout; slow_down: real start speed > 0.5 m/s);
  every level is scored on the same windows. Counterfactual: each policy held
  for k steps from its starts (slow_down: starts whose real speed is > 0.5
  m/s). Mean dv / heading are printed per level so the size of
  the model's change can be compared with the real one, not just its sign; the
  frozen model passes both speed rules with dv = 0, which the means expose.

COMPOUNDING ERROR  (logged actions)
    MAE_h per variable against the real label at t+h, in m/s and rad/s, for the
    rollout and, at the same frames, one_step (teacher forced: prior on the TRUE
    z^{t+h-1}), decoder (true z^{t+h}), persistence (label at t) and frozen.
    compounding(h) = MAE_rollout(h) - MAE_one_step(h)  (as results/sep23/compounding.py)
    Latent error: mean over dims of (z_hat - z_true)^2 / var(z_true), rollout vs one_step.

HELD-PAIR MODELS  (core/experiments/train_cwm.py, core/experiments/train_ncwm.py with --held_dir)
    --step_frames 2: one model step covers 2 frames (0.5 s); its action is the mean of their
    actions, as in training, and every rule, window and premise is read on model steps (a step's
    controls are that mean, so a step brakes when either frame brakes). --held_dir swaps in the
    APPLIED brake the held models were trained on. Starts need horizon x step_frames real future
    frames. The rule thresholds are per model step, as written above.
    --held_premise: a rule fires only if its action holds on EVERY frame of the step (brake on
    both, or no brake on both; throttle > thr_min on both; steering beyond steer_eps to the same side
    on both). Steps whose action changes inside the step are not checked: averaged controls let a
    brake-then-throttle step fire slow_down although the car accelerates (real test data: 0.3% of
    held braking steps break slow_down, 31.7% of steps braking only in their second half).
    --premise_speed real: the speed conditions of the premises (moving car) read the REAL logged
    speed at t instead of the model's predicted speed, so every model is checked on the same steps.
"""

HORIZON_DOC = """
Horizon-dependent evaluation: rollout vs persistence at every step k = 1 .. --horizon.

    python evaluation/rollout_eval.py horizon --model_ckpt <ckpt> --mapper_dir <outputs/mappers dir> --output_dir <dir>

    MAE(k) = mean_i | v_hat_{t+k}^(i) - v_{t+k}^(i) |      (also yaw rate, RMSE, R2, bias)

Every start t of test_indep that has --horizon real future frames in its route is
used for every k, so all horizons are scored on the same starts. A rollout is
autoregressive (real frames after t are never encoded again), so step k of one
H-step rollout IS the k-step rollout from t. Every step is scored and written to
the CSV; the console prints the steps in REPORT_KS.

Some sampled trajectories run off to non-finite values. Every step is checked:
the share of non-finite trajectories is reported per k, and the metrics use the
finite predictions only ("avg of trajectories" averages a start's finite
trajectories and drops a start whose trajectories are all non-finite).

Several mappers (--mapper_dir a b ...) decode the SAME sampled latents, so their
results differ only in the read-out. Predictions of v_{t+k} compared
(E = encoder + flow, D = a dense causal mapper,
T = the transition prior, a = the logged actions):
    rollout, sampled      each step draws z_{t+h} ~ T(z_{t+h-1}, a_{t+h-1}) and the
                          state is read as D(z). --n_traj independent trajectories
                          per start: "1 trajectory" = the mean error of a single
                          trajectory, "avg of trajectories" = the error of their
                          mean decoded speed.
    rollout, mean latent  feeds the prior MEAN forward (what averaging samples in
                          latent space converges to; the earlier rollout_eval.py rules
                          numbers). Kept to show the decoding artifact per horizon.
    one step              T(E(x_{t+k-1}), a_{t+k-1}), mean of 8 decoded samples:
                          the same transition restarted from the real previous frame
                          (rollout minus this = compounding).
    persistence (real)    v_t, the true current speed.
    persistence (decoded) D(E(x_t)): the current frame read through the same decoder
                          the model's predictions go through -- the fair baseline.
    decoder ceiling       D(E(x_{t+k})): the real future frame decoded.
Rows: all starts, starts moving (v_t > 0.5 m/s), starts stopped, starts turning (moving and
|yaw_t| > --turn_thr), and two per-target groups taken at the predicted frame t+k: targets turning
(the real car turning at t+k) and targets moving straight.

Held-pair models (core/experiments/train_cwm.py --held_dir): --step_frames 2 makes one model step cover 2 frames
(0.5 s), with the mean of their actions as the step action, as in training; --held_dir swaps in the
APPLIED brake they were trained on. Starts then need horizon x step_frames real future frames, so
--horizon 32 --step_frames 2 scores the same starts as --horizon 64 at one frame per step.
--held_subsets (needs --held_dir) also scores two subsets at every k, from the SAME rollouts:
"held" = the first k steps of the rollout are all held windows (prepare/held_pairs.py: both
0.25 s actions in the same category, no compass glitch), i.e. the transitions the held-pair
models were trained on; "with non-held steps" = the rest. Rows then
carry a `subset` field (all / held / with non-held steps); n gives the starts scored at each k.

Shared observation-space read-out (--obs_mapper_dir, as rollout_eval.py rules): every model's latents are
mapped back to the observation, x = flow^-1(z) / scale_latents, and read by ONE dense mapper fitted on
the observations themselves (the identity NCWM's mapper), so all models share the read-out. It is
added as one more decoder (label --obs_label) next to any --mapper_dir decoders, on the same latents.
--save_per_start writes per_start.npz with every decoder's per-start predictions (mean-latent rollout,
all sampled trajectories, one step, persistence, decoder ceiling), the truth and the route of every
start, for proper scores and route-clustered intervals (evaluation/p4_scores.py, CPU only).

Ground-truth read-out (--gt_readout, P1 oracle models trained with obs='gt'): the observation IS the
normalised [ego_speed, ego_yaw_rate], so no mapper is fitted: x = flow^-1(z) / scale_latents is
de-standardised by the fixed GT "autoencoder" (model.autoencoder.decoder) and de-normalised with the
dataset's norm stats. Added as one more decoder, label --gt_label (default 'gt').
"""


# ==================================================================== shared helpers

def build_transitions(dataset, horizon):
    """Valid (start_frame, route) pairs with `horizon` real future frames.

    A transition is only valid inside one route. CarlaDataset already builds
    self.indices per route boundary and, under use_diff, drops each route's
    first frame (its diff has no predecessor). Those same indices are the only
    frames whose encodings exist, so both the start and every future frame of a
    rollout must be drawn from them.

    Returns (starts, routes, n_candidates, n_dropped).
    """
    idx = np.asarray(dataset.indices).astype(np.int64)
    have = np.zeros(int(idx.max()) + horizon + 2, dtype=bool)
    have[idx] = True

    bounds = dataset.seq_boundaries
    starts_arr = np.array([s for s, _ in bounds], dtype=np.int64)
    lens_arr = np.array([l for _, l in bounds], dtype=np.int64)
    route_of = np.searchsorted(starts_arr, idx, side='right') - 1
    route_end = starts_arr[route_of] + lens_arr[route_of] - 1   # inclusive

    # Every frame f..f+horizon must be in the same route AND encoded.
    within = (idx + horizon) <= route_end
    encoded = np.ones_like(within)
    for h in range(1, horizon + 1):
        encoded &= have[idx + h]

    keep = within & encoded
    return idx[keep], route_of[keep], len(idx), int((~keep).sum())


@torch.no_grad()
def encode_frames(model, dataset, frames, batch_size, device, scale_latents=1.0):
    """z for each requested GLOBAL frame id, in the order given.

    Deterministic on purpose: BISCUITNF.encode(random=True) adds
    N(0, noise_level) to the autoencoder latents, which is a training-time
    regularizer. Leaving it on would make every metric below noisy and
    irreproducible, so random=False throughout.
    """
    idx = np.asarray(dataset.indices).astype(np.int64)
    pos = {int(f): i for i, f in enumerate(idx)}
    rows = [pos[int(f)] for f in frames]

    out = []
    for b in range(0, len(rows), batch_size):
        chunk = rows[b:b + batch_size]
        imgs = torch.stack([dataset[r][0] for r in chunk]).float().to(device)
        z_ae = model.autoencoder.encoder(imgs)
        if scale_latents != 1.0:
            z_ae = z_ae * scale_latents
        out.append(model.encode(z_ae, random=False).cpu())
    return torch.cat(out, dim=0)


class Mapper:
    """The trained causal mapper, applied exactly as it was during fitting.

    Standardizes with the SAME mean/std that causal_mappers_all.py computed on
    the fit split and saved alongside the encoders, then feeds each variable's
    masked MLP the latents its target assignment selected. Used for the true
    z^{t+1} and the predicted z_hat^{t+1} alike -- if the two went through
    different preprocessing the comparison would be meaningless.
    """

    def __init__(self, mapper_dir, threshold, device):
        f = os.path.join(mapper_dir, f'causal_encoders_carla_thr{threshold}.pt')
        if not os.path.isfile(f):
            avail = sorted(x for x in os.listdir(mapper_dir)
                           if x.startswith('causal_encoders_carla_thr'))
            raise SystemExit(f'no mapper at {f}\n  available: {avail}')
        d = torch.load(f, map_location='cpu', weights_only=False)
        self.ta = d['target_assignment'].bool()
        self.encoders = [e.to(device).eval() for e in d['causal_encoders']]
        self.mean = d['all_encs_mean'].to(device)
        self.std = d['all_encs_std'].to(device)
        self.var_info = OrderedDict(d['causal_var_info'])
        self.keys = list(self.var_info.keys())
        self.threshold = threshold
        self.n_lat = {k: int(self.ta[:, j].sum()) for j, k in enumerate(self.keys)}
        self.device = device

    @torch.no_grad()
    def __call__(self, z):
        """z [N, L] (unstandardized) -> dict var -> [N] prediction.

        Continuous predictions stay in the mapper's own [0,1] space here; the
        caller de-normalizes with the dataset's norm_stats so that prediction
        and target are always compared in the same space.
        """
        z = z.to(self.device)
        zn = ((z - self.mean) / self.std).float()
        out = {}
        for j, k in enumerate(self.keys):
            o = self.encoders[j](zn[:, self.ta[:, j]])
            if self.var_info[k].startswith('continuous'):
                out[k] = o.squeeze(-1).cpu()
            else:
                out[k] = o.argmax(dim=-1).cpu()
        return out


@torch.no_grad()
def step_prior(model, z, action, num_samples, generator=None, chunk=256):
    """One transition. Returns z_hat [N, L], the mean over prior samples.

    prior_t1.sample is STOCHASTIC -- it returns
    randn * exp(logstd) + mean, shaped [batch, num_samples, num_latents].
    With --num_samples 1 that is a single draw, not the mean; averaging several
    draws approaches the prior mean without substituting it, which the API does
    not offer directly.

    CHUNKED over the batch. The prior expands to [N * num_latents, num_samples,
    ...] inside action_preprocess, so peak memory is quadratic in the things
    that look innocuous at the call site: 1500 transitions x 128 latents x 8
    samples asked for a 26.37 GiB allocation on a 24 GiB card and killed job
    51325. --batch_size bounded the ENCODING pass only; the prior steps ran the
    whole split in one call. Chunking here fixes every call site at once --
    the one-step row, both action ablations, and each step of the horizon
    rollout -- rather than at four separate places.
    """
    outs = []
    for i in range(0, z.shape[0], chunk):
        z_t1, _ = model.prior_t1.sample(z[i:i + chunk],
                                        action=action[i:i + chunk],
                                        num_samples=num_samples)
        outs.append(z_t1.mean(dim=1))
    return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]


# ==================================================================== rules: rule-consistency rollouts

RULES = ('speed_up', 'slow_down', 'turn_right', 'turn_left')
POLICIES = ('speed_up', 'slow_down', 'turn_right', 'turn_left')
SPEED, YAW = 'ego_speed', 'ego_yaw_rate'
REPORT_H = (1, 2, 4, 5, 8, 10, 15, 20)
WINDOWS = (5, 10, 20)                 # logged windows (action held on all k real steps)
CF_WINDOWS = (1, 5, 10, 20)           # counterfactual windows (policy held by construction)
WINDOW_RULES = RULES


# -------------------------------------------------------------------- decoder

class DenseDecoder:
    """causal_mappers_all.py's dense MultiHeadMLP, applied as during fitting."""

    def __init__(self, mapper_dir, n_latents, norm_stats, device):
        with open(os.path.join(mapper_dir, 'causal_var_info_carla.json')) as f:
            info = json.load(f)
        self.keys = list(info)
        assert all(v.startswith('continuous') for v in info.values()), info
        assert SPEED in self.keys and YAW in self.keys, self.keys
        sizes = [int(v.split('_')[1]) for v in info.values()]
        self.net = MultiHeadMLP(n_latents, sizes, ['continuous'] * len(sizes))
        self.net.load_state_dict(torch.load(os.path.join(mapper_dir, 'baseline_model_carla.pt'),
                                            map_location='cpu'))
        self.net.to(device).eval()
        st = torch.load(os.path.join(mapper_dir, 'normalization_stats_subsample_1.0_carla.pt'),
                        map_location='cpu')
        self.mean, self.std = st['mean'].to(device), st['std'].to(device)
        assert self.mean.shape[-1] == n_latents, (self.mean.shape, n_latents)
        self.lohi = {k: [float(x) for x in norm_stats[k]] for k in self.keys}
        self.device = device

    @torch.no_grad()
    def __call__(self, z, chunk=8192):
        """z [N, L] -> {var: float64 [N]} in original units."""
        out = {k: [] for k in self.keys}
        for i in range(0, len(z), chunk):
            zn = ((z[i:i + chunk].to(self.device) - self.mean) / self.std).float()
            for k, o in zip(self.keys, self.net(zn)):
                lo, hi = self.lohi[k]
                out[k].append((lo + o.reshape(-1) * (hi - lo)).cpu())
        return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


class MaskedDecoder:
    """causal_mappers_all.py's masked per-variable mappers (rollout.Mapper): each variable is read from
    the latents its target assignment selected, mapped to original units as in DenseDecoder."""

    def __init__(self, mapper_dir, threshold, norm_stats, device):
        self.mapper = Mapper(mapper_dir, threshold, device)
        self.keys = self.mapper.keys
        assert SPEED in self.keys and YAW in self.keys, self.keys
        self.lohi = {k: [float(x) for x in norm_stats[k]] for k in self.keys}

    @torch.no_grad()
    def __call__(self, z, chunk=8192):
        """z [N, L] -> {var: float64 [N]} in original units."""
        out = {k: [] for k in self.keys}
        for i in range(0, len(z), chunk):
            d = self.mapper(z[i:i + chunk])
            for k in self.keys:
                lo, hi = self.lohi[k]
                out[k].append(lo + d[k].reshape(-1) * (hi - lo))
        return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


# ---------------------------------------------------------------------- rules

def check_rules(v0, v1, y1, steer, thr, brk, cfg, vp=None):
    """{rule: (n_premise, fraction holding)} for transitions with state v0 -> (v1, y1)
    under controls (steer, thr, brk) at t. vp: speed for the premises (default v0)."""
    dv = v1 - v0
    vp = v0 if vp is None else vp
    prem = {'speed_up': (thr > cfg.thr_min) & (brk <= 0),
            'slow_down': (brk > 0) & (vp > cfg.brake_v_min),
            'turn_right': (steer > cfg.steer_eps) & (vp >= cfg.v_min),
            'turn_left': (steer < -cfg.steer_eps) & (vp >= cfg.v_min)}
    concl = {'speed_up': dv >= -cfg.tol_speed_up,
             'slow_down': dv <= cfg.tol_slow_down,
             'turn_right': y1 >= 0,
             'turn_left': y1 <= 0}
    out = OrderedDict()
    for r in RULES:
        n = int(prem[r].sum())
        out[r] = (n, float(concl[r][prem[r]].mean()) if n else float('nan'))
    return out


def step_violations(v0, v1, y1, steer, thr, brk, cfg, vp=None):
    """Per-step rule checks on arrays of any shape: state v0 at t, (v1, y1) at t+1,
    controls at t. Returns ({rule: bool violated}, {rule: bool premise fired}).
    Same rules as check_rules; a step can violate at most one speed rule and one turn rule.
    vp: speed for the premises (default v0)."""
    dv = v1 - v0
    vp = v0 if vp is None else vp
    prem = {'speed_up': (thr > cfg.thr_min) & (brk <= 0),
            'slow_down': (brk > 0) & (vp > cfg.brake_v_min),
            'turn_right': (steer > cfg.steer_eps) & (vp >= cfg.v_min),
            'turn_left': (steer < -cfg.steer_eps) & (vp >= cfg.v_min)}
    viol = {'speed_up': prem['speed_up'] & (dv < -cfg.tol_speed_up),
            'slow_down': prem['slow_down'] & (dv > cfg.tol_slow_down),
            'turn_right': prem['turn_right'] & (y1 < 0),
            'turn_left': prem['turn_left'] & (y1 > 0)}
    return viol, prem


def violations_per_rollout(v, y, steer, thr, brk, cfg, vp=None):
    """step_violations along whole trajectories: v, y [H+1, n] (row 0 = start),
    controls [H, n] (the control at step h drives h -> h+1), vp [H, n] premise speeds
    (default: the trajectory's own). Returns [H, n] masks."""
    return step_violations(v[:-1], v[1:], y[1:], steer, thr, brk, cfg, vp=vp)


def violation_summary(viol, prem, mask=None):
    """Mean violations per rollout (total, per rule, cumulative at REPORT_H), mean checks per
    rollout and the share of rollouts with no violation, over rollouts in `mask`."""
    H, n = next(iter(viol.values())).shape
    m = np.ones(n, bool) if mask is None else mask
    tot = sum(viol[r][:, m].astype(int) for r in RULES)            # [H, n_m]
    out = OrderedDict(n_rollouts=int(m.sum()),
                      mean_violations=float(tot.sum(0).mean()),
                      std_violations=float(tot.sum(0).std()),
                      mean_checks=float(sum(prem[r][:, m].sum(0) for r in RULES).mean()),
                      share_zero=float((tot.sum(0) == 0).mean()))
    for r in RULES:
        out[f'mean_{r}'] = float(viol[r][:, m].sum(0).mean())
    for h in (h for h in REPORT_H if h <= H):
        out[f'mean_by_h{h}'] = float(tot[:h].sum(0).mean())
    return out


def pool(results):
    """Combine several check_rules outputs (e.g. over h) into one, weighted by n."""
    out = OrderedDict()
    for r in RULES:
        n = sum(x[r][0] for x in results)
        hold = sum(x[r][0] * x[r][1] for x in results if x[r][0])
        out[r] = (n, hold / n if n else float('nan'))
    return out


def window_check(v, y, k, dt, cfg):
    """v, y [>= k+1, n] trajectories (row 0 = window start). Returns
    ({rule: holds [n]}, dv [n] in m/s, heading change [n] in rad)."""
    dv = v[k] - v[0]
    head = y[1:k + 1].sum(0) * dt
    holds = {'speed_up': dv >= -cfg.tol_speed_up, 'slow_down': dv <= cfg.tol_slow_down,
             'turn_right': head >= 0, 'turn_left': head <= 0}
    return holds, dv, head


def window_premises(starts, k, steer, thr, brk, spd, cfg, step=1):
    """{rule: [n] bool}: the REAL logged action was held on all k steps of [s, s+k*step]."""
    a = starts[:, None] + step * np.arange(k)[None]
    full = starts[:, None] + step * np.arange(k + 1)[None]
    mov = (spd[full] >= cfg.v_min).all(1)
    return {'speed_up': ((thr[a] > cfg.thr_min) & (brk[a] <= 0)).all(1),
            'slow_down': (brk[a] > 0).all(1) & (spd[starts] > cfg.brake_v_min),
            'turn_right': (steer[a] > cfg.steer_eps).all(1) & mov,
            'turn_left': (steer[a] < -cfg.steer_eps).all(1) & mov}


def window_stats(holds, dv, head, rule, mask):
    """(n, fraction holding, mean dv m/s or mean heading deg) for `rule` over `mask`."""
    n = int(mask.sum())
    if not n:
        return n, float('nan'), float('nan')
    mean = float(np.degrees(head[mask].mean())) if rule.startswith('turn') else float(dv[mask].mean())
    return n, float(holds[rule][mask].mean()), mean


def mae_r2(pred, true):
    err = pred - true
    sst = ((true - true.mean()) ** 2).sum()
    return float(np.abs(err).mean()), float(1 - (err ** 2).sum() / sst) if sst > 0 else float('nan')


# -------------------------------------------------------------------- actions

def control_index(names):
    split = ('steer_left', 'steer_right', 'throttle', 'brake')
    signed = ('steer', 'throttle', 'brake')
    for ctrls in (split, signed):
        if all(c in names for c in ctrls):
            return {c: names.index(c) for c in ctrls}
    raise SystemExit(f'expected {split} or {signed} in action_names, got {names}')


def raw_controls(rob, ci):
    """robot_state [N, A] -> (steer signed, throttle, brake) numpy."""
    r = rob.numpy().astype(np.float64)
    steer = r[:, ci['steer_right']] - r[:, ci['steer_left']] if 'steer_left' in ci else r[:, ci['steer']]
    return steer, r[:, ci['throttle']], r[:, ci['brake']]


def policy_action(real, steer, thr, brk, ci):
    """Overwrite the control channels of `real` [N, A]; context channels are kept."""
    a = real.clone()
    if 'steer_left' in ci:
        a[:, ci['steer_left']] = max(-steer, 0.0)
        a[:, ci['steer_right']] = max(steer, 0.0)
    else:
        a[:, ci['steer']] = steer
    a[:, ci['throttle']] = thr
    a[:, ci['brake']] = brk
    return a


def policy_values(steer, thr, brk, speed, cfg):
    """Held controls per policy, from the split's own real actions."""
    mov = speed >= cfg.v_min
    up = (thr > cfg.thr_min) & (brk <= 0)
    right = (steer > cfg.steer_eps) & mov
    left = (steer < -cfg.steer_eps) & mov
    turn_thr = float(np.median(thr[(right | left) & (brk <= 0)]))
    return OrderedDict([
        ('speed_up', (0.0, float(np.median(thr[up])), 0.0)),
        ('slow_down', (0.0, 0.0, 1.0)),
        ('turn_right', (float(np.median(steer[right])), turn_thr, 0.0)),
        ('turn_left', (-float(np.median(-steer[left])), turn_thr, 0.0)),
    ])


@torch.no_grad()
def step(model, z, a, num_samples, chunk, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return step_prior(model, z, a, num_samples, chunk=chunk)


# ----------------------------------------------------------------------- main

def main_rules(argv=None):
    ap = argparse.ArgumentParser(prog='rollout_eval.py rules', description=RULES_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model_ckpt', required=True)
    ap.add_argument('--mapper_dir', required=True)
    ap.add_argument('--obs_mapper_dir', default=None,
                    help='read every latent out in OBSERVATION space instead: x = flow^-1(z) / scale_latents, '
                         'decoded with this dense mapper fitted on the observations themselves (the identity '
                         "NCWM's mapper), so all models share one read-out; --mapper_dir is then unused")
    ap.add_argument('--masked_thr', default=None,
                    help='read each variable from its assigned latents: the masked mappers of --mapper_dir at this '
                         'target-assignment threshold (e.g. 0.1), instead of the dense mapper')
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--split', default='test', help='test -> test_indep in CarlaDataset')
    ap.add_argument('--horizon', type=int, default=20, help='model steps')
    ap.add_argument('--step_frames', type=int, default=1,
                    help='frames per model step (2 for the 0.5 s held-pair models)')
    ap.add_argument('--held_dir', default=None,
                    help='data/carla_v3_held05: use the applied brake, as the held-pair models were trained')
    ap.add_argument('--held_premise', action='store_true',
                    help='rules fire only on steps whose action holds on every frame of the step')
    ap.add_argument('--premise_speed', choices=['pred', 'real'], default='pred',
                    help="speed for the premises' moving-car conditions: the model's own (pred) or the "
                         'real logged speed (real: every model is checked on the same steps)')
    ap.add_argument('--num_samples', type=int, default=8)
    ap.add_argument('--sample_scale', type=float, default=1.0,
                    help='scale of the transition noise when sampling: z = mean + s * (draw - mean); '
                         '1 = the model as trained, 0 = its mean (deterministic)')
    ap.add_argument('--batch_size', type=int, default=128, help='encoding batch and prior chunk')
    ap.add_argument('--max_starts', type=int, default=-1, help='logged rollouts; -1 = every valid start')
    ap.add_argument('--cf_max_starts', type=int, default=4000, help='counterfactual start states per arm')
    ap.add_argument('--thr_min', type=float, default=0.5)
    ap.add_argument('--steer_eps', type=float, default=0.05)
    ap.add_argument('--v_min', type=float, default=1.0, help='turn rules: speed[t] >= v_min')
    ap.add_argument('--brake_v_min', type=float, default=0.5, help='slow_down: speed[t] > brake_v_min')
    ap.add_argument('--tol_speed_up', type=float, default=0.25)
    ap.add_argument('--tol_slow_down', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--start_z', default=None,
                    help='npz (starts, z), e.g. attacked start states: the logged-action rollouts start from these latents '
                         'instead of the encoded start frames; everything else (one-step, decoder rows, labels, noise '
                         'draws, counterfactual arms) is unchanged')
    ap.add_argument('--output_dir', required=True)
    cfg = ap.parse_args(argv)
    t_start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(cfg.output_dir, exist_ok=True)
    H, S, B = cfg.horizon, cfg.num_samples, cfg.batch_size
    F = cfg.step_frames

    # ---------------------------------------------------------------- setup
    model = CMA.load_model(cfg.model_ckpt, None, device=device)
    if cfg.sample_scale != 1.0:
        # Same draws, deviation from the transition mean scaled: sigma times sample_scale.
        _sample = model.prior_t1.sample

        def scaled_sample(*args, **kwargs):
            z, (mean, logstd) = _sample(*args, **kwargs)
            m = mean if mean.dim() == z.dim() else mean.unsqueeze(1)
            return m + cfg.sample_scale * (z - m), (mean, logstd)
        model.prior_t1.sample = scaled_sample
        print(f'[sample] transition noise scaled by {cfg.sample_scale}')
    scale = float(getattr(model.hparams, 'scale_latents', 1.0))
    data_dir = cfg.data_dir or os.path.join(_CARLA, 'data', 'carla_v3')
    kw = CMA.carla_kwargs_from_model(model)
    kw['causal_subset'] = [SPEED, YAW]
    ds = CMA.load_dataset('carla', data_dir, split=cfg.split, subsample_percentage=1.0, carla_kwargs=kw)
    norm_stats = ds.norm_stats
    keys = ds.target_names()
    lat = ds.latent_state.numpy().astype(np.float64)
    gt = {k: norm_stats[k][0] + lat[:, j] * (norm_stats[k][1] - norm_stats[k][0]) for j, k in enumerate(keys)}
    rob = ds.robot_state
    ci = control_index(list(ds.action_names))
    if cfg.held_dir:
        hz = np.load(os.path.join(cfg.held_dir, f'{ds.resolved_split}_held.npz'))
        assert len(hz['applied_brake']) == len(rob), 'held file is not row-aligned with this split'
        rob = rob.clone()
        rob[:, ci['brake']] = torch.as_tensor(hz['applied_brake'])
    if F > 1:                                          # action of the model step starting at each frame
        per_frame = rob.clone()
        rob = per_frame.clone()
        n_ok = len(rob) - F + 1
        rob[:n_ok] = sum(per_frame[i:n_ok + i] for i in range(F)) / F
    steer, thr, brk = raw_controls(rob, ci)
    steer_a, thr_a, brk_a = steer, thr, brk            # step actions (counterfactual policy values)
    if cfg.held_premise and F > 1:
        # Premise controls: held over every frame of the step, otherwise neutral, so a step
        # whose action changes inside it fires no rule (brake NaN: neither brake > 0 nor <= 0).
        fs, ft, fb = raw_controls(per_frame, ci)
        n_ok = len(fs) - F + 1
        stack = lambda x: np.stack([x[i:n_ok + i] for i in range(F)])          # [F, n_ok]
        S_, T_, B_ = stack(fs), stack(ft), stack(fb)
        right, left = (S_ > cfg.steer_eps).all(0), (S_ < -cfg.steer_eps).all(0)
        steer, thr, brk = np.zeros(len(fs)), np.zeros(len(fs)), np.full(len(fs), np.nan)
        steer[:n_ok] = np.where(right, S_.min(0), np.where(left, S_.max(0), 0.0))
        thr[:n_ok] = T_.min(0)
        brk[:n_ok] = np.where((B_ > 0).all(0), 1.0, np.where((B_ <= 0).all(0), 0.0, np.nan))
        print(f'[held_premise] steps with a held action: brake {(brk == 1).sum()}, no brake {(brk == 0).sum()}, '
              f'mixed {np.isnan(brk[:n_ok]).sum()}; steering held right {right.sum()}, left {left.sum()}')
    print(f'[setup] premise speed: {cfg.premise_speed}')
    print(f'[setup] split={cfg.split} actions={ds.action_names} horizon={H} steps of {F} frame(s) '
          f'= {F * float(ds.dt):g} s, brake={"applied" if cfg.held_dir else "recorded"}, '
          f'num_samples={S} device={device}')

    starts, routes, n_cand, n_drop = build_transitions(ds, H * F)
    if 0 < cfg.max_starts < len(starts):
        sel = np.linspace(0, len(starts) - 1, cfg.max_starts).astype(int)
        starts, routes = starts[sel], routes[sel]
    N = len(starts)
    print(f'[starts] {N} logged-action start states (candidates {n_cand}, dropped at route end {n_drop})')

    need = np.unique((starts[:, None] + F * np.arange(H + 1)[None]).ravel())
    t0 = time.time()
    Z = encode_frames(model, ds, need.tolist(), B, device, scale)
    assert torch.isfinite(Z).all()
    zpos = np.full(int(need.max()) + 1, -1, np.int64)
    zpos[need] = np.arange(len(need))

    def zrow(fr):
        return Z[torch.as_tensor(zpos[np.asarray(fr)])]

    if cfg.obs_mapper_dir:
        obs_decoder = DenseDecoder(cfg.obs_mapper_dir, Z.shape[1], norm_stats, device)

        @torch.no_grad()
        def decoder(z, chunk=32768):
            x = torch.cat([model.flow.reverse(z[i:i + chunk].to(device)).cpu() / scale
                           for i in range(0, len(z), chunk)])
            return obs_decoder(x)
        print(f'[decoder] observation space: flow^-1 of {type(model.flow).__name__}, mapper {cfg.obs_mapper_dir}')
    elif cfg.masked_thr:
        decoder = MaskedDecoder(cfg.mapper_dir, cfg.masked_thr, norm_stats, device)
        print(f'[decoder] masked mappers, threshold {cfg.masked_thr}, latents per variable {decoder.mapper.n_lat}')
    else:
        decoder = DenseDecoder(cfg.mapper_dir, Z.shape[1], norm_stats, device)
    dec_need = decoder(Z)
    dec = {k: np.full(len(zpos), np.nan) for k in keys}
    for k in keys:
        dec[k][need] = dec_need[k]
    zvar = Z.var(dim=0).clamp(min=1e-8)
    print(f'[encode] {len(need)} frames in {time.time() - t0:.0f}s; '
          f'decoder on true z: speed MAE {mae_r2(dec_need[SPEED], gt[SPEED][need])[0]:.3f} m/s, '
          f'yaw MAE {mae_r2(dec_need[YAW], gt[YAW][need])[0]:.4f} rad/s')

    # ------------------------------------------------- one-step (teacher forced)
    T1 = np.unique((starts[:, None] + F * np.arange(H)[None]).ravel())  # every transition t -> t+F used
    t0 = time.time()
    z1 = torch.cat([step(model, zrow(T1[i:i + 4096]).to(device), rob[torch.as_tensor(T1[i:i + 4096])].to(device), S, B).cpu()
                    for i in range(0, len(T1), 4096)])
    d1 = decoder(z1)
    os_v = np.full(len(zpos), np.nan); os_y = np.full(len(zpos), np.nan); os_lat = np.full(len(zpos), np.nan)
    os_v[T1], os_y[T1] = d1[SPEED], d1[YAW]                             # indexed by t, predicts t+F
    os_lat[T1] = (((z1 - zrow(T1 + F)) ** 2) / zvar).mean(dim=1).numpy()
    print(f'[one_step] {len(T1)} transitions in {time.time() - t0:.0f}s')

    # -------------------------------------------- autoregressive, logged actions
    t0 = time.time()
    V = np.zeros((H + 1, N)); Y = np.zeros((H + 1, N)); LAT = np.zeros((H + 1, N))
    V[0], Y[0] = dec[SPEED][starts], dec[YAW][starts]
    z = zrow(starts).to(device)
    if cfg.start_z:
        sz = np.load(cfg.start_z)
        assert np.array_equal(sz['starts'], starts), f'{cfg.start_z} covers different starts'
        z = torch.as_tensor(sz['z']).float().to(device)
        assert z.shape == (N, Z.shape[1]) and torch.isfinite(z).all(), z.shape
        d0 = decoder(z)
        V[0], Y[0] = d0[SPEED], d0[YAW]
        print(f'[start_z] {N} start latents from {cfg.start_z}; read-out of the start moves '
              f'{np.abs(V[0] - dec[SPEED][starts]).mean():.3f} m/s, {np.abs(Y[0] - dec[YAW][starts]).mean():.4f} rad/s')
    for h in range(1, H + 1):
        z = step(model, z, rob[torch.as_tensor(starts + F * (h - 1))].to(device), S, B)
        d = decoder(z)
        V[h], Y[h] = d[SPEED], d[YAW]
        LAT[h] = (((z.cpu() - zrow(starts + F * h)) ** 2) / zvar).mean(dim=1).numpy()
    # Sampled trajectories (--num_samples 1) can run off to non-finite values. Such rollouts are
    # dropped and counted, and every level below is scored on the same remaining starts.
    fin = np.isfinite(V).all(0) & np.isfinite(Y).all(0)
    n_nonfinite = int((~fin).sum())
    if n_nonfinite:
        starts, routes, V, Y, LAT = starts[fin], routes[fin], V[:, fin], Y[:, fin], LAT[:, fin]
        N = len(starts)
    print(f'[rollout] {N} x {H} steps in {time.time() - t0:.0f}s; '
          f'{n_nonfinite} non-finite rollouts dropped ({100 * n_nonfinite / (N + n_nonfinite):.2f}%)')

    # ---------------------------------------------------------- compounding
    comp = []
    for h in range(1, H + 1):
        f, t = starts + F * h, starts + F * (h - 1)
        for k, P in ((SPEED, V), (YAW, Y)):
            ar, os_ = P[h], (os_v if k == SPEED else os_y)[t]
            row = OrderedDict(h=h, variable=k, n=N)
            row['mae_rollout'], row['r2_rollout'] = mae_r2(ar, gt[k][f])
            row['mae_one_step'], row['r2_one_step'] = mae_r2(os_, gt[k][f])
            row['mae_decoder'], _ = mae_r2(dec[k][f], gt[k][f])
            row['mae_persistence'], _ = mae_r2(gt[k][starts], gt[k][f])
            row['mae_frozen'], _ = mae_r2(dec[k][starts], gt[k][f])
            row['compounding'] = row['mae_rollout'] - row['mae_one_step']
            row['latent_err_rollout'] = float(LAT[h].mean())
            row['latent_err_one_step'] = float(os_lat[t].mean())
            comp.append(row)

    # Per-rollout trajectories, so errors can later be conditioned on what the real car does
    # at each step (turning, accelerating, ...) without rerunning the rollouts. Row h = state
    # after h model steps (row 0 = start); controls row h drives h -> h+1.
    fr_all = starts[None] + F * np.arange(H + 1)[:, None]
    np.savez_compressed(os.path.join(cfg.output_dir, 'trajectories.npz'),
                        starts=starts, routes=routes, step_frames=F,
                        pred_speed=V, pred_yaw=Y, gt_speed=gt[SPEED][fr_all], gt_yaw=gt[YAW][fr_all],
                        dec_speed=dec[SPEED][fr_all], dec_yaw=dec[YAW][fr_all],
                        steer=steer[fr_all[:-1]], throttle=thr[fr_all[:-1]], brake=brk[fr_all[:-1]])

    # -------------------------------------------------- rules, logged actions
    def at(x, idx):
        return x[idx]

    T = T1
    real_p = cfg.premise_speed == 'real'
    pv_at = lambda idx: gt[SPEED][idx] if real_p else None          # premise speed for frames idx
    rules_logged = OrderedDict()
    rules_logged[('data', 'all')] = check_rules(gt[SPEED][T], gt[SPEED][T + F], gt[YAW][T + F],
                                                steer[T], thr[T], brk[T], cfg)
    rules_logged[('decoder', 'all')] = check_rules(dec[SPEED][T], dec[SPEED][T + F], dec[YAW][T + F],
                                                   steer[T], thr[T], brk[T], cfg, vp=pv_at(T))
    rules_logged[('one_step', 'all')] = check_rules(dec[SPEED][T], os_v[T], os_y[T],
                                                    steer[T], thr[T], brk[T], cfg, vp=pv_at(T))
    per_h_roll, per_h_frozen = [], []
    for h in range(1, H + 1):
        t = starts + F * (h - 1)
        r = check_rules(V[h - 1], V[h], Y[h], at(steer, t), at(thr, t), at(brk, t), cfg, vp=pv_at(t))
        fz = check_rules(V[0], V[0], Y[0], at(steer, t), at(thr, t), at(brk, t), cfg, vp=pv_at(t))
        rules_logged[('rollout', h)] = r
        rules_logged[('frozen', h)] = fz
        per_h_roll.append(r); per_h_frozen.append(fz)
    rules_logged[('rollout', 'all')] = pool(per_h_roll)
    rules_logged[('frozen', 'all')] = pool(per_h_frozen)

    # ------------------------------------- violations per rollout, logged actions
    tr = starts[None] + F * np.arange(H)[:, None]                      # [H, N] control frames
    fr = starts[None] + F * np.arange(H + 1)[:, None]                  # [H+1, N] state frames
    ctl = (steer[tr], thr[tr], brk[tr])
    vp_tr = pv_at(tr)
    viol_logged = OrderedDict()
    viol_logged['data'] = violation_summary(*violations_per_rollout(gt[SPEED][fr], gt[YAW][fr], *ctl, cfg))
    viol_logged['decoder'] = violation_summary(*violations_per_rollout(dec[SPEED][fr], dec[YAW][fr], *ctl, cfg,
                                                                       vp=vp_tr))
    # one_step: every step starts again from the TRUE frame t (decoded), so nothing compounds
    viol_logged['one_step'] = violation_summary(*step_violations(dec[SPEED][tr], os_v[tr], os_y[tr], *ctl, cfg,
                                                                 vp=vp_tr))
    viol_logged['rollout'] = violation_summary(*violations_per_rollout(V, Y, *ctl, cfg, vp=vp_tr))
    viol_logged['frozen'] = violation_summary(*violations_per_rollout(
        np.repeat(V[:1], H + 1, 0), np.repeat(Y[:1], H + 1, 0), *ctl, cfg, vp=vp_tr))

    # ------------------------------------------------- counterfactual policies
    pv = policy_values(steer_a, thr_a, brk_a, gt[SPEED], cfg)
    print('[policies] held (steer, throttle, brake): '
          + ', '.join(f'{p} {tuple(round(x, 3) for x in v)}' for p, v in pv.items()))

    def cf_starts(mask):
        s = starts[mask]
        if 0 < cfg.cf_max_starts < len(s):
            s = s[np.linspace(0, len(s) - 1, cfg.cf_max_starts).astype(int)]
        return s

    arms = {'speed': cf_starts(np.ones(N, bool)), 'turn': cf_starts(gt[SPEED][starts] >= cfg.v_min)}
    arm_of = {'speed_up': 'speed', 'slow_down': 'speed', 'turn_right': 'turn', 'turn_left': 'turn'}
    t0 = time.time()
    CF = {}
    for p in POLICIES:
        s = arms[arm_of[p]]
        st, th, br = pv[p]
        Vp = np.zeros((H + 1, len(s))); Yp = np.zeros((H + 1, len(s)))
        Vp[0], Yp[0] = dec[SPEED][s], dec[YAW][s]
        z = zrow(s).to(device)
        for h in range(1, H + 1):
            a = policy_action(rob[torch.as_tensor(s + F * (h - 1))], st, th, br, ci).to(device)
            z = step(model, z, a, S, B, seed=cfg.seed + h)
            d = decoder(z)
            Vp[h], Yp[h] = d[SPEED], d[YAW]
        CF[p] = (Vp, Yp)
    # Non-finite counterfactual rollouts: drop a start from BOTH policies of its pair, so the
    # contrast still compares the same start states under the same noise.
    cf_nonfinite = {}
    for arm, pair in (('speed', ('speed_up', 'slow_down')), ('turn', ('turn_right', 'turn_left'))):
        ok = np.ones(len(arms[arm]), bool)
        for p in pair:
            ok &= np.isfinite(CF[p][0]).all(0) & np.isfinite(CF[p][1]).all(0)
        cf_nonfinite[arm] = int((~ok).sum())
        if not ok.all():
            arms[arm] = arms[arm][ok]
            for p in pair:
                CF[p] = (CF[p][0][:, ok], CF[p][1][:, ok])
    print(f'[counterfactual] {len(arms["speed"])} speed starts, {len(arms["turn"])} moving turn starts, '
          f'4 policies x {H} steps in {time.time() - t0:.0f}s; non-finite starts dropped {cf_nonfinite}')

    rules_cf = OrderedDict()
    for p in POLICIES:
        Vp, Yp = CF[p]
        n = Vp.shape[1]
        st, th, br = pv[p]
        per_h = []
        for h in range(1, H + 1):
            r = check_rules(Vp[h - 1], Vp[h], Yp[h], np.full(n, st), np.full(n, th), np.full(n, br), cfg)
            rules_cf[(p, h)] = r[p]
            per_h.append(r)
        rules_cf[(p, 'all')] = pool(per_h)[p]
        fz = check_rules(Vp[0], Vp[0], Yp[0], np.full(n, st), np.full(n, th), np.full(n, br), cfg)[p]
        rules_cf[(p, 'frozen')] = fz

    viol_cf = OrderedDict()
    for p in POLICIES:
        Vp, Yp = CF[p]
        n = Vp.shape[1]
        ctl_p = tuple(np.full((H, n), x) for x in pv[p])
        moving = gt[SPEED][arms[arm_of[p]]] > cfg.brake_v_min
        for lv, (vv, yy) in (('rollout', (Vp, Yp)),
                             ('frozen', (np.repeat(Vp[:1], H + 1, 0), np.repeat(Yp[:1], H + 1, 0)))):
            masks = violations_per_rollout(vv, yy, *ctl_p, cfg)
            viol_cf[(p, 'all starts', lv)] = violation_summary(*masks)
            if p == 'slow_down':
                viol_cf[(p, 'moving starts', lv)] = violation_summary(*masks, mask=moving)

    def order(a, b):
        return float((a > b).mean() + 0.5 * (a == b).mean())

    contrast = []
    for h in range(1, H + 1):
        vu, vd = CF['speed_up'][0][h], CF['slow_down'][0][h]
        yr, yl = CF['turn_right'][1][h], CF['turn_left'][1][h]
        contrast.append(OrderedDict(
            h=h, p_speed_up_gt_slow_down=order(vu, vd), mean_speed_diff=float((vu - vd).mean()),
            p_yaw_right_gt_left=order(yr, yl), mean_yaw_diff=float((yr - yl).mean())))

    # ------------------------------------------------------------ window rules
    dt = F * float(ds.dt)
    win_logged = []
    for k in (k for k in WINDOWS if k <= H):
        prem = window_premises(starts, k, steer, thr, brk, gt[SPEED], cfg, step=F)
        full = starts[:, None] + F * np.arange(k + 1)[None]
        levels = OrderedDict([
            ('data', (gt[SPEED][full].T, gt[YAW][full].T)),
            ('decoder', (dec[SPEED][full].T, dec[YAW][full].T)),
            ('rollout', (V[:k + 1], Y[:k + 1])),
            ('frozen', (np.repeat(V[:1], k + 1, 0), np.repeat(Y[:1], k + 1, 0))),
        ])
        for lv, (vv, yy) in levels.items():
            holds, dv, head = window_check(vv, yy, k, dt, cfg)
            for r in WINDOW_RULES:
                n, p, mean = window_stats(holds, dv, head, r, prem[r])
                win_logged.append(OrderedDict(k=k, rule=r, level=lv, n=n, holds=p, mean_change=mean))

    win_cf = []
    for p in POLICIES:
        Vp, Yp = CF[p]
        # slow_down: only starts where the real car moves (> brake_v_min), as the rule requires
        mask = gt[SPEED][arms[arm_of[p]]] > (cfg.brake_v_min if p == 'slow_down' else -np.inf)
        for k in (k for k in CF_WINDOWS if k <= H):
            for lv, (vv, yy) in (('rollout', (Vp, Yp)),
                                 ('frozen', (np.repeat(Vp[:1], k + 1, 0), np.repeat(Yp[:1], k + 1, 0)))):
                holds, dv, head = window_check(vv, yy, k, dt, cfg)
                n, frac, mean = window_stats(holds, dv, head, p, mask)
                win_cf.append(OrderedDict(policy=p, rule=p, k=k, level=lv, n=n, holds=frac, mean_change=mean))

    # ---------------------------------------------------------------- report
    Hs = [h for h in REPORT_H if h <= H]
    print('\n' + '=' * 100)
    print('COMPOUNDING ERROR  (logged actions; MAE in m/s and rad/s; compounding = rollout - one_step)')
    print('=' * 100)
    for k in (SPEED, YAW):
        print(f'  {k}')
        print(f"  {'h':>4}{'rollout':>10}{'one_step':>10}{'compound':>10}{'decoder':>10}"
              f"{'persist':>10}{'frozen':>10}{'R2 roll':>10}{'lat roll':>10}{'lat 1step':>10}")
        for r in comp:
            if r['variable'] == k and r['h'] in Hs:
                print(f"  {r['h']:>4}{r['mae_rollout']:>10.4f}{r['mae_one_step']:>10.4f}{r['compounding']:>+10.4f}"
                      f"{r['mae_decoder']:>10.4f}{r['mae_persistence']:>10.4f}{r['mae_frozen']:>10.4f}"
                      f"{r['r2_rollout']:>10.3f}{r['latent_err_rollout']:>10.3f}{r['latent_err_one_step']:>10.3f}")

    def fmt(x):
        n, p = x
        return f"{100 * p:6.1f}% ({n:>6})" if n else f"{'-':>7} ({n:>6})"

    print('\n' + '=' * 100)
    print('RULE CONSISTENCY, LOGGED ACTIONS  (% of premise-firing transitions where the rule holds, (n))')
    print('=' * 100)
    print(f"  {'level':<16}" + ''.join(f'{r:>18}' for r in RULES))
    rows = [('data', 'all'), ('decoder', 'all'), ('one_step', 'all'), ('rollout', 'all'), ('frozen', 'all')] \
        + [('rollout', h) for h in Hs]
    for lv in rows:
        name = f'{lv[0]}' + ('' if lv[1] == 'all' else f' h={lv[1]}')
        print(f'  {name:<16}' + ''.join(f'{fmt(rules_logged[lv][r]):>18}' for r in RULES))

    print('\n' + '=' * 100)
    print('RULE CONSISTENCY, COUNTERFACTUAL POLICIES  (each policy checked against its own rule)')
    print('=' * 100)
    print(f"  {'policy':<12}{'all h':>18}{'frozen':>18}" + ''.join(f'{"h=" + str(h):>18}' for h in Hs))
    for p in POLICIES:
        print(f'  {p:<12}{fmt(rules_cf[(p, "all")]):>18}{fmt(rules_cf[(p, "frozen")]):>18}'
              + ''.join(f'{fmt(rules_cf[(p, h)]):>18}' for h in Hs))

    print('\n' + '=' * 100)
    print('CONTRAST  (same start, same noise; chance 0.5, a model that ignores the action gives 0.5)')
    print('=' * 100)
    print(f"  {'h':>4}{'P(v_up>v_down)':>18}{'mean dv m/s':>14}{'P(yaw_R>yaw_L)':>18}{'mean dyaw':>12}")
    for c in contrast:
        if c['h'] in Hs:
            print(f"  {c['h']:>4}{c['p_speed_up_gt_slow_down']:>18.3f}{c['mean_speed_diff']:>14.3f}"
                  f"{c['p_yaw_right_gt_left']:>18.3f}{c['mean_yaw_diff']:>12.4f}")

    Hv = [h for h in REPORT_H if h <= H]
    vhead = (f"{'mean +- std':>14}{'checks':>8}{'0 viol':>8}" + ''.join(f'{r:>11}' for r in RULES)
             + ''.join(f'{"<=h" + str(h):>8}' for h in Hv))

    def vrow(s):
        return (f"{s['mean_violations']:>7.2f} +-{s['std_violations']:>5.2f}{s['mean_checks']:>8.1f}"
                f"{100 * s['share_zero']:>7.1f}%" + ''.join(f"{s['mean_' + r]:>11.2f}" for r in RULES)
                + ''.join(f"{s[f'mean_by_h{h}']:>8.2f}" for h in Hv))

    print('\n' + '=' * 130)
    print(f'VIOLATIONS PER ROLLOUT, LOGGED ACTIONS  ({N} rollouts of {H} steps; per-step rule checks counted '
          f'over the rollout)')
    print('  mean +- std violations per rollout | checks = premise firings per rollout | 0 viol = rollouts '
          'without any | per rule | cumulative by step h')
    print('=' * 130)
    print(f"  {'level':<10}" + vhead)
    for lv, s in viol_logged.items():
        print(f'  {lv:<10}' + vrow(s))

    print('\n' + '=' * 130)
    print(f'VIOLATIONS PER ROLLOUT, COUNTERFACTUAL POLICIES  (policy held for {H} steps; columns as above)')
    print('=' * 130)
    print(f"  {'policy':<12}{'starts':<15}{'level':<9}{'n':>6}" + vhead)
    for (p, who, lv), s in viol_cf.items():
        print(f'  {p:<12}{who:<15}{lv:<9}{s["n_rollouts"]:>6}' + vrow(s))

    def wfmt(row):
        if not row['n']:
            return f"{'-':>22}"
        unit = 'deg' if row['rule'].startswith('turn') else 'm/s'
        return f"{100 * row['holds']:5.1f}% {row['mean_change']:+7.2f} {unit:<3}"

    print('\n' + '=' * 118)
    print('WINDOW RULES, LOGGED ACTIONS  (real action held on all k steps; same windows at every level)')
    print('  cell = % of windows where the rule holds, then the mean change over the window '
          '(dv m/s, or heading deg)')
    print('=' * 118)
    print(f"  {'k':>3} {'rule':<18}{'n':>6}" + ''.join(f'{lv:>24}' for lv in ('data', 'decoder', 'rollout', 'frozen')))
    for k in (k for k in WINDOWS if k <= H):
        for r in WINDOW_RULES:
            cells = {x['level']: x for x in win_logged if x['k'] == k and x['rule'] == r}
            print(f"  {k:>3} {r:<18}{cells['data']['n']:>6}"
                  + ''.join(f'{wfmt(cells[lv]):>24}' for lv in ('data', 'decoder', 'rollout', 'frozen')))

    print('\n' + '=' * 118)
    print('WINDOW RULES, COUNTERFACTUAL POLICIES  (policy held for k steps; cell as above)')
    print('=' * 118)
    ks = [k for k in CF_WINDOWS if k <= H]
    print(f"  {'policy / rule':<30}{'level':<9}{'n':>6}" + ''.join(f'{"k=" + str(k):>24}' for k in ks))
    for p in POLICIES:
        for lv in ('rollout', 'frozen'):
            cells = {x['k']: x for x in win_cf if x['policy'] == p and x['level'] == lv}
            print(f"  {p + ' / ' + p:<30}{lv:<9}{cells[ks[0]]['n']:>6}"
                  + ''.join(f'{wfmt(cells[k]):>24}' for k in ks))

    # ----------------------------------------------------------------- files
    def write_csv(name, dicts):
        with open(os.path.join(cfg.output_dir, name), 'w') as fh:
            fh.write(','.join(dicts[0]) + '\n')
            for d in dicts:
                fh.write(','.join(str(v) for v in d.values()) + '\n')

    write_csv('compounding.csv', comp)
    write_csv('rules_logged.csv', [OrderedDict(level=lv[0], h=lv[1], rule=r, n_premise=x[r][0], holds=x[r][1])
                                   for lv, x in rules_logged.items() for r in RULES])
    write_csv('rules_counterfactual.csv', [OrderedDict(policy=p, h=h, n_premise=x[0], holds=x[1])
                                           for (p, h), x in rules_cf.items()])
    write_csv('contrast.csv', contrast)
    write_csv('window_rules_logged.csv', win_logged)
    write_csv('window_rules_counterfactual.csv', win_cf)
    write_csv('violations_per_rollout_logged.csv',
              [OrderedDict(level=lv, **s) for lv, s in viol_logged.items()])
    write_csv('violations_per_rollout_counterfactual.csv',
              [OrderedDict(policy=p, starts=who, level=lv, **s) for (p, who, lv), s in viol_cf.items()])
    summary = OrderedDict(
        model_ckpt=cfg.model_ckpt, mapper_dir=cfg.obs_mapper_dir or cfg.mapper_dir, start_z=cfg.start_z,
        decoder=('dense MultiHeadMLP on observations, x = flow^-1(z)' if cfg.obs_mapper_dir
                 else f'masked per-variable MLPs, threshold {cfg.masked_thr}' if cfg.masked_thr
                 else 'dense MultiHeadMLP (all latents)'),
        split=cfg.split, horizon=H, step_frames=F, step_seconds=F * float(ds.dt), held_dir=cfg.held_dir,
        num_samples=S, sample_scale=cfg.sample_scale, seed=cfg.seed, n_starts=N, n_nonfinite_rollouts=n_nonfinite,
        n_cf_starts={a: int(len(s)) for a, s in arms.items()}, n_cf_nonfinite=cf_nonfinite,
        rule_params=dict(held_premise=cfg.held_premise, premise_speed=cfg.premise_speed,
                         thr_min=cfg.thr_min, steer_eps=cfg.steer_eps, v_min=cfg.v_min,
                         brake_v_min=cfg.brake_v_min,
                         tol_speed_up=cfg.tol_speed_up, tol_slow_down=cfg.tol_slow_down),
        policies={p: dict(steer=v[0], throttle=v[1], brake=v[2]) for p, v in pv.items()},
        rules_logged={f'{lv[0]}@{lv[1]}': {r: dict(n=x[r][0], holds=x[r][1]) for r in RULES}
                      for lv, x in rules_logged.items()},
        rules_counterfactual={f'{p}@{h}': dict(n=x[0], holds=x[1]) for (p, h), x in rules_cf.items()},
        violations_per_rollout_logged=viol_logged,
        violations_per_rollout_counterfactual={f'{p}|{who}|{lv}': s for (p, who, lv), s in viol_cf.items()},
        contrast=contrast, compounding=comp, window_rules_logged=win_logged,
        window_rules_counterfactual=win_cf, runtime_s=round(time.time() - t_start))
    with open(os.path.join(cfg.output_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(f'\nwritten to {cfg.output_dir} ({time.time() - t_start:.0f}s)')


# ==================================================================== horizon: rollout vs persistence per step

REPORT_KS = (1, 2, 4, 8, 16, 32, 64)   # console columns; every step is computed and saved


def score(pred, true):
    ok = np.isfinite(pred)
    pred, true = pred[ok], true[ok]
    if not ok.any():
        return OrderedDict(n_used=0, mae=float('nan'), rmse=float('nan'), r2=float('nan'), bias=float('nan'))
    err = pred - true
    sst = ((true - true.mean()) ** 2).sum()
    return OrderedDict(n_used=int(ok.sum()), mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
                       r2=float(1 - (err ** 2).sum() / sst) if sst > 0 else float('nan'),
                       bias=float(err.mean()))


@torch.no_grad()
def prior_step(model, z, a, chunk, mode):
    """One transition for every row: mode 'sample' draws z ~ T, 'mean' takes the prior mean."""
    out = []
    for i in range(0, len(z), chunk):
        zs, (mu, _) = model.prior_t1.sample(z[i:i + chunk], action=a[i:i + chunk], num_samples=1)
        out.append(zs[:, 0] if mode == 'sample' else mu.reshape(-1, z.shape[1]))
    return torch.cat(out)


@torch.no_grad()
def one_step_avg(model, decoders, z, a, chunk, k=8):
    """Mean over k prior samples of the decoded state, {mapper: {var: [N]}}. The samples
    are drawn once and every mapper decodes the same ones."""
    acc = {lb: {SPEED: [], YAW: []} for lb in decoders}
    for i in range(0, len(z), chunk):
        zs, _ = model.prior_t1.sample(z[i:i + chunk], action=a[i:i + chunk], num_samples=k)
        for lb, decoder in decoders.items():
            dec = [decoder(zs[:, j]) for j in range(k)]
            for v in (SPEED, YAW):
                acc[lb][v].append(np.mean([d[v] for d in dec], 0))
    return {lb: {v: np.concatenate(x) for v, x in a_.items()} for lb, a_ in acc.items()}


def main_horizon(argv=None):
    ap = argparse.ArgumentParser(prog='rollout_eval.py horizon', description=HORIZON_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model_ckpt', required=True)
    ap.add_argument('--mapper_dir', nargs='*', default=[],
                    help='one or more causal-mapper output folders; every rollout latent is decoded by each')
    ap.add_argument('--obs_mapper_dir', default=None,
                    help='also read every latent in OBSERVATION space: x = flow^-1(z) / scale_latents through this '
                         "dense mapper fitted on the observations (the identity NCWM's mapper), shared by all models")
    ap.add_argument('--obs_label', default='shared_obs', help='decoder label of --obs_mapper_dir')
    ap.add_argument('--gt_readout', action='store_true',
                    help="P1 oracle (obs='gt' checkpoints): read flow^-1(z) directly as the de-standardised, "
                         'de-normalised ground truth, no mapper')
    ap.add_argument('--gt_label', default='gt', help='decoder label of --gt_readout')
    ap.add_argument('--save_per_start', action='store_true',
                    help='write per_start.npz (per-start predictions of every decoder, truth, routes)')
    ap.add_argument('--mapper_labels', nargs='+', default=None, help='short names, one per --mapper_dir')
    ap.add_argument('--masked_thr', default=None,
                    help='also read every --mapper_dir through its masked per-variable mappers at this target-'
                         'assignment threshold (the CWM read-out by design), labelled <label>_masked<T>, on the '
                         'same latents as the dense read-out')
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--split', default='test')
    ap.add_argument('--n_traj', type=int, default=5)
    ap.add_argument('--horizon', type=int, default=32, help='model steps')
    ap.add_argument('--step_frames', type=int, default=1,
                    help='frames per model step (2 for the 0.5 s held-pair models)')
    ap.add_argument('--held_dir', default=None,
                    help='data/carla_v3_held05: use the applied brake, as the held-pair models were trained')
    ap.add_argument('--held_subsets', action='store_true',
                    help='also score, at every k, the rollouts whose first k steps are all held, and the rest '
                         '(needs --held_dir)')
    ap.add_argument('--batch_size', type=int, default=64, help='encoding batch')
    ap.add_argument('--chunk', type=int, default=128, help='prior rows per call')
    ap.add_argument('--max_starts', type=int, default=-1, help='smoke tests')
    ap.add_argument('--v_moving', type=float, default=0.5)
    ap.add_argument('--turn_thr', type=float, default=0.1,
                    help='turning = moving and |yaw rate| > turn_thr rad/s (starts turning, targets turning)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output_dir', required=True)
    cfg = ap.parse_args(argv)
    if cfg.held_subsets and not cfg.held_dir:
        ap.error('--held_subsets needs --held_dir')
    if not cfg.mapper_dir and not cfg.obs_mapper_dir and not cfg.gt_readout:
        ap.error('give --mapper_dir, --obs_mapper_dir and/or --gt_readout')
    t_start = time.time()
    device = cfg.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(cfg.output_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    H = cfg.horizon
    KS = tuple(range(1, H + 1))

    model = CMA.load_model(cfg.model_ckpt, None, device=device)
    model.eval()
    data_dir = cfg.data_dir or os.path.join(_CARLA, 'data', 'carla_v3')
    kw = CMA.carla_kwargs_from_model(model)
    kw['causal_subset'] = [SPEED, YAW]
    ds = CMA.load_dataset('carla', data_dir, split=cfg.split, subsample_percentage=1.0, carla_kwargs=kw)
    ns = ds.norm_stats
    lat = ds.latent_state.numpy().astype(np.float64)
    gt = {k: ns[k][0] + lat[:, j] * (ns[k][1] - ns[k][0]) for j, k in enumerate(ds.target_names())}
    rob = ds.robot_state
    S = cfg.step_frames
    if cfg.held_dir:
        hz = np.load(os.path.join(cfg.held_dir, f'{ds.resolved_split}_held.npz'))
        assert len(hz['applied_brake']) == len(rob), 'held file is not row-aligned with this split'
        rob = rob.clone()
        rob[:, list(ds.action_names).index('brake')] = torch.as_tensor(hz['applied_brake'])
    step_a = rob.clone()                               # action of the model step starting at each frame
    if S > 1:
        n_ok = len(rob) - S + 1
        step_a[:n_ok] = sum(rob[i:n_ok + i] for i in range(S)) / S
    dt_step = S * getattr(ds, 'dt', 0.25)

    starts, routes, n_cand, n_drop = build_transitions(ds, H * S)
    if 0 < cfg.max_starts < len(starts):
        sel = np.linspace(0, len(starts) - 1, cfg.max_starts).astype(int)
        starts, routes = starts[sel], routes[sel]
    N, K = len(starts), cfg.n_traj
    print(f'[starts] {N} starts with {H * S} real future frames (of {n_cand}; {n_drop} too close to a route end); '
          f'{H} model steps of {S} frame(s) = {dt_step:g} s, brake = {"applied" if cfg.held_dir else "recorded"}',
          flush=True)
    if cfg.held_subsets:                               # step h of start i is the window starting at starts[i] + S*h
        step_held = np.isin(starts[None] + S * np.arange(H)[:, None], hz['starts'])     # [H, N]
        print('[held] share of rollout steps held %.1f%%; starts whose first k steps are all held: %s' % (
            100 * step_held.mean(), ', '.join(f'k={k} {int(step_held[:k].all(0).sum())}' for k in REPORT_KS if k <= H)),
            flush=True)

    need = np.unique((starts[:, None] + S * np.arange(H + 1)[None]).ravel())
    Z = encode_frames(model, ds, need.tolist(), cfg.batch_size, device, 1.0)
    pos = np.full(int(need.max()) + 1, -1, np.int64)
    pos[need] = np.arange(len(need))
    labels = cfg.mapper_labels or [os.path.basename(os.path.normpath(d)) for d in cfg.mapper_dir]
    assert len(labels) == len(cfg.mapper_dir), '--mapper_labels needs one label per --mapper_dir'
    decoders = OrderedDict()
    for lb, d in zip(labels, cfg.mapper_dir):
        decoders[lb] = DenseDecoder(d, Z.shape[1], ns, device)
        if cfg.masked_thr:
            decoders[f'{lb}_masked{cfg.masked_thr}'] = MaskedDecoder(d, cfg.masked_thr, ns, device)
            print(f'[mappers] {lb}_masked{cfg.masked_thr}: latents per variable {decoders[f"{lb}_masked{cfg.masked_thr}"].mapper.n_lat}', flush=True)
    if cfg.obs_mapper_dir:
        assert cfg.obs_label not in decoders, f'--obs_label {cfg.obs_label} clashes with a --mapper_dir label'
        scale = float(getattr(model.hparams, 'scale_latents', 1.0) or 1.0)
        obs_decoder = DenseDecoder(cfg.obs_mapper_dir, Z.shape[1], ns, device)

        @torch.no_grad()
        def decode_obs(z, chunk=32768):
            x = torch.cat([model.flow.reverse(z[i:i + chunk].to(device)).cpu() / scale
                           for i in range(0, len(z), chunk)])
            return obs_decoder(x)
        decoders[cfg.obs_label] = decode_obs
        labels = labels + [cfg.obs_label]
        print(f'[mappers] {cfg.obs_label}: observation space, flow^-1 of {type(model.flow).__name__} '
              f'(scale_latents {scale:g}), mapper {cfg.obs_mapper_dir}', flush=True)
    if cfg.gt_readout:
        assert cfg.gt_label not in decoders, f'--gt_label {cfg.gt_label} clashes with another decoder label'
        assert str(getattr(model.hparams, 'obs', '')) == 'gt', '--gt_readout needs a checkpoint trained with obs=gt'
        gscale = float(getattr(model.hparams, 'scale_latents', 1.0) or 1.0)
        gvars = list(ds.target_names())
        assert Z.shape[1] == len(gvars), (Z.shape, gvars)
        g_lohi = {k: [float(x) for x in ns[k]] for k in gvars}

        @torch.no_grad()
        def decode_gt(z, chunk=32768):
            x = torch.cat([model.autoencoder.decoder(model.flow.reverse(z[i:i + chunk].to(device)) / gscale)
                           .flatten(1).cpu() for i in range(0, len(z), chunk)]).double().numpy()
            return {k: g_lohi[k][0] + x[:, j] * (g_lohi[k][1] - g_lohi[k][0]) for j, k in enumerate(gvars)}
        decoders[cfg.gt_label] = decode_gt
        labels = labels + [cfg.gt_label]
        print(f'[mappers] {cfg.gt_label}: ground truth read directly, flow^-1 of {type(model.flow).__name__} '
              f'(scale_latents {gscale:g}), variables {gvars}', flush=True)
    D = {}
    for lb, decoder in decoders.items():
        dZ = decoder(Z)
        D[lb] = {v: np.full(len(pos), np.nan) for v in (SPEED, YAW)}
        for v in (SPEED, YAW):
            D[lb][v][need] = dZ[v]
    mapper_dirs = dict(zip(labels, list(cfg.mapper_dir) + ([cfg.obs_mapper_dir] if cfg.obs_mapper_dir else [])
                           + (['ground truth (no mapper)'] if cfg.gt_readout else [])))
    print(f'[mappers] {mapper_dirs}', flush=True)

    def zrow(fr):
        return Z[torch.as_tensor(pos[np.asarray(fr)])]

    # ------------------------------------------------- rollouts: sampled x K, and mean latent
    t0 = time.time()
    samp = {lb: {v: np.zeros((len(KS), K, N)) for v in (SPEED, YAW)} for lb in decoders}
    meanlat = {lb: {v: np.zeros((len(KS), N)) for v in (SPEED, YAW)} for lb in decoders}
    z = zrow(np.repeat(starts, K)).to(device)          # row = start i, trajectory j  ->  i * K + j
    zm = zrow(starts).to(device)
    for h in range(1, H + 1):
        a = step_a[torch.as_tensor(starts + S * (h - 1))]
        z = prior_step(model, z, a.repeat_interleave(K, 0).to(device), cfg.chunk, 'sample')
        zm = prior_step(model, zm, a.to(device), cfg.chunk, 'mean')
        for lb, decoder in decoders.items():           # every mapper reads the SAME latents
            d, dm = decoder(z), decoder(zm)
            for v in (SPEED, YAW):
                samp[lb][v][h - 1] = d[v].reshape(N, K).T
                meanlat[lb][v][h - 1] = dm[v]
        if h in REPORT_KS:
            bad = ~torch.isfinite(z).all(1).cpu().numpy().reshape(N, K)
            print(f'  step {h:3d}: non-finite sampled trajectories {100 * bad.mean():5.2f}% '
                  f'({int(bad.any(1).sum())} of {N} starts affected)', flush=True)
    print(f'[rollout] {N} starts x {K} sampled trajectories + mean latent, {H} steps in {time.time() - t0:.0f}s',
          flush=True)

    # ------------------------------------------------- one step from the real previous frame
    t0 = time.time()
    prev = np.unique(np.concatenate([starts + S * (k - 1) for k in KS]))
    os_ = one_step_avg(model, decoders, zrow(prev).to(device), step_a[torch.as_tensor(prev)].to(device), cfg.chunk)
    OS = {lb: {v: np.full(len(pos), np.nan) for v in (SPEED, YAW)} for lb in decoders}
    for lb in decoders:
        for v in (SPEED, YAW):
            OS[lb][v][prev] = os_[lb][v]                 # indexed by the PREVIOUS frame
    print(f'[one_step] {len(prev)} transitions in {time.time() - t0:.0f}s', flush=True)

    # ------------------------------------------------------------------ metrics
    mov = gt[SPEED][starts] > cfg.v_moving
    groups = OrderedDict([('all starts', np.ones(N, bool)), ('starts moving', mov), ('starts stopped', ~mov),
                          ('starts turning', mov & (np.abs(gt[YAW][starts]) > cfg.turn_thr))])
    # Per-target groups: the real car at the PREDICTED frame f = start + S*k, so turns that begin
    # during the horizon count too; recomputed for every k.
    target_groups = ('targets turning', 'targets moving straight')
    methods = ['rollout, 1 trajectory', 'rollout, avg of trajectories', 'rollout, mean latent', 'one step',
               'persistence (real)', 'persistence (decoded)', 'decoder ceiling']
    rows = []
    for lb in decoders:
        for var in (SPEED, YAW):
            for i, k in enumerate(KS):
                f = starts + S * k
                sv = samp[lb][var][i]
                with np.errstate(invalid='ignore'), warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    avg_traj = np.nanmean(sv, 0)          # finite trajectories of each start
                f_mov = gt[SPEED][f] > cfg.v_moving
                f_turn = f_mov & (np.abs(gt[YAW][f]) > cfg.turn_thr)
                grp = OrderedDict(groups)
                grp['targets turning'], grp['targets moving straight'] = f_turn, f_mov & ~f_turn
                subsets = OrderedDict([('all', None)])
                if cfg.held_subsets:
                    pre = step_held[:k].all(0)
                    subsets['held'], subsets['with non-held steps'] = pre, ~pre
                for (sname, smask), (g, m0) in itertools.product(subsets.items(), grp.items()):
                    m = m0 if smask is None else m0 & smask
                    sub = {'subset': sname} if cfg.held_subsets else {}
                    true = gt[var][f][m]
                    preds = OrderedDict([
                        ('rollout, avg of trajectories', avg_traj[m]),
                        ('rollout, mean latent', meanlat[lb][var][i][m]),
                        ('one step', OS[lb][var][f - S][m]),
                        ('persistence (real)', gt[var][starts][m]),
                        ('persistence (decoded)', D[lb][var][starts][m]),
                        ('decoder ceiling', D[lb][var][f][m]),
                    ])
                    per_traj = [score(sv[j][m], true) for j in range(K)]
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        one = OrderedDict((key, float(np.nanmean([s[key] for s in per_traj])))
                                          for key in per_traj[0])
                    one['mae_std_over_trajectories'] = float(np.nanstd([s['mae'] for s in per_traj]))
                    one['nonfinite_traj_frac'] = float((~np.isfinite(sv[:, m])).mean())
                    rows.append(OrderedDict(mapper=lb, variable=var, k=k, seconds=k * dt_step, **sub, group=g,
                                            method='rollout, 1 trajectory', n=int(m.sum()), **one))
                    for name, p in preds.items():
                        rows.append(OrderedDict(mapper=lb, variable=var, k=k, seconds=k * dt_step, **sub, group=g,
                                                method=name, n=int(m.sum()), **score(p, true)))

    # ------------------------------------------------------------------ report
    unit = {SPEED: 'm/s', YAW: 'rad/s'}
    shown = [k for k in REPORT_KS if k <= H]
    subset_names = ['all', 'held', 'with non-held steps'] if cfg.held_subsets else [None]
    for lb, sname in itertools.product(decoders, subset_names):
        for var in (SPEED, YAW):
            for g in list(groups) + list(target_groups):
                sel = [r for r in rows if r['mapper'] == lb and r['variable'] == var and r['group'] == g
                       and r.get('subset') == sname]
                tag = '' if sname is None else f' [{sname}: n at k=1 {sel[0]["n"]}, at k={H} {sel[-1]["n"]}]'
                print('\n' + '=' * 138)
                print(f'[{lb}] {var}, {g}{tag}: MAE({unit[var]}) by horizon k, one step = {dt_step:g} s   (R2 in brackets)')
                print('=' * 138)
                print(f"  {'method':<30}" + ''.join(f'{"k=" + str(k):>17}' for k in shown))
                for meth in methods:
                    cells = {r['k']: r for r in sel if r['method'] == meth}
                    print(f'  {meth:<30}' + ''.join(f"{cells[k]['mae']:>9.3f} ({cells[k]['r2']:>5.2f})" for k in shown))
                rr = {r['k']: r['mae'] for r in sel if r['method'] == 'rollout, avg of trajectories'}
                pd = {r['k']: r['mae'] for r in sel if r['method'] == 'persistence (decoded)'}
                print(f"  {'avg rollout / decoded persistence':<30}" + ''.join(f'{rr[k] / pd[k] if pd[k] else float("nan"):>17.2f}' for k in shown))
                nf = {r['k']: r['nonfinite_traj_frac'] for r in sel if r['method'] == 'rollout, 1 trajectory'}
                print(f"  {'non-finite trajectories (%)':<30}" + ''.join(f'{100 * nf[k]:>17.2f}' for k in shown))

    def write_csv(name, dicts):
        keys = list(OrderedDict.fromkeys(key for d in dicts for key in d))
        with open(os.path.join(cfg.output_dir, name), 'w') as fh:
            fh.write(','.join(keys) + '\n')
            for d in dicts:
                fh.write(','.join(str(d.get(key, '')) for key in keys) + '\n')

    write_csv('horizon_metrics.csv', rows)
    if cfg.save_per_start:
        fr = starts[None] + S * np.arange(H + 1)[:, None]          # [H + 1, N] frame of step h (row 0 = start)
        arrs = dict(starts=starts, routes=routes, step_frames=S, horizons=np.asarray(KS),
                    gt_speed=gt[SPEED][fr], gt_yaw=gt[YAW][fr], decoders=np.asarray(list(decoders)))
        if cfg.held_subsets:
            arrs['step_held'] = step_held                          # [H, N] bool: step h of start i is a held window
        for lb in decoders:
            for v, short in ((SPEED, 'speed'), (YAW, 'yaw')):
                arrs[f'{lb}|{short}|mean_latent'] = meanlat[lb][v].astype(np.float32)          # [H, N]
                arrs[f'{lb}|{short}|samples'] = samp[lb][v].astype(np.float32)                 # [H, K, N]
                arrs[f'{lb}|{short}|one_step'] = OS[lb][v][fr[:-1]].astype(np.float32)         # [H, N]
                arrs[f'{lb}|{short}|decoded'] = D[lb][v][fr].astype(np.float32)                # [H + 1, N]
        np.savez_compressed(os.path.join(cfg.output_dir, 'per_start.npz'), **arrs)
        print(f'[per_start] {len(arrs)} arrays -> {os.path.join(cfg.output_dir, "per_start.npz")}', flush=True)
    with open(os.path.join(cfg.output_dir, 'summary.json'), 'w') as fh:
        json.dump(OrderedDict(model_ckpt=cfg.model_ckpt, mappers=mapper_dirs, masked_thr=cfg.masked_thr, split=cfg.split,
                              horizons=list(KS), step_frames=S, step_seconds=dt_step, held_dir=cfg.held_dir,
                              held_subsets=cfg.held_subsets,
                              n_starts=N, n_traj=K, seed=cfg.seed, rows=rows,
                              runtime_s=round(time.time() - t_start)), fh, indent=1)
    print(f'\nwritten to {cfg.output_dir} ({time.time() - t_start:.0f}s)')


EXPERIMENTS = {'rules': main_rules, 'horizon': main_horizon}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in EXPERIMENTS:
        raise SystemExit('usage: python evaluation/rollout_eval.py {rules,horizon} [flags]   '
                         '(--help after the experiment name lists its flags)')
    EXPERIMENTS[sys.argv[1]](sys.argv[2:])
