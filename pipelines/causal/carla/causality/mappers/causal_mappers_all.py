import os
import torch
import numpy as np
from torch import nn, optim
import torch.nn.functional as F
from torch.utils import data
from tqdm import tqdm
from collections import OrderedDict
import matplotlib.pyplot as plt
import argparse
import json
import random

def set_seed(seed=42):
    """
    Set the random seed for reproducibility.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_arguments():
    """
    Parse command-line arguments.

    Returns:
        args: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description='Train and evaluate causal mappers.')
    parser.add_argument('--environment', type=str, choices=['ithor', 'gridworld', 'carla'], default='ithor',
                        help='Environment to use (ithor, gridworld or carla).')
    parser.add_argument('--data_folder', type=str, default=None,
                        help='Path to the data folder.')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to the BISCUITNF model checkpoint.')
    parser.add_argument('--autoencoder_path', type=str, default=None,
                        help='Path to the autoencoder checkpoint.')
    parser.add_argument('--subsample_percentage', type=float, default=0.1,
                        help='Subsample percentage for training dataset.')
    parser.add_argument('--output_folder', type=str, default=None,
                        help='Folder to save outputs (models, target assignments, plots).')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use for computation (cuda or cpu).')
    parser.add_argument('--assignment_threshold', type=float, default=0.1,
                        help='Threshold construct_target_assignment applies '
                             'after normalizing the R2 matrix by its '
                             'per-column max. Default 0.1 (the historical '
                             'hardcoded value).')
    parser.add_argument('--threshold_sweep', type=str, default=None,
                        help='Comma-separated thresholds to sweep, e.g. '
                             '"0.04,0.06,0.08,0.1,0.15". The R2 matrix and the '
                             'MultiHeadMLP control are computed ONCE and shared '
                             'across thresholds -- only the assignment and the '
                             'masked mappers are refitted per threshold. '
                             'Overrides --assignment_threshold when given.')
    parser.add_argument('--mapper_split', type=str, default='route',
                        choices=['frame', 'route'],
                        help="How to split encoded samples when fitting and "
                             "scoring the R2 matrix that defines the target "
                             "assignment. 'route' (default) keeps whole CARLA "
                             "routes on one side; 'frame' is the original "
                             "uniformly-random frame split, kept to reproduce "
                             "previous results.")
    parser.add_argument('--gt_subset', type=str, nargs='+', default=None,
                        help='Restrict the GROUND-TRUTH variables the mapper '
                             'predicts, e.g. --gt_subset ego_speed angle. The '
                             'model and its latents are untouched -- only the '
                             'targets change, so the R2 matrix becomes '
                             '[num_latents x len(gt_subset)] and one masked MLP '
                             'is fitted per named variable. Any variable in the '
                             'memmap may be named, including ones the model was '
                             'never trained against.')
    parser.add_argument('--test_subsample', type=float, default=1.0,
                        help='Subsample fraction for the evaluation split. '
                             '1.0 (default) uses all of it; lower only for '
                             'plumbing checks, never for reported numbers.')
    parser.add_argument('--encoder_epochs', type=int, default=100,
                        help='Epochs for the causal encoder that fits the '
                             'target assignment.')
    parser.add_argument('--mapper_epochs', type=int, default=50,
                        help='Epochs for the per-variable mappers and the '
                             'MultiHeadMLP baseline.')
    parser.add_argument('--fit_split', type=str, default='val',
                        help="Split the mappers are fitted on. 'val' (default) keeps the "
                             "original behaviour; 'train' uses the model's training frames.")
    args = parser.parse_args()
    return args

def load_model(model_path, autoencoder_path, device='cuda'):
    """
    Load the pre-trained BISCUITNF model.

    Args:
        model_path (str): Path to the BISCUITNF model checkpoint.
        autoencoder_path (str): Path to the autoencoder checkpoint.
        device (str): Device to load the model on.

    Returns:
        model: Loaded BISCUITNF or BISCUITVAE model, exposing the same two
        attributes encode_dataset() needs: `.autoencoder.encoder` mapping
        images to z_ae, and `.encode(z_ae, random=False)` mapping z_ae to z.
    """
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    hp = ckpt.get('hyper_parameters', {}) or {}

    # Decide on what the checkpoint CONTAINS, not on its hyperparameters.
    # BISCUITNF subclasses BISCUITVAE, so it inherits hparams like
    # use_flow_prior and linear_encoder_decoder and cannot be told apart by
    # them -- testing those sends every NF checkpoint down the VAE path and it
    # fails with several hundred unexpected state_dict keys. The structural
    # difference is unambiguous: BISCUITNF registers the frozen autoencoder as
    # a submodule, so its state dict has autoencoder.* entries; the
    # VAE-on-a-frozen-AE owns no autoencoder at all (it trained on cached
    # z_ae). Class name is no good either -- it is the BISCUITVAEOnAE subclass,
    # defined in a training script this file should not import.
    sd = ckpt.get('state_dict', {}) or {}
    is_vae = not any(k.startswith('autoencoder.') for k in sd)

    if is_vae:
        from models.biscuit_vae import BISCUITVAE
        from models.ae.checkpoint_io import load_autoencoder
        # Loads through the base class: BISCUITVAEOnAE adds no parameters, it
        # only drops a callback, so the state dict matches exactly.
        model = BISCUITVAE.load_from_checkpoint(model_path, map_location=device)
        model = model.to(device).eval()

        # The VAE owns no autoencoder -- it was handed cached z_ae during
        # training and never saw a pixel. encode_dataset() below feeds images,
        # so attach the same frozen AE the run was trained against; its path is
        # recorded in the checkpoint. That makes the VAE path identical to the
        # NF path from here on: images -> ae.encoder -> z_ae -> model.encode.
        ae_path = autoencoder_path or hp.get('autoencoder_checkpoint')
        if ae_path is None:
            raise SystemExit(
                f'{model_path} is a VAE checkpoint with no '
                f'autoencoder_checkpoint in its hyperparameters; pass '
                f'--autoencoder_path explicitly.')
        ae = load_autoencoder(ae_path, map_location='cpu').to(device).eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        model.autoencoder = ae

        print(f"[model] {model_path}")
        print(f"[model] kind        = BISCUIT-VAE on a frozen autoencoder")
        print(f"[model] autoencoder = {ae_path}")
        print(f"[model] vae latents = {model.hparams.num_latents} "
              f"(from ae width {model.hparams.c_in}), "
              f"use_flow_prior = {model.hparams.use_flow_prior}")
        return model

    # NCWM (the non-causal ablation) also registers the frozen autoencoder as a
    # submodule, so is_vae is False for it and it would otherwise be sent down
    # the BISCUITNF path and fail on several hundred mismatched state_dict keys.
    # Tell them apart the same way this function tells VAE from NF -- on what the
    # checkpoint CONTAINS, not on hyperparameters. NCWM's transition is one dense
    # stack (prior_t1.net.*, prior_t1.out_layer.*); BISCUITNF's is a factorised
    # prior (prior_t1.inp_layer/action_layer/context_layer/...). prior_t1.net is
    # unique to the NCWM and present whether or not the flow arm is used.
    if 'prior_t1.net.0.weight' in sd:
        from models.ncwm import NCWM
        overrides = {}
        if autoencoder_path is not None:
            overrides['autoencoder_checkpoint'] = autoencoder_path
        model = NCWM.load_from_checkpoint(
            model_path, map_location=device, **overrides
        )
        model = model.to(device)
        model.eval()
        # Same interface the NF path returns: .autoencoder.encoder for images
        # -> z_ae, and .encode(z_ae, random=False) for z_ae -> z (IdentityFlow
        # on the identity arm, AutoregNormalizingFlow on the flow arm).
        print(f"[model] {model_path}")
        print(f"[model] kind        = NCWM ({'flow' if model.hparams.use_flow else 'identity'})")
        print(f"[model] autoencoder = {model.hparams.autoencoder_checkpoint}")
        print(f"[model] num_latents = {model.hparams.num_latents}, "
              f"hidden_dim = {model.hparams.hidden_dim} x {model.hparams.num_layers}, "
              f"noise_level = {model.hparams.noise_level}")
        return model

    from models.biscuit_nf import BISCUITNF  # Import here to avoid circular imports
    # The hyperparameter BISCUITNF actually reads is 'autoencoder_checkpoint'
    # (lightning_module.py:72). Passing 'autoencoder_path' set an unused hparam
    # and left the checkpoint's own AE path in force, so an override on the
    # command line did nothing. Override the real name, and only when asked.
    overrides = {}
    if autoencoder_path is not None:
        overrides['autoencoder_checkpoint'] = autoencoder_path
    model = BISCUITNF.load_from_checkpoint(
        model_path, map_location=device, **overrides
    )
    model = model.to(device)
    model.eval()
    print(f"[model] {model_path}")
    print(f"[model] kind        = BISCUIT-NF")
    print(f"[model] autoencoder = {model.hparams.autoencoder_checkpoint}")
    print(f"[model] num_latents = {model.hparams.num_latents}, "
          f"noise_level = {model.hparams.noise_level}")
    return model

def load_dataset(environment, data_folder, split='val', subsample_percentage=0.01,
                 carla_kwargs=None):
    """
    Load the dataset based on the environment.

    Args:
        environment (str): 'carla' (the only dataset of this code).
        data_folder (str): Path to the data folder.
        split (str): Dataset split to load ('train', 'val', 'test').
        subsample_percentage (float): Percentage of data to subsample.

    Returns:
        dataset: Loaded dataset.
    """
    if environment == 'carla':
        from experiments.datasets import CarlaDataset
        # carla_kwargs carries use_diff / chan_norm / diff_a / norm_k /
        # causal_subset, read off the BISCUIT-NF checkpoint by
        # carla_kwargs_from_model(). They are NOT defaulted here on purpose:
        # chan_norm and use_diff must match the frozen autoencoder, and a
        # mismatch produces no error at all -- the encoder simply receives
        # out-of-distribution input (preflight_report.md, B3 / V3b).
        ck = dict(carla_kwargs or {})
        dataset = CarlaDataset(
            data_folder=data_folder,
            split=split,
            return_targets=False,
            single_image=True,
            return_latents=True,
            return_text=False,
            triplet=False,
            seq_len=2,
            cluster=False,
            subsample_percentage=subsample_percentage,
            **ck
        )
        # P1.4 -- the split the caller asked for is not necessarily the split
        # on disk. CarlaDataset carries a fallback table ('test' -> 'test_indep'
        # here) and announces substitutions; print the realized mapping so the
        # run log says which frames these numbers came from.
        print(f"[split] environment=carla requested={split!r} "
              f"-> split_name={getattr(dataset, 'split_name', '?')!r} "
              f"resolved={getattr(dataset, 'resolved_split', '?')!r} "
              f"n={len(dataset)}")
    else:
        raise ValueError(f"Unknown environment: {environment}")
    return dataset


def carla_kwargs_from_model(model):
    """CarlaDataset arguments that MUST agree with the frozen autoencoder.

    Read from the BISCUIT-NF checkpoint rather than hardcoded: the checkpoint
    records what the AE was actually trained under, so this cannot drift the
    way a literal in this file would.
    """
    hp = model.hparams
    kw = {
        'use_diff':   bool(getattr(hp, 'use_diff', True)),
        'obs':        str(getattr(hp, 'obs', 'rgb')),
        'chan_norm':  str(getattr(hp, 'chan_norm', 'asinh')),
        'diff_a':     float(getattr(hp, 'diff_a', 20.0)),
        'norm_k':     float(getattr(hp, 'norm_k', 3.0)),
        # Does not affect the encodings (the mapper reads images and latents,
        # never robot_state), but keeping it faithful to the checkpoint means
        # action_names and action_size match the model that produced them.
        'split_steer': bool(getattr(hp, 'split_steer', False)),
    }
    subset = getattr(hp, 'causal_subset', None)
    if subset:
        kw['causal_subset'] = list(subset)

    # The GROUND-TRUTH scaling, which none of the keys above cover. chan_norm
    # governs the images the frozen AE sees; norm_stats_file governs the [0,1]
    # min-max applied to the causal variables the mapper is scored against.
    # Leaving it unset silently falls back to <data_folder>/memmap/
    # norm_stats.json, whose bounds come from raw extremes: ego_yaw_rate is
    # [-12.57, 12.57] there against [-1.47, 1.76] in norm_stats_clean.json,
    # which is what the sweep_clean runs trained under. _normalize CLIPS to
    # [0, 1], so this is NOT an affine rescale that R^2 is invariant to -- the
    # real signal is squashed into ~11% of the range and the yaw R^2 would be
    # measured in that squashed space. Read off the checkpoint for the same
    # reason as everything else here: it records what training actually used.
    # The ACTION encoding. These models were trained with --regime_action, so
    # the prior's action is [controls] || one-hot(constraining object) -- 8
    # channels, not the 3 raw controls CarlaDataset builds by default. Nothing
    # in the same-step mapper reads the action, so omitting these was harmless
    # here; evaluation/rollout_eval.py feeds the action straight into
    # prior_t1.sample and died on it:
    #   RuntimeError: Expected size for first two dimensions of batch2 tensor
    #   to be: [192000, 8] but got: [192000, 3]
    # intv_mode/tau_* come along because regime_dir is what they are defined
    # against, and because the 'clean' mask is what training used; the
    # intervention mask does not enter the mapper fit either, but reporting it
    # under a different rule than training would be quietly misleading.
    kw['intv_mode'] = str(getattr(hp, 'intv_mode', 'action'))     # the clean masks need no regime file
    kw['tau_long'] = float(getattr(hp, 'tau_long', 0.95))
    kw['tau_steer'] = float(getattr(hp, 'tau_steer', 0.02))
    rd = getattr(hp, 'regime_dir', None)
    if rd and os.path.isdir(rd):
        kw['regime_dir'] = str(rd)
        kw['regime_action'] = bool(getattr(hp, 'regime_action', False))
    elif rd:
        print(f'[carla_kwargs] WARNING: checkpoint records regime_dir={rd} but '
              f'that directory does not exist. The action will be the 3 raw '
              f'controls, which will NOT match a regime_action model.')

    ns = getattr(hp, 'norm_stats_file', None)
    if ns and os.path.isfile(ns):
        kw['norm_stats_file'] = str(ns)
        # Unused while the file exists (_load_or_build_norm_stats returns
        # early), but forwarded so a rebuild would reproduce the same bounds.
        kw['norm_quantile'] = float(getattr(hp, 'norm_quantile', 0.0))
    elif ns:
        print(f'[carla_kwargs] WARNING: checkpoint records norm_stats_file='
              f'{ns} but that file does not exist. Falling back to the data '
              f'folder default -- GT variable scaling will NOT match training.')
    return kw


# Per-channel std of CarlaDataset output under each chan_norm mode, measured in
# preflight_report.md section V3b. The two modes are far enough apart on the
# diff channel to tell them apart from the data alone, which is the only
# runtime evidence available for a failure that raises nothing.
_CHAN_NORM_SIGNATURE = {
    'asinh': {'rgb': 0.3385, 'diff': 0.2523},
    'std':   {'rgb': 0.3385, 'diff': 0.2785},
    'none':  {'rgb': 0.5239, 'diff': 0.1792},
}


def check_input_normalization(dataset, model, n_frames=256, seed=0):
    """P1.1 -- verify the encoder is being fed what it was trained on.

    A chan_norm mismatch is the one failure in this pipeline that produces no
    exception, no shape error and no warning. Two independent checks:
    the declared mode against the autoencoder's, and the measured per-channel
    std against the signature of each mode.
    """
    print("\n" + "=" * 78)
    print("P1.1  INPUT NORMALIZATION CHECK")
    print("=" * 78)

    ae_norm = getattr(getattr(model.autoencoder, 'hparams', object()), 'chan_norm', None)
    ds_norm = getattr(dataset, 'chan_norm_mode', None)
    print(f"  dataset chan_norm    : {ds_norm!r}")
    print(f"  autoencoder chan_norm: {ae_norm!r}")
    if ae_norm is not None and ds_norm is not None and ae_norm != ds_norm:
        raise SystemExit(
            f"FATAL: chan_norm mismatch -- dataset {ds_norm!r} vs autoencoder "
            f"{ae_norm!r}. This raises nothing at runtime and silently "
            f"produces garbage encodings. Pass chan_norm={ae_norm!r}.")

    ae_c_in = getattr(getattr(model.autoencoder, 'hparams', object()), 'c_in', None)
    ds_c_in = dataset.get_inp_channels()
    print(f"  dataset channels     : {ds_c_in}   autoencoder c_in: {ae_c_in}")
    if ae_c_in is not None and ds_c_in != ae_c_in:
        raise SystemExit(
            f"FATAL: channel mismatch -- dataset {ds_c_in} vs autoencoder "
            f"{ae_c_in}. Check use_diff.")

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(dataset), size=min(n_frames, len(dataset)), replace=False)
    imgs = torch.stack([dataset[int(i)][0].float() for i in idx], dim=0)  # (N,C,H,W)
    stds = imgs.std(dim=(0, 2, 3)).numpy()
    mins = imgs.amin(dim=(0, 2, 3)).numpy()
    maxs = imgs.amax(dim=(0, 2, 3)).numpy()
    names = ['R', 'G', 'B', 'diff'][:len(stds)]
    print(f"\n  measured over {len(idx)} frames:")
    print(f"    {'ch':>6} {'min':>9} {'max':>9} {'std':>9}")
    for n, mn, mx, sd in zip(names, mins, maxs, stds):
        print(f"    {n:>6} {mn:9.4f} {mx:9.4f} {sd:9.4f}")

    if len(stds) == 4:
        rgb = float(np.mean(stds[:3])); diff = float(stds[3])
        print(f"\n    mean RGB std = {rgb:.4f}   diff std = {diff:.4f}   "
              f"ratio = {diff / max(rgb, 1e-9):.3f}x")
        # Distance to every known mode, not just the winner. The diff channel
        # alone does NOT separate 'none' (0.1792) from 'asinh' (0.2523) once
        # split-to-split variation in motion is allowed for; the RGB channels
        # do, because 'none' leaves them at 0.524 while both 'asinh' and 'std'
        # z-norm them to 0.339. Read the RGB column first.
        print(f"\n    {'mode':>7} {'exp RGB':>9} {'exp diff':>9} "
              f"{'d(RGB)':>9} {'d(diff)':>9} {'L1':>9}")
        best, bestd = None, None
        for mode, sig in _CHAN_NORM_SIGNATURE.items():
            drgb, ddiff = abs(rgb - sig['rgb']), abs(diff - sig['diff'])
            d = drgb + ddiff
            mark = '  <- declared' if mode == ds_norm else ''
            print(f"    {mode:>7} {sig['rgb']:9.4f} {sig['diff']:9.4f} "
                  f"{drgb:9.4f} {ddiff:9.4f} {d:9.4f}{mark}")
            if bestd is None or d < bestd:
                best, bestd = mode, d
        rgb_best = min(_CHAN_NORM_SIGNATURE,
                       key=lambda m: abs(rgb - _CHAN_NORM_SIGNATURE[m]['rgb']))
        print(f"\n    closest overall: {best!r};  closest on RGB alone: "
              f"{rgb_best!r} (the discriminating channel)")
        if ds_norm is not None and rgb_best != ds_norm and best != ds_norm:
            print(f"    *** WARNING: measured statistics look like "
                  f"chan_norm={best!r}, not the declared {ds_norm!r}. ***")
        else:
            print(f"    consistent with the declared mode {ds_norm!r}.")
    print("=" * 78)


def check_target_ranges(dataset, causal_var_info):
    """P1.5 -- the continuous MLP heads end in sigmoid, so their targets must
    lie in [0,1]. A negative target is unreachable: the loss then has a floor
    above zero and every continuous R2 computed against it is invalid."""
    print("\n" + "=" * 78)
    print("P1.5  SIGMOID RANGE CHECK (continuous targets must be in [0,1])")
    print("=" * 78)
    lat = dataset.latent_state.float().numpy()
    keys = list(causal_var_info.keys())
    print(f"  {'variable':<20} {'type':<14} {'min':>10} {'max':>10} "
          f"{'mean':>10}  status")
    bad = []
    for i, k in enumerate(keys):
        v = lat[:, i]
        info = causal_var_info[k]
        mn, mx, mu = float(v.min()), float(v.max()), float(v.mean())
        if info.startswith('continuous'):
            if mn < 0.0:
                status = 'NEGATIVE -> UNREACHABLE'
                bad.append((k, mn, mx))
            elif mx > 1.0:
                status = 'ABOVE 1 -> UNREACHABLE'
                bad.append((k, mn, mx))
            else:
                status = 'ok'
        else:
            uniq = np.unique(v)
            status = 'ok' if set(uniq.tolist()) <= {0.0, 1.0} else f'NOT 0/1: {uniq[:5]}'
            if not status.startswith('ok'):
                bad.append((k, mn, mx))
        print(f"  {k:<20} {info:<14} {mn:10.4f} {mx:10.4f} {mu:10.4f}  {status}")
    if bad:
        print("\n  *** " + "!" * 68)
        print("  *** SIGMOID RANGE VIOLATION on "
              f"{len(bad)} variable(s): {[b[0] for b in bad]}")
        print("  *** The sigmoid heads cannot reach these targets. Every")
        print("  *** continuous R2 below is measured against an unreachable")
        print("  *** target and is INVALID.")
        print("  *** " + "!" * 68)
    else:
        print("\n  All continuous targets lie in [0,1] and all categorical "
              "targets are 0/1.")
        print("  CarlaDataset._normalize min-max scales continuous variables "
              "and clips,")
        print("  so this is by construction -- the check confirms it held for "
              "this split.")
    print("=" * 78)
    return bad


def report_split_leakage(dataset, seed=42):
    """P1.6 -- random_split over route-length sequences is near-no-split.

    Adjacent frames within a route are near-duplicates, so a uniformly random
    frame split puts a near-copy of almost every held-out frame in the training
    half. Quantify it: what fraction of held-out frames have a temporal
    neighbour in the training half, and how far apart a route-aware split
    would be.
    """
    print("\n" + "=" * 78)
    print("P1.6  ASSIGNMENT-FIT SPLIT: random frames vs route-aware")
    print("=" * 78)
    n = len(dataset)
    bounds = getattr(dataset, 'seq_boundaries', None)
    idx_map = np.asarray(dataset.indices).astype(np.int64)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).numpy()
    n_train = int(0.9 * n)
    train_pos, test_pos = perm[:n_train], perm[n_train:]
    train_frames = set(idx_map[train_pos].tolist())

    neighbour_hits = sum(
        1 for f in idx_map[test_pos].tolist()
        if (f - 1) in train_frames or (f + 1) in train_frames
    )
    frac = neighbour_hits / max(len(test_pos), 1)
    print(f"  frames                                    : {n}")
    print(f"  random 90/10 split -> held out            : {len(test_pos)}")
    print(f"  held-out frames with an adjacent frame")
    print(f"  (t-1 or t+1) in the TRAIN half            : {neighbour_hits} "
          f"({100 * frac:.2f}%)")

    if bounds:
        starts = np.array([st for st, _ in bounds])
        route_of = np.searchsorted(starts, idx_map, side='right') - 1
        # Size each route by the frames THIS dataset actually holds. Using the
        # full route lengths from seq_boundaries overshoots whenever the
        # dataset is subsampled, and the 90% budget is then spent after a
        # handful of routes.
        present, counts = np.unique(route_of, return_counts=True)
        print(f"  routes represented here                   : {len(present)} "
              f"(median {int(np.median(counts))} frames each)")
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(present))
        cut, acc, held_routes = int(0.9 * n), 0, set()
        for oi in order:
            if acc + int(counts[oi]) <= cut:
                acc += int(counts[oi])
            else:
                held_routes.add(int(present[oi]))
        route_test = np.array([r in held_routes for r in route_of])
        print(f"  route-aware 90/10 split -> held out        : "
              f"{int(route_test.sum())} frames in {len(held_routes)} routes")
        print(f"  held-out frames with an adjacent frame")
        print(f"  in the TRAIN half, route-aware            : 0 (0.00%) "
              f"by construction")
    else:
        print("  (no seq_boundaries on this dataset; route-aware split "
              "not available)")

    print("\n  Interpretation: train_causal_encoder() fits the target")
    print("  assignment on a uniformly random 90/10 frame split. At "
          f"{100 * frac:.1f}% neighbour")
    print("  leakage the held-out half is essentially a copy of the training")
    print("  half, so the R2 matrix that DEFINES the assignment is optimistic.")
    print("  It inflates the assignment fit, not the test numbers in PART 2 --")
    print("  those come from test_indep, a different split entirely. The risk")
    print("  is a target assignment chosen on noise that does not generalize.")
    print("=" * 78)
    return frac

def encode_dataset(model, dataset, batch_size=256, device='cpu'):
    """
    Encode the dataset using the model's encoder.

    Args:
        model: The pre-trained model with an encoder.
        dataset: The dataset to encode.
        batch_size (int): Batch size for encoding.
        device (str): Device to perform encoding on.

    Returns:
        full_dataset: TensorDataset containing encoded inputs and latents.
    """
    loader = data.DataLoader(
        dataset, batch_size=batch_size, drop_last=False, shuffle=False
    )
    all_encs, all_latents = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Encoding dataset"):
            inps, *_, latents = batch
            inps = model.autoencoder.encoder(inps.to(device))
            # random=False: BISCUITNF.encode() otherwise adds N(0, noise_level)
            # to every latent (noise_level=0.02 for this checkpoint). That is a
            # training-time regularizer; leaving it on makes the mapper inputs
            # -- and therefore every number in PART 2 -- nondeterministic.
            encs = model.encode(inps, random=False)
            all_encs.append(encs.cpu())
            all_latents.append(latents)

    all_encs = torch.cat(all_encs, dim=0)
    all_latents = torch.cat(all_latents, dim=0)

    full_dataset = data.TensorDataset(all_encs, all_latents)
    return full_dataset

def carla_route_ids(raw_dataset):
    """Route id per sample, aligned to the rows of the ENCODED dataset.

    encode_dataset() iterates the raw dataset with shuffle=False, so encoded
    row i corresponds to raw sample i, whose global frame number is
    raw_dataset.indices[i]. CarlaDataset.seq_boundaries holds (start, length)
    per route, so a searchsorted on the starts gives the route without ever
    inferring one from frame adjacency.

    Returns (route_ids, frame_ids) or (None, None) if the dataset carries no
    route metadata.
    """
    bounds = getattr(raw_dataset, 'seq_boundaries', None)
    idx = getattr(raw_dataset, 'indices', None)
    if not bounds or idx is None:
        return None, None
    starts = np.asarray([st for st, _ in bounds], dtype=np.int64)
    frames = np.asarray(idx).astype(np.int64)
    route_ids = np.searchsorted(starts, frames, side='right') - 1
    return route_ids, frames


def _same_route_neighbour_leakage(frames, route_ids, train_mask):
    """Fraction of held-out samples whose t-1 or t+1 frame is in the training
    half AND belongs to the same route.

    The same-route condition is what makes this an honest measure. Routes are
    contiguous frame ranges, so the last frame of one route and the first of
    the next differ by 1 in index but are not temporal neighbours at all --
    they are different episodes. Counting those would report phantom leakage
    for a split that has none.
    """
    train_frames = set(frames[train_mask].tolist())
    route_of = {int(f): int(r) for f, r in zip(frames.tolist(), route_ids.tolist())}
    val_f = frames[~train_mask]
    val_r = route_ids[~train_mask]
    hits = 0
    for f, r in zip(val_f.tolist(), val_r.tolist()):
        for nb in (f - 1, f + 1):
            if nb in train_frames and route_of.get(nb, -1) == r:
                hits += 1
                break
    return hits / max(len(val_f), 1), hits


def route_aware_split(route_ids, train_frac=0.9, seed=42):
    """Split sample positions by ROUTE: every frame of a route lands wholly on
    one side. Deterministic given `seed`.

    Routes are visited in a seeded random order and accumulated into train
    until the frame budget is met; the remainder becomes validation. The ratio
    is therefore approximate -- routes are indivisible -- but tracks
    `train_frac` closely when there are many routes.
    """
    routes, counts = np.unique(route_ids, return_counts=True)
    n = len(route_ids)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(routes))

    target = train_frac * n
    acc = 0
    train_routes = set()
    for oi in order:
        if acc >= target:
            break
        train_routes.add(int(routes[oi]))
        acc += int(counts[oi])

    # Both sides must be non-empty. With one route, or when the budget swallows
    # every route, hand the smallest route back to validation.
    if len(train_routes) == len(routes) and len(routes) > 1:
        smallest = int(routes[int(np.argmin(counts))])
        train_routes.discard(smallest)
    if not train_routes and len(routes) > 1:
        train_routes.add(int(routes[int(order[0])]))

    train_mask = np.isin(route_ids, list(train_routes))
    return train_mask, train_routes, routes


def make_assignment_split(n, route_ids, frames, split_mode='route',
                          train_frac=0.9, seed=42):
    """Train/val positions for fitting and scoring the R2 matrix.

    'frame' reproduces the original uniformly-random frame split; 'route'
    keeps whole routes together. Prints the diagnostics for whichever is used
    and, for CARLA, the leakage of the other one alongside so the two are
    directly comparable.
    """
    print("\n" + "=" * 78)
    print(f"ASSIGNMENT-FIT SPLIT  (mode={split_mode!r}, seed={seed}, "
          f"train_frac={train_frac})")
    print("=" * 78)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).numpy()
    n_train = int(train_frac * n)
    frame_mask = np.zeros(n, dtype=bool)
    frame_mask[perm[:n_train]] = True

    if route_ids is None:
        if split_mode == 'route':
            print("  no route metadata on this dataset -- falling back to the "
                  "frame split")
        print(f"  frames: train {int(frame_mask.sum())} / "
              f"val {int((~frame_mask).sum())}")
        print("=" * 78)
        return frame_mask

    frame_leak, frame_hits = _same_route_neighbour_leakage(
        frames, route_ids, frame_mask)

    route_mask, train_routes, all_routes = route_aware_split(
        route_ids, train_frac=train_frac, seed=seed)
    route_leak, route_hits = _same_route_neighbour_leakage(
        frames, route_ids, route_mask)

    n_val_routes = len(all_routes) - len(train_routes)
    print(f"  routes total                : {len(all_routes)}")
    print(f"  {'':28}{'frame split':>16} {'route split':>16}")
    print(f"  {'train routes':<28}{'(mixed)':>16} {len(train_routes):>16}")
    print(f"  {'val routes':<28}{'(mixed)':>16} {n_val_routes:>16}")
    print(f"  {'train frames':<28}{int(frame_mask.sum()):>16} "
          f"{int(route_mask.sum()):>16}")
    print(f"  {'val frames':<28}{int((~frame_mask).sum()):>16} "
          f"{int((~route_mask).sum()):>16}")
    print(f"  {'train fraction':<28}{frame_mask.mean():>16.4f} "
          f"{route_mask.mean():>16.4f}")
    print(f"  {'same-route t+-1 leakage':<28}{100 * frame_leak:>15.2f}% "
          f"{100 * route_leak:>15.2f}%")
    print(f"  {'  (leaked val frames)':<28}{frame_hits:>16} {route_hits:>16}")

    overlap = set(np.unique(route_ids[route_mask]).tolist()) & \
              set(np.unique(route_ids[~route_mask]).tolist())
    assert not overlap, f"route split put these routes on both sides: {overlap}"

    if split_mode == 'route':
        assert route_leak == 0.0, (
            f"route split still leaks {100 * route_leak:.2f}% of held-out "
            f"frames ({route_hits} frames): routes are not contiguous or were "
            f"not separated correctly")
        print("\n  route split verified: no route on both sides, and 0.00% "
              "same-route")
        print("  temporal-neighbour leakage.")
        print("=" * 78)
        return route_mask

    print("\n  using the FRAME split (--mapper_split frame) -- reproduces the "
          "previous")
    print("  behaviour, including the leakage above.")
    print("=" * 78)
    return frame_mask


def train_causal_encoder(model, dataset, device='cuda', num_epochs=100,
                         route_ids=None, frame_ids=None, split_mode='route',
                         seed=42):
    """
    Train the causal encoder to predict causal factors from latent variables.

    Args:
        model: The pre-trained model.
        dataset: The encoded dataset.
        device (str): Device to perform training on.
        route_ids: per-sample CARLA route id, aligned to the rows of `dataset`
            (from carla_route_ids). None -> frame split, as before.
        frame_ids: per-sample global frame number, for the leakage diagnostic.
        split_mode: 'route' (default) keeps whole routes on one side;
            'frame' reproduces the original uniformly-random frame split.
        seed: makes the split deterministic.

    Returns:
        r2_matrix: R^2 matrix of the trained model.
        encoder: Trained causal encoder.
        target_assignment: Target assignment matrix.
        all_encs_mean: Mean of the encodings.
        all_encs_std: Standard deviation of the encodings.
    """
    # Prepare data.
    #
    # This split both FITS the causal encoder and SCORES the R2 matrix that
    # construct_target_assignment then turns into the latent->variable
    # assignment. A uniformly random frame split is close to no split at all
    # here: CARLA frames come in route-length sequences, so ~98% of held-out
    # frames have a t+-1 neighbour in the training half and the R2 that decides
    # the assignment is read off near-duplicates. Splitting by route removes
    # that. data.Subset replaces data.random_split so the positions are ours
    # to choose; .indices is still exposed, which is what the scoring below
    # uses.
    all_encs, all_latents = dataset.tensors
    n = len(dataset)
    if route_ids is not None and len(route_ids) != n:
        print(f"  [split] WARNING: {len(route_ids)} route ids for {n} encoded "
              f"rows -- ignoring route metadata and using the frame split")
        route_ids, frame_ids = None, None

    train_mask = make_assignment_split(
        n, route_ids, frame_ids, split_mode=split_mode, seed=seed)
    train_pos = np.flatnonzero(train_mask)
    test_pos = np.flatnonzero(~train_mask)
    train_dataset = data.Subset(dataset, train_pos.tolist())
    test_dataset = data.Subset(dataset, test_pos.tolist())

    # Set target assignment
    if hasattr(model, 'target_assignment') and model.target_assignment is not None:
        target_assignment = model.target_assignment.clone().to(device)
    else:
        target_assignment = torch.eye(all_encs.shape[-1]).to(device)

    # Train the causal encoder
    encoder, losses = train_network(model, train_dataset, target_assignment,
                                    device, num_epochs=num_epochs)

    # Evaluate the model and compute R^2 matrix
    test_inps, test_labels = all_encs[test_dataset.indices], all_latents[test_dataset.indices]
    test_inps = test_inps.to(device)
    test_labels = test_labels.to(device)
    test_exp_inps, test_exp_labels = prepare_input(
        test_inps, target_assignment, test_labels, flatten_inp=False
    )
    pred_dict = encoder.forward(test_exp_inps.to(device))
    _, _, norm_dists = encoder.calculate_loss_distance(pred_dict, test_exp_labels)

    avg_norm_dists, r2_matrix = log_r2_statistic(
        encoder, pred_dict, test_labels, norm_dists
    )

    return r2_matrix, encoder, target_assignment, losses

def prepare_input(inps, target_assignment, latents, flatten_inp=True):
    # Move inputs and latents to the device of target_assignment
    device = target_assignment.device
    inps = inps.to(device)
    latents = latents.to(device)
    
    ta = target_assignment.detach()[None, :, :].expand(inps.shape[0], -1, -1)
    inps = torch.cat([inps[:, :, None] * ta, ta], dim=-2).permute(0, 2, 1)
    latents = latents[:, None].expand(-1, inps.shape[1], -1)
    if flatten_inp:
        inps = inps.flatten(0, 1)
        latents = latents.flatten(0, 1)
    return inps, latents

def train_network(model, train_dataset, target_assignment, device, num_epochs=100):
    """
    Train the causal encoder network.

    Args:
        model: The pre-trained model.
        train_dataset: The training dataset.
        target_assignment: Target assignment matrix.
        device (str): Device to perform training on.
        num_epochs (int): Number of training epochs.

    Returns:
        encoder: Trained causal encoder.
        losses: Training losses over epochs.
    """
    from models.shared import CausalEncoder
    causal_var_info = model.hparams.causal_var_info
    encoder = CausalEncoder(
        c_hid=256,
        lr=3e-3,
        causal_var_info=causal_var_info,
        single_linear=True,
        c_in=model.hparams.num_latents * 2,
        warmup=0,
    ).float().to(device)

    optimizer = optim.Adam(encoder.parameters(), lr=3e-3)
    train_loader = data.DataLoader(
        train_dataset, batch_size=512, shuffle=True, drop_last=False
    )
    target_assignment = target_assignment.to(device)
    encoder.train()
    losses = []

    for epoch in tqdm(range(num_epochs), desc="Training causal encoder"):
        avg_loss = 0.0
        for inps, latents in train_loader:
            inps = inps.to(device).float()
            latents = latents.to(device).float()
            inps, latents = prepare_input(inps, target_assignment, latents)
            loss = encoder._get_loss([inps, latents], mode=None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            avg_loss += loss.item()
        losses.append(avg_loss / len(train_loader))

    return encoder, losses

def log_r2_statistic(encoder, pred_dict, test_labels, norm_dists):
    """
    Calculate R^2 statistics for the predictions.

    Args:
        encoder: The trained causal encoder.
        pred_dict: Dictionary of model predictions.
        test_labels: Ground truth labels.
        norm_dists: Normalized distances.

    Returns:
        avg_norm_dists: Average normalized distances.
        r2_matrix: R^2 matrix.
    """
    causal_var_info = encoder.hparams.causal_var_info
    avg_pred_dict = OrderedDict()
    for i, var_key in enumerate(causal_var_info):
        var_info = causal_var_info[var_key]
        gt_vals = test_labels[..., i]
        if var_info.startswith('continuous'):
            avg_pred_dict[var_key] = gt_vals.mean(dim=0, keepdim=True).expand(gt_vals.shape[0],)
        elif var_info.startswith('angle'):
            avg_angle = torch.atan2(
                torch.sin(gt_vals).mean(dim=0, keepdim=True),
                torch.cos(gt_vals).mean(dim=0, keepdim=True),
            ).expand(gt_vals.shape[0],)
            avg_angle = torch.where(avg_angle < 0.0, avg_angle + 2 * np.pi, avg_angle)
            avg_pred_dict[var_key] = torch.stack([torch.sin(avg_angle), torch.cos(avg_angle)], dim=-1)
        elif var_info.startswith('categ'):
            gt_vals = gt_vals.long()
            mode = torch.mode(gt_vals, dim=0, keepdim=True).values
            avg_pred_dict[var_key] = F.one_hot(mode, int(var_info.split('_')[-1])).float().expand(gt_vals.shape[0], -1)
        else:
            raise ValueError(f'Unknown variable type: "{var_key}" in R^2 statistics.')

    _, _, avg_norm_dists = encoder.calculate_loss_distance(
        avg_pred_dict, test_labels, keep_sign=True
    )

    r2_matrix = []
    for var_key in causal_var_info:
        ss_res = (norm_dists[var_key] ** 2).mean(dim=0)
        ss_tot = (avg_norm_dists[var_key] ** 2).mean(dim=0, keepdim=True)
        ss_tot = torch.where(ss_tot == 0.0, torch.tensor(1.0), ss_tot)
        r2 = 1 - ss_res / ss_tot
        r2_matrix.append(r2)
    r2_matrix = torch.stack(r2_matrix, dim=-1).cpu().detach().numpy()
    return avg_norm_dists, r2_matrix

def summarize_assignment(ta, r2_matrix, causal_var_info, threshold):
    """Per-variable assignment facts for one threshold.

    'dropped' latents are those assigned to NO variable. A lower threshold
    admits more latents per variable, so any accuracy gain must be read next to
    the latent count -- more inputs alone can improve an MLP without the
    assignment having found anything.
    """
    keys = list(causal_var_info.keys())
    ta_np = ta.detach().cpu().numpy().astype(bool)
    n_lat = ta_np.shape[0]
    per = OrderedDict()
    for j, k in enumerate(keys):
        idxs = np.flatnonzero(ta_np[:, j]).tolist()
        per[k] = {
            'n_latents': len(idxs),
            'latent_indices': idxs,
            'best_r2_any_latent': float(np.asarray(r2_matrix)[:, j].max()),
            'zero': len(idxs) == 0,
            'hogs_majority': len(idxs) > n_lat / 2,
        }
    assigned_any = ta_np.any(axis=1)
    return {
        'threshold': float(threshold),
        'n_latents_total': int(n_lat),
        'n_dropped': int((~assigned_any).sum()),
        'dropped_indices': np.flatnonzero(~assigned_any).tolist(),
        'n_zero_vars': int(sum(v['zero'] for v in per.values())),
        'per_variable': per,
    }


def print_threshold_assignment(summary, causal_var_info):
    s = summary
    print("\n" + "=" * 100)
    print(f"ASSIGNMENT @ threshold={s['threshold']}   "
          f"({s['n_latents_total']} latents total)")
    print("=" * 100)
    print(f"  {'variable':<18}{'#lat':>5}{'%of all':>9}  "
          f"{'latent indices':<30}{'best R2':>9}  flags")
    for k, v in s['per_variable'].items():
        pct = 100.0 * v['n_latents'] / max(s['n_latents_total'], 1)
        idx = ','.join(str(i) for i in v['latent_indices'][:12])
        if len(v['latent_indices']) > 12:
            idx += ',...'
        flags = []
        if v['zero']:
            flags.append('ZERO -> constant predictor')
        if v['hogs_majority']:
            flags.append('*** >50% OF ALL LATENTS ***')
        print(f"  {k:<18}{v['n_latents']:>5}{pct:>8.1f}%  {idx or '-':<30}"
              f"{v['best_r2_any_latent']:>9.4f}  {'; '.join(flags)}")
    print("  " + "-" * 96)
    print(f"  latents assigned to NO variable (dropped): {s['n_dropped']} / "
          f"{s['n_latents_total']}  {s['dropped_indices'][:20]}")
    print(f"  zero-latent variables: {s['n_zero_vars']} / "
          f"{len(causal_var_info)}")
    print("=" * 100)


def construct_target_assignment(r2_matrix, threshold=0.1, environment='ithor'):
    """
    Construct the target assignment matrix based on the R^2 matrix.

    Args:
        r2_matrix: The R^2 matrix.
        threshold (float): Threshold for assigning targets.
        environment (str): The environment ('ithor' or 'gridworld').

    Returns:
        ta: Target assignment matrix.
    """
    r2_matrix = torch.from_numpy(r2_matrix)
    r2_matrix_ = r2_matrix / r2_matrix.abs().max(dim=0, keepdims=True).values.clamp(min=threshold)
    max_values, max_indices = r2_matrix_.max(dim=1, keepdim=True)
    mask = max_values > threshold
    ta = torch.zeros_like(r2_matrix_, dtype=torch.bool)
    ta.scatter_(1, max_indices, mask)

    if environment == 'ithor':
        ta = torch.cat([
            ta[:, :1],
            ta[:, 1:7].sum(dim=-1, keepdims=True),
            ta[:, 7:9],
            ta[:, 9:13].sum(dim=-1, keepdims=True),
            ta[:, 13:],
        ], dim=-1)
    elif environment == 'gridworld':
        ta = torch.cat([
            ta[:, :2].sum(dim=-1, keepdims=True),
            ta[:, 2:4],
            ta[:, 4:6],
            ta[:, 6:7],
            ta[:, 7:8],
        ], dim=-1)
    elif environment == 'carla':
        # All CARLA causal variables are scalars (VAR_INFO is continuous_1 /
        # categ_2 throughout), so there are no multi-dimensional groups to
        # merge and the grouping is the IDENTITY. Stated explicitly rather
        # than falling off the end of the chain, which would look identical
        # but assert nothing. Must stay the exact inverse of the ta_expanded
        # branch in main() and of the CarlaDataset branch in
        # models/shared/callbacks.py.
        n_before = ta.shape[1]
        assert ta.shape[1] == r2_matrix.shape[1], (
            f'carla merge must be the identity, but r2_matrix has '
            f'{r2_matrix.shape[1]} columns and ta has {ta.shape[1]}')
        assert ta.shape[1] == n_before
    else:
        raise ValueError(f"Unknown environment: {environment}")

    return ta

class MLP(nn.Module):
    """
    Multi-Layer Perceptron for causal variable prediction.
    """
    def __init__(self, input_size, output_size, output_type):
        super(MLP, self).__init__()
        self.output_type = output_type
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_size)
        )

    def forward(self, x):
        x = self.layers(x)
        if self.output_type == 'continuous':
            return torch.sigmoid(x)
        elif self.output_type == 'categorical':
            return x

class MultiHeadMLP(nn.Module):
    """
    Multi-Head MLP model for baseline causal variable prediction.
    """
    def __init__(self, input_size, output_sizes, output_types):
        super(MultiHeadMLP, self).__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.heads = nn.ModuleList()
        self.output_types = output_types
        for output_size, output_type in zip(output_sizes, output_types):
            if output_type == 'continuous':
                head = nn.Sequential(
                    nn.Linear(128, output_size),
                    nn.Sigmoid()
                )
            else:
                head = nn.Linear(128, output_size)
            self.heads.append(head)

    def forward(self, x):
        x = self.shared_layers(x)
        outputs = []
        for head in self.heads:
            outputs.append(head(x))
        return outputs

def train_causal_mappers(causal_encoders, optimizers, train_loader, val_loader, ta_expanded, device='cuda', epochs=50):
    """
    Train the causal mappers (MLPs) for each causal variable.
    """
    model_losses = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')

        # Training phase
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            for idx, (model, optimizer) in enumerate(zip(causal_encoders, optimizers)):
                optimizer.zero_grad()
                model_inputs = inputs[:, ta_expanded.T[idx].bool()].float().clone().detach()
                model_targets = targets[:, idx].float().clone().detach()

                if 'categorical' in model.output_type:
                    model_targets = model_targets.long()

                outputs = model(model_inputs)
                if outputs.dim() > 1 and outputs.shape[1] == 1:
                    outputs = outputs.squeeze(1)

                if model.output_type == 'continuous':
                    loss = F.mse_loss(outputs, model_targets)
                else:
                    loss = F.cross_entropy(outputs, model_targets)

                loss.backward()
                optimizer.step()

        # Validation phase
        val_losses = []
        with torch.no_grad():
            for idx, model in enumerate(causal_encoders):
                val_loss = 0.0
                for val_inputs, val_targets in val_loader:
                    val_inputs, val_targets = val_inputs.to(device), val_targets.to(device)
                    val_model_inputs = val_inputs[:, ta_expanded.T[idx].bool()].float().clone().detach()
                    val_model_targets = val_targets[:, idx].float().clone().detach()

                    if 'categorical' in model.output_type:
                        val_model_targets = val_model_targets.long()

                    val_outputs = model(val_model_inputs)
                    if val_outputs.dim() > 1 and val_outputs.shape[1] == 1:
                        val_outputs = val_outputs.squeeze(1)

                    if model.output_type == 'continuous':
                        val_loss += F.mse_loss(val_outputs, val_model_targets).item()
                    else:
                        val_loss += F.cross_entropy(val_outputs, val_model_targets).item()

                val_loss /= len(val_loader)
                val_losses.append(val_loss)

        avg_val_loss = sum(val_losses) / len(val_losses)
        print(f'Epoch {epoch+1}/{epochs} - Val Loss: {avg_val_loss:.4f}')

    return causal_encoders

def evaluate_causal_mappers(causal_encoders, test_dataset, ta_expanded, causal_var_info, output_folder, environment, device='cuda'):
    """
    Evaluate the causal mappers on the test dataset.
    """
    test_loader = data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    all_predictions = []
    all_ground_truths = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        inputs, targets = batch
        inputs = inputs.to(device)

        batch_predictions = []
        for idx, model in enumerate(causal_encoders):
            model.eval()
            model_inputs = inputs[:, ta_expanded.T[idx].bool()].float().clone().detach()
            with torch.no_grad():
                outputs = model(model_inputs)
                if outputs.dim() > 1 and outputs.shape[1] == 1:
                    outputs = outputs.squeeze(1)
                if 'categorical' in model.output_type:
                    outputs = outputs.argmax(dim=-1)
                batch_predictions.append(outputs.cpu().numpy())

        all_predictions.append(np.column_stack(batch_predictions))
        all_ground_truths.append(targets.cpu().numpy())

    # Convert lists to arrays
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_ground_truths = np.concatenate(all_ground_truths, axis=0)

    # Calculate MAE
    mae = np.mean(np.abs(all_predictions - all_ground_truths), axis=0)
    dimensions = np.arange(len(mae))

    # Plot MAE
    plt.figure(figsize=(10, 5))
    plt.bar(dimensions, mae, tick_label=dimensions)
    plt.xlabel('Dimension')
    plt.ylabel('Mean Absolute Error')
    plt.title(f'MAE for Each Dimension - {environment}')
    plt.xticks(dimensions, causal_var_info.keys(), rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'causal_mappers_mae_{environment}.png'))
    plt.close()

    return all_predictions, all_ground_truths

def train_multi_head_model(model, train_loader, val_loader, causal_var_info, device='cuda', epochs=50):
    """
    Train the multi-head MLP baseline model.
    """
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.to(device)
    model_losses = {'train_loss': [], 'val_loss': []}

    keys = list(causal_var_info.keys())
    output_types = ['continuous' if 'continuous' in causal_var_info[key] else 'categorical' for key in keys]

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} (Training)', leave=False)
        for inputs, targets in train_pbar:
            inputs, targets = inputs.to(device).float(), targets.to(device).float()
            optimizer.zero_grad()
            outputs = model(inputs)

            loss = 0
            for idx, output in enumerate(outputs):
                target = targets[:, idx]
                if output_types[idx] == 'continuous':
                    loss += F.mse_loss(output.squeeze(), target)
                else:
                    loss += F.cross_entropy(output, target.long())

            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_pbar.set_postfix(train_loss=loss.item())
        train_pbar.close()

        train_loss /= len(train_loader)
        model_losses['train_loss'].append(train_loss)

        model.eval()
        val_loss = 0.0
        val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} (Validation)', leave=False)
        with torch.no_grad():
            for inputs, targets in val_pbar:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)

                loss = 0
                for idx, output in enumerate(outputs):
                    target = targets[:, idx]
                    if output_types[idx] == 'continuous':
                        loss += F.mse_loss(output.squeeze(), target)
                    else:
                        loss += F.cross_entropy(output, target.long())
                val_loss += loss.item()
                val_pbar.set_postfix(val_loss=loss.item())
        val_pbar.close()

        val_loss /= len(val_loader)
        model_losses['val_loss'].append(val_loss)

        print(f'Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

    return model_losses

def evaluate_baseline_model(model, dataset, causal_var_info, output_folder, environment, device='cuda'):
    """
    Evaluate the baseline model on the test dataset.
    """
    model = model.to(device)
    model.eval()

    all_predictions = []
    all_ground_truths = []
    dataloader = data.DataLoader(dataset, batch_size=512, shuffle=False)

    keys = list(causal_var_info.keys())
    output_types = ['continuous' if 'continuous' in causal_var_info[key] else 'categorical' for key in keys]

    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Evaluating Baseline Model"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            batch_predictions = []
            for idx, output in enumerate(outputs):
                if output_types[idx] == 'continuous':
                    batch_predictions.append(output.squeeze().cpu().numpy())
                else:
                    batch_predictions.append(output.argmax(dim=-1).cpu().numpy())

            all_predictions.append(np.column_stack(batch_predictions))
            all_ground_truths.append(targets.cpu().numpy())

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_ground_truths = np.concatenate(all_ground_truths, axis=0)

    # Calculate MAE
    mae = np.mean(np.abs(all_predictions - all_ground_truths), axis=0)

    # Plot MAE
    dimensions = np.arange(len(mae))
    plt.figure(figsize=(10, 5))
    plt.bar(dimensions, mae, tick_label=dimensions)
    plt.xlabel('Dimension')
    plt.ylabel('Mean Absolute Error')
    plt.title(f'MAE for Each Dimension - Baseline Model ({environment})')
    plt.xticks(dimensions, causal_var_info.keys(), rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'baseline_model_mae_{environment}.png'))
    plt.close()

    return all_predictions, all_ground_truths


# =========================================================================
# PART 2 -- same-step evaluation reporting (z^t -> C^t)
# =========================================================================

def per_variable_metrics(preds, gts, causal_var_info, norm_stats=None):
    """Per-variable test metrics.

    Continuous variables are reported as R2 (scale free) and RMSE in ORIGINAL
    units: CarlaDataset min-max scales them into [0,1], so undoing it is a
    multiply by (hi - lo) from the same norm_stats the dataset used.

    Categorical variables get accuracy, balanced accuracy and the accuracy of
    the constant all-majority predictor. Raw accuracy alone is misleading here
    -- light_red / light_present / lead_present / junction are imbalanced, and
    a constant predictor scores well on all four.
    """
    out = OrderedDict()
    for i, (k, info) in enumerate(causal_var_info.items()):
        p = np.asarray(preds[:, i]).astype(np.float64)
        g = np.asarray(gts[:, i]).astype(np.float64)
        m = {'type': 'continuous' if info.startswith('continuous') else 'categorical'}
        if m['type'] == 'continuous':
            ss_res = float(((g - p) ** 2).sum())
            ss_tot = float(((g - g.mean()) ** 2).sum())
            m['r2'] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')
            rmse_n = float(np.sqrt(((g - p) ** 2).mean()))
            m['rmse_norm'] = rmse_n
            lo, hi = (norm_stats or {}).get(k, [0.0, 1.0])
            m['scale'] = float(hi) - float(lo)
            m['rmse_orig'] = rmse_n * m['scale']
            m['lo'], m['hi'] = float(lo), float(hi)
        else:
            gi = g.astype(int); pi = p.astype(int)
            m['acc'] = float((gi == pi).mean())
            classes = np.unique(gi)
            recalls = [float((pi[gi == c] == c).mean()) for c in classes if (gi == c).sum() > 0]
            m['balanced_acc'] = float(np.mean(recalls)) if recalls else float('nan')
            counts = np.array([(gi == c).sum() for c in classes], dtype=np.float64)
            m['majority_acc'] = float(counts.max() / counts.sum())
            m['majority_class'] = int(classes[int(counts.argmax())])
            m['pos_rate'] = float((gi == 1).mean())
        out[k] = m
    return out


UNITS = {
    'ego_speed': 'm/s', 'ego_yaw_rate': 'deg/s', 'lead_gap': 'm',
    'lead_rel_speed': 'm/s', 'obstacle_gap': 'm',
}


def print_metrics_table(title, metrics, ta_expanded, causal_var_info):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(f"  {'variable':<17}{'lat':>4}  {'R2':>8} {'RMSE(norm)':>11} "
          f"{'RMSE(orig)':>12}  unit")
    print("  " + "-" * 96)
    for i, (k, m) in enumerate(metrics.items()):
        n_lat = int(ta_expanded[:, i].sum().item())
        zero = '  <- 0 latents: constant predictor' if n_lat == 0 else ''
        if m['type'] == 'continuous':
            print(f"  {k:<17}{n_lat:>4}  {m['r2']:8.4f} {m['rmse_norm']:11.4f} "
                  f"{m['rmse_orig']:12.4f}  {UNITS.get(k, '')} "
                  f"(range {m['lo']:.2f}..{m['hi']:.2f}){zero}")
    print("  " + "-" * 96)
    print(f"  {'variable':<17}{'lat':>4}  {'acc':>8} {'bal_acc':>11} "
          f"{'majority':>12}  {'lift':>7}  pos_rate")
    print("  " + "-" * 96)
    for i, (k, m) in enumerate(metrics.items()):
        n_lat = int(ta_expanded[:, i].sum().item())
        if m['type'] == 'categorical':
            lift = m['acc'] - m['majority_acc']
            flag = '' if lift > 0.01 else '   <- no better than constant'
            if n_lat == 0:
                flag = '   <- 0 latents assigned'
            print(f"  {k:<17}{n_lat:>4}  {m['acc']:8.4f} "
                  f"{m['balanced_acc']:11.4f} {m['majority_acc']:12.4f}  "
                  f"{lift:+7.4f}  {m['pos_rate']:.4f}{flag}")
    print("=" * 100)


def print_bisection(masked, baseline, ta_expanded, causal_var_info,
                    r2_good=0.30, bal_good=0.60):
    """The critical comparison: masked per-variable MLPs (assignment-selected
    latents) against MultiHeadMLP on ALL latents with no masking.

      baseline good, masked bad -> the information IS in z; the target
                                   assignment is what is losing it.
      both bad                  -> the information is not in z at all
                                   (autoencoder capacity / observability).
      both good                 -> assignment is fine for this variable.
    """
    print("\n" + "=" * 100)
    print("CRITICAL COMPARISON -- masked per-variable MLP  vs  MultiHeadMLP "
          "(all latents, no masking)")
    print("=" * 100)
    print(f"  {'variable':<17}{'lat':>4}  {'metric':<10} {'masked':>9} "
          f"{'baseline':>9} {'delta':>9}   verdict")
    print("  " + "-" * 96)
    verdicts = OrderedDict()
    cats = OrderedDict()
    for i, (k, mm) in enumerate(masked.items()):
        bm = baseline[k]
        n_lat = int(ta_expanded[:, i].sum().item())
        if mm['type'] == 'continuous':
            met, mv, bv, good = 'R2', mm['r2'], bm['r2'], r2_good
        else:
            met, mv, bv, good = 'bal_acc', mm['balanced_acc'], bm['balanced_acc'], bal_good
        m_ok, b_ok = mv >= good, bv >= good
        if n_lat == 0:
            # construct_target_assignment gave this variable no latent at all,
            # so the masked MLP has a zero-width input and can only emit a
            # constant. The masked column is a floor, not a measurement, and
            # the baseline alone decides whether the information exists.
            if b_ok:
                v, cat = 'NO LATENTS ASSIGNED -> info in z, assignment wrong', 'assignment'
            else:
                v, cat = 'NO LATENTS ASSIGNED + info not in z', 'representation'
        elif b_ok and not m_ok:
            v, cat = 'INFO IN z, ASSIGNMENT WRONG', 'assignment'
        elif not b_ok and not m_ok:
            v, cat = 'INFO NOT IN z (AE/observability)', 'representation'
        elif m_ok and b_ok:
            v, cat = 'both good', 'both_good'
        else:
            v, cat = 'masked > baseline (odd; check)', 'odd'
        verdicts[k] = v
        cats[k] = cat
        print(f"  {k:<17}{n_lat:>4}  {met:<10} {mv:9.4f} {bv:9.4f} "
              f"{bv - mv:+9.4f}   {v}")
    print("  " + "-" * 96)
    print(f"  thresholds: continuous R2 >= {r2_good}, "
          f"categorical balanced accuracy >= {bal_good}")
    n_zero = sum(1 for i, k in enumerate(masked)
                 if int(ta_expanded[:, i].sum().item()) == 0)
    n_assign = sum(1 for c in cats.values() if c == 'assignment')
    n_absent = sum(1 for c in cats.values() if c == 'representation')
    n_good = sum(1 for c in cats.values() if c == 'both_good')
    n_odd = sum(1 for c in cats.values() if c == 'odd')
    total = len(cats)
    print(f"\n  SUMMARY over {total} variables: "
          f"{n_assign} blame the assignment, {n_absent} blame the "
          f"representation,")
    print(f"           {n_good} are fine, {n_odd} masked-beats-baseline "
          f"(inspect: usually the baseline underfitting a rare class).")
    if n_zero:
        print(f"  {n_zero} variable(s) were assigned ZERO latents -- their "
              f"masked MLP is a constant predictor")
        print(f"  by construction, so their masked column above is a floor, "
              f"not a measurement.")
    print("=" * 100)
    return verdicts, cats


ACTION_RESPONSIVE = ('ego_speed', 'ego_yaw_rate')


def _score_of(m):
    """One comparable number per variable: R2 for continuous, balanced accuracy
    for categorical. Balanced accuracy, not raw accuracy -- light_red,
    light_present, lead_present and junction are imbalanced enough that a
    constant predictor scores well on raw accuracy."""
    return m['r2'] if m['type'] == 'continuous' else m['balanced_acc']


def _mean_score(metrics):
    v = [_score_of(m) for m in metrics.values()]
    v = [x for x in v if x == x]      # drop NaN
    return float(np.mean(v)) if v else float('nan')


def print_threshold_sweep_table(sweep, baseline_metrics, causal_var_info):
    """Threshold sweep, with the latent count printed beside every score.

    A lower threshold admits more latents per variable, so a score can improve
    simply because the MLP got more inputs rather than because the assignment
    found real structure. The two numbers are therefore never shown apart.
    """
    if not sweep:
        return
    keys = list(causal_var_info.keys())
    act = [k for k in keys if k in ACTION_RESPONSIVE]
    world = [k for k in keys if k not in ACTION_RESPONSIVE]

    print("\n" + "=" * 118)
    print("THRESHOLD SWEEP -- score is R2 (continuous) or balanced accuracy "
          "(categorical); 'n' is latents assigned")
    print("=" * 118)
    for group, title in ((act, 'ACTION-RESPONSIVE (interaction mask fires)'),
                         (world, 'WORLD-STATE (interaction pattern identically zero)')):
        if not group:
            continue
        print(f"\n  {title}")
        head = ''.join(f'{k[:11]:>15}' for k in group)
        print(f"  {'threshold':<12}{head}{'mean':>9}{'dropped':>9}{'zero':>6}")
        print("  " + "-" * 114)
        for thr, d in sweep.items():
            cells = ''
            for k in group:
                n = d['assignment']['per_variable'][k]['n_latents']
                cells += f"{_score_of(d['masked'][k]):>10.3f}/{n:<4}"
            gm = [_score_of(d['masked'][k]) for k in group]
            gm = float(np.mean([x for x in gm if x == x]))
            print(f"  {thr:<12}{cells}{gm:>9.3f}"
                  f"{d['assignment']['n_dropped']:>9}"
                  f"{d['assignment']['n_zero_vars']:>6}")
        bl = ''.join(f"{_score_of(baseline_metrics[k]):>10.3f}/all " for k in group)
        gm = [_score_of(baseline_metrics[k]) for k in group]
        gm = float(np.mean([x for x in gm if x == x]))
        print("  " + "-" * 114)
        print(f"  {'BASELINE':<12}{bl}{gm:>9.3f}{'-':>9}{'-':>6}")

    print("\n  " + "-" * 114)
    beats = []
    for thr, d in sweep.items():
        n_better = sum(1 for k in keys
                       if _score_of(d['masked'][k]) > _score_of(baseline_metrics[k]) + 1e-9)
        beats.append((thr, n_better))
        hogs = [k for k in keys
                if d['assignment']['per_variable'][k]['hogs_majority']]
        if hogs:
            print(f"  threshold {thr}: *** {hogs} assigned MORE THAN HALF of all "
                  f"latents -- barely a mask ***")
    print("\n  variables where the masked mapper beats the dense baseline:")
    for thr, n in beats:
        print(f"    threshold {thr:<8}: {n} / {len(keys)}")
    if all(n == 0 for _, n in beats):
        print("\n  At EVERY threshold the dense MultiHeadMLP matches or beats the")
        print("  masked mappers on every variable. The target assignment is")
        print("  adding nothing: masking latents only removes information.")
    print("=" * 118)


def print_assignment_report(ta, r2_matrix, causal_var_info, split_mode=''):
    """Items 7-8: what construct_target_assignment actually handed each
    variable, and how many variables it handed nothing.

    A variable with zero latents cannot be predicted by its masked MLP at all
    -- the input is zero-width and the head can only emit a constant. Its later
    'bad' score is then a property of the assignment, not of the
    representation, and the bisection cannot tell those apart. Hence the count.
    """
    keys = list(causal_var_info.keys())
    R = np.asarray(r2_matrix)
    ta_np = ta.detach().cpu().numpy().astype(bool)
    print("\n" + "=" * 96)
    print(f"TARGET ASSIGNMENT  (threshold=0.1, split={split_mode!r})   "
          f"ta shape {tuple(ta_np.shape)}")
    print("=" * 96)
    print(f"  {'variable':<18}{'#lat':>5}  {'latent indices':<26}"
          f"{'best R2 (all latents)':>22}   zero?")
    print("  " + "-" * 92)
    n_zero = 0
    for j, k in enumerate(keys):
        idxs = np.flatnonzero(ta_np[:, j]).tolist()
        best = float(R[:, j].max()) if R.shape[0] else float('nan')
        best_at = int(np.argmax(R[:, j])) if R.shape[0] else -1
        zero = len(idxs) == 0
        n_zero += int(zero)
        idx_s = ','.join(str(i) for i in idxs) if idxs else '-'
        print(f"  {k:<18}{len(idxs):>5}  {idx_s:<26}"
              f"{best:>15.4f} @L{best_at:<3}   {'YES' if zero else ''}")
    print("  " + "-" * 92)
    print(f"  zero-latent variables: {n_zero} / {len(keys)}")
    print("=" * 96)
    return n_zero


def print_r2_matrix(r2_matrix, causal_var_info, ta, output_folder, environment,
                    tag=''):
    """The full (latent blocks x variables) R2 matrix, plus the off-diagonal
    structure it implies.

    Tests the stated prediction: world-state variables are causally upstream of
    the action, so they should mix into the SAME latents as the ego variables
    rather than mixing unstructured.
    """
    keys = list(causal_var_info.keys())
    R = np.asarray(r2_matrix)
    print("\n" + "=" * 100)
    print(f"R2 MATRIX  (rows = latent blocks, cols = causal variables)  "
          f"shape {R.shape}")
    print("=" * 100)
    print("  NOTE: BISCUITNF exposes no target_assignment, so train_causal_encoder")
    print("  falls back to eye(num_latents): rows are INDIVIDUAL LATENTS, and the")
    print(f"  matrix is {R.shape[0]}x{R.shape[1]}, not 9x9.")
    hdr = ' '.join(f'{k[:9]:>9}' for k in keys)
    print(f"\n  {'block':>6} {hdr}   argmax")
    for b in range(R.shape[0]):
        row = ' '.join(f'{R[b, j]:9.3f}' for j in range(R.shape[1]))
        j = int(np.argmax(R[b]))
        star = keys[j] if R[b, j] > 0.1 else '-'
        print(f"  {b:>6} {row}   {star}")
    print("\n  per-variable max over blocks:")
    for j, k in enumerate(keys):
        b = int(np.argmax(R[:, j]))
        n_assigned = int(ta[:, j].sum().item())
        print(f"    {k:<18} max R2 {R[b, j]:6.3f} at block {b:>3}   "
              f"latents assigned by ta: {n_assigned}")

    ego = [j for j, k in enumerate(keys) if k in ('ego_speed', 'ego_yaw_rate')]
    world = [j for j in range(len(keys)) if j not in ego]
    Rc = np.clip(R, 0.0, None)
    denom = Rc.sum(axis=0, keepdims=True)
    P = Rc / np.where(denom > 0, denom, 1.0)   # each variable's load over blocks

    def overlap(a, b):
        return float(np.minimum(P[:, a], P[:, b]).sum())   # 0..1 shared mass

    ew = [overlap(a, b) for a in ego for b in world]
    ww = [overlap(world[x], world[y])
          for x in range(len(world)) for y in range(x + 1, len(world))]
    ee = [overlap(ego[x], ego[y])
          for x in range(len(ego)) for y in range(x + 1, len(ego))]
    print("\n  LATENT-SHARING (overlap of normalized R2 mass over blocks; "
          "1.0 = identical loading)")
    print(f"    ego <-> world   mean {np.mean(ew):.3f}  "
          f"(n={len(ew)})" if ew else "    ego <-> world   n/a")
    print(f"    world <-> world mean {np.mean(ww):.3f}  "
          f"(n={len(ww)})" if ww else "    world <-> world n/a")
    print(f"    ego <-> ego     mean {np.mean(ee):.3f}  "
          f"(n={len(ee)})" if ee else "    ego <-> ego     n/a")
    if ew and ww:
        if np.mean(ew) > np.mean(ww) * 1.15:
            print("\n    -> Ego-world sharing EXCEEDS world-world sharing: "
                  "consistent with the")
            print("       prediction that world variables mix specifically "
                  "into the ego latents.")
        elif np.mean(ww) > np.mean(ew) * 1.15:
            print("\n    -> World-world sharing exceeds ego-world: the mixing "
                  "is NOT specifically")
            print("       into ego latents; world variables mostly share "
                  "latents with each other.")
        else:
            print("\n    -> Ego-world and world-world sharing are comparable: "
                  "the mixing looks")
            print("       UNSTRUCTURED, which does not support the "
                  "causal-upstream prediction.")
    print("=" * 100)

    np.save(os.path.join(output_folder,
            f'r2_matrix_full_{environment}{tag}.npy'), R)
    try:
        fig, ax = plt.subplots(figsize=(9, max(4, 0.3 * R.shape[0])), dpi=150)
        im = ax.imshow(R, aspect='auto', vmin=0.0, vmax=1.0, cmap='cividis')
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=45, ha='right')
        ax.set_ylabel('latent block')
        ax.set_title(f'R2: latent blocks x causal variables {tag}')
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(os.path.join(output_folder,
                    f'r2_matrix_{environment}{tag}.png'))
        plt.close(fig)
    except Exception as e:
        print(f"  (heatmap skipped: {e})")


def infer_single_sample(latents, causal_encoders, target_assignment, mean, std, device='cpu'):
    """
    Perform inference on a single input sample using trained causal encoders.

    Args:
        latents: The latent representation (batched) to use as input.
        causal_encoders: List of trained causal encoders.
        target_assignment: Target assignment matrix.
        mean: Mean used for normalization.
        std: Standard deviation used for normalization.
        device: Device to perform inference on.

    Returns:
        causal_outputs: Dictionary containing predictions for each encoder.
    """
    latents = (latents - mean) / std
    latents = latents.to(device).float()

    causal_outputs = {}

    for idx, model in enumerate(causal_encoders):
        model.eval()


        model_inputs = latents[:, target_assignment.T[idx].bool()].clone().detach()

        with torch.no_grad():
            output = model(model_inputs)

        if output.dim() == 2 and output.shape[1] == 1:
            output = output.squeeze(1)

        causal_outputs[f'model_{idx}'] = output.cpu().numpy()

    return causal_outputs



class CausalMappers:
    def __init__(self, causal_encoders, target_assignment, mean, std, device='cpu'):
        self.causal_encoders = [encoder.to(device) for encoder in causal_encoders]
        self.target_assignment = target_assignment.to(device)
        self.mean = mean.to(device)
        self.std = std.to(device)
        self.device = device

    def __call__(self, latents):
        res = infer_single_sample(latents, self.causal_encoders, self.target_assignment, self.mean, self.std, device=self.device)

        batch_size = latents.shape[0]
        result_list = [[] for _ in range(batch_size)]

        for idx in range(len(self.causal_encoders)):
            model_output = torch.tensor(res[f'model_{idx}'])
            for i in range(batch_size):
                if model_output.dim() > 1 and model_output.shape[1] > 1:
                    result_list[i].append(model_output[i].argmax(-1).item())
                else:
                    result_list[i].append(model_output[i].item())

        return result_list

def main():
    set_seed()

    args = parse_arguments()
    environment = args.environment

    if args.data_folder is None:
        if environment == 'ithor':
            data_folder = 'data/ithor/'
        elif environment == 'gridworld':
            data_folder = 'data/gridworld/'
        elif environment == 'carla':
            data_folder = 'data/carla_v3'
        else:
            raise ValueError(f"--data_folder is required for {environment}")
    else:
        data_folder = args.data_folder

    if args.model_path is None:
        if environment == 'ithor':
            model_path = 'pretrained_models/ithor_biscuit.ckpt'
        elif environment == 'gridworld':
            model_path = 'pretrained_models/gridworld_biscuit.ckpt'
        else:
            raise ValueError(f"--model_path is required for {environment}")
    else:
        model_path = args.model_path

    if args.autoencoder_path is None:
        if environment == 'ithor':
            autoencoder_path = 'pretrained_models/AE_iTHOR/AE_40l_64hid.ckpt'
        elif environment == 'gridworld':
            autoencoder_path = 'pretrained_models/AE_gridworld/AE_40l_64hid.ckpt'
        else:
            # carla: the BISCUIT-NF checkpoint already records the absolute
            # path of the AE it was trained against. Overriding it would be a
            # way to silently evaluate against the wrong encoder.
            autoencoder_path = None
    else:
        autoencoder_path = args.autoencoder_path

    if args.output_folder is None:
        output_folder = f'causal_mappers_outputs_{environment}/'
    else:
        output_folder = args.output_folder

    subsample_percentage = args.subsample_percentage
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    os.makedirs(output_folder, exist_ok=True)

    model = load_model(model_path, autoencoder_path, device)

    # -------------------- Training and Validation Data Preparation --------------------

    subsample_str = f"subsample_{subsample_percentage}"
    # The cached TensorDataset holds (encodings, TARGETS). The encodings do not
    # depend on --gt_subset but the targets do, so the subset has to be part of
    # the key: without it a cached 10-variable file would be handed to a
    # 2-variable run and every column would be scored against the wrong
    # variable, silently.
    gt_str = ('_gt' + '-'.join(args.gt_subset)) if args.gt_subset else ''
    encoded_train_dataset_path = os.path.join(output_folder, f'encoded_train_dataset_{subsample_str}{gt_str}_{environment}.pt')
    normalization_stats_path = os.path.join(output_folder, f'normalization_stats_{subsample_str}{gt_str}_{environment}.pt')

    # CarlaDataset construction is cheap (it memmaps images lazily and reads
    # only the meta npz), so build it unconditionally: the PART 1 checks and
    # the original-unit rescaling in PART 2 both need the raw dataset, and
    # skipping them whenever an encoding cache happens to exist would mean the
    # normalization check silently stops running.
    carla_kwargs = carla_kwargs_from_model(model) if environment == 'carla' else None
    if environment == 'carla' and args.gt_subset:
        # Targets only. The model, its latents and the encodings are untouched;
        # this changes which columns of latent_state the mapper is asked to
        # predict, so the R2 matrix narrows to [num_latents x len(gt_subset)].
        missing = [k for k in args.gt_subset
                   if k not in model.hparams.causal_var_info]
        if missing:
            print(f"[gt_subset] NOTE: {missing} were not in the model's own "
                  f"variable set. That is allowed -- the latents do not depend "
                  f"on the target list -- but the model was never trained with "
                  f"an intervention pattern for them.")
        carla_kwargs['causal_subset'] = list(args.gt_subset)

    fit_raw = None
    norm_stats = None
    if environment == 'carla':
        fit_raw = load_dataset(environment, data_folder, split=args.fit_split,
                               subsample_percentage=subsample_percentage,
                               carla_kwargs=carla_kwargs)
        if args.gt_subset:
            # Take the variable dict from the DATASET, not the checkpoint: it is
            # built in keys_causal order, which is exactly the column order of
            # latent_state. Deriving it any other way risks silently scoring
            # variable i against column j. Overwriting the hparam propagates the
            # narrowed set to every consumer at once -- train_network's
            # CausalEncoder, the R2 statistics, and the reporting.
            model.hparams.causal_var_info = fit_raw.get_causal_var_info()
            print(f"[gt_subset] mapper targets restricted to "
                  f"{list(model.hparams.causal_var_info.keys())}")
        norm_stats = getattr(fit_raw, 'norm_stats', None)
        check_input_normalization(fit_raw, model)
        check_target_ranges(fit_raw, model.hparams.causal_var_info)
        report_split_leakage(fit_raw)

    if os.path.exists(encoded_train_dataset_path) and os.path.exists(normalization_stats_path):
        print(f"Loading encoded train dataset from {encoded_train_dataset_path}")
        encoded_dataset = torch.load(encoded_train_dataset_path)
        normalization_stats = torch.load(normalization_stats_path)
        all_encs_mean = normalization_stats['mean']
        all_encs_std = normalization_stats['std']
    else:
        train_dataset_raw = fit_raw if fit_raw is not None else load_dataset(
            environment, data_folder, split=args.fit_split,
            subsample_percentage=subsample_percentage)
        encoded_dataset = encode_dataset(
            model,
            train_dataset_raw,
            device=device
        )
        torch.save(encoded_dataset, encoded_train_dataset_path)

        train_encs, train_latents = encoded_dataset.tensors
        all_encs_mean = train_encs.mean(dim=0, keepdim=True)
        all_encs_std = train_encs.std(dim=0, keepdim=True).clamp(min=1e-2)

        torch.save({'mean': all_encs_mean, 'std': all_encs_std}, normalization_stats_path)

    train_encs, train_latents = encoded_dataset.tensors
    train_encs = (train_encs - all_encs_mean) / all_encs_std
    encoded_dataset = data.TensorDataset(train_encs, train_latents)

    train_size = int(0.8 * len(encoded_dataset))
    val_size = len(encoded_dataset) - train_size
    train_dataset, val_dataset = data.random_split(
        encoded_dataset, lengths=[train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = data.DataLoader(train_dataset, batch_size=512, shuffle=True, drop_last=False)
    val_loader = data.DataLoader(val_dataset, batch_size=512, shuffle=False, drop_last=False)

    # -------------------- Train Causal Encoder and Compute R^2 Matrix --------------------

    # Route metadata for the assignment-fit split. carla_route_ids works off
    # seq_boundaries (boundaries_start / boundaries_len) on the raw dataset,
    # aligned to the encoded rows by construction: encode_dataset iterates with
    # shuffle=False.
    route_ids, frame_ids = (carla_route_ids(fit_raw)
                            if fit_raw is not None else (None, None))
    r2_matrix, encoder, target_assignment, losses = train_causal_encoder(
        model, encoded_dataset, device, num_epochs=args.encoder_epochs,
        route_ids=route_ids, frame_ids=frame_ids,
        split_mode=args.mapper_split, seed=42)

    np.save(os.path.join(output_folder, f'r2_matrix_{environment}.npy'), r2_matrix)
    torch.save(target_assignment, os.path.join(output_folder, f'target_assignment_{environment}.pt'))

    ta = construct_target_assignment(r2_matrix, environment=environment)

    if environment == 'carla':
        print_r2_matrix(r2_matrix, model.hparams.causal_var_info, ta,
                        output_folder, environment)
        n_zero_assign = print_assignment_report(
            ta, r2_matrix, model.hparams.causal_var_info,
            split_mode=args.mapper_split)

    # -------------------- Prepare Causal Mappers --------------------

    causal_var_info = model.hparams.causal_var_info
    if environment == 'ithor':
        ta_expanded = torch.cat([
            ta[:, :1].repeat(1, 1),
            ta[:, 1:2].repeat(1, 6),
            ta[:, 2:4].repeat(1, 1),
            ta[:, 4:5].repeat(1, 4),
            ta[:, 5:].repeat(1, 1)
        ], dim=1)
    elif environment == 'gridworld':
        ta_expanded = torch.cat([ta[:, 0:1], ta], dim=1)
    elif environment == 'carla':
        # Identity, and it must be the exact inverse of the carla branch in
        # construct_target_assignment: one column per causal variable, no
        # expansion. Asserted rather than trusted -- if either side ever gains
        # a real merge, a silent shape agreement here would misroute every
        # latent to the wrong variable and still run.
        ta_expanded = ta
        assert ta_expanded.shape == ta.shape, (
            f'carla ta_expanded must be the identity: {ta_expanded.shape} '
            f'!= {ta.shape}')
        assert ta_expanded.shape[1] == len(causal_var_info), (
            f'ta_expanded has {ta_expanded.shape[1]} columns but there are '
            f'{len(causal_var_info)} causal variables')
        assert torch.equal(ta_expanded, ta), (
            'carla ta_expanded must be ta unchanged (identity merge)')
        print(f"[P1.3] ta_expanded identity verified: shape {tuple(ta.shape)} "
              f"= (latent blocks x {len(causal_var_info)} variables)")
    else:
        raise ValueError(f"Unknown environment: {environment}")

    # ---------------- Test data, prepared ONCE ----------------
    # Hoisted above the threshold loop: encoding the evaluation split is the
    # expensive step and does not depend on the assignment.
    encoded_test_dataset_path = os.path.join(output_folder, f'encoded_test_dataset{gt_str}_{environment}.pt')
    # P1.4: pass split='test' rather than reaching for 'test_indep' directly,
    # so the documented CarlaDataset fallback is exercised and printed.
    test_raw = None
    if environment == 'carla':
        test_raw = load_dataset(environment, data_folder, split='test',
                                subsample_percentage=args.test_subsample,
                                carla_kwargs=carla_kwargs)
        if norm_stats is None:
            norm_stats = getattr(test_raw, 'norm_stats', None)
        check_target_ranges(test_raw, model.hparams.causal_var_info)
    if os.path.exists(encoded_test_dataset_path):
        print(f"Loading encoded test dataset from {encoded_test_dataset_path}")
        encoded_test_dataset = torch.load(encoded_test_dataset_path)
    else:
        test_dataset_raw = test_raw if test_raw is not None else load_dataset(
            environment, data_folder, split='test',
            subsample_percentage=args.test_subsample)
        encoded_test_dataset = encode_dataset(model, test_dataset_raw, device=device)
        torch.save(encoded_test_dataset, encoded_test_dataset_path)

    test_encs, test_latents = encoded_test_dataset.tensors
    test_encs = (test_encs - all_encs_mean) / all_encs_std
    encoded_test_dataset = data.TensorDataset(test_encs, test_latents)

    # ---------------- Dense control, trained ONCE ----------------
    # MultiHeadMLP sees every latent and uses no assignment, so it is identical
    # at every threshold. Training it once keeps the comparison honest and the
    # sweep affordable.
    input_size = train_encs.shape[1]
    if environment == 'ithor':
        output_sizes = [int(value.split('_')[1][0]) for value in causal_var_info.values()]
    else:
        output_sizes = [int(value.split('_')[1]) for value in causal_var_info.values()]
    output_types = ['continuous' if 'continuous' in value else 'categorical'
                    for value in causal_var_info.values()]

    multi_head_model = MultiHeadMLP(input_size=input_size, output_sizes=output_sizes,
                                    output_types=output_types)
    train_multi_head_model(multi_head_model, train_loader, val_loader,
                           causal_var_info, device=device, epochs=args.mapper_epochs)
    torch.save(multi_head_model.state_dict(),
               os.path.join(output_folder, f'baseline_model_{environment}.pt'))
    base_preds, base_gts = evaluate_baseline_model(
        multi_head_model, encoded_test_dataset, causal_var_info,
        output_folder, environment, device=device)
    baseline_metrics = per_variable_metrics(base_preds, base_gts,
                                            causal_var_info, norm_stats)
    ta_all = torch.ones(train_encs.shape[1], len(causal_var_info))
    print_metrics_table(
        f"BASELINE MultiHeadMLP (all {train_encs.shape[1]} latents, no masking, "
        f"threshold-independent) -- test split, {len(base_gts)} frames",
        baseline_metrics, ta_all, causal_var_info)

    # ---------------- Threshold sweep ----------------
    if args.threshold_sweep:
        thresholds = [float(t) for t in args.threshold_sweep.split(',') if t.strip()]
    else:
        thresholds = [float(args.assignment_threshold)]
    print(f"\n>>> thresholds to evaluate: {thresholds}")

    sweep = OrderedDict()
    for thr in thresholds:
        print("\n" + "#" * 100)
        print(f"# THRESHOLD {thr}")
        print("#" * 100)
        ta_t = construct_target_assignment(r2_matrix, threshold=thr,
                                           environment=environment)
        if environment == 'carla':
            assert ta_t.shape == ta_expanded.shape, (
                f'carla identity merge broken at threshold {thr}: '
                f'{ta_t.shape} != {ta_expanded.shape}')
        ta_exp_t = ta_t
        a_sum = summarize_assignment(ta_t, r2_matrix, causal_var_info, thr)
        print_threshold_assignment(a_sum, causal_var_info)

        enc_t, opt_t = [], []
        for idx, (key, value) in enumerate(causal_var_info.items()):
            if environment == 'ithor':
                output_size = int(value.split('_')[1][0])
            else:
                output_size = int(value.split('_')[1])
            output_type = 'continuous' if 'continuous' in value else 'categorical'
            in_size = int(ta_exp_t[:, idx].sum().item())
            m = MLP(input_size=in_size, output_size=output_size,
                    output_type=output_type)
            enc_t.append(m.to(device))
            opt_t.append(optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5))

        enc_t = train_causal_mappers(enc_t, opt_t, train_loader, val_loader,
                                     ta_exp_t, device, epochs=args.mapper_epochs)
        m_preds, m_gts = evaluate_causal_mappers(
            enc_t, encoded_test_dataset, ta_exp_t, causal_var_info,
            output_folder, f'{environment}_thr{thr}', device)
        m_metrics = per_variable_metrics(m_preds, m_gts, causal_var_info, norm_stats)
        print_metrics_table(
            f"MASKED PER-VARIABLE MLPs @ threshold={thr} -- test split, "
            f"{len(m_gts)} frames",
            m_metrics, ta_exp_t, causal_var_info)
        verdicts, cats = print_bisection(m_metrics, baseline_metrics,
                                         ta_exp_t, causal_var_info)
        sweep[str(thr)] = {'assignment': a_sum, 'masked': m_metrics,
                           'verdicts': verdicts, 'verdict_categories': cats}
        torch.save({'causal_encoders': enc_t, 'target_assignment': ta_t,
                    'all_encs_mean': all_encs_mean, 'all_encs_std': all_encs_std,
                    'causal_var_info': causal_var_info, 'threshold': thr},
                   os.path.join(output_folder,
                                f'causal_encoders_{environment}_thr{thr}.pt'))

    print_threshold_sweep_table(sweep, baseline_metrics, causal_var_info)

    # Full R2 matrix for the best configuration, chosen by mean masked score.
    if environment == 'carla' and sweep:
        best_thr = max(sweep, key=lambda t: _mean_score(sweep[t]['masked']))
        print(f"\n>>> best configuration by mean masked score: "
              f"threshold={best_thr}")
        ta_best = construct_target_assignment(
            r2_matrix, threshold=float(best_thr), environment=environment)
        print_r2_matrix(r2_matrix, causal_var_info, ta_best, output_folder,
                        environment, tag=f'_best_thr{best_thr}')

    summary = {
        'model_path': model_path,
        'autoencoder': str(model.hparams.autoencoder_checkpoint),
        'num_latents': int(model.hparams.num_latents),
        'chan_norm': str(getattr(model.hparams, 'chan_norm', None)),
        'mapper_split': args.mapper_split,
        'n_test': int(len(base_gts)),
        'baseline': baseline_metrics,
        'thresholds': sweep,
    }
    with open(os.path.join(output_folder,
                           f'part2_summary_{environment}.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nPART 2 summary written to "
          f"{os.path.join(output_folder, f'part2_summary_{environment}.json')}")

    # -------------------- Save Additional Outputs --------------------

    with open(os.path.join(output_folder, f'causal_var_info_{environment}.json'), 'w') as f:
        json.dump(causal_var_info, f)

if __name__ == '__main__':
    main()
