"""Format-detecting loader for autoencoder checkpoints.

Two different scripts in this repository produce autoencoder weights, and they
write two incompatible files. This module hides that difference behind one
function so callers do not have to care.

Format A -- PyTorch Lightning
    Written by `core/experiments/train_ae.py` / `core/experiments/train_ae.py` via
    `pl.Trainer`'s ModelCheckpoint. The file is a dict containing
    ``state_dict`` and ``hyper_parameters``, and
    ``Autoencoder.load_from_checkpoint`` reads it directly.

Format B -- raw sweep checkpoint
    Written by `core/train_ae.py::save_ckpt`, which trains a bare
    encoder/decoder pair without Lightning and saves::

        {'enc': ..., 'dec': ..., 'opt': ..., 'sched': ..., 'epoch': int,
         'cfg': vars(argparse_namespace), 'chan_var': [...],
         'chan_weight': [...], 'hist': [...], 'curve': [...],
         'np_rng': ..., 'torch_rng': ...}

    There is no ``state_dict`` and no ``hyper_parameters``, so
    ``load_from_checkpoint`` fails twice over: first because torch >= 2.6
    defaults to ``weights_only=True`` and the ``np_rng`` entry contains a
    ``numpy._core.multiarray.scalar`` global, and then -- once that is worked
    around -- because Lightning cannot find the keys it needs. Every CARLA
    autoencoder in ``carla/ae/results/`` is in this format. See
    ``carla/preflight_report.md`` section "V2 -- CHANNELS", blocker B1.

    For this format the hyperparameters are reconstructed from ``cfg`` and from
    the tensor shapes, an ``Autoencoder`` is built, and ``enc``/``dec`` are
    loaded into it with ``strict=True``.

Format C -- pooled optical flow (models/ae/flowpool.py)
    A dict with ``flowpool: True``: no learned weights, the "encoder" standardizes and
    flattens a pooled RAFT flow grid (CarlaDataset obs='flowpool'). Returned as a
    FlowPoolAE, which exposes the same attributes as below.

In both cases the returned module exposes the hyperparameters callers rely on:
``.hparams.c_in``, ``.hparams.num_latents``, ``.hparams.noise_level``,
``.hparams.img_width`` and ``.hparams.img_height``. For format B two extra
non-Lightning attributes are attached, because the information exists only
there and downstream code needs it to feed the encoder correctly:

``.ae_cfg``
    the raw ``cfg`` dict from the sweep run.
``.hparams.chan_norm``
    the input normalization mode the weights were trained under
    (``'none'`` / ``'std'`` / ``'asinh'``), plus ``.hparams.diff_a`` and
    ``.hparams.norm_k``. Feeding an encoder input normalized any other way is
    silent: no error, no shape mismatch, just out-of-distribution activations.
    ``core/experiments/utils.preflight_autoencoder`` asserts on this.
"""

import os

import torch

from models.ae.lightning_module import Autoencoder
from models.ae.flowpool import FlowPoolAE, is_flowpool_checkpoint


__all__ = ['load_autoencoder', 'is_lightning_checkpoint', 'read_raw_ae_config']


def is_lightning_checkpoint(ckpt):
    """True if `ckpt` is a Lightning checkpoint dict (format A)."""
    return isinstance(ckpt, dict) and 'hyper_parameters' in ckpt and 'state_dict' in ckpt


def _infer_hw(enc_state, c_hid, c_in):
    """Recover (height, width) from an encoder state_dict of format B.

    The encoder halves both spatial dimensions once per downsampling stage and
    then flattens into ``Linear(h_final * w_final * c_hid, 4 * c_hid)``. So:

        num_layers  = number of downsampling stages  (counted from the keys)
        h_final     = 4                              (by construction: the
                                                      height drives num_layers
                                                      and lands on 4)
        w_final     = flat_dim / (h_final * c_hid)
        height      = h_final * 2**num_layers
        width       = w_final * 2**num_layers

    See `models/shared/encoder_decoder.py::EncoderNoCoordConv` for the forward
    direction of this arithmetic.
    """
    # Each downsampling stage is `net.<i>.0.weight`, a Conv2d with stride 2.
    stages = sorted({int(k.split('.')[1]) for k in enc_state
                     if k.startswith('net.') and k.endswith('.0.weight')
                     and k.count('.') == 3})
    num_layers = len(stages)
    if num_layers < 1:
        raise ValueError('could not find any downsampling stage in the encoder '
                         'state_dict; is this really a CARLA sweep checkpoint?')
    # The first (and only) 2-D weight after the flatten is the head Linear.
    flat_dim = None
    for k, v in enc_state.items():
        if v.ndim == 2 and v.shape[1] % c_hid == 0 and v.shape[0] == 4 * c_hid:
            flat_dim = int(v.shape[1])
            break
    if flat_dim is None:
        raise ValueError('could not locate the encoder head Linear '
                         f'(expected out_features == 4*c_hid == {4 * c_hid})')
    h_final = 4
    w_final, rem = divmod(flat_dim, h_final * c_hid)
    if rem != 0:
        raise ValueError(f'flat_dim {flat_dim} is not divisible by '
                         f'h_final*c_hid = {h_final * c_hid}')
    scale = 2 ** num_layers
    return h_final * scale, w_final * scale


def read_raw_ae_config(path, map_location='cpu'):
    """Read the `cfg` block of a format-B checkpoint without building a model.

    Cheap enough to call from an assertion. Returns a dict with the normalized
    keys `num_latents`, `c_hid`, `c_in`, `noise_level`, `chan_norm`, `diff_a`,
    `norm_k`, `height`, `width`, plus `raw_cfg`. Raises ValueError if `path` is
    a Lightning checkpoint instead.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if is_lightning_checkpoint(ckpt):
        raise ValueError(f'{path} is a Lightning checkpoint, not a raw sweep '
                         'checkpoint; read ckpt["hyper_parameters"] instead')
    return _normalize_raw_cfg(ckpt)


def _normalize_raw_cfg(ckpt):
    for key in ('enc', 'dec', 'cfg'):
        if key not in ckpt:
            raise ValueError(f"checkpoint is neither a Lightning checkpoint nor "
                             f"a carla/ae sweep checkpoint (missing '{key}'); "
                             f"top-level keys: {sorted(ckpt.keys())}")
    cfg = dict(ckpt['cfg'])
    enc_state = ckpt['enc']
    c_hid = int(cfg['c_hid'])
    # c_in from the first conv rather than from cfg['rgb_only'], so the tensor
    # on disk is the authority.
    c_in = int(enc_state['net.0.0.weight'].shape[1])
    height, width = _infer_hw(enc_state, c_hid, c_in)
    return {
        'num_latents': int(cfg['num_latents']),
        'c_hid': c_hid,
        'c_in': c_in,
        'noise_level': float(cfg.get('noise_level', 0.05)),
        'chan_norm': str(cfg.get('chan_norm', 'none')),
        'diff_a': float(cfg.get('diff_a', 20.0)),
        'norm_k': float(cfg.get('norm_k', 3.0)),
        'height': height,
        'width': width,
        'epoch': int(ckpt.get('epoch', -1)),
        'raw_cfg': cfg,
    }


def load_autoencoder(path, map_location=None, strict=True):
    """Load an autoencoder checkpoint of either format and return an Autoencoder.

    Parameters
    ----------
    path : str
        Path to the checkpoint.
    map_location : str or torch.device, optional
        Passed through to `torch.load`. Defaults to CPU for format B; format A
        follows Lightning's own default when None.
    strict : bool
        Whether the format-B state dicts must match exactly. Leave True; a
        mismatch here means the architecture was reconstructed wrongly and
        every encoding downstream would be meaningless.

    Returns
    -------
    Autoencoder
        In eval mode. Callers are responsible for freezing parameters.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'autoencoder checkpoint not found: {path}')

    # weights_only=False is required: format B stores numpy RNG state, which
    # torch >= 2.6 refuses to unpickle under the new default. These are our own
    # training checkpoints, so this is not an added trust assumption.
    ckpt = torch.load(path, map_location=map_location or 'cpu', weights_only=False)

    if is_flowpool_checkpoint(ckpt):
        # Format C: fixed standardize/flatten over pooled RAFT flow (models/ae/flowpool.py).
        return FlowPoolAE(ckpt)

    if is_lightning_checkpoint(ckpt):
        # Format A: unchanged behaviour, let Lightning do it.
        kwargs = {} if map_location is None else {'map_location': map_location}
        model = Autoencoder.load_from_checkpoint(path, **kwargs)
        model.eval()
        return model

    cfg = _normalize_raw_cfg(ckpt)
    model = Autoencoder(num_latents=cfg['num_latents'],
                        c_in=cfg['c_in'],
                        c_hid=cfg['c_hid'],
                        img_width=cfg['width'],
                        img_height=cfg['height'],
                        noise_level=cfg['noise_level'],
                        action_size=-1,
                        mi_reg_weight=0.0)
    enc_res = model.encoder.load_state_dict(ckpt['enc'], strict=strict)
    dec_res = model.decoder.load_state_dict(ckpt['dec'], strict=strict)
    if strict and (getattr(enc_res, 'missing_keys', None) or
                   getattr(enc_res, 'unexpected_keys', None) or
                   getattr(dec_res, 'missing_keys', None) or
                   getattr(dec_res, 'unexpected_keys', None)):
        raise RuntimeError(f'state_dict mismatch loading {path}: '
                           f'enc {enc_res}, dec {dec_res}')

    # Carry the sweep-only information forward. `chan_norm` in particular is
    # not optional bookkeeping: it says how the input must be scaled, and
    # getting it wrong fails silently.
    model.ae_cfg = cfg['raw_cfg']
    model.hparams.chan_norm = cfg['chan_norm']
    model.hparams.diff_a = cfg['diff_a']
    model.hparams.norm_k = cfg['norm_k']
    model.hparams.ae_source_epoch = cfg['epoch']
    model.eval()
    return model
