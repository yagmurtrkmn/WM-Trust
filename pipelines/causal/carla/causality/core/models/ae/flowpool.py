"""Fixed (parameter-free) "autoencoder" over pooled optical flow.

Stands in for the learned CARLA autoencoder when the observation is the RAFT
optical flow t-1 -> t average-pooled to a coarse grid (CarlaDataset
obs='flowpool', written by generation/raft_flowpool.py). The encoder
standardizes and flattens the grid, the decoder undoes it, so BISCUIT-NF and the
NCWM train their flow and transition on the pooled flow itself, and every caller
that does `model.autoencoder.encoder(dataset[i][0])` keeps working.

Checkpoint (torch.save'd dict, detected by load_autoencoder via the 'flowpool' key):

    {'flowpool': True, 'grid': [gh, gw], 'mean': (2*gh*gw,), 'std': (2*gh*gw,),
     'clip': float, 'noise_level': float, 'source': str, 'stats': {...}}

mean/std are per flattened dimension, in the order of x.flatten(1) for x of shape
(B, c_in, gh, gw): all u cells, then all v cells (then all cells of any extra channel).
'c_in' (optional, default 2) is the channel count: 3 for u, v + pooled inverse depth
(prepare/stack_obs.py, raft_flowpool.py --stats_only). Standardized values are clipped to
+-clip; the decoder cannot restore what the clip removed.
"""

import torch
import torch.nn as nn
from lightning_fabric.utilities.data import AttributeDict


class _Standardize(nn.Module):
    def __init__(self, mean, std, clip):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        self.clip = float(clip)

    def forward(self, x):                       # (B, c_in, gh, gw) raw -> (B, c_in*gh*gw)
        return ((x.flatten(1) - self.mean) / self.std).clamp(-self.clip, self.clip)


class _Unstandardize(nn.Module):
    def __init__(self, mean, std, grid, c_in=2):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        self.grid = tuple(int(g) for g in grid)
        self.c_in = int(c_in)

    def forward(self, z):                       # (B, c_in*gh*gw) -> (B, c_in, gh, gw) raw px/frame
        return (z * self.std + self.mean).unflatten(1, (self.c_in,) + self.grid)


class FlowPoolAE(nn.Module):
    """Exposes what callers of an Autoencoder use: .encoder, .decoder and
    .hparams (c_in, num_latents, img_height, img_width, noise_level, chan_norm)."""

    def __init__(self, ckpt):
        super().__init__()
        gh, gw = (int(g) for g in ckpt['grid'])
        # c_in / chan_norm: 2 / 'flowpool' for the RAFT checkpoints (keys absent). The P1 oracle
        # checkpoint (prepare/gt_oracle_ae.py) stores c_in = number of causal variables, grid 1x1,
        # chan_norm 'gt', matching CarlaDataset obs='gt'.
        c_in = int(ckpt.get('c_in', 2))
        self.encoder = _Standardize(ckpt['mean'], ckpt['std'], ckpt['clip'])
        self.decoder = _Unstandardize(ckpt['mean'], ckpt['std'], (gh, gw), c_in)
        self.hparams = AttributeDict(c_in=c_in, num_latents=c_in * gh * gw, img_height=gh, img_width=gw,
                                     noise_level=float(ckpt.get('noise_level', 0.04)),
                                     chan_norm=str(ckpt.get('chan_norm', 'flowpool')), diff_a=0.0, norm_k=0.0)
        self.ae_cfg = {k: v for k, v in ckpt.items() if k not in ('mean', 'std')}
        self.eval()


def is_flowpool_checkpoint(ckpt):
    return isinstance(ckpt, dict) and bool(ckpt.get('flowpool', False))
