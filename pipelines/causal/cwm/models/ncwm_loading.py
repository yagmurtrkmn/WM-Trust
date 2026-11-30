"""Checkpoint loading shared by the non-causal world model variants.

``models.ncwm.NCWM`` (identity or NF flow second stage) and
``models.ncwm_vae.NCWMVAE`` differ only in their second stage. Downstream
consumers — dense mapper training, planning, causal-inference eval — treat them
identically via the shared ``flow.forward`` / ``prior_t1.sample`` API.
"""

from __future__ import annotations

import torch

# User-facing aliases → internal class selector used by resolve_ncwm_class.
# identity / flow both load models.ncwm.NCWM; the checkpoint's ``use_flow``
# hparam decides IdentityFlow vs AutoregNormalizingFlow.
_NCWM_TYPE_ALIASES = {
    'auto': 'auto',
    'identity': 'ncwm',
    'flow': 'ncwm',
    'ncwm': 'ncwm',
    'vae': 'ncwm_vae',
    'ncwm_vae': 'ncwm_vae',
}


def normalize_ncwm_model_type(model_type: str) -> str:
    """Map aliases (identity/flow/vae) to ``auto`` | ``ncwm`` | ``ncwm_vae``."""
    key = (model_type or 'auto').strip().lower()
    if key not in _NCWM_TYPE_ALIASES:
        raise ValueError(
            f"Unknown NCWM model_type {model_type!r}. "
            f"Choose from: {sorted(_NCWM_TYPE_ALIASES)}"
        )
    return _NCWM_TYPE_ALIASES[key]


def resolve_ncwm_class(checkpoint_path, model_type='auto', map_location='cpu'):
    """Return the NCWM class a checkpoint was trained with.

    ``NCWMVAE`` derives from ``BISCUITVAE`` and therefore always records
    ``linear_encoder_decoder`` among its hyperparameters, which the flow /
    identity ``NCWM`` never does.
    """
    model_type = normalize_ncwm_model_type(model_type)
    if model_type == 'auto':
        hparams = torch.load(checkpoint_path, map_location=map_location,
                             weights_only=False).get('hyper_parameters', {})
        model_type = 'ncwm_vae' if hparams.get('linear_encoder_decoder', False) else 'ncwm'
    if model_type == 'ncwm_vae':
        from models.ncwm_vae import NCWMVAE
        return NCWMVAE
    from models.ncwm import NCWM
    return NCWM


def verify_ncwm_variant(model, requested_type: str) -> None:
    """Optionally check identity vs flow request against checkpoint hparams."""
    key = (requested_type or 'auto').strip().lower()
    if key not in ('identity', 'flow'):
        return
    hparams = getattr(model, 'hparams', None)
    if hparams is None:
        return
    if getattr(hparams, 'linear_encoder_decoder', False):
        raise ValueError(
            f'Checkpoint is NCWM-VAE, but --ncwm_model_type {key} was requested. '
            'Use --ncwm_model_type vae (or auto).'
        )
    use_flow = bool(getattr(hparams, 'use_flow', False))
    if key == 'identity' and use_flow:
        raise ValueError(
            'Checkpoint has use_flow=True (NF flow), but --ncwm_model_type identity '
            'was requested. Pass --ncwm_model_type flow (or auto).'
        )
    if key == 'flow' and not use_flow:
        raise ValueError(
            'Checkpoint has use_flow=False (IdentityFlow), but --ncwm_model_type flow '
            'was requested. Pass --ncwm_model_type identity (or auto).'
        )


def describe_ncwm_variant(model) -> str:
    """Stable tag for result filenames: ncwm_identity | ncwm_flow | ncwm_vae."""
    hparams = getattr(model, 'hparams', None)
    if hparams is not None and getattr(hparams, 'linear_encoder_decoder', False):
        return 'ncwm_vae'
    use_flow = bool(getattr(hparams, 'use_flow', False)) if hparams is not None else False
    return 'ncwm_flow' if use_flow else 'ncwm_identity'


def load_ncwm_checkpoint(checkpoint_path, autoencoder_checkpoint=None, model_type='auto',
                         device='cpu'):
    """Load an NCWM (identity/flow) or NCWM-VAE checkpoint onto ``device``, in eval mode."""
    requested = (model_type or 'auto').strip().lower()
    model_class = resolve_ncwm_class(checkpoint_path, model_type=requested, map_location=device)
    model = model_class.load_from_checkpoint(checkpoint_path,
                                             autoencoder_checkpoint=autoencoder_checkpoint,
                                             map_location=device)
    model = model.to(device).eval()
    verify_ncwm_variant(model, requested)
    return model
