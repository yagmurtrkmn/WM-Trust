"""
Transition model for the non-causal world model (NCWM) ablation.

``InteractionTransitionPrior`` derives a binary interaction variable per latent
from the action and factorises the transition as
``p(z^t1 | z^t, I) = prod_i p(z_i^t1 | z^t, I_i)``.  That factorisation, together
with the disentangling flow, is what makes BISCUIT identifiable.

``EntangledTransition`` deliberately removes all of it: one dense network sees
the whole latent vector and the whole action embedding at once and emits a joint
Gaussian over the next latent.  No interaction variables, no per-latent
factorisation, no intervention targets, no logit regulariser.  Everything else
(frozen autoencoder, frozen text encoder, training data, rollout code) is shared
with the CWM so that the two differ only in causal structure.
"""

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.append('../../')
from models.shared.utils import gaussian_log_prob, kl_divergence as gaussian_kl_divergence
from models.shared.modules import SinusoidalEncoding
from models.shared.text_models import SentenceTransformer, TextMLP, SigLIP


class IdentityFlow(nn.Module):
    """Stand-in for ``AutoregNormalizingFlow`` that applies no transformation.

    Default NCWM flow so the rollout code, the correlation callbacks and the
    mapper training script stay shared with BISCUIT-NF. Pass ``use_flow=True``
    on ``NCWM`` to swap this for the real invertible map without changing the
    entangled (non-causal) transition.
    """

    def forward(self, x):
        return x, x.new_zeros(x.shape[:-1])

    def reverse(self, z):
        return z


class EntangledTransition(nn.Module):
    """Dense action-conditioned Gaussian transition ``p(z^t1 | z^t, a^t1)``."""

    def __init__(self, num_latents, c_hid=64,
                 hidden_dim=512,
                 num_layers=3,
                 action_size=-1,
                 img_width=32,
                 text=False,
                 text_only=False,
                 predict_delta=True,
                 min_logstd=-6.0,
                 max_logstd=2.0,
                 init_logstd=-2.0,
                 **kwargs):
        """
        Parameters
        ----------
        num_latents : int
                      Dimensionality of the (entangled) autoencoder latent space.
        c_hid : int
                Hidden dimensionality of the text projection. Kept identical to the
                CWM prior so the action pathway has the same capacity.
        hidden_dim : int
                     Width of the dense transition network.
        num_layers : int
                     Number of hidden layers in the dense transition network.
        predict_delta : bool
                        Predict ``z^t1 - z^t`` instead of ``z^t1``. A residual
                        connection is a generic architectural convenience, not
                        causal structure, and keeping it avoids handicapping the
                        ablation on latents that rarely change.
        min_logstd, max_logstd : float
                                 Clamp range for the predicted log standard deviation.
        init_logstd : float
                      Log standard deviation the network outputs at initialisation.
        """
        super().__init__()
        self.num_latents = num_latents
        self.c_hid = c_hid
        self.action_size = action_size
        self.text = text
        self.text_only = text_only
        self.predict_delta = predict_delta
        self.min_logstd = min_logstd
        self.max_logstd = max_logstd

        act_dim = 0
        if self.text:
            text_encoder = kwargs.get('text_encoder', None) or 'sentence_transformer'
            if text_encoder == 'sentence_transformer':
                self.text_encoder = SentenceTransformer()
                text_proj_dim = self.text_encoder.model.config.hidden_size
            elif text_encoder == 'siglip':
                self.text_encoder = SigLIP()
                text_proj_dim = self.text_encoder.model.text_projection.out_features
            else:
                raise ValueError(f'Unknown text encoder {text_encoder}. '
                                 f"Valid options are ['sentence_transformer', 'siglip']")
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            self.text_MLP = TextMLP(text_proj_dim, c_hid // 4,
                                    hidden_dim=c_hid // 2,
                                    num_layers=2,
                                    non_linearity=nn.SiLU())
            act_dim += c_hid // 4

        if not self.text_only:
            if self.action_size == 2:
                self.encoding_layer = SinusoidalEncoding(grid_size=img_width,
                                                         out_dim=c_hid // 4,
                                                         input_dim=self.action_size)
                act_dim += self.encoding_layer.get_output_dim(self.action_size)
            else:
                self.encoding_layer = nn.Identity()
                act_dim += max(self.action_size, 0)
        else:
            self.encoding_layer = nn.Identity()
        self.act_dim = act_dim

        layers, in_dim = [], num_latents + act_dim
        for _ in range(num_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
            in_dim = hidden_dim
        self.out_layer = nn.Linear(in_dim, 2 * num_latents)
        self.net = nn.Sequential(*layers)

        # Start from the identity transition so early training is stable.
        nn.init.zeros_(self.out_layer.weight)
        with torch.no_grad():
            self.out_layer.bias[:num_latents].zero_()
            self.out_layer.bias[num_latents:].fill_(init_logstd)

    def _get_action_feats(self, action=None, tokenized_description=None, tokenized=True):
        feats = []
        if self.text:
            with torch.no_grad():
                text_embeddings = self.text_encoder(tokenized_description, tokenized=tokenized)
            feats.append(self.text_MLP(text_embeddings))
        if not self.text_only:
            if action is None:
                raise ValueError('A coordinate action is required when text_only=False.')
            if action.ndim < 2:
                raise ValueError(
                    f'Got an action of shape {tuple(action.shape)}, but this model was trained '
                    f'with text_only=False and conditions on {self.action_size}-d coordinates. '
                    'The planning harness supplies only action text and a placeholder action, '
                    'so it needs a model trained with --text --text_only.')
            feats.append(self.encoding_layer(action).flatten(1))
        if not feats:
            raise ValueError('EntangledTransition needs either a text or a coordinate action.')
        return torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]

    def _match_batch(self, feats, batch_size):
        """Broadcast per-transition action features over latent samples."""
        if feats.shape[0] == batch_size:
            return feats
        if batch_size % feats.shape[0] == 0:
            return feats.repeat_interleave(batch_size // feats.shape[0], dim=0)
        raise ValueError(f'Cannot broadcast action features of batch {feats.shape[0]} '
                         f'to latent batch {batch_size}.')

    def forward(self, z_t, action=None, tokenized_description=None, action_feats=None, tokenized=True):
        """Return the Gaussian parameters of ``p(z^t1 | z^t, a)``."""
        if action_feats is None:
            action_feats = self._get_action_feats(action=action,
                                                  tokenized_description=tokenized_description,
                                                  tokenized=tokenized)
        action_feats = self._match_batch(action_feats, z_t.shape[0])
        params = self.out_layer(self.net(torch.cat([z_t, action_feats], dim=-1)))
        mean, logstd = params.chunk(2, dim=-1)
        if self.predict_delta:
            mean = mean + z_t
        logstd = logstd.clamp(min=self.min_logstd, max=self.max_logstd)
        return mean, logstd

    def kl_divergence(self, z_t, action=None, z_t1_mean=None, z_t1_logstd=None,
                      z_t1_sample=None, tokenized_description=None, **kwargs):
        """KL between the VAE posterior at t+1 and this transition, per transition.

        Counterpart of ``InteractionTransitionPrior.kl_divergence`` for the VAE
        setup. Both distributions are diagonal Gaussians, so the KL is closed
        form and no sampling is needed; ``z_t1_sample`` is accepted only so the
        signature matches the causal prior and the two are interchangeable.
        """
        mean, logstd = self.forward(z_t, action=action,
                                    tokenized_description=tokenized_description)
        kld = gaussian_kl_divergence(z_t1_mean, z_t1_logstd, mean, logstd)
        return kld.sum(dim=-1)

    def sample_based_nll(self, z_t, z_t1, action=None, tokenized_description=None, **kwargs):
        """Negative log likelihood of ``z^t1`` under the transition.

        Mirrors ``InteractionTransitionPrior.sample_based_nll``: ``z_t`` and
        ``z_t1`` carry multiple autoencoder samples per transition over dim 1,
        and the NLL is averaged over the sample cross-product and summed over
        latents, giving a per-transition loss of shape ``[batch_size]``.
        """
        batch_size, num_samples, _ = z_t.shape
        action_feats = self._get_action_feats(action=action,
                                              tokenized_description=tokenized_description)
        mean, logstd = self.forward(z_t.flatten(0, 1), action_feats=action_feats)
        mean = mean.unflatten(0, (batch_size, num_samples))
        logstd = logstd.unflatten(0, (batch_size, num_samples))
        nll = -gaussian_log_prob(mean[:, None, :, :], logstd[:, None, :, :], z_t1[:, :, None, :])
        return nll.mean(dim=[1, 2]).sum(dim=-1)

    def sample(self, z_t, action=None, num_samples=1, tokenized_description=None,
               deterministic=False, **kwargs):
        """Sample ``z^t1``; signature matches ``InteractionTransitionPrior.sample``."""
        mean, logstd = self.forward(z_t, action=action, tokenized_description=tokenized_description)
        mean = mean[:, None, :].expand(-1, num_samples, -1)
        logstd = logstd[:, None, :].expand(-1, num_samples, -1)
        if deterministic:
            z_t1 = mean
        else:
            z_t1 = mean + torch.randn_like(mean) * torch.exp(logstd)
        return z_t1, (mean, logstd)

    def num_parameters(self, trainable_only=True):
        params = (p for p in self.parameters() if p.requires_grad or not trainable_only)
        return int(np.sum([p.numel() for p in params]))
