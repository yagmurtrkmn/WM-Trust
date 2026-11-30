"""
Non-causal world model with a VAE second stage (NCWM-VAE).

Same two-stage setup as ``models/ncwm``: a frozen pretrained autoencoder maps
observations to encodings, and a second stage maps those encodings into the
space the transition model operates on. Only that second stage changes.

    NCWM     : AE encodings -> identity or normalising flow -> EntangledTransition
    NCWM-VAE : AE encodings -> VAE                          -> EntangledTransition

The VAE stage is BISCUIT's own ``BISCUITVAE`` with two flags from the official
release: ``linear_encoder_decoder=True`` builds an MLP encoder/decoder over
vectors instead of images, so it operates on autoencoder encodings, and
``use_flow_prior=False`` gives the plain ELBO with an analytic KL against the
transition. Only the prior is replaced, so the non-causal ablation is
unchanged: one dense network over the whole latent vector, no interaction
variables, no factorisation, no intervention targets.

Note that the VAE, unlike the flow, is not invertible. An encoding cannot be
recovered exactly from a latent, so rendering and next-step image metrics pass
through the VAE decoder before the frozen autoencoder decoder and the two
reconstruction errors compound. This is an extra lossy stage that BISCUIT-NF
does not have, so a comparison against it is no longer "identical perception,
different transition".
"""

import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import LearningRateMonitor
from torch.optim import AdamW

import sys
sys.path.append('../')
from models.ae import Autoencoder
from models.biscuit_vae import BISCUITVAE
from models.shared import CosineWarmupScheduler, EntangledTransition
from models.shared import PermutationCorrelationMetricsLogCallback
from models.shared.loss_curves import TrainValLossPlotCallback


class VAEFlowAdapter:
    """Gives the VAE stage the ``AutoregNormalizingFlow`` interface.

    The planning harness and the visualisation callbacks call
    ``model.flow.forward(encodings)`` and ``model.flow.reverse(latents)``.
    Exposing the VAE under the same names keeps that code shared with
    BISCUIT-NF and the flow-based NCWM. ``forward`` returns the posterior mean,
    the deterministic counterpart of the flow map, and a zero log-determinant,
    since the change of variables the term accounts for does not exist here.

    Deliberately not an ``nn.Module``: it only holds a reference to the model,
    so the encoder and decoder are not registered a second time.
    """

    def __init__(self, model):
        self._model = model

    def forward(self, x):
        z_mean, _ = self._model.encoder(x)
        return z_mean, x.new_zeros(x.shape[:-1])

    def __call__(self, x):
        return self.forward(x)

    def reverse(self, z):
        return self._model.decoder(z)

    def parameters(self):
        yield from self._model.encoder.parameters()
        yield from self._model.decoder.parameters()


class NCWMVAE(BISCUITVAE):
    """Dense latent dynamics model with a VAE over frozen autoencoder encodings."""

    def __init__(self, *args,
                 autoencoder_checkpoint=None,
                 hidden_dim=512,
                 num_layers=3,
                 beta=1.0,
                 noise_level=0.0,
                 scale_latents=1.0,
                 predict_delta=True,
                 text=False,
                 text_only=False,
                 text_encoder=None,
                 lr_text=1e-4,
                 **kwargs):
        """
        Parameters
        ----------
        *args, **kwargs : see BISCUIT-VAE for the full list. ``c_in`` must be the
                          width of the autoencoder encodings, and ``num_latents``
                          is the width of the VAE latent space.
        autoencoder_checkpoint : str
                                 Checkpoint of the *same* autoencoder the CWM uses.
        hidden_dim, num_layers : int
                                 Size of the dense transition network, as in NCWM.
        beta : float
               Weight on the KL term. At 1.0 this is the exact BISCUIT-VAE ELBO.
               Worth tuning, because the reconstruction target here is a latent
               vector of a few dozen dimensions rather than an image, so the two
               terms are on a very different scale than in the published setup.
        noise_level : float
                      Std of the noise added to the encodings before the VAE
                      encoder; reconstruction targets stay clean. Zero by default,
                      since the VAE posterior already supplies the stochasticity
                      this noise stands in for in BISCUIT-NF. Below zero, the
                      autoencoder's own noise level is used, which matches the
                      input distribution BISCUIT-NF and NCWM see.
        predict_delta : bool
                        Predict the residual instead of the next latent directly.
        """
        # Set through kwargs rather than as explicit keywords so that reloading a
        # checkpoint, which replays every saved hyperparameter as an argument,
        # does not pass them twice.
        kwargs['linear_encoder_decoder'] = True
        kwargs['use_flow_prior'] = False
        super().__init__(*args, **kwargs)
        self.text = text
        self.text_only = text_only

        # Replaces the interaction prior BISCUIT-VAE built. Keeping ``text`` out
        # of the kwargs above means that prior never instantiated a text encoder.
        self.prior_t1 = EntangledTransition(num_latents=self.hparams.num_latents,
                                            c_hid=self.hparams.c_hid,
                                            hidden_dim=hidden_dim,
                                            num_layers=num_layers,
                                            action_size=self.hparams.action_size,
                                            img_width=self.hparams.img_width,
                                            predict_delta=predict_delta,
                                            text=text,
                                            text_only=text_only,
                                            text_encoder=text_encoder)

        if self.hparams.autoencoder_checkpoint is not None:
            self.autoencoder = Autoencoder.load_from_checkpoint(self.hparams.autoencoder_checkpoint)
            for p in self.autoencoder.parameters():
                p.requires_grad_(False)
            if self.hparams.noise_level < 0.0:
                self.hparams.noise_level = self.autoencoder.hparams.noise_level
        else:
            self.autoencoder = None
            self.hparams.noise_level = 0.0

    @property
    def flow(self):
        return VAEFlowAdapter(self)

    def encode(self, x, random=True):
        """Map autoencoder encodings to the model's latent space."""
        if random and self.hparams.noise_level > 0.0:
            x = x + torch.randn_like(x) * self.hparams.noise_level
        z_mean, z_logstd = self.encoder(x)
        if random:
            return z_mean + torch.randn_like(z_mean) * z_logstd.exp()
        return z_mean

    def _get_loss(self, batch, mode='train'):
        input_ids = token_type_ids = attention_mask = None
        if len(batch) == 2:
            x_enc, action = batch
        elif len(batch) == 3:
            x_enc, action, _ = batch
        elif len(batch) == 5:
            x_enc, action, input_ids, token_type_ids, attention_mask = batch
        else:
            x_enc, _, action = batch

        x_enc = x_enc * self.hparams.scale_latents
        batch_size, seq_len, _ = x_enc.shape
        if self.hparams.noise_level > 0.0:
            x_in = x_enc + torch.randn_like(x_enc) * self.hparams.noise_level
        else:
            x_in = x_enc

        z_mean, z_logstd = self.encoder(x_in.flatten(0, 1))
        z_sample = z_mean + torch.randn_like(z_mean) * z_logstd.exp()
        z_mean, z_logstd, z_sample = [t.unflatten(0, (batch_size, seq_len))
                                      for t in [z_mean, z_logstd, z_sample]]

        x_rec = self.decoder(z_sample[:, 1:].flatten(0, 1)).unflatten(0, (batch_size, seq_len - 1))
        rec_loss = F.mse_loss(x_rec, x_enc[:, 1:], reduction='none').sum(dim=-1)

        tokenized_description = None
        if self.text:
            tokenized_description = dict(input_ids=input_ids,
                                         token_type_ids=token_type_ids,
                                         attention_mask=attention_mask)

        kld = self.prior_t1.kl_divergence(z_t=z_mean[:, :-1].flatten(0, 1),
                                          action=action.flatten(0, 1) if action is not None else None,
                                          z_t1_mean=z_mean[:, 1:].flatten(0, 1),
                                          z_t1_logstd=z_logstd[:, 1:].flatten(0, 1),
                                          z_t1_sample=z_sample[:, 1:].flatten(0, 1),
                                          tokenized_description=tokenized_description)
        kld = kld.unflatten(0, (batch_size, seq_len - 1))

        loss = (self.hparams.beta * kld.sum(dim=1) + rec_loss.sum(dim=1)).mean() / (seq_len - 1)

        self.log(f'{mode}_kld_t1', kld.mean())
        self.log(f'{mode}_rec_loss_t1', rec_loss.mean())
        return loss

    def configure_optimizers(self):
        if self.text:
            # Match BISCUIT-NF: text projection at lr_text, everything else at lr.
            text_params = list(self.prior_t1.text_MLP.parameters())
            text_ids = {id(p) for p in text_params}
            rest_params = [p for p in self.parameters()
                           if p.requires_grad and id(p) not in text_ids]
            optimizer = AdamW([{'params': text_params, 'lr': self.hparams.lr_text, 'weight_decay': 0.01},
                               {'params': rest_params, 'lr': self.hparams.lr}],
                              lr=self.hparams.lr, weight_decay=0.0)
        else:
            optimizer = AdamW([p for p in self.parameters() if p.requires_grad],
                              lr=self.hparams.lr, weight_decay=0.0)
        lr_scheduler = CosineWarmupScheduler(optimizer,
                                             warmup=self.hparams.warmup,
                                             max_iters=self.hparams.max_iters)
        return [optimizer], [{'scheduler': lr_scheduler, 'interval': 'step'}]

    @staticmethod
    def get_callbacks(exmp_inputs=None, dataset=None, cluster=False, correlation_dataset=None,
                      correlation_test_dataset=None, **kwargs):
        callbacks = [
            LearningRateMonitor('step'),
            TrainValLossPlotCallback(),
        ]
        if correlation_dataset is not None:
            callbacks.append(PermutationCorrelationMetricsLogCallback(
                correlation_dataset, cluster=cluster, test_dataset=correlation_test_dataset))
        return callbacks
