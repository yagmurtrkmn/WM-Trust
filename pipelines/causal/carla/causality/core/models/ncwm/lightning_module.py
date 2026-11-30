"""
Non-causal world model (NCWM): the controlled ablation of BISCUIT-NF.

Both models share the same frozen autoencoder, the same training data, the same
frozen text encoder for actions and the same rollout/evaluation harness. They
differ only in what sits between the encoder and the readout:

    BISCUIT-NF : AE latents -> normalising flow -> InteractionTransitionPrior
                 (per-latent interaction variables, factorised transition)
    NCWM       : AE latents -> identity or flow -> EntangledTransition
                 (one dense network over the whole latent vector)

The default keeps an identity map so CWM vs NCWM differs only in causal
structure. ``use_flow=True`` inserts the same ``AutoregNormalizingFlow`` as
BISCUIT-NF without adding interaction variables or a factorised prior: the
flow is only a change of coordinates, and the Jacobian term is included in
the likelihood exactly as in BISCUIT-NF.
"""

import torch
from pytorch_lightning.callbacks import LearningRateMonitor
from torch.optim import AdamW
import pytorch_lightning as pl

import sys
sys.path.append('../')
from models.ae import load_autoencoder
from models.shared import CosineWarmupScheduler, EntangledTransition, IdentityFlow
from models.shared import AutoregNormalizingFlow, get_act_fn
from models.shared import PermutationCorrelationMetricsLogCallback


class NCWM(pl.LightningModule):
    """Dense latent dynamics model trained on frozen autoencoder encodings."""

    def __init__(self, c_hid, num_latents, lr,
                 autoencoder_checkpoint=None,
                 hidden_dim=512,
                 num_layers=3,
                 num_samples=2,
                 noise_level=-1,
                 action_size=-1,
                 img_width=32,
                 lr_text=1e-4,
                 warmup=100,
                 max_iters=100000,
                 scale_latents=1.0,
                 predict_delta=True,
                 use_flow=False,
                 num_flows=6,
                 hidden_per_var=16,
                 flow_act_fn='silu',
                 **kwargs):
        """
        Parameters
        ----------
        c_hid : int
                Hidden dimensionality of the action pathway. Match the CWM.
        num_latents : int
                      Number of autoencoder latents.
        autoencoder_checkpoint : str
                                 Checkpoint of the *same* autoencoder the CWM uses.
        hidden_dim, num_layers : int
                                 Size of the dense transition network. Tune these to
                                 match the CWM prior's parameter count; the count of
                                 both is printed by ``core/experiments/train_ncwm.py``.
        num_samples : int
                      Number of noisy samples drawn per encoding during training.
        noise_level : float
                      Std of the noise added to encodings. Below zero, the
                      autoencoder's own noise level is used.
        use_flow : bool
                   If False (default), AE latents are left as-is (``IdentityFlow``).
                   If True, they are remapped by ``AutoregNormalizingFlow`` before
                   the entangled transition, without introducing causal structure.
        num_flows, hidden_per_var, flow_act_fn
                   Flow hyperparameters, matched to ``core/experiments/train_cwm.py``.
        """
        super().__init__()
        self.save_hyperparameters()
        self.text = kwargs.get('text', False)
        self.stop_grad = kwargs.get('stop_grad', False)

        # Same forward/reverse API as BISCUIT-NF so rollout, correlation callbacks
        # and mapper training stay shared. IdentityFlow is a no-op; the real flow
        # is still not a causal prior (no interaction variables, no factorisation).
        if use_flow:
            self.flow = AutoregNormalizingFlow(num_latents,
                                               num_flows,
                                               act_fn=get_act_fn(flow_act_fn),
                                               hidden_per_var=hidden_per_var)
        else:
            self.flow = IdentityFlow()
        self.prior_t1 = EntangledTransition(num_latents=num_latents,
                                            c_hid=c_hid,
                                            hidden_dim=hidden_dim,
                                            num_layers=num_layers,
                                            action_size=action_size,
                                            img_width=img_width,
                                            predict_delta=predict_delta,
                                            text=self.text,
                                            text_only=kwargs.get('text_only', False),
                                            text_encoder=kwargs.get('text_encoder', None))

        if self.hparams.autoencoder_checkpoint is not None:
            # Not Autoencoder.load_from_checkpoint: the CARLA sweep writes raw
            # {enc, dec, cfg} dicts from core/train_ae.py, not a Lightning
            # checkpoint. load_autoencoder detects both formats. This mirrors
            # models/biscuit_nf/lightning_module.py so NCWM and BISCUIT-NF load
            # the very same encoder from the very same file.
            self.autoencoder = load_autoencoder(self.hparams.autoencoder_checkpoint)
            for p in self.autoencoder.parameters():
                p.requires_grad_(False)
            if self.hparams.noise_level < 0.0:
                self.hparams.noise_level = self.autoencoder.hparams.noise_level
        else:
            self.autoencoder = None
            self.hparams.noise_level = 0.0

        self.target_assignment = None
        self.register_buffer('last_target_assignment', torch.zeros(num_latents, 1))

    def encode(self, x, random=True):
        """Map autoencoder encodings to the model's latent space."""
        if random:
            x = x + torch.randn_like(x) * self.hparams.noise_level
        z, _ = self.flow(x)
        return z

    def _get_loss(self, batch, mode='train'):
        intv_targets = None
        if len(batch) == 2:
            x_enc, action = batch
            input_ids = token_type_ids = attention_mask = None
        elif len(batch) == 3:
            x_enc, action, intv_targets = batch
            input_ids = token_type_ids = attention_mask = None
        elif len(batch) == 5:
            x_enc, action, input_ids, token_type_ids, attention_mask = batch
        else:
            x_enc, _, action = batch
            input_ids = token_type_ids = attention_mask = None

        with torch.no_grad():
            x_enc = x_enc[..., None, :].expand(-1, -1, self.hparams.num_samples, -1) * self.hparams.scale_latents
            batch_size, seq_len, num_samples, _ = x_enc.shape
            # Noise only the input frame; the target stays at the encoder's mean.
            x_sample = torch.cat([x_enc[:, 0:1] + torch.randn_like(x_enc[:, 0:1]) * self.hparams.noise_level,
                                  x_enc[:, 1:]], dim=1)
            if self.stop_grad:
                x_t = x_sample[:, 0:1].detach()
                x_t1 = x_sample[:, 1:]
            else:
                x_sample = x_sample.flatten(0, 2)

        tokenized_description = None
        if self.text:
            tokenized_description = dict(input_ids=input_ids,
                                         token_type_ids=token_type_ids,
                                         attention_mask=attention_mask)

        # Same change-of-variables as BISCUIT-NF. IdentityFlow returns ldj=0, so
        # the default ablation is numerically unchanged.
        if self.stop_grad:
            z_t1, ldj_t1 = self.flow(x_t1.flatten(0, 2))
            z_t1 = z_t1.unflatten(0, (batch_size, seq_len - 1, num_samples))
            ldj_t1 = ldj_t1.reshape(batch_size, seq_len - 1, num_samples)
            z_t, ldj_t = self.flow(x_t.flatten(0, 2))
            z_t = z_t.unflatten(0, (batch_size, 1, num_samples))
            ldj_t = ldj_t.reshape(batch_size, 1, num_samples)
            z_sample = torch.cat([z_t, z_t1], dim=1)
            ldj = torch.cat([ldj_t, ldj_t1], dim=1)
        else:
            z_sample, ldj = self.flow(x_sample)
            z_sample = z_sample.unflatten(0, (batch_size, seq_len, num_samples))
            ldj = ldj.reshape(batch_size, seq_len, num_samples)

        nll = self.prior_t1.sample_based_nll(z_t=z_sample[:, :-1].flatten(0, 1),
                                             z_t1=z_sample[:, 1:].flatten(0, 1),
                                             tokenized_description=tokenized_description,
                                             action=action.flatten(0, 1) if action is not None else None)
        ldj = ldj[:, 1:].flatten(0, 1).mean(dim=-1)
        loss = nll + ldj
        loss = (loss * (seq_len - 1)).mean()

        self.log(f'{mode}_nll', nll.mean())
        self.log(f'{mode}_ldj', ldj.mean())
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._get_loss(batch, mode='train')
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._get_loss(batch, mode='val')
        self.log('val_loss', loss)
        return loss

    def test_step(self, batch, batch_idx):
        loss = self._get_loss(batch, mode='test')
        self.log('test_loss', loss)
        return loss

    def on_load_checkpoint(self, checkpoint):
        # The correlation callback resizes this buffer to one column per grouped causal
        # variable during training, so a freshly built module cannot load it by shape.
        # BISCUITVAE, which BISCUIT-NF inherits from, does the same.
        if 'last_target_assignment' in checkpoint['state_dict']:
            self.last_target_assignment.data = checkpoint['state_dict']['last_target_assignment']

    def configure_optimizers(self):
        weight_decay = self.hparams.get('weight_decay', 0.0)
        if self.text:
            # Match BISCUIT-NF: text projection at lr_text, transition + flow at lr.
            prior_text_params = list(self.prior_t1.text_MLP.parameters())
            all_params = list(self.prior_t1.parameters()) + list(self.flow.parameters())
            rest_params = [p for p in all_params
                           if p.requires_grad and id(p) not in {id(q) for q in prior_text_params}]
            optimizer = AdamW([{'params': prior_text_params, 'lr': self.hparams.lr_text, 'weight_decay': 0.01},
                               {'params': rest_params, 'lr': self.hparams.lr, 'weight_decay': weight_decay}],
                              lr=self.hparams.lr, weight_decay=weight_decay)
        elif self.hparams.get('transition_lr') is not None:
            # The dense transition in its own AdamW group at transition_lr; the flow (if any) keeps lr.
            trans = [p for p in self.prior_t1.parameters() if p.requires_grad]
            ids = {id(p) for p in trans}
            rest = [p for p in self.parameters() if p.requires_grad and id(p) not in ids]
            groups = [{'params': trans, 'lr': self.hparams.transition_lr}]
            if rest:                                  # empty under the identity flow
                groups.append({'params': rest, 'lr': self.hparams.lr})
            optimizer = AdamW(groups, lr=self.hparams.lr, weight_decay=weight_decay)
        else:
            optimizer = AdamW([p for p in self.parameters() if p.requires_grad],
                              lr=self.hparams.lr, weight_decay=weight_decay)
        lr_scheduler = CosineWarmupScheduler(optimizer,
                                             warmup=self.hparams.warmup,
                                             max_iters=self.hparams.max_iters)
        return [optimizer], [{'scheduler': lr_scheduler, 'interval': 'step'}]

    @staticmethod
    def get_callbacks(exmp_inputs=None, dataset=None, cluster=False, correlation_dataset=None,
                      correlation_test_dataset=None, **kwargs):
        callbacks = [LearningRateMonitor('step')]
        if correlation_dataset is not None:
            callbacks.append(PermutationCorrelationMetricsLogCallback(
                correlation_dataset, cluster=cluster, test_dataset=correlation_test_dataset))
        return callbacks
