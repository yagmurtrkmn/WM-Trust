import torch
import torch.nn as nn
import numpy as np

import sys
sys.path.append('../../')
from models.shared.utils import kl_divergence, gaussian_log_prob
from models.shared.modules import MultivarLinear, MultivarSequential, LinearScheduler, SinusoidalEncoding
from models.shared.text_models import SentenceTransformer, TextMLP, SigLIP

def create_interaction_prior(*args, extra_args=None, **kwargs):
    if extra_args is None:
        extra_args = dict()
    for key in extra_args:
        if key not in kwargs:
            kwargs[key] = extra_args[key]
    ModelClass = InteractionTransitionPrior
    return ModelClass(*args, **kwargs)


def parse_switch_state_dims(spec, num_latents):
    """switch_state_dims spec -> (latent indices or None, projection width or None).
    None -> (None, None): the switches see all of z^t, as upstream."""
    if spec is None or spec == '' or spec == 'all':
        return None, None
    spec = str(spec)
    if spec.startswith('proj:'):
        k = int(spec.split(':', 1)[1])
        if k < 1:
            raise ValueError(f'switch_state_dims proj:K needs K >= 1, got {spec!r}')
        return None, k
    idx = [int(x) for x in spec.replace(' ', '').split(',') if x != '']
    if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= num_latents:
        raise ValueError(f'switch_state_dims needs distinct latent indices in [0, {num_latents}), got {spec!r}')
    return idx, None


class InteractionTransitionPrior(nn.Module):
    """
    Transition prior of BISCUIT
    """

    def __init__(self, num_latents, c_hid,
                 action_size=-1,
                 logit_reg_factor=0.004,
                 temp_schedule=[(1.0, 0), (2.5, 50000), (5.0, 100000)],
                 add_prev_state=False,
                 img_width=32,
                 text=False,
                 text_only=False,
                 min_logstd=-5,
                 max_logstd=2,
                 prior_residual=False,
                 prior_residual_init_logstd=-2.0,
                 switch_state_dims=None,
                 switch_state_detach=False,
                 **kwargs):
        """
        Parameters
        ----------
        num_latents : int
                      Number of latents in the model
        c_hid : int
                Hidden dimensionality of the networks
        action_size : int, default -1
                      Dimensionality of the action/regime variable
        logit_reg_factor : float, default 0.004
                           Regularization factor for the logits of the action variable
        temp_schedule : list of tuples, default [(1.0, 0), (2.5, 50000), (5.0, 100000)]
                        Schedule for the temperature factor of the Tanh activation function
                        of the interaction variable. The first value of each tuple is the
                        temperature factor, the second value is the number of training steps
                        after which the temperature factor is reached. We interpolate linearly
                        between the steps.
        add_prev_state : bool, default False
                         Whether to add the previous state to the interaction variable prediction.
        img_width : int, default 32
                    Width of the images in the dataset. Only used if action_size == 2.
        prior_residual : bool, default False
                         Predict the change of each latent: the prior mean is z_i^t + out_i
                         (as EntangledTransition's predict_delta for the NCWM). The last layer
                         of out_layer then starts at zero with log std bias
                         prior_residual_init_logstd, i.e. the prior starts as the identity
                         transition. False = upstream BISCUIT (mean = out_i, default init).
        switch_state_dims : str or None, default None
                            With add_prev_state: which part of z^t the interaction-variable MLPs
                            see. None = all latents (upstream). 'i,j,...' = only these latent
                            indices; 'proj:K' = a learned linear projection of z^t to K dims,
                            shared by every switch. Keeps I_i = g_i(z^t, a^t) from becoming a
                            function of the full state.
        switch_state_detach : bool, default False
                              With add_prev_state: stop gradients from the switches into z^t.
        """
        super().__init__()
        self.num_latents = num_latents
        self.c_hid = c_hid
        self.action_size = action_size
        self.logit_reg_factor = logit_reg_factor
        # Optional bounds on the predicted log std. DEFAULT IS None = NO CLAMP,
        # which is upstream BISCUIT / LLMCWM behaviour -- neither the reference
        # repo nor the GridWorld copy clamps here. Only EntangledTransition (the NCWM
        # ablation, written later) does, at [-6, 2].
        #
        # Enabling this makes the CWM deviate from the published method, so it
        # is an EXPERIMENTAL ARM, not a bug fix, and must be reported as such.
        # See _get_prior_params for what it does and why it is tempting.
        self.min_logstd = None if min_logstd is None else float(min_logstd)
        self.max_logstd = None if max_logstd is None else float(max_logstd)
        self.temp_scheduler = LinearScheduler(temp_schedule)
        self.step = 0
        self.add_prev_state = add_prev_state
        self.action_values = 'none'          # 'gated' / 'direct': see enable_action_values
        self.prior_residual = bool(prior_residual)
        self.switch_state_detach = bool(switch_state_detach)
        self.switch_state_dims = switch_state_dims
        # Width of the state part of the switch input (num_latents = upstream).
        self._switch_state_idx, self._switch_state_proj_dim = parse_switch_state_dims(switch_state_dims, num_latents)
        if (switch_state_dims is not None or self.switch_state_detach) and not add_prev_state:
            raise ValueError('switch_state_dims / switch_state_detach need add_prev_state=True')
        if self._switch_state_idx is not None:
            state_dim = len(self._switch_state_idx)
        elif self._switch_state_proj_dim is not None:
            state_dim = self._switch_state_proj_dim
        else:
            state_dim = self.num_latents
        self.switch_state_dim = state_dim
        self.last_batch_prev_state = None
        self.variable_alignments = None
        self.text = text
        self.text_only = text_only
        if self.text:
            if kwargs.get('text_encoder', None) is None:
                kwargs['text_encoder'] = 'sentence_transformer'
            text_encoder = kwargs['text_encoder']

        # Create prior network. The prior network is a simple MLP with
        # the input of the previous latent variable z_i^t, all variables z^t,
        # and the predicted interaction variable I_i^t separated.
        self.inp_layer = MultivarLinear(1,
                                        c_hid, [self.num_latents])
        self.action_layer = MultivarLinear(1,
                                           self.c_hid,
                                          [self.num_latents])
        self.action_layer.weight.data.fill_(0.0)
        self.context_layer = MultivarSequential(
            MultivarLinear(self.num_latents, 
                           self.c_hid,
                           [self.num_latents]),
            nn.Tanh(),
            MultivarLinear(self.c_hid, 
                           self.c_hid,
                           [self.num_latents])
        )
        self.out_layer = MultivarSequential(
            nn.SiLU(),
            MultivarLinear(c_hid, c_hid, [self.num_latents]),
            nn.SiLU(),
            MultivarLinear(c_hid, 2, 
                           [self.num_latents])
        )

        if self.text:
            valid_text_encoders = ['sentence_transformer', 'siglip']
            if text_encoder == 'sentence_transformer':
                self.text_encoder = SentenceTransformer()
                text_proj_dim = self.text_encoder.model.config.hidden_size
            elif text_encoder == 'siglip':
                self.text_encoder = SigLIP()
                text_proj_dim = self.text_encoder.model.text_projection.out_features
            else:
                raise ValueError(f'Unknown text encoder {text_encoder}. Valid options are {valid_text_encoders}')
            for param in self.text_encoder.parameters():
                param.requires_grad = False

            self.text_MLP = TextMLP(text_proj_dim, c_hid // 4,
                                hidden_dim=c_hid // 2,
                                num_layers=2,
                                non_linearity=nn.SiLU())

        # Action preprocessing network, i.e. the MLP for interaction variable prediction.
        if self.action_size == 2:
            # Encoding x-y coordinates via sinusoidal embeddings
            encoding_layer = SinusoidalEncoding(grid_size=img_width, 
                                                out_dim=self.c_hid // 4,
                                                input_dim=self.action_size)
            self.encoding_layer = encoding_layer
            enc_dim = encoding_layer.get_output_dim(self.action_size)
            if self.text:
                enc_dim_with_text = enc_dim + self.c_hid // 4
            if self.text_only:
                enc_dim_text_only = self.c_hid // 4
        else:
            encoding_layer = nn.Identity()
            enc_dim = self.action_size
        if self.text and not self.text_only:
            self.action_preprocess = MultivarSequential(
                MultivarLinear(enc_dim_with_text + (state_dim if self.add_prev_state else 0), 
                    self.c_hid,
                    [self.num_latents]),
                nn.SiLU(),
                MultivarLinear(self.c_hid, 
                    self.c_hid,
                    [self.num_latents]),
                nn.SiLU(),
                    MultivarLinear(self.c_hid, 
                    1,
                    [self.num_latents])
            )
        elif self.text_only:
            self.action_preprocess = MultivarSequential(
                MultivarLinear(enc_dim_text_only + (state_dim if self.add_prev_state else 0),
                    self.c_hid,
                    [self.num_latents]),
                nn.SiLU(),
                MultivarLinear(self.c_hid, 
                    self.c_hid,
                    [self.num_latents]),
                nn.SiLU(),
                MultivarLinear(self.c_hid, 
                    1,
                    [self.num_latents])
            )
        else:
            self.action_preprocess = MultivarSequential(
                encoding_layer,
                MultivarLinear(enc_dim + (state_dim if self.add_prev_state else 0), 
                            self.c_hid,
                            [self.num_latents]),
                nn.SiLU(),
                MultivarLinear(self.c_hid, 
                            self.c_hid,
                            [self.num_latents]),
                nn.SiLU(),
                MultivarLinear(self.c_hid, 
                            1,
                            [self.num_latents])
            )
        if self.add_prev_state:
            # If we add the previous state, it is better to initialize the weights
            # to put equal importance on actions and previous states, since the
            # previous state is usually much higher dimensional (e.g. 2/16 vs 40 in iTHOR)
            if self.text and not self.text_only:
                self.action_preprocess[0].weight.data[...,enc_dim_with_text:] *= np.sqrt(enc_dim_with_text / state_dim)
                self.action_preprocess[0].weight.data[...,:enc_dim_with_text] *= np.sqrt(state_dim / enc_dim_with_text)
            elif self.text_only:
                self.action_preprocess[0].weight.data[...,enc_dim_text_only:] *= np.sqrt(enc_dim_text_only / state_dim)
                self.action_preprocess[0].weight.data[...,:enc_dim_text_only] *= np.sqrt(state_dim / enc_dim_text_only)
            else:
                self.action_preprocess[1].weight.data[...,enc_dim:] *= np.sqrt(enc_dim / state_dim)
                self.action_preprocess[1].weight.data[...,:enc_dim] *= np.sqrt(state_dim / enc_dim)

        # Created after every upstream module, so the default construction draws the
        # same random numbers as before.
        if self._switch_state_proj_dim is not None:
            self.switch_state_proj = nn.Linear(self.num_latents, self._switch_state_proj_dim, bias=False)
        if self.prior_residual:
            # Identity start, as EntangledTransition: last layer zero, mean bias 0, log std bias init.
            last = self.out_layer[-1]
            with torch.no_grad():
                last.weight.zero_()
                last.bias[..., 0].zero_()
                last.bias[..., 1].fill_(float(prior_residual_init_logstd))

    def switch_state(self, z_t):
        """The part of z^t the interaction-variable MLPs see (all of it by default)."""
        if self.switch_state_detach:
            z_t = z_t.detach()
        if self._switch_state_idx is not None:
            return z_t[..., self._switch_state_idx]
        if self._switch_state_proj_dim is not None:
            return self.switch_state_proj(z_t)
        return z_t

    def finish_prior_params(self, prior_params, z_t):
        """Residual mean (prior_residual) and log std clamp; shared by every _get_prior_params."""
        if self.prior_residual:
            prior_params = [prior_params[0] + z_t[:, None, :], prior_params[1]]
        if self.min_logstd is not None or self.max_logstd is not None:
            prior_params = [prior_params[0],
                            prior_params[1].clamp(min=self.min_logstd,
                                                  max=self.max_logstd)]
        return prior_params

    def _prepare_prior_input(self):
        # Validation and evaluation use the temperature of the current training
        # stage (upstream used 1.0, i.e. softer switches than the model was
        # trained with). Only training advances the schedule.
        temp_factor = self.temp_scheduler.get_factor(self.step)
        if self.training:
            self.step += 1
        return {'temp_factor': temp_factor}

    def requires_prev_state(self):
        return self.add_prev_state

    def _get_prior_params(self, z_t, action, tokenized_description=None, detach_weights=False, intv_targets=None, **kwargs):
        """
        Abstracting the execution of the networks for estimating the prior parameters.

        Parameters
        ----------
        z_t : torch.FloatTensor, shape [batch_size, num_latents]
              Latents at time step t, i.e. the input to the prior
        action : torch.FloatTensor, shape [batch_size, action_size]
        detach_weights : bool, default False
                         Whether to detach the weights of the prior network.
                         Not strictly used anymore, but can be useful for debugging.
        """
        action_feats, extra_info = self._get_action_feats(action, 
                z_t=z_t.reshape(action.shape[0], -1, z_t.shape[-1])[:,0], 
                detach_weights=detach_weights,
                tokenized_description=tokenized_description,
                intv_targets=intv_targets,
                **kwargs)
        
        if z_t.shape[0] > action_feats.shape[0]:
            sample_ext = int(z_t.shape[0] / action_feats.shape[0])
            action_feats = action_feats[:,None].expand(-1, sample_ext, -1, -1, -1).flatten(0, 1)

        net_inp = z_t
        context = self.context_layer(net_inp[...,None,:].expand(-1, self.num_latents, -1),
                                     detach_weights=detach_weights)
        net_inp_exp = net_inp.unflatten(-1, (self.num_latents, -1))
        block_inp = self.inp_layer(net_inp_exp,
                                   detach_weights=detach_weights)

        prior_inp = context[:, None, :, :] + block_inp[:, None, :, :] + action_feats
        prior_inp = prior_inp.flatten(0, 1)
        prior_params = self.out_layer(prior_inp, detach_weights=detach_weights)
        prior_params = prior_params.unflatten(0, action_feats.shape[:2])
        prior_params = prior_params.chunk(2, dim=-1)
        prior_params = [p.flatten(-2, -1) for p in prior_params]

        # Clamp the predicted log std, as EntangledTransition already does.
        #
        # This is the ONE place prior params are produced -- sample_based_nll,
        # kl_divergence (via sample_based_nll) and sample() all come through
        # here -- so bounding it here bounds every consumer.
        #
        # Why: unclamped, this head can drive log std arbitrarily far in either
        # direction, and a Gaussian NLL is unbounded when it does. Checkpoint
        # selection is on val_loss, so "best epoch" could be chosen by comparing
        # infinities.
        #
        # The bounds match EntangledTransition exactly ([-6, 2]) so the causal
        # and non-causal arms are subject to the same constraint and the
        # comparison is not confounded by one of them being free to diverge.
        #
        # NOTE ON EXISTING CHECKPOINTS: these are constructor defaults, so a
        # checkpoint trained before this change picks them up on reload and its
        # inference changes, because the upper tail of the predicted log std is
        # clipped. Numbers from CWM checkpoints trained without the bounds will not
        # reproduce exactly against this code.
        prior_params = self.finish_prior_params(prior_params, z_t)
        return prior_params, extra_info

    def enable_action_values(self, mode):
        """Give each latent's mechanism the continuous action values next to its interaction variable.

        The switch network becomes action_layer([I_i, v_i]) instead of action_layer(I_i), with
            gated   v_i = a * (I_i + 1) / 2   (latent i sees the values only while its switch is on)
            direct  v_i = a                   (every latent sees the raw values; I_i is an extra input)
        BISCUITNF.__init__ calls this after building every other module, so the rest of the model is
        initialised exactly as without it. The new layer starts at zero, as the original does.
        action_value_mask (unused) keeps the checkpoints' state_dict keys.
        """
        assert mode in ('gated', 'direct'), f"action_values must be 'gated' or 'direct', got {mode!r}"
        assert not self.text, 'action values do not support text actions'
        new = MultivarLinear(1 + self.action_size, self.c_hid, [self.num_latents]).to(self.action_layer.weight.device)
        new.weight.data.fill_(0.0)
        self.action_layer = new
        self.register_buffer('action_value_mask', torch.zeros(self.num_latents, self.action_size))
        self.action_values = mode

    def _action_feats_with_values(self, action, temp_factor=1.0, z_t=None, detach_weights=False, intv_targets=None):
        """_get_action_feats with action values (enable_action_values): the same interaction variables
        I = tanh(tau f(a [, z_t])), then action_layer([I_i, v_i])."""
        assert action.ndim == 2, f'expected action [batch, action_size], got {tuple(action.shape)}'
        inp = action
        if self.add_prev_state:
            inp = torch.cat([inp, self.switch_state(z_t)], dim=-1)
            if self.training:
                self.last_batch_prev_state = z_t.detach()
        inp = inp[..., None, :].expand(-1, self.num_latents, -1)
        logits = self.action_preprocess(inp, detach_weights=detach_weights)
        abs_logits = torch.abs(logits)
        I = torch.tanh(logits * temp_factor)
        if intv_targets is not None:
            I = I.clone()
            I[..., :intv_targets.shape[-1], :] = intv_targets.transpose(-1, -2) * 2 - 1
            I[..., intv_targets.shape[-1]:, :] = 0.
        values = action[..., None, :].expand(-1, self.num_latents, -1)
        if self.action_values == 'gated':
            values = values * (I + 1) / 2
        feats = self.action_layer(torch.cat([I, values], dim=-1), detach_weights=detach_weights)
        return feats.unsqueeze(dim=1), {'action': I, 'abs_logits': abs_logits, 'action_logits': logits}

    def _get_action_feats(self, action, tokenized_description=None, temp_factor=1.0, z_t=None, detach_weights=False, intv_targets=None, **kwargs):
        """
        Determining the interaction variables from the action and previous time step.

        Parameters
        ----------
        action : torch.FloatTensor, shape [batch_size, action_size]
                 Action/Regime variable at time step t+1 (i.e. causing change from t -> t+1)
        temp_factor: float, default 1.0
                     Temperature factor for the Tanh activation function
        z_t : torch.FloatTensor, shape [batch_size, num_latents]
              Latents at time step t, i.e. previous time step to condition interaction vars on
        detach_weights : bool, default False
                         Whether to detach the weights of the action preprocessing network.
                         Not strictly used anymore, but can be useful for debugging.
        """
        if self.action_values != 'none':
            return self._action_feats_with_values(action, temp_factor=temp_factor, z_t=z_t,
                                                  detach_weights=detach_weights, intv_targets=intv_targets)
        if self.add_prev_state:
            if action.ndim == 3:
                z_t = z_t[:,None,:].expand(-1, action.shape[1], -1)
            if self.training:
                self.last_batch_prev_state = z_t.detach()
            action = torch.cat([action, self.switch_state(z_t)], dim=-1)
        if action.ndim == 2:
            action = action[...,None,:].expand(-1, self.num_latents, -1)

        if self.text:
            with torch.no_grad():
                text_embeddings = self.text_encoder(tokenized_description, tokenized=True)
            text_embeddings = self.text_MLP(text_embeddings)
            text_embeddings = text_embeddings.unsqueeze(dim=1).expand(-1, self.num_latents, -1)
            encoded_action = self.encoding_layer(action)
            if not self.text_only:
                action = torch.cat([encoded_action, text_embeddings], dim=-1)
            else:
                action = text_embeddings
                if self.add_prev_state:
                    z_t = z_t[:,None,:].expand(-1, action.shape[1], -1)
                    action = torch.cat([action, self.switch_state(z_t)], dim=-1)

        action = self.action_preprocess(action, detach_weights=detach_weights)
        abs_logits = torch.abs(action)
        action_logits = action
        action = torch.tanh(action * temp_factor)
        
        if intv_targets is not None:
            # Replace the action with the interventional targets
            # intv targets has a lower dimensionality than action
            # so we have to expand it with zeros
            # action = torch.zeros_like(action)
            # action[:, :intv_targets.shape[-1], :] = intv_targets.transpose(-1, -2)
            action = action.clone()
            # intv_targets = intv_targets.squeeze(1)
            action[..., :intv_targets.shape[-1], :] = intv_targets.transpose(-1, -2) * 2 - 1
            action[..., intv_targets.shape[-1]:, :] = 0.

        action_feats = self.action_layer(action, detach_weights=detach_weights)
        action_feats = action_feats.unsqueeze(dim=1)
        return action_feats, {'action': action, 'abs_logits': abs_logits, 'action_logits': action_logits}

    def get_interaction_quantization(self, action, prev_state=None, soft=False, tokenized_description=None, tokenized=True):
        """
        Return (binarized) interaction variables.

        Parameters
        ----------
        action : torch.FloatTensor, shape [batch_size, action_size]
                 Action/Regime variable at time step t+1 (i.e. causing change from t -> t+1)
        prev_state : torch.FloatTensor, shape [batch_size, num_latents], default None
                     Latents at time step t, i.e. previous time step to condition interaction vars on.
                     If None, the last batch of latents is used if needed.
        soft : bool, default False
               Whether to return the soft (i.e. tanh output) or hard binarization.
        """
        if self.add_prev_state:
            if prev_state is None:
                if self.last_batch_prev_state is None:
                    # Default initialization of prev_state if not provided
                    prev_state_default = action.new_zeros(*action.shape[:-1], self.num_latents)
                else:
                    prev_state_default = self.last_batch_prev_state[0:1]
                    for _ in range(action.ndim - prev_state_default.ndim):
                        prev_state_default = prev_state_default.unsqueeze(0)
                    prev_state_default = prev_state_default.expand(*action.shape[:-1], self.num_latents)
            else:
                # Ensure prev_state is not modified here but later in the respective branches
                prev_state_default = prev_state
        
        if self.text:
            with torch.no_grad():
                text_embeddings = self.text_encoder(tokenized_description, tokenized=tokenized)
                if not tokenized:
                    text_embeddings = text_embeddings.repeat(action.shape[0], 1)
            text_embeddings = self.text_MLP(text_embeddings)

            if self.text_only:
                action = text_embeddings  # In this path, action is replaced with text_embeddings
                
                # Adjust prev_state for the text_only scenario
                if self.add_prev_state and prev_state is None:
                    prev_state = prev_state_default
                if prev_state is not None:
                    # Adjust dimensions of prev_state to match text_embeddings if necessary
                    if prev_state.ndim < action.ndim:
                        prev_state = prev_state.unsqueeze(1)  # Add dimension for sequence length
                    # prev_state = prev_state.expand(-1, action.size(1), -1)
                    action = torch.cat([action, self.switch_state(prev_state)], dim=-1)
            else:
                # For non-text_only scenario, encode action and then concatenate with text_embeddings
                encoded_action = self.encoding_layer(action[...,None,:].expand(-1, self.num_latents, -1))
                # if not tokenized and text_embeddings.ndim < encoded_action.ndim:
                #     text_embeddings = text_embeddings.repeat(encoded_action.shape[0], 1)
                text_embeddings = text_embeddings[...,None,:].expand(-1, self.num_latents, -1)
                action = torch.cat([encoded_action, text_embeddings], dim=-1)
                
                # Concatenate prev_state with action if required and not in text_only mode
                if self.add_prev_state:
                    if prev_state is None:
                        prev_state = prev_state_default
                    action = torch.cat([action, self.switch_state(prev_state)], dim=-1)

            action = self.action_preprocess(action).squeeze(dim=-1)
        else:
            # For scenarios without text, simply process action
            if self.add_prev_state and prev_state is None:
                prev_state = prev_state_default
            if self.add_prev_state:
                action = torch.cat([action, self.switch_state(prev_state)], dim=-1)
            action = self.action_preprocess(action[...,None,:].expand(-1, self.num_latents, -1)).squeeze(dim=-1)
        if soft:
            action_idx = torch.tanh(action)
        else:
            action_idx = (action > 0).long()
        return action_idx

    def kl_divergence(self, z_t, action, z_t1_mean, z_t1_logstd, z_t1_sample):
        return self.sample_based_nll(z_t=z_t[:,None,:], 
                                     z_t1=z_t1_sample[:,None,:],
                                     action=action,
                                     use_KLD=True,
                                     z_t1_logstd=z_t1_logstd,
                                     z_t1_mean=z_t1_mean)

    def sample_based_nll(self, z_t, z_t1, action, tokenized_description=None, use_KLD=False, z_t1_logstd=None, z_t1_mean=None, intv_targets=None):
        """
        Calculate the negative log likelihood of p(z^t1|z^t,I^t+1) in BISCUIT.
        For the NF, we cannot make use of the KL divergence since the normalizing flow 
        transforms the autoencoder distribution in a per-sample fashion. Nonetheless, to 
        improve stability and smooth gradients, we allow z^t and z^t1 to be multiple 
        samples for the same batch elements. 

        Parameters
        ----------
        z_t : torch.FloatTensor, shape [batch_size, num_samples, num_latents]
              Latents at time step t, i.e. the input to the prior, with potentially
              multiple samples over the second dimension.
        z_t1 : torch.FloatTensor, shape [batch_size, num_samples, num_latents]
               Latents at time step t+1, i.e. the samples to estimate the prior for.
               Multiple samples again over the second dimension.
        action : torch.FloatTensor, shape [batch_size, action_size]
                 Action/Regime variable at time step t+1 (i.e. causing change from t -> t+1)
        """
        batch_size, num_samples, _ = z_t.shape

        if len(action.shape) == 3:
            action = action.flatten(0, 1)
        
        extra_params = self._prepare_prior_input()

        # Obtain estimated prior parameters for p(z^t1|z^t,I^t+1)
        prior_params, extra_info = self._get_prior_params(z_t.flatten(0, 1), 
                                                          action=action,
                                                          tokenized_description=tokenized_description,
                                                          intv_targets=intv_targets,
                                                          **extra_params)

        if not use_KLD:
            prior_mean, prior_logstd = [p.unflatten(0, (batch_size, num_samples)) for p in prior_params]
            # prior_mean - shape [batch_size, num_samples, 1+num_blocks, num_latents]
            # Sample-based NLL
            nll = -gaussian_log_prob(prior_mean[:,None,:,:,:], prior_logstd[:,None,:,:,:], z_t1[:,:,None,None,:])
            nll = nll.mean(dim=[1, 2])  # Averaging over input and output samples - shape [batch_size, 1, num_latents]
            nll = nll.sum(dim=[1, 2])  # Summing over latents - shape [batch_size]
        else:
            prior_mean, prior_logstd = prior_params
            # KL-Divergence
            kld = kl_divergence(z_t1_mean[:,None,:], z_t1_logstd[:,None,:], prior_mean, prior_logstd)
            nll = kld.sum(dim=[1, 2])

        loss = self._calculate_loss(nll, **extra_info, **extra_params)

        return loss
    
    def sample(self, z_t, action, num_samples=1, tokenized_description=None, intv_targets=None, **kwargs):
        """
        Sample from the prior distribution p(z^t1|z^t,I^t+1) in BISCUIT.

        Parameters
        ----------
        z_t : torch.FloatTensor, shape [batch_size, num_latents]
              Latents at time step t, i.e. the input to the prior
        action : torch.FloatTensor, shape [batch_size, action_size]
                 Action/Regime variable at time step t+1 (i.e. causing change from t -> t+1)
        num_samples : int, default 1
                      Number of samples to draw from the prior
        """
        extra_params = self._prepare_prior_input()
        prior_params, extra_info = self._get_prior_params(z_t, action=action, tokenized_description=tokenized_description, intv_targets=intv_targets, **extra_params)
        prior_mean, prior_logstd = prior_params
        z_t1 = torch.randn(z_t.shape[0], num_samples, self.num_latents, device=z_t.device)
        z_t1 = z_t1 * torch.exp(prior_logstd) + prior_mean
        return z_t1, (prior_mean, prior_logstd)

    def _calculate_loss(self, nll, action_logits, **kwargs):
        """
        Calculate the loss of the prior network, combining NLL and regularizer.

        Parameters
        ----------
        nll : torch.FloatTensor, shape [batch_size]
              Negative log likelihood of the prior
        action_logits : torch.FloatTensor, shape [batch_size, action_size]
                        Logits of the action variable
        """
        loss = nll

        # Small regularizer on the logits of actions
        # In general, this is only needed to prevent the logits to explode in the first
        # iterations and giving them a negative bias (i.e. 1 for interventional, -1/0 for observational)
        action_logits = action_logits.squeeze(dim=-1)
        logit_reg = self.logit_reg_factor * ((1 + torch.sign(action_logits) + action_logits - action_logits.detach()) ** 2)
        logit_reg = logit_reg.sum(dim=-1)
        logit_reg += self.logit_reg_factor * 0.01 * (action_logits ** 2).mean(dim=-1)
        loss = loss + logit_reg - logit_reg.detach()
        return loss

    def set_variable_alignments(self, variable_alignments):
        if isinstance(variable_alignments, np.ndarray):
            variable_alignments = torch.from_numpy(variable_alignments)
        self.variable_alignments = variable_alignments

    def get_variable_alignments(self):
        return self.variable_alignments

    def allow_sign_flip(self):
        return True