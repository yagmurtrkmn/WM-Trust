import torch
from transformers import AutoTokenizer
# append the parent dir to path
import sys
sys.path.append('../')
sys.path.append('../../../')
from models.shared import CausalEncoder
from models.biscuit_nf import BISCUITNF
from torch import nn
from causal_mappers import CausalMapper, CausalMappers, DenseCausalMapper, MLP, MultiHeadMLP


def _register_mapper_pickle_classes():
    """Allow loading mappers saved from causal_mappers_all.py (__main__.MLP)."""
    main_module = sys.modules.get('__main__')
    if main_module is not None and not hasattr(main_module, 'MLP'):
        main_module.MLP = MLP


def load_models(crl_model_path, autoencoder_path, causal_mapper_path, tokenizer_path, single_causal_mapper=False, nl_model_path=None, device='cuda'):
    _register_mapper_pickle_classes()
    causal_mapper_params = torch.load(
        causal_mapper_path, map_location=device, weights_only=False
    )
    target_assignment = causal_mapper_params['target_assignment']
    encs_mean = causal_mapper_params['all_encs_mean']
    encs_std = causal_mapper_params['all_encs_std']
    causal_var_info = causal_mapper_params['causal_var_info']
    if single_causal_mapper:
        causal_encoder_sd = causal_mapper_params['model_state_dict']
        causal_encoder = CausalEncoder(c_hid=256, lr=4e-3, causal_var_info=causal_var_info, single_linear=True, c_in=80)
        causal_encoder.load_state_dict(causal_encoder_sd)
        causal_mapper = CausalMapper(causal_encoder, encs_mean, encs_std, target_assignment)
    else:
        causal_encoders = causal_mapper_params['causal_encoders']
        causal_mapper = CausalMappers(causal_encoders, target_assignment, encs_mean, encs_std, device=device)
    crl_model = BISCUITNF.load_from_checkpoint(
        crl_model_path, autoencoder_checkpoint=autoencoder_path, map_location=device
    )
    if nl_model_path:
        nl_model = torch.load(nl_model_path, map_location=device, weights_only=False)
    else:
        nl_model = None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return crl_model, causal_mapper, nl_model, tokenizer


def load_ncwm_models(ncwm_model_path, autoencoder_path, dense_mapper_path, tokenizer_path,
                     nl_model_path=None, device='cuda', ncwm_model_type='auto'):
    """Load the non-causal world model and its dense readout.

    Returns the same 4-tuple as ``load_models`` so both world models are
    constructed through an identical code path.

    ``ncwm_model_type``: ``auto`` | ``identity`` | ``flow`` | ``vae``
    (aliases ``ncwm``, ``ncwm_vae``). Identity and flow both use ``models.ncwm.NCWM``;
    the checkpoint's ``use_flow`` selects IdentityFlow vs AutoregNormalizingFlow.
    """
    from models.ncwm_loading import load_ncwm_checkpoint

    mapper_params = torch.load(dense_mapper_path, map_location=device, weights_only=False)
    mapper = MultiHeadMLP(input_size=mapper_params['input_size'],
                          output_sizes=mapper_params['output_sizes'],
                          output_types=mapper_params['output_types'])
    mapper.load_state_dict(mapper_params['model_state_dict'])
    causal_mapper = DenseCausalMapper(mapper,
                                      mapper_params['all_encs_mean'],
                                      mapper_params['all_encs_std'],
                                      device=device)
    ncwm_model = load_ncwm_checkpoint(ncwm_model_path, autoencoder_checkpoint=autoencoder_path,
                                      model_type=ncwm_model_type, device=device)
    if nl_model_path:
        nl_model = torch.load(nl_model_path, map_location=device, weights_only=False)
    else:
        nl_model = None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return ncwm_model, causal_mapper, nl_model, tokenizer