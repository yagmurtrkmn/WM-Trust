import torch
from transformers import AutoTokenizer
from open_clip import get_tokenizer
# append the parent dir to path
import os
import sys
sys.path.append('../')
from models.shared import CausalEncoder
from models.biscuit_nf import BISCUITNF
from torch import nn
from causal_mappers import CausalMapper, CausalMappers, DenseCausalMapper, MLP, MultiHeadMLP


def _register_mapper_pickle_classes():
    main_module = sys.modules.get('__main__')
    if main_module is not None and not hasattr(main_module, 'MLP'):
        main_module.MLP = MLP


def _expand_ithor_target_assignment(ta: torch.Tensor) -> torch.Tensor:
    """Expand collapsed iTHOR target assignment to per-causal-variable columns."""
    return torch.cat([
        ta[:, :1].repeat(1, 1),
        ta[:, 1:2].repeat(1, 6),
        ta[:, 2:4].repeat(1, 1),
        ta[:, 4:5].repeat(1, 4),
        ta[:, 5:].repeat(1, 1),
    ], dim=1)


def _align_target_assignment(target_assignment, causal_encoders, environment='ithor'):
    """Ensure target_assignment column sums match each MLP's input size."""
    expected = [int(m.layers[0].in_features) for m in causal_encoders]
    current = [int(target_assignment[:, i].sum().item()) for i in range(target_assignment.shape[1])]
    if current == expected:
        return target_assignment

    if environment == 'ithor' and target_assignment.shape[1] < len(causal_encoders):
        expanded = _expand_ithor_target_assignment(target_assignment)
        expanded_sums = [int(expanded[:, i].sum().item()) for i in range(expanded.shape[1])]
        if expanded_sums == expected:
            print('Expanded collapsed iTHOR target_assignment to match causal encoder inputs.')
            return expanded

    raise ValueError(
        'target_assignment column sums do not match causal encoder input sizes.\n'
        f'  assignment sums={current}\n'
        f'  encoder in_features={expected}\n'
        'Re-save mappers with ta_expanded, or pass a compatible target_assignment.'
    )


def load_models(crl_model_path, autoencoder_path, causal_mapper_path, tokenizer_path, single_causal_mapper=False, nl_model_path=None, device='cuda', tokenizer_type='open_clip'):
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
        target_assignment = _align_target_assignment(
            target_assignment, causal_encoders, environment='ithor'
        )
        causal_mapper = CausalMappers(causal_encoders, target_assignment, encs_mean, encs_std, device=device)

    # Must be autoencoder_checkpoint (Lightning hparam name). Using autoencoder_path=
    # ignores the CLI path and loads the stale path stored inside the BISCUIT .ckpt.
    autoencoder_path = os.path.abspath(autoencoder_path)
    crl_model_path = os.path.abspath(crl_model_path)
    if not os.path.isfile(autoencoder_path):
        raise FileNotFoundError(f'Autoencoder checkpoint not found: {autoencoder_path}')
    if not os.path.isfile(crl_model_path):
        raise FileNotFoundError(f'BISCUIT checkpoint not found: {crl_model_path}')
    print(f'Loading BISCUIT from {crl_model_path}')
    print(f'Loading AE from {autoencoder_path}')
    crl_model = BISCUITNF.load_from_checkpoint(
        crl_model_path, autoencoder_checkpoint=autoencoder_path, map_location=device
    )
    if nl_model_path:
        nl_model = torch.load(nl_model_path, map_location=device, weights_only=False)
    else:
        nl_model = None
    if tokenizer_type == 'hf':
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    elif tokenizer_type == 'open_clip':
        tokenizer = get_tokenizer(tokenizer_path).tokenizer
    return crl_model, causal_mapper, nl_model, tokenizer


def load_ncwm_models(ncwm_model_path, autoencoder_path, dense_mapper_path, tokenizer_path,
                     nl_model_path=None, device='cuda', ncwm_model_type='auto',
                     tokenizer_type='open_clip'):
    """Load NCWM (identity/flow) or NCWM-VAE plus dense readout.

    Returns the same 4-tuple as ``load_models`` so CWM and NCWM share one code path.
    ``ncwm_model_type``: auto | identity | flow | vae (aliases: ncwm, ncwm_vae).
    """
    from models.ncwm_loading import load_ncwm_checkpoint

    mapper_params = torch.load(dense_mapper_path, map_location=device, weights_only=False)
    mapper = MultiHeadMLP(
        input_size=mapper_params['input_size'],
        output_sizes=mapper_params['output_sizes'],
        output_types=mapper_params['output_types'],
    )
    mapper.load_state_dict(mapper_params['model_state_dict'])
    causal_mapper = DenseCausalMapper(
        mapper,
        mapper_params['all_encs_mean'],
        mapper_params['all_encs_std'],
        device=device,
    )
    autoencoder_path = os.path.abspath(autoencoder_path)
    ncwm_model_path = os.path.abspath(ncwm_model_path)
    if not os.path.isfile(autoencoder_path):
        raise FileNotFoundError(f'Autoencoder checkpoint not found: {autoencoder_path}')
    if not os.path.isfile(ncwm_model_path):
        raise FileNotFoundError(f'NCWM checkpoint not found: {ncwm_model_path}')
    print(f'Loading NCWM ({ncwm_model_type}) from {ncwm_model_path}')
    print(f'Loading AE from {autoencoder_path}')
    ncwm_model = load_ncwm_checkpoint(
        ncwm_model_path,
        autoencoder_checkpoint=autoencoder_path,
        model_type=ncwm_model_type,
        device=device,
    )
    if nl_model_path:
        nl_model = torch.load(nl_model_path, map_location=device, weights_only=False)
    else:
        nl_model = None
    if tokenizer_type == 'hf':
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    elif tokenizer_type == 'open_clip':
        tokenizer = get_tokenizer(tokenizer_path).tokenizer
    else:
        raise ValueError(f'Unknown tokenizer_type: {tokenizer_type}')
    return ncwm_model, causal_mapper, nl_model, tokenizer
