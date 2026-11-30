"""
Train the dense readout for the non-causal world model (NCWM).

The CWM reads each causal variable off its own small latent subset, chosen by an
R^2-derived target assignment (see ``causal_mappers_all.py``). That sparsity is
part of the causal machinery, so the NCWM must not inherit it: here a single
``MultiHeadMLP`` sees the entire latent vector and predicts every causal variable
from it.

Run this after ``experiments/train_ncwm.py`` and point ``--autoencoder_path`` at the
same autoencoder the CWM uses.
"""

import argparse
import json
import os

import torch
from torch.utils import data

from causal_mappers_all import (
    MultiHeadMLP,
    continuous_head_activation,
    encode_dataset,
    evaluate_baseline_model,
    load_dataset,
    set_seed,
    train_multi_head_model,
)


def load_ncwm(model_path, autoencoder_path, model_type='auto', device='cuda'):
    from models.ncwm_loading import load_ncwm_checkpoint
    return load_ncwm_checkpoint(model_path, autoencoder_checkpoint=autoencoder_path,
                                model_type=model_type, device=device)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Train the dense causal readout for the NCWM.')
    parser.add_argument('--environment', type=str, choices=['ithor', 'gridworld'], default='gridworld')
    parser.add_argument('--data_folder', type=str, default=None)
    parser.add_argument('--model_path', type=str, required=True,
                        help='NCWM checkpoint produced by experiments/train_ncwm.py or '
                             'experiments/train_ncwm_vae.py.')
    parser.add_argument('--model_type', type=str, default='auto',
                        choices=['auto', 'ncwm', 'ncwm_vae'],
                        help='Second stage the checkpoint was trained with. Inferred from the '
                             'checkpoint by default.')
    parser.add_argument('--autoencoder_path', type=str, default=None,
                        help='Must be the same autoencoder the CWM uses.')
    parser.add_argument('--subsample_percentage', type=float, default=0.1)
    parser.add_argument('--output_folder', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def main():
    set_seed()
    args = parse_arguments()
    environment = args.environment

    data_folder = args.data_folder or f'data/{environment}/'
    autoencoder_path = args.autoencoder_path or f'pretrained_models/AE_{environment}/AE_40l_64hid.ckpt'
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model = load_ncwm(args.model_path, autoencoder_path, model_type=args.model_type, device=device)

    # The flow and VAE variants produce different latents, so they must not share an
    # output folder: the encoded-dataset cache below is keyed only by split and
    # subsample percentage and would otherwise be silently reused across variants.
    variant = 'ncwm_vae' if type(model).__name__ == 'NCWMVAE' else 'ncwm'
    output_folder = args.output_folder or f'{variant}_mappers_outputs_{environment}/'
    os.makedirs(output_folder, exist_ok=True)

    subsample_str = f'subsample_{args.subsample_percentage}'
    encoded_train_path = os.path.join(output_folder, f'encoded_train_dataset_{subsample_str}_{environment}.pt')
    stats_path = os.path.join(output_folder, f'normalization_stats_{subsample_str}_{environment}.pt')

    if os.path.exists(encoded_train_path) and os.path.exists(stats_path):
        print(f'Loading encoded train dataset from {encoded_train_path}')
        encoded_dataset = torch.load(encoded_train_path, weights_only=False)
        stats = torch.load(stats_path, weights_only=False)
        all_encs_mean, all_encs_std = stats['mean'], stats['std']
    else:
        raw = load_dataset(environment, data_folder, split='val',
                           subsample_percentage=args.subsample_percentage)
        encoded_dataset = encode_dataset(model, raw, device=device)
        torch.save(encoded_dataset, encoded_train_path)
        train_encs, _ = encoded_dataset.tensors
        all_encs_mean = train_encs.mean(dim=0, keepdim=True)
        all_encs_std = train_encs.std(dim=0, keepdim=True).clamp(min=1e-2)
        torch.save({'mean': all_encs_mean, 'std': all_encs_std}, stats_path)

    train_encs, train_latents = encoded_dataset.tensors
    train_encs = (train_encs - all_encs_mean) / all_encs_std
    encoded_dataset = data.TensorDataset(train_encs, train_latents)

    train_size = int(0.8 * len(encoded_dataset))
    train_dataset, val_dataset = data.random_split(
        encoded_dataset, lengths=[train_size, len(encoded_dataset) - train_size],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = data.DataLoader(train_dataset, batch_size=512, shuffle=True, drop_last=False)
    val_loader = data.DataLoader(val_dataset, batch_size=512, shuffle=False, drop_last=False)

    causal_var_info = model.hparams.causal_var_info
    if environment == 'ithor':
        output_sizes = [int(v.split('_')[1][0]) for v in causal_var_info.values()]
    else:
        output_sizes = [int(v.split('_')[1]) for v in causal_var_info.values()]
    output_types = ['continuous' if 'continuous' in v else 'categorical' for v in causal_var_info.values()]

    mapper = MultiHeadMLP(input_size=train_encs.shape[1],
                          output_sizes=output_sizes,
                          output_types=output_types,
                          continuous_activation=continuous_head_activation(environment))
    train_multi_head_model(mapper, train_loader, val_loader, causal_var_info,
                           device=device, epochs=args.epochs)

    encoded_test_path = os.path.join(output_folder, f'encoded_test_dataset_{environment}.pt')
    if os.path.exists(encoded_test_path):
        print(f'Loading encoded test dataset from {encoded_test_path}')
        encoded_test_dataset = torch.load(encoded_test_path, weights_only=False)
    else:
        raw_test = load_dataset(environment, data_folder, split='test', subsample_percentage=1.0)
        encoded_test_dataset = encode_dataset(model, raw_test, device=device)
        torch.save(encoded_test_dataset, encoded_test_path)

    test_encs, test_latents = encoded_test_dataset.tensors
    test_encs = (test_encs - all_encs_mean) / all_encs_std
    evaluate_baseline_model(mapper, data.TensorDataset(test_encs, test_latents),
                            causal_var_info, output_folder, f'{variant}_{environment}', device=device)

    save_path = os.path.join(output_folder, f'dense_mapper_{environment}.pt')
    torch.save({
        'model_state_dict': mapper.state_dict(),
        'input_size': train_encs.shape[1],
        'output_sizes': output_sizes,
        'output_types': output_types,
        'all_encs_mean': all_encs_mean,
        'all_encs_std': all_encs_std,
        'causal_var_info': causal_var_info,
    }, save_path)
    print(f'Dense causal mapper saved to {save_path}')

    with open(os.path.join(output_folder, f'causal_var_info_{environment}.json'), 'w') as f:
        json.dump(causal_var_info, f)


if __name__ == '__main__':
    main()
