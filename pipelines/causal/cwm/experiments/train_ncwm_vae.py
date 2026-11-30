"""
Run file for training the non-causal world model with a VAE second stage.

Mirrors ``experiments/train_ncwm.py`` and reuses its encoding cache, so the
NCWM-VAE sees exactly the same frozen autoencoder encodings and the same text
actions as BISCUIT-NF and the flow-based NCWM. Pass the *same*
``--autoencoder_checkpoint`` you used for the CWM.

The difference from ``train_ncwm.py`` is that the encodings are mapped into the
transition's latent space by a VAE rather than by a normalising flow, so there
are two latent widths to set: ``--ae_latents`` is the width of the autoencoder
encodings that the VAE reads, and ``--num_latents`` is the width of the VAE
latent space the transition operates on.
"""

import os
import sys
print(os.getcwd())
sys.path.append('../')

from models.ncwm_vae import NCWMVAE
from experiments.train_nf import encode_dataset
from experiments.train_ncwm import count_trainable, learned_params
from experiments.utils import train_model, load_datasets, get_default_parser, print_params
import wandb
from pytorch_lightning.loggers import WandbLogger


def report_capacity(model, crl_model_path=None, autoencoder_checkpoint=None):
    """Print the NCWM-VAE size next to the CWM's so the ablation can be capacity-matched."""
    trans = learned_params(model.prior_t1)
    vae = count_trainable(model.encoder) + count_trainable(model.decoder)
    print(f'-> NCWM-VAE transition: {trans:,} | VAE encoder+decoder: {vae:,} '
          f'| total: {trans + vae:,}')
    if crl_model_path is None:
        print('   (pass --crl_model_path <biscuit.ckpt> to compare against the CWM)')
        return
    from models.biscuit_nf import BISCUITNF
    crl_model = BISCUITNF.load_from_checkpoint(crl_model_path,
                                               autoencoder_checkpoint=autoencoder_checkpoint,
                                               map_location='cpu')
    prior_params = learned_params(crl_model.prior_t1)
    flow_params = count_trainable(crl_model.flow)
    print(f'-> CWM prior: {prior_params:,} | CWM flow: {flow_params:,} '
          f'| CWM total: {prior_params + flow_params:,}')
    print(f'   ratio (transition only): {trans / max(prior_params, 1):.2f}')
    print(f'   ratio (transition + representation): '
          f'{(trans + vae) / max(prior_params + flow_params, 1):.2f}')


if __name__ == '__main__':
    parser = get_default_parser()
    parser.add_argument('--autoencoder_checkpoint', type=str, required=True)
    parser.add_argument('--c_hid', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Width of the dense transition network.')
    parser.add_argument('--num_layers', type=int, default=3,
                        help='Number of hidden layers in the dense transition network.')
    parser.add_argument('--num_latents', type=int, default=40,
                        help='Width of the VAE latent space the transition operates on.')
    parser.add_argument('--ae_latents', type=int, default=-1,
                        help='Width of the autoencoder encodings the VAE reads. '
                             'Defaults to --num_latents.')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='Weight on the KL term. 1.0 is the exact BISCUIT-VAE ELBO. '
                             'The reconstruction target is a latent vector rather than an '
                             'image here, so this usually needs tuning.')
    parser.add_argument('--noise_level', type=float, default=0.0,
                        help='Noise added to the encodings before the VAE encoder. Pass a '
                             'negative value to use the autoencoder\'s own noise level, which '
                             'matches the input distribution BISCUIT-NF sees.')
    parser.add_argument('--try_encodings', type=bool, default=True)
    parser.add_argument('--text', default=False, action='store_true')
    parser.add_argument('--text_only', default=False, action='store_true')
    parser.add_argument('--text_encoder', type=str, default='sentence_transformer')
    parser.add_argument('--lr_text', type=float, default=1e-4)
    parser.add_argument('--wandb', default=False, action='store_true')
    parser.add_argument('--subsample_percentage', type=float, default=1.0)
    parser.add_argument('--subsample_chunk', type=int, default=1)
    parser.add_argument('--debug_data', default=False, action='store_true')
    parser.add_argument('--scale_latents', type=float, default=1.0)
    parser.add_argument('--no_predict_delta', default=False, action='store_true',
                        help='Predict the next latent directly instead of a residual.')
    parser.add_argument('--max_steps', type=int, default=-1)
    parser.add_argument('--crl_model_path', type=str, default=None,
                        help='Optional BISCUIT-NF checkpoint, used only to report its size '
                             'so the NCWM-VAE can be capacity-matched.')
    # Accepted for parity with train_ncwm.py so the same launch scripts work.
    parser.add_argument('--perfect_intv', default=False, action='store_true')
    parser.add_argument('--pass_gt_causals', default=False, action='store_true')
    parser.add_argument('--transform_gt', default=False, action='store_true')

    args = parser.parse_args()
    model_args = vars(args)
    if not args.text and args.text_only:
        raise ValueError('Cannot have text_only=True without text=True')
    if args.perfect_intv:
        raise ValueError('--perfect_intv supplies ground-truth intervention targets, which the '
                         'NCWM deliberately does not use. Drop the flag.')

    datasets, data_loaders, data_name = load_datasets(args)

    if args.max_steps > 0:
        model_args['max_iters'] = args.max_steps
        steps_per_epoch = len(data_loaders['train'])
        model_args['max_epochs'] = (args.max_steps + steps_per_epoch - 1) // steps_per_epoch
    else:
        model_args['max_epochs'] = args.max_epochs
        model_args['max_iters'] = args.max_epochs * len(data_loaders['train'])

    model_args['data_folder'] = [s for s in args.data_dir.split('/') if len(s) > 0][-1]
    model_args['width'] = datasets['train'].get_img_width()
    model_args['img_width'] = datasets['train'].get_img_width()
    if hasattr(datasets['train'], 'action_size'):
        model_args['action_size'] = datasets['train'].action_size()
    model_args['predict_delta'] = not args.no_predict_delta
    # The VAE reads autoencoder encodings, so its input width is the AE latent width.
    model_args['c_in'] = args.ae_latents if args.ae_latents > 0 else args.num_latents

    textornot = 'text' if args.text else 'notext'
    textornot += '_textonly' if args.text_only else ''
    logger_name = (f'NCWMVAE_{args.num_latents}l_{model_args["c_in"]}ae_'
                   f'{args.hidden_dim}h{args.num_layers}L_{args.c_hid}hid_{data_name}_{textornot}_'
                   f'beta{args.beta}_ss{args.subsample_percentage}_sc{args.subsample_chunk}_'
                   f'noiselvl{args.noise_level}')
    args_logger_name = model_args.pop('logger_name', '')
    if len(args_logger_name) > 0:
        logger_name += '/' + args_logger_name

    callback_kwargs = {
        'dataset': datasets['train'],
        'correlation_dataset': datasets['val'],
        'correlation_test_dataset': datasets['test'],
        'next_step_dataset': datasets['val_seq'],
    }

    print_params(logger_name, model_args)

    if args.wandb:
        run = wandb.init(project='BISCUIT', name=logger_name, config=model_args)
        wandb.config.update(args, allow_val_change=True)
        logger = WandbLogger(name=logger_name, project='BISCUIT', config=model_args, experiment=run)
        logger.log_hyperparams(model_args)
    else:
        logger = None

    check_val_every_n_epoch = model_args.pop('check_val_every_n_epoch', -1)
    if check_val_every_n_epoch <= 0:
        check_val_every_n_epoch = 5 if not args.cluster else 10

    def before_running(model):
        report_capacity(model, args.crl_model_path, args.autoencoder_checkpoint)
        encode_dataset(model, list(datasets.values()), args)

    train_model(
        model_class=NCWMVAE,
        train_loader=data_loaders['train'],
        val_loader=data_loaders['val_seq'],
        test_loader=data_loaders['test_seq'],
        logger_name=logger_name,
        check_val_every_n_epoch=check_val_every_n_epoch,
        progress_bar_refresh_rate=0 if args.cluster else 1,
        callback_kwargs=callback_kwargs,
        var_names=datasets['train'].target_names(),
        op_before_running=before_running,
        save_last_model=True,
        cluster_logging=args.cluster,
        causal_var_info=datasets['train'].get_causal_var_info(),
        wandb_logger=logger,
        **model_args
    )
