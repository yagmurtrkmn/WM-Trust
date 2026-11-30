"""
Run file for training the non-causal world model (NCWM) ablation.

Mirrors ``experiments/train_nf.py`` argument for argument, and reuses its
encoding cache, so the NCWM sees exactly the same frozen autoencoder encodings
and the same text actions as BISCUIT-NF. Pass the *same* ``--autoencoder_checkpoint``
you used for the CWM, otherwise differences in perception will be confounded with
differences in causal structure.

By default the flow is an identity map. Pass ``--use_flow`` to insert the same
``AutoregNormalizingFlow`` as BISCUIT-NF in front of the dense transition,
without interaction variables or a factorised prior.

Each run writes train/val curves under the TensorBoard log dir:

  checkpoints/NCWM/<run_name>/version_*/loss_curves.csv
  checkpoints/NCWM/<run_name>/version_*/loss_curves.png

Compare setups after training:

  python experiments/ncwm_loss_curves.py \\
    path/to/run_a/loss_curves.csv=512h3L \\
    path/to/run_b/loss_curves.csv=1024h3L \\
    --out compare_ncwm.png
"""

import os
import sys
print(os.getcwd())
sys.path.append('../')

from models.ncwm import NCWM
from experiments.train_nf import encode_dataset
from experiments.utils import train_model, load_datasets, get_default_parser, print_params
import wandb
from pytorch_lightning.loggers import WandbLogger


def count_trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def learned_params(transition):
    """Trainable parameters excluding the frozen text encoder, which both models share."""
    n = count_trainable(transition)
    if getattr(transition, 'text', False):
        n -= count_trainable(transition.text_encoder)
    return n


def suggest_hidden_dim(model, target):
    """Hidden width that would bring the NCWM's parameter count closest to ``target``."""
    transition = model.prior_t1
    num_layers = model.hparams.num_layers
    num_latents = model.hparams.num_latents
    in_dim = num_latents + transition.act_dim
    # Everything outside the dense stack (the text projection) stays fixed.
    fixed = (learned_params(transition)
             - count_trainable(transition.net)
             - count_trainable(transition.out_layer))

    def total(hidden):
        n = (in_dim + 1) * hidden
        n += (num_layers - 1) * (hidden * hidden + hidden)
        n += (hidden + 1) * 2 * num_latents
        return fixed + n

    return min(range(32, 4097, 16), key=lambda h: abs(total(h) - target))


def report_capacity(model, crl_model_path=None, autoencoder_checkpoint=None):
    """Print the NCWM size next to the CWM's so the ablation can be capacity-matched.

    Two readings are defensible and they differ a lot here, so both are shown:
    matching the *transition* alone treats the flow as part of the representation,
    while matching transition + flow equalises total learned capacity.
    """
    ncwm_trans = learned_params(model.prior_t1)
    ncwm_flow = count_trainable(model.flow)
    print(f'-> NCWM transition: {ncwm_trans:,} | NCWM flow: {ncwm_flow:,} '
          f'| NCWM total: {ncwm_trans + ncwm_flow:,}')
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
    ncwm_params = ncwm_trans + ncwm_flow
    for label, target in [('transition only', prior_params),
                          ('transition + flow', prior_params + flow_params)]:
        print(f'   vs {label}: ratio {ncwm_params / max(target, 1):.2f}, '
              f'match at --hidden_dim {suggest_hidden_dim(model, target - ncwm_flow)}')


if __name__ == '__main__':
    parser = get_default_parser()
    parser.add_argument('--autoencoder_checkpoint', type=str, required=True)
    parser.add_argument('--c_hid', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Width of the dense transition network. Pass --crl_model_path to have '
                             'the capacity-matched widths printed for your own CWM checkpoint '
                             'before training starts.')
    parser.add_argument('--num_layers', type=int, default=3,
                        help='Number of hidden layers in the dense transition network.')
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--num_latents', type=int, default=40)
    parser.add_argument('--try_encodings', type=bool, default=True)
    parser.add_argument('--text', default=False, action='store_true')
    parser.add_argument('--text_only', default=False, action='store_true')
    parser.add_argument('--text_encoder', type=str, default='sentence_transformer')
    parser.add_argument('--lr_text', type=float, default=1e-4)
    parser.add_argument('--wandb', default=False, action='store_true')
    parser.add_argument('--subsample_percentage', type=float, default=1.0)
    parser.add_argument('--subsample_chunk', type=int, default=1)
    parser.add_argument('--debug_data', default=False, action='store_true')
    parser.add_argument('--stop_grad', default=False, action='store_true')
    parser.add_argument('--noise_level', type=float, default=-1)
    parser.add_argument('--scale_latents', type=float, default=1.0)
    parser.add_argument('--no_predict_delta', default=False, action='store_true',
                        help='Predict the next latent directly instead of a residual.')
    parser.add_argument('--use_flow', default=False, action='store_true',
                        help='Insert AutoregNormalizingFlow before the dense transition. '
                             'Does not add interaction variables or a factorised prior.')
    parser.add_argument('--num_flows', type=int, default=6)
    parser.add_argument('--hidden_per_var', type=int, default=16)
    parser.add_argument('--flow_act_fn', type=str, default='silu')
    parser.add_argument('--max_steps', type=int, default=-1)
    parser.add_argument('--crl_model_path', type=str, default=None,
                        help='Optional BISCUIT-NF checkpoint, used only to report its '
                             'transition size so the NCWM can be capacity-matched.')
    # Accepted for parity with train_nf.py so the same launch scripts work.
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

    textornot = 'text' if args.text else 'notext'
    textornot += '_textonly' if args.text_only else ''
    flow_tag = f'flow{args.num_flows}' if args.use_flow else 'identity'
    logger_name = (f'NCWM_{args.num_latents}l_{args.hidden_dim}h{args.num_layers}L_{args.c_hid}hid_'
                   f'{data_name}_{textornot}_{flow_tag}_ss{args.subsample_percentage}_sc{args.subsample_chunk}_'
                   f'numsamples{args.num_samples}_noiselvl{args.noise_level}')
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
        model_class=NCWM,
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
