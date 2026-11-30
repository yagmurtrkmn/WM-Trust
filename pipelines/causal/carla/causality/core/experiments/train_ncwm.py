"""
Train the non-causal world model (NCWM) on CARLA.

    python core/experiments/train_ncwm.py --data_dir <data dir> --autoencoder_checkpoint <FlowPoolAE ckpt> \
        --held_dir <held pairs> --balance strength [--use_flow] --hidden_dim 3760 --transition_lr LR <flags>

Same data (0.5 s held pairs, --held_dir; balanced training draws, --balance), observation and schedule as
core/experiments/train_cwm.py. --transition_lr puts the dense transition in its own AdamW group (the flow keeps
--lr). Checkpoints: <wandb dir>/<run>/files/checkpoints (best validation loss, and last).

"""

import os

from models.ncwm import NCWM
from experiments.utils import (train_model, load_datasets, get_default_parser, print_params, encode_dataset,
                               preflight_autoencoder, wandb_logger, LossPrinter, SnapEpochs)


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
    # strict=False: only parameter counts are read. With a different encoder than the
    # reference CWM was trained on (e.g. --obs flowpool against an RGB CWM) the stored
    # autoencoder.* weights do not fit the rebuilt autoencoder; prior and flow are unaffected.
    crl_model = BISCUITNF.load_from_checkpoint(crl_model_path,
                                               autoencoder_checkpoint=autoencoder_checkpoint,
                                               map_location='cpu', strict=False)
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
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='AdamW weight decay on flow + transition (text MLP keeps its own 0.01)')
    parser.add_argument('--wandb', default=True, action='store_true')
    # Same shape as train_nf.py: --wandb is store_true with default=True, so it
    # can never be turned off without an explicit opposite flag.
    parser.add_argument('--no_wandb', dest='wandb', action='store_false',
                        help='disable Weights & Biases logging')
    parser.add_argument('--wandb_dir', type=str, default=None,
                        help='W&B run directory. Default: $WANDB_DIR or causality/wandb.')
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
    parser.add_argument('--flow_init_std_factor', type=float, default=0.2)
    parser.add_argument('--max_steps', type=int, default=-1,
                        help='Maximum number of training steps')
    parser.add_argument('--crl_model_path', type=str, default=None,
                        help='Optional BISCUIT-NF checkpoint, used only to report its '
                             'transition size so the NCWM can be capacity-matched.')
    parser.add_argument('--accumulate_grad_batches', type=int, default=1,
                        help='Run this many micro-batches per optimizer step. '
                             'Lets a large effective batch fit on a smaller GPU.')
    # Accepted for parity with train_nf.py so the same launch scripts work.
    parser.add_argument('--perfect_intv', default=False, action='store_true')
    parser.add_argument('--pass_gt_causals', default=False, action='store_true')
    parser.add_argument('--transform_gt', default=False, action='store_true')

    # ------------------------------------------------------------------
    # CARLA dataset flags. These must stay identical to train_nf.py: they are
    # read out of `args` by experiments/utils.load_datasets via getattr, so a
    # flag that is missing here is silently dropped rather than erroring, and
    # the NCWM would quietly train on a different dataset than the CWM.
    # ------------------------------------------------------------------
    parser.add_argument('--causal_subset', type=str, nargs='+', default=None,
                        help='CARLA only: which causal variables to expose. '
                             'Defaults to CarlaDataset.DEFAULT_SUBSET.')
    parser.add_argument('--use_diff', action='store_true',
                        help='CARLA only: frame difference as a 4th channel')
    parser.add_argument('--obs', type=str, default='rgb', choices=['rgb', 'flowpool', 'gt'],
                        help="CARLA only: 'flowpool' = pooled RAFT optical flow instead of "
                             "RGB [+ diff] (models/ae/flowpool.py); 'gt' = the normalised ground-truth "
                             'causal variables (P1 oracle, prepare/gt_oracle_ae.py)')
    parser.add_argument('--norm_quantile', type=float, default=0.0,
                        help='CARLA only: take normalization bounds from this '
                             'percentile instead of the min/max (0 = min/max)')
    parser.add_argument('--chan_norm', type=str, default='asinh',
                        choices=['none', 'std', 'asinh'],
                        help='CARLA only: input channel normalization. MUST '
                             'match what the autoencoder was trained with; '
                             'asserted against the checkpoint below.')
    parser.add_argument('--diff_a', type=float, default=20.0,
                        help='CARLA only: asinh scale for the diff channel')
    parser.add_argument('--norm_k', type=float, default=3.0,
                        help='CARLA only: std-clip factor for chan_norm')
    parser.add_argument('--throttle_tau', type=float, default=None,
                        help='CARLA only: throttle threshold for the ego_speed intervention')
    parser.add_argument('--brake_tau', type=float, default=None,
                        help='CARLA only: brake threshold (default: 0.5)')
    parser.add_argument('--split_steer', action='store_true',
                        help='CARLA only: rectify steer into steer_left/steer_right, '
                             'making action_size 4 instead of 3.')
    parser.add_argument('--regime_dir', type=str, default=None,
                        help='CARLA only, optional: directory holding <split>_regime.npz. '
                             'Needed only for a light_red mask and --regime_action.')
    parser.add_argument('--intv_mode', type=str, default='action',
                        choices=['action', 'clean'],
                        help="CARLA only: 'action' is the original mask. 'clean': "
                             "|throttle-brake|>tau_long, |steer|>tau_steer while moving.")
    parser.add_argument('--tau_long', type=float, default=0.95,
                        help='CARLA only: |throttle-brake| threshold for the clean mask.')
    parser.add_argument('--tau_steer', type=float, default=0.02,
                        help='CARLA only: |steer| threshold for the clean mask.')
    parser.add_argument('--norm_stats_file', type=str, default=None,
                        help='CARLA only: where per-variable min/max live.')
    parser.add_argument('--v_min_yaw', type=float, default=0.0,
                        help='CARLA only: minimum ego speed (m/s) for '
                             'I[ego_yaw_rate] to count as an intervention. '
                             'Steering a stationary car produces no yaw rate, '
                             'so |steer|>tau alone marks interventions that '
                             'cannot move the target; 42%% of frames are below '
                             '0.5 m/s. 0.0 = the original mask.')
    parser.add_argument('--steer_tau', type=float, default=None,
                        help='CARLA only: |steer| threshold for ego_yaw_rate (default 0.05)')
    parser.add_argument('--held_dir', type=str, default=None, help='0.5 s held pairs (prepare/held_pairs.py)')
    parser.add_argument('--balance', type=str, default=None, choices=['category', 'strength'],
                        help='equal training shares per held category or per action-strength class')
    parser.add_argument('--transition_lr', type=float, default=None,
                        help='the dense transition in its own AdamW group at this LR (the flow keeps --lr)')
    parser.add_argument('--snap_epochs', type=int, nargs='+', default=None,
                        help='also keep the weights after these 1-based epochs')

    args = parser.parse_args()
    snap_epochs = args.snap_epochs
    model_args = vars(args)
    model_args.pop('snap_epochs')
    if not args.text and args.text_only:
        raise ValueError('Cannot have text_only=True without text=True')
    if args.perfect_intv:
        raise ValueError('--perfect_intv supplies ground-truth intervention targets, which the '
                         'NCWM deliberately does not use. Drop the flag.')

    datasets, data_loaders, data_name = load_datasets(args)

    preflight_autoencoder(args.autoencoder_checkpoint, datasets['train'], args.num_latents)

    # max_iters drives CosineWarmupScheduler, which is stepped once per
    # OPTIMIZER step (interval='step'). With gradient accumulation there are
    # len(loader)/accumulate optimizer steps per epoch, so counting
    # micro-batches here would stretch the cosine over N times more steps than
    # actually occur and the run would stop mid-decay.
    accum = max(1, int(args.accumulate_grad_batches))
    opt_steps_per_epoch = (len(data_loaders['train']) + accum - 1) // accum
    if args.max_steps > 0:
        model_args['max_iters'] = args.max_steps
        model_args['max_epochs'] = ((args.max_steps + opt_steps_per_epoch - 1)
                                    // opt_steps_per_epoch)
    else:
        model_args['max_epochs'] = args.max_epochs
        model_args['max_iters'] = args.max_epochs * opt_steps_per_epoch
    if accum > 1:
        print(f'[accumulate] micro-batch {args.batch_size} x {accum} = '
              f'effective batch {args.batch_size * accum}; '
              f'{opt_steps_per_epoch} optimizer steps/epoch, '
              f'max_iters={model_args["max_iters"]}')

    model_args['data_folder'] = [s for s in args.data_dir.split('/') if len(s) > 0][-1]
    model_args['width'] = datasets['train'].get_img_width()
    model_args['img_width'] = datasets['train'].get_img_width()
    if hasattr(datasets['train'], 'action_size'):
        model_args['action_size'] = datasets['train'].action_size()
    # Record the realized variable list in the checkpoint hparams, as train_nf.py
    # does, so a checkpoint says which variables it was trained on.
    model_args['causal_subset'] = list(datasets['train'].target_names())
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

    logger = None
    if args.wandb:
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # causality/
        logger = wandb_logger('BISCUIT', logger_name, model_args, args,
                              args.wandb_dir or os.environ.get('WANDB_DIR') or os.path.join(here, 'wandb'))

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
        extra_callbacks=[LossPrinter(int(os.environ.get('LOSS_EVERY', 50)))]
                        + ([SnapEpochs(snap_epochs)] if snap_epochs else []),
        **model_args
    )
