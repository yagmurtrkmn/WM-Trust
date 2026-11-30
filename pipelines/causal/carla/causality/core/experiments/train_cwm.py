#!/usr/bin/env python
"""
Train the causal world model (CWM): BISCUIT-NF on the CARLA flow observation.

    python core/experiments/train_cwm.py --data_dir <data dir> --autoencoder_checkpoint <FlowPoolAE ckpt> \
        --held_dir <held pairs> --balance strength --action_values gated <flags>

Model (core/models/biscuit_nf): a normalizing flow over the frozen FlowPoolAE observation and BISCUIT's
interaction transition prior, with these options:
    --action_values gated|direct   each mechanism also gets the continuous action values, gated by its
                                   interaction variable (gated) or raw (direct)
    --min_logstd / --max_logstd    bound the prior's predicted log std
    --prior_residual               prior mean z_i^t + out_i
    --prior_action_add_prev_state  interaction variables from (z^t, a^t); --switch_state_detach stops the
                                   gradient from the switches into z^t
    --prior_lr LR                  the prior in its own AdamW group (the flow keeps --lr)
Data: 0.5 s held pairs (--held_dir, prepare/held_pairs.py) and balanced training draws (--balance).
Schedule: with --accumulate_grad_batches the cosine LR schedule is counted in optimizer steps; --temp_fix
counts the interaction-temperature schedule [(1, 0), (2.5, 50k), (5, 100k)] in optimizer steps too.
Checkpoints: <wandb dir>/<run>/files/checkpoints (best validation loss, and last).
"""

import math
import os

from models.biscuit_nf import BISCUITNF
from experiments.utils import (train_model, load_datasets, get_default_parser, print_params, encode_dataset,
                               preflight_autoencoder, wandb_logger, LossPrinter, SnapEpochs)


def build_parser():
    parser = get_default_parser()
    # ------------------------------------------------------------------ BISCUIT-NF (upstream LLMCWM)
    parser.add_argument('--autoencoder_checkpoint', type=str, required=True)
    parser.add_argument('--c_hid', type=int, default=64)
    parser.add_argument('--num_flows', type=int, default=6)
    parser.add_argument('--num_samples', type=int, default=2)
    parser.add_argument('--flow_act_fn', type=str, default='silu')
    parser.add_argument('--hidden_per_var', type=int, default=16)
    parser.add_argument('--act_fn', type=str, default='silu')
    parser.add_argument('--num_latents', type=int, default=40)
    parser.add_argument('--prior_action_add_prev_state', action='store_true')
    parser.add_argument('--try_encodings', type=bool, default=True)
    parser.add_argument('--logit_reg_factor', type=float, default=0.004)
    parser.add_argument('--text', default=False, action='store_true')
    parser.add_argument('--lr_text', type=float, default=1e-4)
    parser.add_argument('--wandb', default=True, action='store_true')
    parser.add_argument('--text_encoder', type=str, default='sentence_transformer')
    parser.add_argument('--subsample_percentage', type=float, default=1.0)
    parser.add_argument('--subsample_chunk', type=int, default=1)
    parser.add_argument('--debug_data', default=False, action='store_true')
    parser.add_argument('--perfect_intv', default=False, action='store_true')
    parser.add_argument('--text_only', default=False, action='store_true')
    parser.add_argument('--stop_grad', default=False, action='store_true')
    parser.add_argument('--noise_level', type=float, default=-1)
    parser.add_argument('--pass_gt_causals', default=False, action='store_true')
    parser.add_argument('--transform_gt', default=False, action='store_true')
    parser.add_argument('--scale_latents', type=float, default=1.0)
    parser.add_argument('--flow_init_std_factor', type=float, default=0.2)
    parser.add_argument('--max_steps', type=int, default=-1)
    # ------------------------------------------------------------------ CARLA data (CarlaDataset)
    parser.add_argument('--causal_subset', type=str, nargs='+', default=None)
    parser.add_argument('--use_diff', action='store_true')
    parser.add_argument('--obs', type=str, default='rgb', choices=['rgb', 'flowpool', 'gt'])
    parser.add_argument('--norm_quantile', type=float, default=0.0)
    parser.add_argument('--chan_norm', type=str, default='asinh', choices=['none', 'std', 'asinh'])
    parser.add_argument('--diff_a', type=float, default=20.0)
    parser.add_argument('--norm_k', type=float, default=3.0)
    parser.add_argument('--throttle_tau', type=float, default=None)
    parser.add_argument('--brake_tau', type=float, default=None)
    parser.add_argument('--steer_tau', type=float, default=None)
    parser.add_argument('--split_steer', action='store_true')
    parser.add_argument('--regime_dir', type=str, default=None)
    parser.add_argument('--intv_mode', type=str, default='action', choices=['action', 'clean'])
    parser.add_argument('--tau_long', type=float, default=0.95)
    parser.add_argument('--tau_steer', type=float, default=0.02)
    parser.add_argument('--norm_stats_file', type=str, default=None)
    parser.add_argument('--v_min_yaw', type=float, default=0.0)
    parser.add_argument('--held_dir', type=str, default=None, help='0.5 s held pairs (prepare/held_pairs.py)')
    parser.add_argument('--balance', type=str, default=None, choices=['category', 'strength'],
                        help='equal training shares per held category or per action-strength class')
    # ------------------------------------------------------------------ CWM prior and schedule
    parser.add_argument('--action_values', type=str, default='none', choices=['none', 'gated', 'direct'])
    parser.add_argument('--min_logstd', type=float, default=None, help='lower bound of the prior log std, e.g. -6')
    parser.add_argument('--max_logstd', type=float, default=None, help='upper bound of the prior log std, e.g. 2')
    parser.add_argument('--prior_residual', action='store_true')
    parser.add_argument('--prior_residual_init_logstd', type=float, default=-2.0)
    parser.add_argument('--switch_state_detach', action='store_true')
    parser.add_argument('--prior_lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--noise_target', action='store_true', help='noise x_t1 as well as x_t (original BISCUIT)')
    parser.add_argument('--accumulate_grad_batches', type=int, default=1)
    parser.add_argument('--temp_fix', action='store_true')
    parser.add_argument('--snap_epochs', type=int, nargs='+', default=None,
                        help='also keep the weights after these 1-based epochs')
    parser.add_argument('--wandb_dir', type=str, default=None, help='default $WANDB_DIR or causality/wandb')
    return parser


if __name__ == '__main__':
    args = build_parser().parse_args()
    if args.text_only and not args.text:
        raise ValueError('Cannot have text_only=True without text=True')
    if (args.prior_residual_init_logstd != -2.0) and not args.prior_residual:
        raise SystemExit('--prior_residual_init_logstd needs --prior_residual')
    if args.switch_state_detach and not args.prior_action_add_prev_state:
        raise SystemExit('--switch_state_detach needs --prior_action_add_prev_state')
    snap_epochs, wandb_dir = args.snap_epochs, args.wandb_dir
    model_args = vars(args)
    for k in ('snap_epochs', 'wandb_dir'):
        model_args.pop(k)
    for k in ('min_logstd', 'max_logstd'):           # not given: the prior's own default
        if model_args[k] is None:
            model_args.pop(k)

    datasets, data_loaders, data_name = load_datasets(args)

    # The cosine schedule is stepped per OPTIMIZER step, so max_iters counts optimizer steps.
    accum = max(1, int(args.accumulate_grad_batches))
    steps_per_epoch = math.ceil(len(data_loaders['train']) / accum)
    if args.max_steps > 0:
        if accum > 1:
            raise SystemExit('--max_steps with --accumulate_grad_batches is not supported; use --max_epochs')
        model_args['max_iters'] = args.max_steps
        model_args['max_epochs'] = (args.max_steps + steps_per_epoch - 1) // steps_per_epoch
    else:
        model_args['max_epochs'] = args.max_epochs
        model_args['max_iters'] = args.max_epochs * steps_per_epoch
    if accum > 1:
        print(f'[accumulate] {accum} micro-batches/step, {steps_per_epoch} optimizer steps/epoch, '
              f'max_iters={model_args["max_iters"]}')
    if args.temp_fix:
        # the prior steps its temperature schedule once per FORWARD pass: rescaled to optimizer steps
        model_args['temp_schedule'] = [(1.0, 0), (2.5, 50000 * accum), (5.0, 100000 * accum)]

    model_args['data_folder'] = [s for s in args.data_dir.split('/') if len(s) > 0][-1]
    model_args['width'] = datasets['train'].get_img_width()
    model_args['img_width'] = datasets['train'].get_img_width()
    if hasattr(datasets['train'], 'action_size'):
        model_args['action_size'] = datasets['train'].action_size()
    textornot = 'text' if args.text else 'notext'
    textornot += '_textonly' if args.text_only else ''
    logger_name = (f'BISCUITNF_{args.num_latents}l_{datasets["train"].num_vars()}b_{args.c_hid}hid_{data_name}_'
                   f'{textornot}_ss{args.subsample_percentage}_sc{args.subsample_chunk}_'
                   f'{"perfect_intv" if args.perfect_intv else "est_intv"}_numsamples{args.num_samples}_'
                   f'noiselvl{args.noise_level}_passgtcausals{args.pass_gt_causals}_transformgtcausals{args.transform_gt}_'
                   f'scalelatents{args.scale_latents}_frozenflowinitstd{args.flow_init_std_factor}')
    args_logger_name = model_args.pop('logger_name', '')
    if len(args_logger_name) > 0:
        logger_name += '/' + args_logger_name

    callback_kwargs = {'dataset': datasets['train'],
                       'correlation_dataset': datasets['val'],
                       'correlation_test_dataset': datasets['test'],
                       'next_step_dataset': datasets['val_seq']}
    if 'action' in data_loaders:
        callback_kwargs['action_data_loader'] = data_loaders['action']
    print_params(logger_name, model_args)
    print(f'[cwm] held pairs {args.held_dir} (balance {args.balance}); action_values {args.action_values}; '
          f'logstd clamp [{model_args.get("min_logstd")}, {model_args.get("max_logstd")}]; prior_residual '
          f'{args.prior_residual}; switches from z_t {args.prior_action_add_prev_state} (detach {args.switch_state_detach}); '
          f'prior_lr {args.prior_lr}; weight_decay {args.weight_decay}', flush=True)

    logger = None
    if args.wandb:
        here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # causality/
        logger = wandb_logger('BISCUIT', logger_name, model_args, args,
                              wandb_dir or os.environ.get('WANDB_DIR') or os.path.join(here, 'wandb'))
    check_val_every_n_epoch = model_args.pop('check_val_every_n_epoch', -1)
    if check_val_every_n_epoch <= 0:
        check_val_every_n_epoch = 5 if not args.cluster else 10
    preflight_autoencoder(args.autoencoder_checkpoint, datasets['train'], args.num_latents)
    extra = [LossPrinter(int(os.environ.get('LOSS_EVERY', 50)))] + ([SnapEpochs(snap_epochs)] if snap_epochs else [])

    train_model(
        model_class=BISCUITNF,
        train_loader=data_loaders['train'],
        val_loader=data_loaders['val_seq'],
        test_loader=data_loaders['test_seq'],
        logger_name=logger_name,
        check_val_every_n_epoch=check_val_every_n_epoch,
        progress_bar_refresh_rate=0 if args.cluster else 1,
        callback_kwargs=callback_kwargs,
        var_names=datasets['train'].target_names(),
        op_before_running=lambda model: encode_dataset(model, list(datasets.values()), args),
        save_last_model=True,
        cluster_logging=args.cluster,
        causal_var_info=datasets['train'].get_causal_var_info(),
        wandb_logger=logger,
        extra_callbacks=extra,
        **model_args
    )
