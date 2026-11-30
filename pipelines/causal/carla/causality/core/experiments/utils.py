"""
General training function with PyTorch Lightning
"""

import os
import argparse
import hashlib
import json
import math
import torch
import torch.utils.data as data
import pytorch_lightning as pl 
from pytorch_lightning.callbacks import ModelCheckpoint
from shutil import copyfile

import sys
sys.path.append('../')
from experiments.datasets import CarlaDataset, balanced_train_loader
from pytorch_lightning.loggers import WandbLogger
import wandb

def get_device():
    return torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

def resolve_symlink(path):
    if os.path.islink(path):
        return os.readlink(path)
    return path

def get_default_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--cluster', action="store_true")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=18)
    parser.add_argument('--data_img_width', type=int, default=-1)
    parser.add_argument('--seq_len', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--check_val_every_n_epoch', type=int, default=-1)
    parser.add_argument('--logger_name', type=str, default='')
    parser.add_argument('--files_to_save', type=str, nargs='+', default='')
    parser.add_argument('--compile', action='store_true')
    return parser

def load_datasets(args):
    pl.seed_everything(args.seed)
    print('Loading datasets...')
    if 'carla' in args.data_dir:
        data_name = 'carla' + args.data_dir.split('carla')[-1].replace('/','')
        DataClass = CarlaDataset
        # The prep writes train / val / test_indep only. The six datasets below
        # ask for 'val_indep' and 'test' as well; CarlaDataset maps those onto
        # what exists (val_indep -> val, test -> test_indep) and prints which
        # split it actually opened. 'val' is therefore used both as the
        # correlation set (single_image) and as the sequence val set, and the
        # test sequence set reuses test_indep.
        dataset_args = {}
        # chan_norm/diff_a/norm_k must reach CarlaDataset: they decide the input
        # scaling, which has to match the autoencoder the flow is trained on.
        # train_nf.py asserts the match against the checkpoint (preflight B3).
        for k in ('causal_subset', 'use_diff', 'obs', 'norm_quantile', 'chan_norm',
                  'diff_a', 'norm_k', 'throttle_tau', 'brake_tau', 'steer_tau',
                  'split_steer', 'regime_dir', 'intv_mode', 'regime_action',
                  'sparse_index', 'tau_long', 'tau_steer', 'norm_stats_file',
                  'v_min_yaw', 'held_dir'):
            if getattr(args, k, None) is not None:
                dataset_args[k] = getattr(args, k)
    else:
        assert False, f'Unknown data class for {args.data_dir}'
    if hasattr(args, 'try_encodings'):
        dataset_args['try_encodings'] = args.try_encodings
    if hasattr(args, 'debug_data'):
        dataset_args['debug_data'] = args.debug_data
    if hasattr(args, 'perfect_intv'):
        perfect_intv = args.perfect_intv
    if hasattr(args, 'text_only'):
        dataset_args['text_only'] = args.text_only
    if hasattr(args, 'pass_gt_causals'):
        dataset_args['pass_gt_causals'] = args.pass_gt_causals
    dataset_args['transform_gt'] = args.transform_gt
    train_dataset = DataClass(
        data_folder=args.data_dir, split='train', return_targets=True if perfect_intv else False, single_image=False, triplet=False, seq_len=args.seq_len, cluster=args.cluster, return_text=args.text, subsample_percentage=args.subsample_percentage, **dataset_args)
    val_dataset = DataClass(
         data_folder=args.data_dir, split='val_indep', return_targets=True if perfect_intv else False, single_image=True, return_latents=True, triplet=False, seq_len=args.seq_len, cluster=args.cluster, return_text=args.text, subsample_percentage=1.0, **dataset_args)
    val_seq_dataset = DataClass(
        data_folder=args.data_dir, split='val', return_targets=True if perfect_intv else False, single_image=False, triplet=False, seq_len=args.seq_len, cluster=args.cluster, return_text=args.text, subsample_percentage=1.0, **dataset_args)
    test_dataset = DataClass(
          data_folder=args.data_dir, split='test_indep', return_targets=True if perfect_intv else False, single_image=True, return_latents=True, triplet=False, seq_len=args.seq_len, cluster=args.cluster, return_text=args.text, subsample_percentage=1.0, **dataset_args)
    test_seq_dataset = DataClass(
        data_folder=args.data_dir, split='test', return_targets=True if perfect_intv else False, single_image=False, triplet=False, seq_len=args.seq_len, cluster=args.cluster, return_text=args.text, subsample_percentage=1.0, **dataset_args)
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size,
                                   shuffle=True, pin_memory=True, drop_last=True, num_workers=args.num_workers)
    val_seq_loader = data.DataLoader(val_seq_dataset, batch_size=args.batch_size,
                                  shuffle=False, drop_last=False, num_workers=args.num_workers)
    test_seq_loader = data.DataLoader(test_seq_dataset, batch_size=args.batch_size,
                                  shuffle=False, drop_last=False, num_workers=args.num_workers)
    

    print(f'Training dataset size: {len(train_dataset)} / {len(train_loader)}')
    print(f'Val sequence dataset size: {len(val_seq_dataset)} / {len(val_seq_loader)}')
    if isinstance(val_dataset, dict):
        print(f'Val correlation dataset sizes: { {key: len(val_dataset[key]) for key in val_dataset} }')
    else:
        print(f'Val correlation dataset size: {len(val_dataset)}')
    print(f'Test sequence dataset size: {len(test_seq_dataset)} / {len(test_seq_loader)}')
    if isinstance(test_dataset, dict):
        print(f'Test correlation dataset sizes: { {key: len(test_dataset[key]) for key in test_dataset} }')
    else:
        print(f'Test correlation dataset size: {len(test_dataset)}')

    datasets = {
        'train': train_dataset,
        'val': val_dataset,
        'val_seq': val_seq_dataset,
        'test': test_dataset,
        'test_seq': test_seq_dataset
    }
    data_loaders = {
        'train': train_loader,
        'val_seq': val_seq_loader,
        'test_seq': test_seq_loader
    }

    if hasattr(datasets['train'], 'action_size'):
        for key in ['return_robot_state', 'return_targets']:
            if key in dataset_args:
                dataset_args.pop(key)
        action_dataset = DataClass(data_folder=args.data_dir,
                                   split='val',
                                   return_robot_state=True,
                                   triplet=False,
                                   return_targets=True,
                                   return_text=args.text,
                                   subsample_percentage=1.0,
                                   **dataset_args
                                   )
        action_loader = data.DataLoader(action_dataset,
                                        batch_size=args.batch_size,
                                        shuffle=False)
        datasets['action'] = action_dataset
        data_loaders['action'] = action_loader

    if getattr(args, 'balance', None):
        data_loaders['train'] = balanced_train_loader(data_loaders['train'], datasets['train'],
                                                      args.balance, int(args.seed))
    return datasets, data_loaders, data_name

def autoencoder_fingerprint(ckpt_path, num_latents, chan_norm=None,
                            diff_a=None, norm_k=None):
    """Short hash identifying WHICH autoencoder, fed WHICH inputs, produced a
    set of encodings.

    The cache used to be keyed on {data_folder}_{split} alone. All eight CARLA
    autoencoders live in the same directory, so a second run with a different
    checkpoint -- including a different num_latents, where the flow is built for
    a different dimensionality -- would silently load the first run's
    encodings. Hashing path + mtime + num_latents makes that a cache miss
    instead of a wrong answer. See carla/preflight_report.md, section
    "V7 -- ENCODING CACHE".

    The input normalization is part of the key too. An encoding is a function of
    the AE weights AND of what the dataset fed them, so two runs that differ
    only in chan_norm / diff_a / norm_k produce different encodings from the
    same checkpoint. chan_norm alone is asserted against the AE by F6 below, but
    diff_a and norm_k are not asserted against anything, so without them here a
    changed --diff_a silently reuses stale encodings. Now that there are two AE
    families (asinh in ae/results/, std in ae/results_z/) this is no longer
    hypothetical.
    """
    try:
        mtime = os.path.getmtime(ckpt_path)
    except OSError:
        mtime = -1.0
    key = (f'{os.path.abspath(ckpt_path)}|{mtime:.6f}|{num_latents}'
           f'|{chan_norm}|{diff_a}|{norm_k}')
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def encode_dataset(model, datasets, args):
    if isinstance(datasets, data.Dataset):
        datasets = [datasets]
    if any([isinstance(d, dict) for d in datasets]):
        new_datasets = []
        for d in datasets:
            if isinstance(d, dict):
                new_datasets += list(d.values())
            else:
                new_datasets.append(d)
        datasets = new_datasets
    ae_hash = autoencoder_fingerprint(model.hparams.autoencoder_checkpoint,
                                      model.hparams.num_latents,
                                      chan_norm=getattr(args, 'chan_norm', None),
                                      diff_a=getattr(args, 'diff_a', None),
                                      norm_k=getattr(args, 'norm_k', None))
    for dataset in datasets:
        if dataset.encodings_active:
            continue
        autoencoder_folder = model.hparams.autoencoder_checkpoint.rsplit('/', 1)[0]
        encoding_folder = os.path.join(autoencoder_folder, 'encodings/')
        os.makedirs(encoding_folder, exist_ok=True)
        # Keyed on the RESOLVED split, not the requested one: CarlaDataset maps
        # val_indep -> val and test -> test_indep, so those pairs read the same
        # frames and would otherwise be encoded and stored twice under
        # different names. Plus the autoencoder fingerprint (F5).
        split_key = getattr(dataset, 'resolved_split', None) or dataset.split_name
        encoding_filename = os.path.join(
            encoding_folder,
            f'{model.hparams.data_folder}_{split_key}_{ae_hash}.pt')
        if not os.path.exists(encoding_filename):
            print(f'[encode] {dataset.split_name} (-> {split_key}) '
                  f'-> {os.path.basename(encoding_filename)}')
            encodings = dataset.encode_dataset(lambda batch: model.autoencoder.encoder(batch.to(model.device)).cpu())
            # as_tensor, not the raw numpy array encode_dataset returns: a
            # pickled numpy array cannot be read back by torch >= 2.6 under the
            # weights_only=True default, and that only fails on a cache hit.
            torch.save(torch.as_tensor(encodings), encoding_filename)
        else:
            print(f'[encode] {dataset.split_name} (-> {split_key}) '
                  f'<- cached {os.path.basename(encoding_filename)}')
            dataset.load_encodings(encoding_filename)


def preflight_autoencoder(ckpt, dataset, num_latents):
    """The dataset must match the frozen autoencoder (channels, num_latents, image size, chan_norm). A
    chan_norm mismatch gives NO error at runtime: the encoder just receives out-of-distribution input."""
    from models.ae import load_autoencoder
    hp = load_autoencoder(ckpt, map_location='cpu').hparams
    bad = []
    if dataset.get_inp_channels() != hp.c_in:
        bad.append(f'input channels: dataset {dataset.get_inp_channels()} vs AE c_in {hp.c_in}')
    if num_latents != hp.num_latents:
        bad.append(f'num_latents: {num_latents} vs AE {hp.num_latents}')
    hw = (dataset.get_img_height(), dataset.get_img_width())
    if hw != (hp.img_height, hp.img_width):
        bad.append(f'image size: dataset {hw} vs AE {(hp.img_height, hp.img_width)}')
    ae_cn, ds_cn = getattr(hp, 'chan_norm', None), getattr(dataset, 'chan_norm_mode', None)
    if ae_cn is not None and ds_cn is not None and ae_cn != ds_cn:
        bad.append(f'chan_norm: dataset {ds_cn!r} vs AE {ae_cn!r}')
    if bad:
        raise SystemExit(f'FATAL: dataset does not match the autoencoder {ckpt}\n' + ''.join(f'  - {m}\n' for m in bad))
    print(f'[preflight] dataset matches the autoencoder: c_in={hp.c_in} num_latents={num_latents} (H,W)={hw} '
          f'chan_norm={ds_cn!r} ae_noise_level={getattr(hp, "noise_level", None)}', flush=True)


def wandb_logger(project, name, config, args, wandb_dir):
    """A W&B run in wandb_dir, validation and per-epoch summaries plotted against the epoch."""
    os.makedirs(wandb_dir, exist_ok=True)
    run = wandb.init(project=project, name=name, config=config, dir=wandb_dir)
    wandb.config.update(args, allow_val_change=True)
    run.define_metric('epoch', hidden=True)
    run.define_metric('val_*', step_metric='epoch')
    run.define_metric('epoch/*', step_metric='epoch')
    logger = WandbLogger(name=name, project=project, config=config, experiment=run)
    logger.log_hyperparams(config)
    return logger


def _f(v):
    try:
        return f'{float(v):.4f}'
    except (TypeError, ValueError):
        return str(v)


class LossPrinter(pl.Callback):
    """Plain, flushed train / val loss lines on stdout: every `every` optimizer steps, a per-epoch train mean
    (with the count of non-finite batches) and every validation round."""

    def __init__(self, every=50):
        self.every = every

    def on_train_epoch_start(self, trainer, pl_module):
        self._losses, self._nonfinite = [], 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs['loss'] if isinstance(outputs, dict) else outputs
        if loss is None:
            return
        v = float(loss.detach())
        if math.isfinite(v):
            self._losses.append(v)
        else:
            self._nonfinite += 1
        step = trainer.global_step
        if (batch_idx + 1) % trainer.accumulate_grad_batches == 0 and step % self.every == 0:
            m = trainer.callback_metrics
            lr = trainer.optimizers[0].param_groups[-1]['lr']
            print(f'[train] epoch {trainer.current_epoch:3d} step {step:6d} loss {v:.4f} '
                  f'nll {_f(m.get("train_nll"))} ldj {_f(m.get("train_ldj"))} lr {lr:.2e}', flush=True)

    def on_train_epoch_end(self, trainer, pl_module):
        mean = sum(self._losses) / len(self._losses) if self._losses else float('nan')
        true = mean * trainer.accumulate_grad_batches     # outputs['loss'] is divided by the accumulation
        print(f'[epoch] {trainer.current_epoch:3d}/{trainer.max_epochs} train_loss_mean {mean:.4f} '
              f'true_loss_mean {true:.4f} batches {len(self._losses)} nonfinite {self._nonfinite}', flush=True)
        if wandb.run is not None:
            wandb.run.log({'epoch/train_loss': true, 'epoch': trainer.current_epoch})

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        keys = [k for k in ('val_loss', 'val_loss_median', 'val_frac_nonfinite', 'val_nll', 'val_ldj') if k in m]
        print(f'[val]   epoch {trainer.current_epoch:3d} ' + ' '.join(f'{k} {_f(m[k])}' for k in keys), flush=True)
        if wandb.run is not None:
            row = {f'epoch/{k}': float(m[k]) for k in keys}
            row['epoch'] = trainer.current_epoch
            wandb.run.log(row)


class SnapEpochs(pl.Callback):
    """Keep the weights after the given 1-based epoch counts, next to the best / last checkpoints, as
    <checkpoint dir>/snap-ep<count:03d>_epoch=<index>.ckpt (weights only)."""

    def __init__(self, counts):
        assert all(c >= 1 for c in counts), counts
        self.counts = set(counts)

    def on_train_epoch_end(self, trainer, pl_module):
        count = trainer.current_epoch + 1
        if count not in self.counts or trainer.sanity_checking:
            return
        dirpath = (getattr(trainer.checkpoint_callback, 'dirpath', None)
                   or os.path.join(trainer.default_root_dir, 'checkpoints'))
        os.makedirs(dirpath, exist_ok=True)
        path = os.path.join(dirpath, f'snap-ep{count:03d}_epoch={trainer.current_epoch}.ckpt')
        trainer.save_checkpoint(path, weights_only=True)
        if trainer.is_global_zero:
            print(f'[snap] epoch {count} (global_step {trainer.global_step}) -> {path}', flush=True)


def print_params(logger_name, model_args):
    num_chars = max(50, 11+len(logger_name))
    print('=' * num_chars)
    print(f'Experiment {logger_name}')
    print('-' * num_chars)
    for key in sorted(list(model_args.keys())):
        print(f'-> {key}: {model_args[key]}')
    print('=' * num_chars)

def train_model(model_class, train_loader, val_loader, 
                test_loader=None,
                logger_name=None,
                max_epochs=200,
                progress_bar_refresh_rate=1,
                check_val_every_n_epoch=1,
                debug=False,
                offline=False,
                op_before_running=None,
                load_pretrained=False,
                root_dir=None,
                files_to_save=None,
                gradient_clip_val=1.0,
                cluster=False,
                callback_kwargs=None,
                seed=42,
                save_last_model=False,
                val_track_metric='val_loss',
                data_dir=None,
                compile=False,
                wandb_logger=None,
                accumulate_grad_batches=1,
                extra_callbacks=None,
                **kwargs):
    torch.set_float32_matmul_precision('medium')
    trainer_args = {}
    if root_dir is None or root_dir == '':
        root_dir = os.path.join('checkpoints/', model_class.__name__)
    if not (logger_name is None or logger_name == ''):
        logger_name = logger_name.split('/')
        logger = pl.loggers.TensorBoardLogger(root_dir, 
                                              name=logger_name[0], 
                                              version=logger_name[1] if len(logger_name) > 1 else None)
    if wandb_logger is not None:
        if logger is not None:
            print('Warning: Overwriting logger with WandB logger')
        logger = wandb_logger
        logger.log_hyperparams(kwargs)
        root_dir = logger.experiment.dir + '/checkpoints/'

    
    trainer_args['logger'] = logger
    if accumulate_grad_batches and int(accumulate_grad_batches) > 1:
        trainer_args['accumulate_grad_batches'] = int(accumulate_grad_batches)
    if progress_bar_refresh_rate == 0:
        trainer_args['enable_progress_bar'] = False

    if callback_kwargs is None:
        callback_kwargs = dict()
    callbacks = model_class.get_callbacks(exmp_inputs=next(iter(val_loader)), cluster=cluster, 
                                          **callback_kwargs)
    if not debug:
        callbacks.append(
                ModelCheckpoint(save_weights_only=True, 
                                mode="min", 
                                monitor=val_track_metric,
                                save_last=save_last_model,
                                every_n_epochs=check_val_every_n_epoch)
            )
    callbacks += list(extra_callbacks or [])
    if debug:
        torch.autograd.set_detect_anomaly(True) 
    trainer = pl.Trainer(default_root_dir=root_dir,
                         accelerator='gpu' if torch.cuda.is_available() else 'cpu', 
                         devices=1,
                         max_epochs=max_epochs,
                         callbacks=callbacks,
                         check_val_every_n_epoch=check_val_every_n_epoch,
                         gradient_clip_val=gradient_clip_val,
                         **trainer_args)
    trainer.logger._default_hp_metric = None

    if files_to_save is not None:
        if not isinstance(trainer.logger, pl.loggers.WandbLogger):
            log_dir = trainer.logger.log_dir
        else:
            log_dir = wandb.run.dir
        os.makedirs(log_dir, exist_ok=True)
        for file in files_to_save:
            if os.path.isfile(file):
                filename = file.split('/')[-1]
                copyfile(file, os.path.join(log_dir, filename))
                print(f'=> Copied {filename}')
            else:
                print(f'=> File not found: {file}')

    # Check whether pretrained model exists. If yes, load it and skip training
    pretrained_filename = os.path.join(
        'checkpoints/', model_class.__name__ + ".ckpt")
    if load_pretrained and os.path.isfile(pretrained_filename):
        print("Found pretrained model at %s, loading..." % pretrained_filename)
        # Automatically loads the model with the saved hyperparameters
        model = model_class.load_from_checkpoint(pretrained_filename)
    else:
        if load_pretrained:
            print("Warning: Could not load any pretrained models despite", load_pretrained)
        pl.seed_everything(seed)  # To be reproducable
        model = model_class(**kwargs)
        if op_before_running is not None:
            model.to(get_device())
            op_before_running(model)
        if compile:
            if hasattr(torch, 'compile'):
                model = torch.compile(model)
            else:
                print('Warning: PyTorch version does not support compilation. Skipping...')
        trainer.fit(model, train_loader, val_loader)
        model = model_class.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path)  # Load best checkpoint after training

    if test_loader is not None:
        model_paths = [(trainer.checkpoint_callback.best_model_path, "best")]
        if save_last_model:
            model_paths += [(trainer.checkpoint_callback.last_model_path, "last")]
        for file_path, prefix in model_paths:
            resolved_path = resolve_symlink(file_path)
            # Now verify if this resolved path actually exists
            if not os.path.exists(resolved_path):
                print(f"Warning: {resolved_path} does not exist. Skipping...")
                continue
            model = model_class.load_from_checkpoint(resolved_path)
            test_result = trainer.test(model, dataloaders=test_loader, verbose=False)
            test_result = test_result[0]
            print('='*50)
            print(f'Test results ({prefix}):')
            print('-'*50)
            for key in test_result:
                print(key + ':', test_result[key])
            print('='*50)

            if not isinstance(trainer.logger, pl.loggers.WandbLogger):
                log_file = os.path.join(trainer.logger.log_dir, f'test_results_{prefix}.json')
            else:
                log_file = os.path.join(wandb.run.dir, f'test_results_{prefix}.json')
            with open(log_file, 'w') as f:
                json.dump(test_result, f, indent=4)
        print(f"Model paths: {model_paths}")