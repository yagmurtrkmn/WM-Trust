"""CLI wrapper: overlay NCWM train/val loss curves from several runs.

  python experiments/ncwm_loss_curves.py \\
    path/to/run_a/loss_curves.csv=512h3L \\
    path/to/run_b/loss_curves.csv=1024h3L \\
    --out compare_ncwm.png
"""

from models.shared.loss_curves import _parse_run_arg, overlay_val_curves
import argparse


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Overlay NCWM loss_curves.csv files from different capacity runs.'
    )
    parser.add_argument(
        'runs', nargs='+',
        help='Paths as csv[=label], e.g. path/to/loss_curves.csv=512h3L',
    )
    parser.add_argument('--metric', choices=['val_loss', 'train_loss'], default='val_loss')
    parser.add_argument('--out', type=str, default='ncwm_loss_compare.png')
    args = parser.parse_args()
    overlay_val_curves([_parse_run_arg(r) for r in args.runs], args.out, metric=args.metric)
