"""Train the Gaussian denoiser that denoised smoothing puts in front of Vista.

Salman et al. (NeurIPS 2020): DnCNN, depth 17, 64 channels, residual, identity at init, one
denoiser per sigma, MSE objective. Their stability objective needs a gradient through the
model, which for us is 25 diffusion steps and SAM3, so we take the weaker variant.

  python train_denoiser.py --frames_root DIR --sigma 0.25 --out results/dncnn_s025.pt
"""

import os as _os, sys as _sys
_r = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root and core/
for _p in (_r, _os.path.join(_r, "core")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class DnCNN(nn.Module):
    """Depth-17, 64-channel DnCNN. Predicts the noise; the caller gets x - noise."""

    def __init__(self, channels=3, depth=17, width=64):
        super().__init__()
        layers = [nn.Conv2d(channels, width, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width, eps=1e-4, momentum=0.95),
                       nn.ReLU(inplace=True)]
        last = nn.Conv2d(width, channels, 3, padding=1, bias=False)
        layers.append(last)
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        # the identity start: with a zero last layer the predicted noise is zero, so an untrained
        # denoiser passes its input through unchanged rather than destroying it
        nn.init.constant_(last.weight, 0.0)

    def forward(self, x):
        return x - self.net(x)


class Crops(Dataset):
    """Random crops of real driving frames, in [0,1].

    Crops rather than whole frames: the denoiser is fully convolutional, so it trains on 128px
    tiles and runs on the full 576x1024 frame unchanged, and a batch of tiles covers far more
    distinct content per step than a batch of frames would fit.
    """

    def __init__(self, files, crop=128, per_image=1):
        self.files = files
        self.crop = crop
        self.per_image = per_image

    def __len__(self):
        return len(self.files) * self.per_image

    def __getitem__(self, i):
        p = self.files[i // self.per_image]
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (self.crop, self.crop))
        w, h = im.size
        c = self.crop
        if w < c or h < c:
            im = im.resize((max(w, c), max(h, c)))
            w, h = im.size
        x0, y0 = random.randint(0, w - c), random.randint(0, h - c)
        im = im.crop((x0, y0, x0 + c, y0 + c))
        t = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).float() / 255.0
        return t.permute(2, 0, 1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_root", required=True, help="a directory of jpg/png driving frames")
    ap.add_argument("--sigma", type=float, required=True, help="noise level on the [0,1] scale")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_step", type=int, default=12)
    ap.add_argument("--n_images", type=int, default=12000, help="0 for all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    files = sorted(glob.glob(os.path.join(args.frames_root, "*.jpg")) +
                   glob.glob(os.path.join(args.frames_root, "*.png")))
    if not files:
        raise SystemExit("no frames under " + args.frames_root)
    random.shuffle(files)
    if args.n_images:
        files = files[:args.n_images]
    n_val = max(200, len(files) // 20)
    val_files, train_files = files[:n_val], files[n_val:]
    print(f"[dncnn] sigma={args.sigma}  {len(train_files)} train / {len(val_files)} val frames",
          flush=True)

    tr = DataLoader(Crops(train_files, args.crop), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, drop_last=True, pin_memory=True)
    va = DataLoader(Crops(val_files, args.crop), batch_size=args.batch, shuffle=False,
                    num_workers=args.workers)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DnCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_step, gamma=0.1)

    best = float("inf")
    for ep in range(args.epochs):
        model.train()
        run = n = 0
        for x in tr:
            x = x.to(dev, non_blocking=True)
            # the noise the defence will add, drawn fresh every step so the denoiser sees the
            # whole distribution rather than a fixed set of corruptions
            xn = x + args.sigma * torch.randn_like(x)
            loss = F.mse_loss(model(xn), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()

        model.eval()
        vrun = vn = 0
        with torch.no_grad():
            g = torch.Generator(device=dev).manual_seed(args.seed)
            for x in va:
                x = x.to(dev)
                xn = x + args.sigma * torch.randn(x.shape, generator=g, device=dev)
                vrun += F.mse_loss(model(xn), x).item() * x.size(0)
                vn += x.size(0)
        vmse = vrun / max(vn, 1)
        psnr = 10.0 * torch.log10(torch.tensor(1.0 / max(vmse, 1e-12))).item()
        star = ""
        if vmse < best:
            best = vmse
            star = "  <- saved"
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "sigma": args.sigma,
                        "arch": "dncnn_d17_w64", "val_mse": vmse, "epoch": ep}, args.out)
        print(f"  epoch {ep:>3}  train {run / max(n, 1):.5f}  val {vmse:.5f}  "
              f"({psnr:.2f} dB){star}", flush=True)

    # The number to read is not this one. It says the denoiser removes Gaussian noise, which is
    # what it was trained for; whether that helps Vista is a separate experiment.
    print(f"[dncnn] best val MSE {best:.5f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
