"""The attacker that knows the denoiser is there.

Every defence number so far faces PGD computed against the undefended model, which favours the
defence. This maximises the quantity the defence actually produces: the VAE latent of the frame
after noise and denoising, averaged over noise draws (EOT, Athalye et al. 2018).

  bpda  backward treats the denoiser as identity, the standard attack on purification
  full  backward goes through the denoiser as well; exact, and far more memory

The attacker is not told the defence's noise seed.
"""

import torch
import torch.nn.functional as F
from wmtrust.attacks.pgd import _pgd_loop


def _vae_encode(model, x):
    out = model.first_stage_model.encode(torch.clamp(x, -1.0, 1.0))
    z = out if torch.is_tensor(out) else (out.mode() if hasattr(out, "mode") else out.mean)
    return z * model.scale_factor


def adaptive_vae_attack(model, x, den, sigma, eps, alpha, n_steps, eot=4, mode="bpda"):
    """x is [1,3,H,W] in [-1,1]; eps and alpha are on the [0,1] scale."""
    eps_s, alpha_s = eps * 2.0, alpha * 2.0
    vae = model.first_stage_model
    orig_dev = next(vae.parameters()).device
    vae.cuda()
    with torch.no_grad():
        z_clean = _vae_encode(model, x).detach()

    def loss_fn(pert):
        acc = 0.0
        for _ in range(eot):
            xn = torch.clamp(pert + (sigma * 2.0) * torch.randn_like(pert), -1.0, 1.0)
            if den is None:
                xd = xn
            elif mode == "full":
                xd = den.grad_call(xn, sigma)   # __call__ carries no_grad; this does not
            else:
                # BPDA: the denoiser's output in the forward pass, identity in the backward
                with torch.no_grad():
                    d = den(xn, sigma)
                xd = xn + (d - xn).detach()
            acc = acc + F.mse_loss(_vae_encode(model, xd), z_clean)
        return acc / eot

    with torch.enable_grad():
        adv = _pgd_loop(x, loss_fn, eps_s, alpha_s, n_steps, clip_each_step=True)
    vae.to(orig_dev)
    torch.cuda.empty_cache()
    return adv
