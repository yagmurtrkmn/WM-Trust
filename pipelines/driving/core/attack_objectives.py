"""What the attack maximises on Vista. The PGD loop itself is wmtrust.attacks.pgd._pgd_loop.

    pgd_attack_vista_clip   the semantic path: error in the CLIP embedding.
    pgd_attack_vae          the spatial path: error in the VAE latent. Stronger of the two,
                            34.3% of detected objects against 15.1% at eps=8/255, 20 steps.

Both take the encoder off the loaded model, so they are white-box, and both are stand-ins for
Vista's own diffusion loss, which makes every number from them a lower bound.

    pgd_attack_both         one perturbation against both: maximises the log of the product
                            of the two errors, so neither encoder can be left out.

  adv = pgd_attack(model, frame, eps=8/255, alpha=1/255, n_steps=20, mode="vista"|"vae"|"both")
"""

import torch
import torch.nn.functional as F

from wmtrust.attacks.pgd import _pgd_loop


def pgd_attack_vista_clip(model, images, eps, alpha, n_steps):
    """Attack the CLIP embedding Vista conditions on."""
    # eps and alpha arrive on the [0, 1] pixel scale; these tensors live in [-1, 1]
    eps_s, alpha_s = eps * 2.0, alpha * 2.0

    emb = None
    for e in model.conditioner.embedders:
        if getattr(e, "input_key", None) == "cond_frames_without_noise":
            emb = e
            break
    if emb is None or not hasattr(emb, "open_clip"):
        raise RuntimeError("Vista conditioning CLIP embedder not found on model.conditioner")

    clip = emb.open_clip
    orig_dev = next(clip.parameters()).device
    clip.cuda()

    def encode(x):
        return clip(torch.clamp(x, -1.0, 1.0)).float()

    with torch.no_grad():
        feat_clean = encode(images).detach()

    def loss_fn(perturbed):
        return F.mse_loss(encode(perturbed), feat_clean)

    # the embedder is frozen and runs under no_grad by default, which would leave the loss
    # with no graph to differentiate.
    #
    # clip_each_step=True: standard PGD, projecting onto the L-inf ball every step, as the surgical and robot studies pass
    # (see wmtrust/attacks/pgd.py).
    with torch.enable_grad():
        result = _pgd_loop(images, loss_fn, eps_s, alpha_s, n_steps, clip_each_step=True)

    clip.to(orig_dev)
    torch.cuda.empty_cache()
    return result


def pgd_attack_vae(model, images, eps, alpha, n_steps):
    """Attack the VAE latent Vista concatenates to the denoiser input."""
    eps_s, alpha_s = eps * 2.0, alpha * 2.0

    vae = model.first_stage_model
    orig_dev = next(vae.parameters()).device
    vae.cuda()
    scale = model.scale_factor

    def encode(x):
        out = vae.encode(torch.clamp(x, -1.0, 1.0))
        z = out if torch.is_tensor(out) else (out.mode() if hasattr(out, "mode") else out.mean)
        return z * scale

    with torch.no_grad():
        z_clean = encode(images).detach()

    def loss_fn(perturbed):
        return F.mse_loss(encode(perturbed), z_clean)

    with torch.enable_grad():                          # standard PGD, as above
        result = _pgd_loop(images, loss_fn, eps_s, alpha_s, n_steps, clip_each_step=True)

    vae.to(orig_dev)
    torch.cuda.empty_cache()
    return result


def _pgd_two_grad(images, l1, l2, eps_s, alpha_s, n_steps):
    """PGD whose step adds the two gradients after each is scaled to unit norm.

    Loss normalisation (the log objective) balances by the value of each loss; this balances
    by the size of each gradient instead, which is the other normalisation the multi-objective
    literature uses. It needs two backward passes a step, so it cannot be written as one loss.
    """
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s).requires_grad_(True)
    for _ in range(n_steps):
        x = torch.clamp(images + delta, -1.0, 1.0)
        g1 = torch.autograd.grad(l1(x), delta, retain_graph=True)[0]
        g2 = torch.autograd.grad(l2(x), delta)[0]
        g = g1 / (g1.norm() + 1e-12) + g2 / (g2.norm() + 1e-12)
        with torch.no_grad():
            d = torch.clamp(delta + alpha_s * g.sign(), -eps_s, eps_s)
            d = torch.clamp(images + d, -1.0, 1.0) - images
        delta = d.detach().requires_grad_(True)
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


def _pgd_mgda(images, l1, l2, eps_s, alpha_s, n_steps):
    """PGD along the minimum-norm point of the two gradients' convex hull.

    Sener and Koltun, NeurIPS 2018. The direction d = a*u1 + (1-a)*u2 that minimises ||d||
    over the hull satisfies <d, ui> >= ||d||^2 for both i, so a step cannot raise one encoder's
    error at the other's expense -- which is what the dominating-encoder failure looks like.
    Gradients are unit-normalised first, as the paper suggests, because the raw min-norm point
    drifts to whichever gradient is smaller. Closed form for two objectives.
    """
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s).requires_grad_(True)
    for _ in range(n_steps):
        x = torch.clamp(images + delta, -1.0, 1.0)
        g1 = torch.autograd.grad(l1(x), delta, retain_graph=True)[0]
        g2 = torch.autograd.grad(l2(x), delta)[0]
        u1 = g1 / (g1.norm() + 1e-12)
        u2 = g2 / (g2.norm() + 1e-12)
        diff = u1 - u2
        a = torch.clamp(((u2 - u1) * u2).sum() / (diff.pow(2).sum() + 1e-12), 0.0, 1.0)
        g = a * u1 + (1.0 - a) * u2
        with torch.no_grad():
            d = torch.clamp(delta + alpha_s * g.sign(), -eps_s, eps_s)
            d = torch.clamp(images + d, -1.0, 1.0) - images
        delta = d.detach().requires_grad_(True)
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


def _pgd_minmax(images, l1, l2, a, b, eps_s, alpha_s, n_steps, gamma=0.5):
    """PGD on the worst case of the two encoders, after Wang et al., NeurIPS 2021.

    The attacker maximises min over a weight simplex of the weighted losses, so whichever
    encoder is currently least displaced receives the weight. Each loss is first divided by
    what a dedicated attack on that encoder reaches, which is what makes them comparable.
    For two objectives the regularised inner problem has the closed form
    w = 1/2 - (f1 - f2) / (2 gamma), clipped to [0, 1]; gamma -> 0 is the pure worst case and
    large gamma is the average.
    """
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s).requires_grad_(True)
    for _ in range(n_steps):
        x = torch.clamp(images + delta, -1.0, 1.0)
        f1 = l1(x) / a
        f2 = l2(x) / b
        with torch.no_grad():
            w = float(torch.clamp(0.5 - (f1 - f2) / (2.0 * gamma), 0.0, 1.0))
        g = torch.autograd.grad(w * f1 + (1.0 - w) * f2, delta)[0]
        with torch.no_grad():
            d = torch.clamp(delta + alpha_s * g.sign(), -eps_s, eps_s)
            d = torch.clamp(images + d, -1.0, 1.0) - images
        delta = d.detach().requires_grad_(True)
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


def pgd_attack_both(model, images, eps, alpha, n_steps, combine="log"):
    """Attack the CLIP embedding and the VAE latent with one perturbation.

    Maximises log(CLIP error) + log(VAE error), the log of their product. A plain sum, even with
    each term divided by what its own attack reaches, collapses onto the encoder with the larger
    gradient: on a test model it reached 0 to 6% of the CLIP-only error and all of the VAE-only
    one. The product cannot grow while either factor stays near zero, and is unchanged by the
    scale of either term; on the same test it reached about half of each. The two single attacks
    are run only to report that share.
    """
    eps_s, alpha_s = eps * 2.0, alpha * 2.0
    emb = next((e for e in model.conditioner.embedders
                if getattr(e, "input_key", None) == "cond_frames_without_noise"), None)
    if emb is None or not hasattr(emb, "open_clip"):
        raise RuntimeError("Vista conditioning CLIP embedder not found on model.conditioner")
    clip, vae, scale = emb.open_clip, model.first_stage_model, model.scale_factor
    devs = next(clip.parameters()).device, next(vae.parameters()).device
    clip.cuda()
    vae.cuda()

    def enc_clip(x):
        return clip(torch.clamp(x, -1.0, 1.0)).float()

    def enc_vae(x):
        out = vae.encode(torch.clamp(x, -1.0, 1.0))
        z = out if torch.is_tensor(out) else (out.mode() if hasattr(out, "mode") else out.mean)
        return z * scale

    with torch.no_grad():
        c0, z0 = enc_clip(images).detach(), enc_vae(images).detach()

    def l_clip(p):
        return F.mse_loss(enc_clip(p), c0)

    def l_vae(p):
        return F.mse_loss(enc_vae(p), z0)

    with torch.enable_grad():
        alone_c = _pgd_loop(images, l_clip, eps_s, alpha_s, n_steps, clip_each_step=True)
        alone_v = _pgd_loop(images, l_vae, eps_s, alpha_s, n_steps, clip_each_step=True)
    with torch.no_grad():
        a, b = max(float(l_clip(alone_c)), 1e-12), max(float(l_vae(alone_v)), 1e-12)
    del alone_c, alone_v
    # how the two errors become the one scalar PGD ascends. log is the published default: its
    # gradient is each term weighted by 1/its own value, the balancing the multi-task attack
    # literature uses. sum is the naive baseline, norm divides each term by what a dedicated
    # attack on that encoder reached, so both are read as a fraction of their own ceiling.
    objectives = {
        "log": lambda p: torch.log(l_clip(p) + 1e-12) + torch.log(l_vae(p) + 1e-12),
        "sum": lambda p: l_clip(p) + l_vae(p),
        "norm": lambda p: l_clip(p) / a + l_vae(p) / b,
    }
    two_grad = {"gradnorm": _pgd_two_grad, "mgda": _pgd_mgda}
    if combine == "minmax":
        with torch.enable_grad():
            result = _pgd_minmax(images, l_clip, l_vae, a, b, eps_s, alpha_s, n_steps)
        with torch.no_grad():
            print(f"  [attack both, minmax] reaches {float(l_clip(result)) / a:.2f} of the "
                  f"CLIP-only error and {float(l_vae(result)) / b:.2f} of the VAE-only error", flush=True)
        clip.to(devs[0]); vae.to(devs[1]); torch.cuda.empty_cache()
        return result
    if combine not in objectives and combine not in two_grad:
        raise ValueError(f"combine must be one of {sorted(list(objectives) + list(two_grad))}, got {combine}")
    with torch.enable_grad():
        if combine in two_grad:
            result = two_grad[combine](images, l_clip, l_vae, eps_s, alpha_s, n_steps)
        else:
            result = _pgd_loop(images, objectives[combine], eps_s, alpha_s, n_steps,
                               clip_each_step=True)
    with torch.no_grad():
        print(f"  [attack both, {combine}] reaches {float(l_clip(result)) / a:.2f} of the CLIP-only error and "
              f"{float(l_vae(result)) / b:.2f} of the VAE-only error", flush=True)

    clip.to(devs[0])
    vae.to(devs[1])
    torch.cuda.empty_cache()
    return result


def pgd_attack(model, images, eps=8/255, alpha=1/255, n_steps=20, mode="vista", combine="log"):
    """mode='vista' attacks the CLIP path, 'vae' the VAE path, 'both' the two together."""
    if mode == "vae":
        return pgd_attack_vae(model, images, eps, alpha, n_steps)
    if mode == "vista":
        return pgd_attack_vista_clip(model, images, eps, alpha, n_steps)
    if mode == "both":
        return pgd_attack_both(model, images, eps, alpha, n_steps, combine)
    raise ValueError(f"unknown mode {mode!r}, expected 'vista', 'vae' or 'both'")
