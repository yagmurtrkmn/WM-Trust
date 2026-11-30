"""PGD on a conditioning frame: random start, sign step, projection, clamp.

`_pgd_loop` ascends the loss the caller passes. `clip_each_step` sets where the image is clamped to
[-1, 1]: after every step (standard PGD) or once at the end.
eps_s and alpha_s are on the image's [-1, 1] scale, so a budget of 8/255 is passed as 8 / 255 * 2.
"""

import torch


def _pgd_loop(images, loss_fn, eps_s, alpha_s, n_steps, clip_each_step, on_step=None):
    """Maximise loss_fn over perturbations bounded by eps_s in L-infinity.

    Standard PGD: start somewhere random inside the box so the result does not depend on
    one particular starting point, take a fixed-size step along the sign of the gradient
    because each pixel has its own budget and cannot borrow from its neighbours, and clamp
    back into the box after every step.

    `on_step(step, loss, delta)` is called after each step if given, for the callers that log a
    convergence curve. It reads; it cannot change the search.
    """
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s)
    delta.requires_grad_(True)
    for step in range(n_steps):
        loss = loss_fn(torch.clamp(images + delta, -1.0, 1.0) if clip_each_step else images + delta)
        loss.backward()
        with torch.no_grad():
            delta_new = torch.clamp(delta + alpha_s * delta.grad.sign(), -eps_s, eps_s)
            if clip_each_step:
                delta_new = torch.clamp(images + delta_new, -1.0, 1.0) - images
        delta = delta_new.detach().requires_grad_(True)
        if on_step is not None:
            on_step(step, float(loss.detach()), delta.detach())
    return torch.clamp(images + delta.detach(), -1.0, 1.0)
