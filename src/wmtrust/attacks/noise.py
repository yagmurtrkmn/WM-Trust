"""The random control the three studies compare their attack against.

PGD's sign step saturates the L-infinity box, so |delta| is essentially eps at every pixel. A
control drawn uniformly from [-eps, eps] has RMS eps/sqrt(3), 1.73x less perturbation energy at the
same L-infinity, so part of any attack-versus-random gap would be amplitude rather than structure.
`mode="corner"` puts every pixel at +/-eps and matches both, which isolates structure as the only
difference; `mode="uniform"` is the surgical original, kept because published numbers came from it
and tests/test_noise.py pins both. There is no default: a call has to name its convention.

eps_s is on the image's [-1, 1] scale, as in pgd.py, so a budget of 8/255 is passed as 8 / 255 * 2.
"""

import torch


def random_control(images, eps_s, mode):
    """A same-budget random perturbation of `images`, clamped back into [-1, 1]."""
    if mode == "corner":
        delta = eps_s * torch.randn_like(images).sign()
    elif mode == "uniform":
        delta = torch.empty_like(images).uniform_(-eps_s, eps_s)
    else:
        raise ValueError(f"mode must be 'corner' or 'uniform', got {mode!r}")
    return torch.clamp(images + delta, -1.0, 1.0)
