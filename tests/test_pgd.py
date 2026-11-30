"""The PGD loop, on a toy encoder: no model, no dataset, no GPU.

One loop now serves all three studies, so it carries both of the conventions they arrived with, and
each has to be reproduced exactly: `clip_each_step=False` must be the driving loop that produced the
published driving numbers, and `clip_each_step=True` must be the surgical and robot loop that
produced theirs. Both originals are frozen below and both are checked bit for bit, which is a
stronger guarantee than comparing the source text -- it is the output that the numbers rest on.

The direction tests guard the sign. PGD has to raise the loss it is given; a caller that negates its
objective gets a search for the *least* damaging perturbation, which is what the robot study's loop
was doing before this was shared, so that mistake is pinned here as a test rather than described in a
comment.
"""
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from wmtrust.attacks import pgd

EPS_S, ALPHA_S = 8 / 255 * 2, 1 / 255 * 2


# pgd_attack.py of the original driving codebase, frozen: the driving loop, clip_each_step=False.
def _driving_loop(images, loss_fn, eps_s, alpha_s, n_steps):
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s)
    delta.requires_grad_(True)
    for _ in range(n_steps):
        loss = loss_fn(images + delta)
        loss.backward()
        with torch.no_grad():
            delta_new = torch.clamp(delta + alpha_s * delta.grad.sign(), -eps_s, eps_s)
        delta = delta_new.detach().requires_grad_(True)
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


# surgical/robustness/attack_pgd.py pgd(), frozen with the VAE replaced by loss_fn: the surgical and
# robot loop, clip_each_step=True. It returns delta and its caller clamps, folded in here.
def _surgical_loop(images, loss_fn, eps_s, alpha_s, n_steps):
    delta = torch.empty_like(images).uniform_(-eps_s, eps_s).requires_grad_(True)
    for _ in range(n_steps):
        obj = loss_fn(torch.clamp(images + delta, -1.0, 1.0))
        g, = torch.autograd.grad(obj, delta)
        with torch.no_grad():
            delta += alpha_s * g.sign()
            delta.clamp_(-eps_s, eps_s)
            delta.copy_(torch.clamp(images + delta, -1.0, 1.0) - images)
    return torch.clamp(images + delta.detach(), -1.0, 1.0)


def _case(seed=0, scale=1.0):
    """A linear encoder that clamps its own input, as the driving and VAE encoders do.

    `scale` sets how much of [-1, 1] the image fills, which is what decides whether the two
    conventions can differ: they can only differ where the attack drives a pixel onto the boundary,
    so at scale=1.0 (6.25% of pixels within eps of +-1) they do and at scale=0.9 they cannot.
    """
    torch.manual_seed(seed)
    x = (torch.rand(1, 3, 16, 16) * 2 - 1) * scale
    w = torch.randn(3 * 16 * 16, 8)

    def encode(t):
        return torch.clamp(t, -1.0, 1.0).flatten(1) @ w

    z_clean = encode(x).detach()
    return x, lambda p: F.mse_loss(encode(p), z_clean)


def run(clip_each_step, x, loss_fn, n_steps=20, seed=42, **kw):
    torch.manual_seed(seed)
    return pgd._pgd_loop(x, loss_fn, EPS_S, ALPHA_S, n_steps, clip_each_step, **kw)


def test_reproduces_the_driving_loop_bit_for_bit():
    x, loss_fn = _case()
    torch.manual_seed(42)
    old = _driving_loop(x, loss_fn, EPS_S, ALPHA_S, 20)
    new = run(False, x, loss_fn)
    assert torch.equal(old, new), f"max difference {float((old - new).abs().max())}"


def test_reproduces_the_surgical_loop_bit_for_bit():
    """At full range too, which is where this convention is the one that differs."""
    for scale in (0.5, 1.0):
        x, loss_fn = _case(scale=scale)
        torch.manual_seed(42)
        old = _surgical_loop(x, loss_fn, EPS_S, ALPHA_S, 20)
        new = run(True, x, loss_fn)
        assert torch.equal(old, new), \
            f"scale={scale}: max difference {float((old - new).abs().max())}"


def test_the_conventions_are_one_attack_until_the_box_is_reached():
    """An image the attack cannot push out of range: the two are the same search.

    Not bit-identical, because clip_each_step=True re-derives delta as (x + delta) - x, and that
    round trip loses the last bits of a float even when the clamp changes nothing. The gap is ~1e-8,
    which is the arithmetic and not a difference in the attack.

    The opposite case is not tested here: a toy cannot settle it, and the torch version changes the
    answer.
    """
    x, loss_fn = _case(scale=0.9)
    gap = float((run(False, x, loss_fn) - run(True, x, loss_fn)).abs().max())
    assert gap < 1e-6, f"the conventions differ by {gap} on an image that never reaches the box"


def test_attack_raises_the_loss():
    """Same seed, so the same random start: 0 steps is the start, 20 steps must be worse for the model."""
    x, loss_fn = _case()
    for clip_each_step in (False, True):
        start = run(clip_each_step, x, loss_fn, n_steps=0, seed=0)
        adv = run(clip_each_step, x, loss_fn, n_steps=20, seed=0)
        with torch.no_grad():
            assert loss_fn(adv) > 2 * loss_fn(start), f"clip_each_step={clip_each_step}"


def test_a_negated_objective_searches_for_the_least_damage():
    """The robot study's bug, pinned: minimising the distance is what the loop then does.

    A loop that ascends must be given the distance itself: passing `-mse(z_adv, z_clean)` makes it a
    descent and returns no attack, and a fixed-size sign step then oscillates at the noise level.
    """
    x, loss_fn = _case()
    start = run(True, x, loss_fn, n_steps=0, seed=0)
    inverted = run(True, x, lambda p: -loss_fn(p), n_steps=20, seed=0)
    ascending = run(True, x, loss_fn, n_steps=20, seed=0)
    with torch.no_grad():
        l_start, l_inv, l_asc = float(loss_fn(start)), float(loss_fn(inverted)), float(loss_fn(ascending))
    assert l_inv < 2 * l_start, f"inverted {l_inv} is not at the random start's level {l_start}"
    assert l_asc > 50 * l_inv, f"ascending {l_asc} is not far above inverted {l_inv}"


def test_budget_and_range():
    x, loss_fn = _case(scale=1.0)
    for clip_each_step in (False, True):
        adv = run(clip_each_step, x, loss_fn, n_steps=5, seed=0)
        assert (adv - x).abs().max() <= EPS_S + 1e-6, "perturbation left the L-inf ball"
        assert adv.min() >= -1 and adv.max() <= 1, "image left [-1, 1]"


def test_the_step_callback_reads_and_does_not_steer():
    """The surgical study logs a convergence curve; logging it must not move the result."""
    x, loss_fn = _case()
    seen = []
    plain = run(True, x, loss_fn)
    logged = run(True, x, loss_fn, on_step=lambda i, loss, d: seen.append((i, loss, d.abs().max())))
    assert torch.equal(plain, logged), "passing on_step changed the perturbation"
    assert [i for i, _, _ in seen] == list(range(20))
    assert seen[-1][1] > seen[0][1], "the logged loss did not rise over the run"


def test_every_caller_attacks_with_the_standard_convention():
    """One attack across the three studies, kept by the tests rather than by remembering.

    clip_each_step=False is still implemented and still tested above, because it is the convention the
    published driving figures came from and the record of that belongs in the code. But nothing calls
    it any more: a caller that passes False would put a second PGD back into the group's results, so
    that has to fail here rather than be noticed in review.
    """
    root = Path(__file__).resolve().parents[1] / "pipelines"
    calls = []
    for path in sorted(root.rglob("*.py")):
        if any(p in path.parts for p in ("EWMBench", "submodel", "processing")):
            continue                                  # vendored third-party trees
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            m = re.search(r"clip_each_step\s*=\s*(\w+)", line)
            if m:
                calls.append((path.relative_to(root), n, m.group(1)))

    assert calls, "no caller passes clip_each_step at all, so this test is guarding nothing"
    wrong = [c for c in calls if c[2] != "True"]
    assert not wrong, f"these callers do not use the standard convention: {wrong}"
