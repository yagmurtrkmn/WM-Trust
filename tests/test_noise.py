"""The random control: both originals frozen, and one convention across the callers."""
import re
from pathlib import Path

import torch

from wmtrust.attacks.noise import random_control


def _driving_original(cond_frame_gpu, _e):
    """eval_pipeline.py @ 64a4e40, the energy-matched control."""
    return torch.clamp(cond_frame_gpu + _e * torch.randn_like(cond_frame_gpu).sign(), -1.0, 1.0)


def _surgical_original(x, eps):
    """attack_pgd.py @ 64a4e40, uniform inside the box."""
    return (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(-1, 1)


def test_corner_is_the_driving_original():
    x = torch.rand(2, 3, 16, 16) * 2 - 1
    torch.manual_seed(0)
    want = _driving_original(x, 0.06)
    torch.manual_seed(0)
    got = random_control(x, 0.06, mode="corner")
    assert torch.equal(want, got)


def test_uniform_is_the_surgical_original():
    x = torch.rand(2, 3, 16, 16) * 2 - 1
    torch.manual_seed(0)
    want = _surgical_original(x, 0.06)
    torch.manual_seed(0)
    got = random_control(x, 0.06, mode="uniform")
    assert torch.equal(want, got)


def test_corner_carries_more_energy_at_the_same_budget():
    """The reason the group uses one of them: same L-inf, 1.73x the RMS."""
    x = torch.zeros(1, 3, 128, 128)
    eps = 0.06
    torch.manual_seed(1)
    c = (random_control(x, eps, mode="corner") - x).pow(2).mean().sqrt()
    u = (random_control(x, eps, mode="uniform") - x).pow(2).mean().sqrt()
    assert abs(float(c) - eps) < 1e-4
    assert abs(float(u) - eps / 3 ** 0.5) < 2e-3
    assert 1.6 < float(c / u) < 1.85


def test_the_budget_is_respected():
    x = torch.rand(4, 3, 8, 8) * 2 - 1
    for mode in ("corner", "uniform"):
        d = (random_control(x, 0.05, mode=mode) - x).abs().max()
        assert float(d) <= 0.05 + 1e-6


def test_an_unknown_mode_is_refused():
    try:
        random_control(torch.zeros(1, 1, 2, 2), 0.05, mode="gaussian")
    except ValueError:
        return
    raise AssertionError("an unknown mode must raise")


def test_every_caller_uses_the_energy_matched_control():
    """One control across the three studies, kept by the test rather than by remembering.

    'uniform' stays implemented and tested above, because published surgical figures came from it
    and that record belongs in the code. But a caller passing it would put a second control back
    into the group's results, where a weaker control inflates the attack's apparent advantage, so
    that has to fail here rather than be noticed in review.
    """
    root = Path(__file__).resolve().parents[1] / "pipelines"
    wrong = []
    for path in sorted(root.rglob("*.py")):
        if any(p in path.parts for p in ("EWMBench", "submodel", "processing")):
            continue                                  # vendored third-party trees
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#") or "random_control" not in line:
                continue
            m = re.search(r"mode\s*=\s*[\"'](\w+)[\"']", line)
            if m and m.group(1) != "corner":
                wrong.append(f"{path.relative_to(root)}:{n} uses mode={m.group(1)!r}")
    assert not wrong, "callers must use the energy-matched control:\n" + "\n".join(wrong)
