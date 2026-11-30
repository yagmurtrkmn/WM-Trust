"""The shared FVD path, checked without downloading a backbone.

cdfvd_scores wraps the `cdfvd` package, which fetches I3D and VideoMAE checkpoints on first use.
That cannot run here, so what is checked is everything around the call: the two model names and
the keys they are reported under, the small-n flag that has to travel with the numbers, and the
torch.load patch being put back afterwards.
"""
import sys
import types

import numpy as np
import pytest
import torch

from wmtrust.metrics import video


def test_both_backbones_are_asked_for_under_the_reported_keys():
    assert video.CDFVD_MODELS == (("i3d", "fvd_i3d"), ("videomae", "cd_fvd_videomae"))


def test_torch_load_is_restored_even_when_the_call_fails(monkeypatch):
    """The patch widens unpickling, so leaving it in place would weaken every later load.

    The failure is forced rather than waited for: blanking cdfvd in sys.modules makes the import
    inside the function raise, whether or not the package is installed on the machine running this.
    """
    before = torch.load
    monkeypatch.setitem(sys.modules, "cdfvd", None)
    with pytest.raises(ImportError):
        video.cdfvd_scores(np.zeros((2, 4, 224, 224, 3), dtype="uint8"),
                           np.zeros((2, 4, 224, 224, 3), dtype="uint8"))
    assert torch.load is before, "torch.load was left patched"


class _StubEvaluator:
    """Stands in for cdfvd's evaluator: records the batches it is fed and adds them up.

    Additive on purpose, because that is the property of the real one the batched entry point
    relies on -- add_real_stats folds into the running stats rather than replacing them.
    """

    def __init__(self, **kw):
        self.kw = kw
        self.real, self.fake = [], []

    def add_real_stats(self, v):
        self.real.append(len(v))

    def add_fake_stats(self, v):
        self.fake.append(len(v))

    def compute_fvd_from_stats(self):
        return float(100 * sum(self.real) + sum(self.fake))

    class real_stats:                      # named as cdfvd names it
        """Only get_mean_cov is used, for the feature dimension the rank check needs."""

        @staticmethod
        def get_mean_cov():
            return np.zeros(400), np.zeros((400, 400))


def stub_cdfvd(monkeypatch):
    """Put a fake `cdfvd` in sys.modules so the wrapper runs without a backbone. Returns the
    evaluators it builds, one per backbone, so a test can see what each was asked for."""
    built = []

    def cdfvd(**kw):
        ev = _StubEvaluator(**kw)
        built.append(ev)
        return ev

    mod = types.ModuleType("cdfvd.fvd")
    mod.cdfvd = cdfvd
    pkg = types.ModuleType("cdfvd")
    pkg.fvd = mod
    monkeypatch.setitem(sys.modules, "cdfvd", pkg)
    monkeypatch.setitem(sys.modules, "cdfvd.fvd", mod)
    return built


def vids(n, t=4, r=8):
    return np.zeros((n, t, r, r, 3), dtype="uint8")


def test_the_small_sample_flag_follows_the_counts(monkeypatch):
    """The flag is about the estimator, not the videos, so it has to come from the two counts."""
    stub_cdfvd(monkeypatch)
    small = video.cdfvd_scores(vids(2), vids(2))
    assert small["unstable_small_n"] is True
    assert (small["n_real"], small["n_fake"]) == (2, 2)

    big = video.cdfvd_scores(vids(40), vids(31))
    assert big["unstable_small_n"] is False
    assert (big["n_real"], big["n_fake"]) == (40, 31)

    edge = video.cdfvd_scores(vids(40), vids(29))
    assert edge["unstable_small_n"] is True, "the smaller of the two sets decides"


def test_the_covariance_rank_is_reported_not_just_the_small_n_flag(monkeypatch):
    """n < 30 is far too lenient: the covariance is dim x dim, and I3D's dim is 400.

    A run of 40 videos clears the n < 30 flag while estimating a 400x400 covariance from 40
    samples, so the distance is mostly estimator bias. Both numbers travel with the result, and the
    rank one is the one that says whether the FVD is well posed.
    """
    stub_cdfvd(monkeypatch)
    forty = video.cdfvd_scores(vids(40), vids(40), models=(("i3d", "fvd_i3d"),))
    assert forty["unstable_small_n"] is False, "the lenient flag is what it is"
    assert forty["fvd_i3d_feature_dim"] == 400
    assert forty["fvd_i3d_full_rank_covariance"] is False, \
        "40 videos cannot fill a 400-dimensional covariance"

    plenty = video.cdfvd_scores(vids(500), vids(500), models=(("i3d", "fvd_i3d"),))
    assert plenty["fvd_i3d_full_rank_covariance"] is True


def test_feeding_in_batches_is_the_same_as_feeding_everything(monkeypatch):
    """What the driving study needs: a thousand clips do not fit at once.

    The estimator must still be sized by the totals -- passing a batch's length as n_fake would
    cap it and silently throw the rest away.
    """
    built = stub_cdfvd(monkeypatch)
    real, fake = vids(6), vids(6)

    once = video.cdfvd_scores(real, fake)
    batched = video.cdfvd_scores_batched(lambda: (real[:2], real[2:]),
                                         lambda: (fake[:3], fake[3:]), 6, 6)
    assert batched == once, f"batched {batched} against all at once {once}"
    assert all(ev.kw["n_fake"] == 6 for ev in built), "a batch length was passed as the total"
    assert all(ev.kw["n_real"] == "full" for ev in built)


def test_fvd_batch_trims_and_stacks_without_resizing():
    """It must NOT resize: both backbones do that themselves, so resizing here would silently
    substitute our filter for theirs and make two studies' numbers depend on which they used."""
    clips = [np.random.default_rng(i).integers(0, 255, (20 + i, 48, 64, 3), dtype=np.uint8)
             for i in range(3)]
    out = video.fvd_batch(clips)
    assert out.shape == (3, 20, 48, 64, 3), "resolution changed, or not trimmed to the shortest"
    assert out.dtype == np.uint8
    assert np.array_equal(out[0], clips[0][:20]), "the pixels were altered on the way through"


def test_fvd_batch_refuses_clips_of_different_sizes():
    """Without a resize they cannot be stacked, and guessing one back would be the bug above."""
    clips = [np.zeros((4, 48, 64, 3), dtype=np.uint8), np.zeros((4, 32, 32, 3), dtype=np.uint8)]
    with pytest.raises(ValueError, match="share a frame size"):
        video.fvd_batch(clips)


def test_the_wrapper_is_the_surgical_call_sequence():
    """Run both paths on the same videos and require the same number.

    The wrapper is thin, and what a thin wrapper gets wrong is the arguments: which set is real,
    n_real="full", the device, the order of add_real_stats and add_fake_stats. This calls cdfvd
    the way the original surgical codebase's compute_fvd.py calls it, calls the shared function on the same arrays,
    and requires the two to agree exactly. Skipped where cd-fvd is not installed, which includes
    CI; it runs wherever the package is, and it downloads the I3D weights on first use.

    It skips in CI, so a green CI run does not show that it has run; run it where cd-fvd and the
    I3D weights are installed.
    """
    fvd = pytest.importorskip("cdfvd.fvd", reason="cd-fvd is the 'video' extra")

    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (8, 16, 224, 224, 3), dtype=np.uint8)
    real = base
    fake = np.clip(base.astype(int) + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)

    original_load = torch.load
    torch.load = lambda *a, **k: original_load(*a, **{**k, "weights_only": False})
    try:
        ev = fvd.cdfvd(model="i3d", n_real="full", n_fake=len(fake), device="cpu")
        ev.add_real_stats(real)
        ev.add_fake_stats(fake)
        theirs = float(ev.compute_fvd_from_stats())
    finally:
        torch.load = original_load

    ours = video.cdfvd_scores(real, fake, device="cpu", models=(("i3d", "fvd_i3d"),))
    assert ours["fvd_i3d"] == theirs, f"wrapper {ours['fvd_i3d']} against direct call {theirs}"
