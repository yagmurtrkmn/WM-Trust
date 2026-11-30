import numpy as np
import pytest

from surgwm.stats.bootstrap import (
    bootstrap_ci,
    clip_groups,
    group_indices,
    percentile_interval,
    resamples,
)
from surgwm.stats.frechet import frechet_distance
from surgwm.stats.paired import sign_test


def test_group_indices_sorted_by_label():
    g = group_indices(["video_42", "video_41", "video_42", "video_43"])
    assert [list(x) for x in g] == [[1], [0, 2], [3]]


def test_resamples_deterministic_and_seeded():
    groups = clip_groups(7)
    a, b = resamples(groups, 50, seed=0), resamples(groups, 50, seed=0)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    # clip groups draw exactly rng.integers(0, n, n) per resample (fidelity/score_clean.py)
    rng = np.random.default_rng(0)
    assert all(np.array_equal(x, rng.integers(0, 7, 7)) for x in a)
    c = resamples(groups, 50, seed=1)
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_choice_on_labels_matches_integer_draws():
    # errprop's boot draws rng.choice(sorted labels); it must equal the integer draw used here
    labels = ["b", "a", "c", "a", "b", "d"]
    ug = sorted(set(labels))
    members = {g: np.flatnonzero(np.array(labels) == g) for g in ug}
    rng = np.random.default_rng(0)
    old = [np.concatenate([members[g] for g in rng.choice(ug, len(ug))]) for _ in range(100)]
    new = resamples(group_indices(labels), 100, seed=0)
    assert all(np.array_equal(x, y) for x, y in zip(old, new, strict=True))


def test_bootstrap_ci_known_answer():
    x = np.arange(10, dtype=float)
    lo, hi = bootstrap_ci(lambda i: x[i].mean(), clip_groups(10), n_boot=2000, seed=0)
    assert lo < 4.5 < hi
    assert (lo, hi) == tuple(bootstrap_ci(lambda i: x[i].mean(), clip_groups(10), n_boot=2000, seed=0))
    # constant statistic: degenerate interval
    assert bootstrap_ci(lambda i: 1.0, clip_groups(5), n_boot=20) == [1.0, 1.0]


def test_percentile_interval_nan():
    v = [1.0, 2.0, np.nan, 3.0]
    assert np.isnan(percentile_interval(v)[0])
    assert percentile_interval(v, nan_aware=True) == pytest.approx(
        [np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)]
    )


def test_frechet_identical_sets_is_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 6))
    assert abs(frechet_distance(a, a.copy())) < 1e-6


def test_frechet_mean_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 4))
    shift = np.array([1.0, -2.0, 0.0, 0.5])
    # same covariance, shifted mean: distance is the squared shift
    assert frechet_distance(a, a + shift) == pytest.approx(float((shift**2).sum()), abs=1e-6)


def test_sign_test():
    assert sign_test([1, 2, 3]) == (3, 3, 0.125)
    assert sign_test([-1, -2, -3]) == (0, 3, 1.0)
    pos, n, p = sign_test([1, 0, -1, 2])
    assert (pos, n) == (2, 4) and p == pytest.approx(11 / 16)
    assert sign_test([1, 0, -1, 2], drop_ties=True) == (2, 3, 0.5)
    pos, n, p = sign_test([0, 0], drop_ties=True)
    assert (pos, n) == (0, 0) and np.isnan(p)
