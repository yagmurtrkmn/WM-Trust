"""The sign test, against both implementations it replaces and against reported p-values."""
import math

import pytest

from wmtrust.metrics.stats import sign_test


def old_one_sided(worse, better):
    """final_report.py @ 64a4e40, verbatim."""
    n = worse + better
    return sum(math.comb(n, i) for i in range(worse, n + 1)) / 2 ** n if n else float("nan")


def old_two_sided(worse, better):
    """traj_report.py @ 64a4e40, verbatim."""
    n = worse + better
    if n == 0:
        return float("nan")
    k = min(worse, better)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def test_matches_both_old_implementations_everywhere():
    """Every pair up to 60 against 60, and the counts behind the reported p-values."""
    pairs = [(w, b) for w in range(61) for b in range(61)]
    pairs += [(429, 299), (65, 53), (70, 44), (8, 0), (4, 0)]
    for worse, better in pairs:
        for alt, old in (("greater", old_one_sided), ("two-sided", old_two_sided)):
            a, b = sign_test(worse, better, alt), old(worse, better)
            assert (math.isnan(a) and math.isnan(b)) or a == b, (worse, better, alt)


def test_reported_noise_against_pgd():
    """nuScenes clear, 937 paired clips: PGD worse than random noise in 429, better in 299.

    The reported p, 1.6e-06, is the two-sided one. The one-sided test on the same counts gives
    8.2e-07; which of the two the group reports is decision D7.
    """
    assert sign_test(429, 299, "two-sided") == pytest.approx(1.64e-06, rel=0.01)
    assert sign_test(429, 299, "greater") == pytest.approx(8.2e-07, rel=0.01)


def test_rejects_unknown_alternative():
    with pytest.raises(ValueError):
        sign_test(3, 2, "less")


def test_alternative_must_be_given():
    """The two tests disagree on the same counts, so silence is not an option."""
    with pytest.raises(TypeError):
        sign_test(3, 2)
    assert sign_test(3, 2, "greater") != sign_test(3, 2, "two-sided")
