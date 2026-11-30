import pytest

from surgwm.metrics.skill import PERFECT, recovered, skill, skills


def test_skill_toy_numbers():
    # LPIPS: frozen 0.4, generation 0.3 -> a quarter of the way to perfect
    assert skill(0.3, 0.4, 0.0) == pytest.approx(0.25)
    # SSIM: frozen 0.6, generation 0.7, perfect 1
    assert skill(0.7, 0.6, 1.0) == pytest.approx(0.25)
    # no better than copying the frame / perfect / worse than copying
    assert skill(0.4, 0.4, 0.0) == 0.0
    assert skill(0.0, 0.4, 0.0) == 1.0
    assert skill(500.0, 400.0, 0.0) == pytest.approx(-0.25)


def test_skills_dict():
    gen = {"mse": 300.0, "ssim": 0.7, "lpips": 0.3}
    frozen = {"mse": 400.0, "ssim": 0.6, "lpips": 0.4}
    assert skills(gen, frozen) == pytest.approx({"mse": 0.25, "ssim": 0.25, "lpips": 0.25})
    assert PERFECT == {"mse": 0.0, "ssim": 1.0, "lpips": 0.0}


def test_recovered():
    # clean 20 dB, attacked 14, defended 17: half of the damage recovered
    assert recovered(17.0, 14.0, 20.0) == pytest.approx(0.5)
    assert recovered(20.0, 14.0, 20.0) == pytest.approx(1.0)
