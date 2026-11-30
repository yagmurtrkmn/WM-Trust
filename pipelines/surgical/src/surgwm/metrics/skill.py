"""Persistence Skill (appendix A.1) and the share of an attack's damage a defence recovers.

    S_m = (m_gen - m_frozen) / (m* - m_frozen),   m* = 0 for MSE and LPIPS, 1 for SSIM

computed on clip means. S = 0: no better than copying the conditioning frame; S = 1: perfect;
negative: worse than copying it. PSNR has no finite optimum, so its skill is taken on MSE.
"""

from __future__ import annotations

from collections.abc import Mapping

PERFECT = {"mse": 0.0, "ssim": 1.0, "lpips": 0.0}


def skill(gen: float, frozen: float, best: float) -> float:
    """Persistence Skill of one metric from its clip means."""
    return (gen - frozen) / (best - frozen)


def skills(gen: Mapping[str, float], frozen: Mapping[str, float], metrics=("mse", "ssim", "lpips")) -> dict:
    """Skill of each metric in ``metrics`` from dicts of clip means."""
    return {m: skill(gen[m], frozen[m], PERFECT[m]) for m in metrics}


def recovered(defended: float, attacked: float, clean: float) -> float:
    """Share of the attack's damage the defence recovers: (m_def - m_att) / (m_clean - m_att);
    1 = back to the clean input, 0 = no recovery."""
    return float((defended - attacked) / (clean - attacked))
