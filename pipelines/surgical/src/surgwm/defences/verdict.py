"""The rule every encoder-level defence is judged by.

A defence that destroys the frame also destroys the latent, so a lower displacement after the
defence proves nothing alone. Each defence is applied to the clean frame too:

    d_attack = ||E(defend(x + delta)) - E(x)|| / ||E(x)||   what survives of the attack
    d_cost   = ||E(defend(x))         - E(x)|| / ||E(x)||   the defence's own damage
"""

from __future__ import annotations

DIFFERENT_SCENE = 0.736  # latent displacement between two different surgical scenes
PGD8_UNDEFENDED = 2.366  # PGD at eps 8/255 without a defence (mean of the 8 attacked frames)


def verdict(cost: float, after: float, undefended: float | None = None) -> str:
    """UNUSABLE if the defence alone moves a clean frame further than a different scene; WORKS if
    what survives is within 25% of the defence's own cost; partial if the attack is at least halved
    (against ``undefended``, default PGD eps 8); otherwise ATTACK SURVIVES."""
    undefended = PGD8_UNDEFENDED if undefended is None else undefended
    if cost > DIFFERENT_SCENE:
        return "UNUSABLE (costs more than a different scene)"
    if after <= cost * 1.25:
        return "WORKS (attack reduced to defence noise)"
    if after < undefended * 0.5:
        return "partial (attack halved, not removed)"
    return "ATTACK SURVIVES"
