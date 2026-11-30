import numpy as np

from surgwm.stats.bootstrap import bootstrap_ci, group_indices
from surgwm.tracking.persistence import round_stats, summarise, summarise_rounds


def _track(alive: dict[int, list[int]], area: int = 4) -> dict:
    """{frame: {obj: mask}} from per-object alive patterns; an alive mask has ``area`` pixels."""
    n = len(next(iter(alive.values())))
    out = {}
    for f in range(n):
        out[f] = {}
        for oid, seq in alive.items():
            m = np.zeros((4, 4), bool)
            if seq[f]:
                m.flat[:area] = True
            out[f][oid] = m
    return out


def test_summarise_counts_exits_and_returns():
    # object 1 leaves at frame 2 and comes back at frame 4; object 2 leaves at frame 3 for good
    pf = _track({1: [1, 1, 0, 0, 1, 1], 2: [1, 1, 1, 0, 0, 0]})
    s = summarise(pf, n_seed=2)
    assert s["frames"] == 6 and s["n_seeded"] == 2
    assert s["disappearances"] == 2 and s["reappearances"] == 1
    assert s["survival"] == {1: 4 / 6, 2: 3 / 6}
    assert s["survival_min"] == 0.5
    assert s["empty_rate"] == 1 / 6  # frame 3: nothing alive
    assert s["count_mean"] == np.mean([2, 2, 1, 0, 1, 1]) and s["count_max"] == 2
    assert s["count_over_seeded"] == 0
    assert s["area_mean"] == np.mean([8, 8, 4, 0, 4, 4])
    assert s["area_final_over_initial"] == 0.5


def test_summarise_count_over_seeded_and_empty_start():
    pf = _track({1: [0, 1, 1], 2: [0, 1, 1], 3: [0, 0, 1]})
    s = summarise(pf, n_seed=2)
    assert s["count_over_seeded"] == 1  # three objects alive in the last frame, two seeded
    assert np.isnan(s["area_final_over_initial"])  # no area at frame 0
    assert s["reappearances"] == 3 and s["disappearances"] == 0


def test_summarise_frames_in_index_order():
    pf = _track({1: [1, 0, 1]})
    shuffled = {2: pf[2], 0: pf[0], 1: pf[1]}
    assert summarise(shuffled, 1) == summarise(pf, 1)


def test_round_stats_only_instruments_alive_at_start_count():
    # frames 0..4; object 1 alive at 0, lost at 2, back at 3; object 2 absent at 0, appears at 1
    pf = _track({1: [1, 1, 0, 1, 1], 2: [0, 1, 1, 1, 1]})
    r = round_stats(pf, 0, 4)
    assert r["instruments"] == 1
    assert r["persistence"] == 3 / 4  # object 1 over frames 1..4
    assert r["disappearances"] == 1 and r["reappearances"] == 2  # object 2's entry counts as a return
    # a window starting at frame 2: object 2 alone is alive there
    r2 = round_stats(pf, 2, 4)
    assert r2["instruments"] == 1 and r2["persistence"] == 1.0
    assert r2["reappearances"] == 1 and r2["disappearances"] == 0


def test_round_stats_none_alive():
    pf = _track({1: [0, 1, 1]})
    r = round_stats(pf, 0, 2)
    assert r == dict(instruments=0, persistence=None, disappearances=0, reappearances=1)


def test_summarise_rounds_means_and_bootstrap():
    def rounds(*p):
        return [dict(persistence=x, disappearances=1, reappearances=0) for x in p]

    res = {
        "c": dict(video="video_42", real=rounds(1.0, 0.9), open=rounds(1.0, 1.0), closed=rounds(0.9, 0.8)),
        "a": dict(video="video_41", real=rounds(1.0, 1.0), open=rounds(0.8, 1.0), closed=rounds(1.0, 0.7)),
        "b": dict(video="video_41", real=rounds(0.5, 1.0), open=rounds(1.0, 1.0), closed=rounds(1.0, 1.0)),
    }
    s = summarise_rounds(res, 2)
    assert s["clips"] == 3 and s["procedures"] == 2
    assert s["rounds"][1]["real"]["persistence"] == np.mean([1.0, 0.5, 1.0])  # names sorted: a, b, c
    assert s["rounds"][2]["open"]["disappearances"] == 1.0
    d = np.array([1.0 - 1.0, 1.0 - 0.5, 0.9 - 1.0])  # closed - real of round 1 for a, b, c
    cmr = s["rounds"][1]["closed_minus_real"]
    assert cmr["mean"] == d.mean()
    assert cmr["ci"] == bootstrap_ci(
        lambda i: d[i].mean(), group_indices(["video_41", "video_41", "video_42"])
    )
