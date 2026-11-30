from surgwm.generation.cosmos import rollout_order, rollout_ready, rollout_stem, runnable_specs


def test_stems_and_order():
    assert rollout_stem("knotting_video_46", 1, "") == "knotting_video_46__r1"
    assert rollout_stem("knotting_video_46", 1, "closed") == "knotting_video_46__r1"
    assert rollout_stem("knotting_video_46", 3, "open") == "knotting_video_46__r3_open"
    assert rollout_order(3) == [(1, ""), (2, "closed"), (3, "closed"), (2, "open"), (3, "open")]


def _done(outs, stem):
    (outs / f"{stem}.mp4").write_bytes(b"")
    (outs / f"{stem}_last.png").write_bytes(stem.encode())


def test_closed_round_waits_for_previous_last_frame(tmp_path):
    specs, outs = tmp_path / "specs", tmp_path / "outputs"
    specs.mkdir()
    outs.mkdir()
    assert rollout_ready(specs, outs, "a", 1, "")
    assert rollout_ready(specs, outs, "a", 2, "open")  # its real start frame comes from prep
    assert not rollout_ready(specs, outs, "a", 2, "closed")
    _done(outs, "a__r1")
    assert not rollout_ready(specs, outs, "a", 1, "")  # done
    assert rollout_ready(specs, outs, "a", 2, "closed")
    assert (specs / "a__r2_closed.png").read_bytes() == b"a__r1"  # conditioned on round 1's last frame
    assert not rollout_ready(specs, outs, "a", 3, "closed")


def test_runnable_specs_streams_and_order(tmp_path):
    specs, outs = tmp_path / "specs", tmp_path / "outputs"
    specs.mkdir()
    outs.mkdir()
    clips = [{"name": n} for n in ("a", "b", "c")]
    names = [p.name for p in runnable_specs(clips, specs, outs, 3, stream=0, nstreams=2)]
    assert names == ["a__r1.json", "a__r2_open.json", "a__r3_open.json",
                     "c__r1.json", "c__r2_open.json", "c__r3_open.json"]  # fmt: skip
    _done(outs, "b__r1")
    _done(outs, "b__r2_closed")
    names = [p.name for p in runnable_specs(clips, specs, outs, 3, stream=1, nstreams=2)]
    assert names == ["b__r3_closed.json", "b__r2_open.json", "b__r3_open.json"]
