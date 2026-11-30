import json

from surgwm.generation.specs import spec_dict, spec_files, write_prompt, write_spec, write_spec_json


def test_write_spec_bytes(tmp_path):
    p = write_spec(tmp_path, "knotting_video_46__clean", "real surgery scene: a knot")
    assert p == tmp_path / "knotting_video_46__clean.json"
    assert (tmp_path / "knotting_video_46__clean.txt").read_text() == "real surgery scene: a knot\n"
    expected = (
        '{\n    "inference_type": "image2world",\n    "name": "knotting_video_46__clean",\n'
        '    "input_path": "knotting_video_46__clean.png",\n'
        '    "prompt_path": "knotting_video_46__clean.txt"\n}\n'
    )
    assert p.read_text() == expected
    assert json.loads(p.read_text()) == spec_dict("knotting_video_46__clean")


def test_prompt_without_extra_newline(tmp_path):
    # tier A copies round 4's prompt text, which already ends in a newline
    write_prompt(tmp_path, "a", "prompt\n", newline=False)
    assert (tmp_path / "a.txt").read_text() == "prompt\n"
    write_spec_json(tmp_path, "b")
    assert not (tmp_path / "b.txt").exists()
    png, txt, js = spec_files(tmp_path, "b")
    assert (png.name, txt.name, js.name) == ("b.png", "b.txt", "b.json")
