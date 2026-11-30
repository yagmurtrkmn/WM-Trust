"""configs/paths.yaml is read, the environment overrides it, and relative paths start at the repository root."""
from wmtrust import paths


def test_relative_path_starts_at_repo_root(monkeypatch):
    monkeypatch.delenv("OUT_ROOT", raising=False)
    assert paths.get("OUT_ROOT", "x.json") == paths.ROOT / "outputs" / "x.json"


def test_environment_overrides_the_file(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert paths.get("DATA_ROOT", "nuscenes") == tmp_path / "nuscenes"


def test_unknown_name_says_where_it_looked(monkeypatch):
    monkeypatch.delenv("NO_SUCH_ROOT", raising=False)
    try:
        paths.get("NO_SUCH_ROOT")
    except KeyError as e:
        assert "paths.yaml" in str(e)
    else:
        raise AssertionError("an unknown name must raise")
