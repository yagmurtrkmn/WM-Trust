from pathlib import Path

from surgwm import paths


def test_defaults_are_repo_relative(monkeypatch):
    for var in ("SURGWM_DATA", "SURGWM_RUNS", "SURGWM_MODELS", "COSMOS_REPO", "SURGWM_VAE_PTH"):
        monkeypatch.delenv(var, raising=False)
    root = paths.repo_root()
    assert (root / "src" / "surgwm" / "paths.py").exists()
    assert paths.data_root() == root / "data"
    assert paths.sarrarp50() == root / "data" / "SAR-RARP50" / "test"
    assert paths.runs_root() == root / "runs"
    assert paths.cosmos_repo() == root / "third_party" / "Cosmos-H-Surgical"
    assert paths.cosmos_predict() == root / "third_party" / "Cosmos-H-Surgical" / "predict"
    assert paths.models_root() == Path.home() / "models"


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("SURGWM_DATA", str(tmp_path / "d"))
    monkeypatch.setenv("SURGWM_RUNS", str(tmp_path / "old" / "experiments"))
    monkeypatch.setenv("SURGWM_MODELS", str(tmp_path / "m"))
    monkeypatch.setenv("COSMOS_REPO", str(tmp_path / "cosmos"))
    assert paths.sarrarp50() == tmp_path / "d" / "SAR-RARP50" / "test"
    assert paths.hyper_kvasir() == tmp_path / "d" / "hyper-kvasir"
    # pointing SURGWM_RUNS at the old experiments/ folder makes run names resolve to the old folders
    assert paths.runs("tierA") == tmp_path / "old" / "experiments" / "tierA"
    assert paths.runs("robustness", "stage2") == paths.runs("robustness/stage2")
    assert paths.adm_checkpoint() == tmp_path / "m" / "adm" / "256x256_diffusion_uncond.pt"
    assert paths.adm_repo() == tmp_path / "m" / "adm" / "guided-diffusion"
    assert paths.cosmos_predict() == tmp_path / "cosmos" / "predict"


def test_tilde_expanded(monkeypatch):
    monkeypatch.setenv("SURGWM_RUNS", "~/somewhere")
    assert paths.runs_root() == Path.home() / "somewhere"


def test_hf_cache_and_vae(monkeypatch, tmp_path):
    monkeypatch.delenv("SURGWM_VAE_PTH", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert paths.hf_hub_cache() == tmp_path / "hf" / "hub"
    vae = paths.wan_vae_checkpoint()
    assert vae.name == "tokenizer.pth"
    assert vae.parent.name == paths.COSMOS_PREDICT_REVISION
    assert vae.is_relative_to(tmp_path / "hf" / "hub" / "models--nvidia--Cosmos-Predict2.5-2B")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub2"))
    assert paths.hf_hub_cache() == tmp_path / "hub2"
    monkeypatch.setenv("SURGWM_VAE_PTH", str(tmp_path / "vae.pth"))
    assert paths.wan_vae_checkpoint() == tmp_path / "vae.pth"


def test_resolve(tmp_path):
    assert paths.resolve("gt/a_gt.mp4", tmp_path) == tmp_path / "gt" / "a_gt.mp4"
    assert paths.resolve("/abs/a.mp4", tmp_path) == Path("/abs/a.mp4")
