"""Every location the code reads or writes, resolved from environment variables.

Each function reads its variable when called, so a change to ``os.environ`` takes effect at once.

    variable        default                                  holds
    SURGWM_DATA     <repo>/data                              datasets (SAR-RARP50/test, hyper-kvasir)
    SURGWM_RUNS     <repo>/runs                              specs, frames, videos, scores, logs
    SURGWM_MODELS   ~/models                                 weights not on Hugging Face (adm/)
    COSMOS_REPO     <repo>/third_party/Cosmos-H-Surgical     NVIDIA's repo (scripts/setup_cosmos.sh)
    HF_HUB_CACHE    $HF_HOME/hub or ~/.cache/huggingface/hub Hugging Face cache
    SURGWM_VAE_PTH  (in the HF cache, see wan_vae_checkpoint) Wan 2.1 VAE of Cosmos-Predict2.5-2B

<repo> is the folder that holds ``src/surgwm`` (the defaults assume the source tree or an editable
install; set the variables otherwise).

Run folders. Every experiment writes to ``runs("<name>")`` and keeps the folder and file names of
the original research tree: ``round3``, ``round4``, ``tierA``, ``errprop``, ``fidelity``,
``hallucination``, ``robustness/stage2`` ... ``robustness/stage5``, ``robustness/natural``,
``robustness/smoothing_gen`` and so on, each with its ``specs/``, ``gt/``, ``outputs/``,
``scores/``, ``metrics/``, ``manifest.json``. Pointing SURGWM_RUNS at the old tree's
``experiments/`` folder therefore makes the new code read (and verify against) the stored results:

    SURGWM_RUNS=/path/to/old/surgwm/experiments  ->  runs("tierA") is the old tier-A folder

Write new outputs to a different SURGWM_RUNS when verifying, never into the old tree.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Hugging Face snapshot of nvidia/Cosmos-Predict2.5-2B whose tokenizer.pth is the Wan 2.1 VAE
COSMOS_PREDICT_REPO_ID = "nvidia/Cosmos-Predict2.5-2B"
COSMOS_PREDICT_REVISION = "f176dc95b4a70f53ce01c4b302851595e7322b00"
ADM_CHECKPOINT = "256x256_diffusion_uncond.pt"


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


def repo_root() -> Path:
    """The repository root (the folder holding ``src/``)."""
    return REPO_ROOT


def data_root() -> Path:
    """Dataset root, $SURGWM_DATA or <repo>/data."""
    return _env_path("SURGWM_DATA", REPO_ROOT / "data")


def sarrarp50() -> Path:
    """The SAR-RARP50 test split: <data>/SAR-RARP50/test (folders video_41 ... video_50)."""
    return data_root() / "SAR-RARP50" / "test"


def hyper_kvasir() -> Path:
    """Hyper-Kvasir root: <data>/hyper-kvasir."""
    return data_root() / "hyper-kvasir"


def runs_root() -> Path:
    """Root of all experiment outputs, $SURGWM_RUNS or <repo>/runs."""
    return _env_path("SURGWM_RUNS", REPO_ROOT / "runs")


def runs(*parts: str | os.PathLike) -> Path:
    """An experiment's run folder (or a path inside it): ``runs("robustness", "stage2", "specs")``.

    Parts may also contain slashes: ``runs("robustness/stage2")``. Nothing is created.
    """
    return runs_root().joinpath(*parts)


def models_root() -> Path:
    """Weights that are not on Hugging Face, $SURGWM_MODELS or ~/models."""
    return _env_path("SURGWM_MODELS", Path.home() / "models")


def adm_checkpoint() -> Path:
    """The 256x256 unconditional ADM checkpoint, the C-DAPT denoiser."""
    return models_root() / "adm" / ADM_CHECKPOINT


def adm_repo() -> Path:
    """openai/guided-diffusion source, imported by the ADM denoiser."""
    return models_root() / "adm" / "guided-diffusion"


def cosmos_repo() -> Path:
    """NVIDIA's Cosmos-H-Surgical checkout, $COSMOS_REPO or <repo>/third_party/Cosmos-H-Surgical."""
    return _env_path("COSMOS_REPO", REPO_ROOT / "third_party" / "Cosmos-H-Surgical")


def cosmos_predict() -> Path:
    """The ``predict`` package of the Cosmos-H-Surgical checkout (where examples/inference.py lives)."""
    return cosmos_repo() / "predict"


def hf_hub_cache() -> Path:
    """Hugging Face hub cache: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def wan_vae_checkpoint() -> Path:
    """tokenizer.pth of Cosmos-Predict2.5-2B (the Wan 2.1 VAE), $SURGWM_VAE_PTH or the HF snapshot."""
    snapshot = (
        hf_hub_cache()
        / ("models--" + COSMOS_PREDICT_REPO_ID.replace("/", "--"))
        / "snapshots"
        / COSMOS_PREDICT_REVISION
        / "tokenizer.pth"
    )
    return _env_path("SURGWM_VAE_PTH", snapshot)


def resolve(path: str | os.PathLike, base: str | os.PathLike) -> Path:
    """A path read from a manifest: absolute paths as they are, relative ones against ``base``.

    Old manifests mix both: round 2-4 store ``gt/<name>_gt.mp4`` relative to the manifest folder,
    the robustness stages store absolute paths.
    """
    p = Path(path)
    return p if p.is_absolute() else Path(base) / p
