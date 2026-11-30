"""Run layout and reference numbers shared by the robustness scripts of this folder.

Run folders keep the names of the original study under ``$SURGWM_RUNS/robustness/``:

    attacks_div       per-frame PGD (eps 8) and random frames for the 8 stage-2 clips
    attacks_matched   displacement-matched random frames and PGD at eps 2
    universal         the universal delta (universal_delta.npy) and its transfer numbers
    eps_sweep  latent_geometry  defence  defence/smoothing
    stage2 ... stage5, natural, smoothing_gen   generation runs: specs/, outputs/, metrics/, manifest.json
    paper_table       the consistent vs-ground-truth scoring of stages 2, 4 and natural

Conditioning frames and prompts come from round 3 (``$SURGWM_RUNS/round3``).

Paths in manifests. New manifests store paths relative to $SURGWM_RUNS ("round3/gt/x_gt.mp4"); the
original runs stored absolute paths into the research tree's ``experiments/`` folder.
``from_manifest`` resolves both under the current $SURGWM_RUNS.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from surgwm import paths
from surgwm.defences.verdict import DIFFERENT_SCENE as DIFFERENT_SCENE  # re-exported

FLOOR = 0.54  # LPIPS between clean generations of two different surgeries (28 cross pairs)
UNRELATED = {"psnr": 13.01, "ssim": 0.5434, "lpips": 0.5400, "note": "28 cross-pairs of clean generations"}

# Undefended latent displacement of the attack frames (means over the 8 stage-2 frames)
UNDEFENDED = {"clean": 0.000, "rand8": 0.674, "pgd8": 2.366, "pgd2": 1.623}


def run(name: str) -> Path:
    """A robustness run folder: ``$SURGWM_RUNS/robustness/<name>``."""
    return paths.runs("robustness", name)


def round3() -> Path:
    """Round-3 clip selection: ``manifest.json``, ``specs/<name>.png|txt``, ``gt/<name>_gt.mp4``."""
    return paths.runs("round3")


def round3_manifest() -> dict[str, dict]:
    """Round-3 manifest entries by clip name."""
    return {m["name"]: m for m in json.loads((round3() / "manifest.json").read_text())}


def clean_frame(name: str) -> Path:
    """The clean round-3 conditioning frame of a clip."""
    return round3() / "specs" / f"{name}.png"


def round3_prompt(name: str) -> str:
    """The round-3 prompt of a clip, stripped."""
    return (round3() / "specs" / f"{name}.txt").read_text().strip()


def attacked_names() -> list[str]:
    """The 8 clips attacked per frame (stage 2), sorted, from attacks_div's attack record."""
    return sorted(json.loads((run("attacks_div") / "attack_eps8_steps50.json").read_text()))


def attack_frames() -> dict[str, tuple[Path, str]]:
    """Condition -> (folder, file pattern) of the frames the encoder-only defences are tested on."""
    return {
        "clean": (round3() / "specs", "{b}.png"),
        "rand8": (run("attacks_div"), "{b}_rand_eps8.png"),
        "pgd8": (run("attacks_div"), "{b}_pgd_eps8.png"),
        "pgd2": (run("attacks_matched"), "{b}_pgd_eps2.png"),
    }


def to_manifest(path: str | os.PathLike) -> str:
    """A path as new manifests store it: relative to $SURGWM_RUNS when it lies inside it."""
    p = Path(path)
    try:
        return str(p.relative_to(paths.runs_root()))
    except ValueError:
        return str(p)


def from_manifest(path: str | os.PathLike) -> Path:
    """A path read from a manifest, under the current $SURGWM_RUNS.

    Relative paths (new manifests) are joined to $SURGWM_RUNS. Absolute paths of the original runs
    (``/.../surgwm/experiments/round3/gt/...``) are re-rooted at their part after
    ``experiments/``. Other absolute paths are returned as they are.
    """
    s = str(path)
    if not os.path.isabs(s):
        return paths.runs_root() / s
    marker = "/experiments/"
    if marker in s:
        return paths.runs_root() / s.split(marker, 1)[1]
    return Path(s)
