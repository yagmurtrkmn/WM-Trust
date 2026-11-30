"""In-process Cosmos-H-Surgical generation (the model is loaded once), and chained rollouts.

``CosmosGenerator`` runs the pipeline of NVIDIA's ``predict/examples/inference.py`` unchanged: its
``Args`` and setup defaults, image2world, and whatever the spec files set (the default seed 0, 35
steps, guidance 7 in this project). It differs only in two things:
  * the model is built once and then fed one spec at a time, so a caller can decide the next spec
    after each video (a closed-loop round can start as soon as the round before it is done)
  * next to every ``<stem>.mp4`` it writes ``<stem>_last.png``: the last generated frame quantised
    exactly as the mp4 writer quantises it (clamp to [0, 1], x255, truncate to uint8), before
    compression. A closed-loop round is conditioned on that PNG, never on an mp4-decoded frame,
    whose compression artefacts would compound over rounds.

Run it in the surgwm env with the working directory at ``$COSMOS_REPO/predict``.

Chained rollouts (error propagation): round 1 is ``<clip>__r1``; round h > 1 is
``<clip>__r<h>_closed`` (conditioned on the last generated frame of the closed round before) or
``<clip>__r<h>_open`` (conditioned on the real frame at that moment). A closed spec becomes runnable
when the previous closed round's ``_last.png`` exists; it is then copied in as the spec's PNG.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from surgwm import paths

INFERENCE_TYPE = "image2world"


def rollout_stem(name: str, h: int, loop: str) -> str:
    """Spec / video stem of round ``h`` of a clip: ``<name>__r1``, ``<name>__r<h>_<loop>``."""
    return f"{name}__r1" if h == 1 else f"{name}__r{h}_{loop}"


def rollout_order(n_rounds: int) -> list[tuple[int, str]]:
    """Generation order of one clip: round 1, the closed chain, then the open rounds."""
    return (
        [(1, "")]
        + [(h, "closed") for h in range(2, n_rounds + 1)]
        + [(h, "open") for h in range(2, n_rounds + 1)]
    )


def rollout_ready(
    specs_dir: str | os.PathLike, outs_dir: str | os.PathLike, name: str, h: int, loop: str
) -> bool:
    """True if the spec still has to be generated and its conditioning frame exists.

    For a closed round whose previous round is done, copies that round's ``_last.png`` in as the
    spec's PNG (once).
    """
    specs_dir, outs_dir = Path(specs_dir), Path(outs_dir)
    s = rollout_stem(name, h, loop)
    if (outs_dir / f"{s}.mp4").exists() and (outs_dir / f"{s}_last.png").exists():
        return False
    if loop == "closed":
        prev = outs_dir / f"{rollout_stem(name, h - 1, 'closed')}_last.png"
        if not prev.exists():
            return False
        dst = specs_dir / f"{s}.png"
        if not dst.exists():
            shutil.copy2(prev, dst)
    return True


def runnable_specs(
    clips: Sequence[dict],
    specs_dir: str | os.PathLike,
    outs_dir: str | os.PathLike,
    n_rounds: int,
    stream: int = 0,
    nstreams: int = 1,
) -> list[Path]:
    """Spec jsons that can be generated now, for the clips of one stream (``clips[stream::nstreams]``),
    per clip in ``rollout_order``."""
    todo = []
    for c in list(clips)[stream::nstreams]:
        todo += [
            Path(specs_dir) / f"{rollout_stem(c['name'], h, loop)}.json"
            for h, loop in rollout_order(n_rounds)
            if rollout_ready(specs_dir, outs_dir, c["name"], h, loop)
        ]
    return todo


# ----------------------------------------------------------------------------------- generator


def _examples_args():
    """``Args`` of ``predict/examples/inference.py``, loaded from its file (it is not a package)."""
    path = paths.cosmos_predict() / "examples" / "inference.py"
    name = "cosmos_examples_inference"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # tyro reads Args' field docs through inspect, which needs the module
    spec.loader.exec_module(module)
    return module.Args


def _install_last_frame_hook(ci) -> None:
    """Make ``cosmos_predict2.inference.save_img_or_video`` also write ``<path>_last.png``."""
    from PIL import Image

    save = ci.save_img_or_video

    def save_with_last(video, path, fps=16, **kw):
        # video: (C, T, H, W) in [0, 1]; the same clamp and truncation as save_img_or_video
        last = (video[:, -1].clamp(0, 1).cpu().float().numpy() * 255).astype(np.uint8)
        Image.fromarray(last.transpose(1, 2, 0), mode="RGB").save(f"{path}_last.png")
        return save(video, path, fps=fps, **kw)

    ci.save_img_or_video = save_with_last


class CosmosGenerator:
    """Cosmos-H-Surgical loaded once; ``generate(spec)`` writes ``<stem>.mp4`` and ``<stem>_last.png``.

    ``first_spec`` only seeds the CLI parse of NVIDIA's ``Args`` (setup and override defaults); every
    call to ``generate`` reads its own spec. Close with ``close()``.
    """

    def __init__(
        self, first_spec: str | os.PathLike, output_dir: str | os.PathLike, inference_type=INFERENCE_TYPE
    ):
        from cosmos_oss.init import init_environment, init_output_dir

        init_environment()
        import tyro
        from cosmos_predict2 import inference as ci
        from cosmos_predict2.config import InferenceArguments

        args_cls = _examples_args()
        _install_last_frame_hook(ci)
        self.output_dir = Path(output_dir)
        self._arguments = InferenceArguments
        self.args = tyro.cli(
            args_cls,
            args=["-i", str(first_spec), "-o", str(self.output_dir), f"--inference-type={inference_type}"],
            config=(tyro.conf.OmitArgPrefixes,),
        )
        init_output_dir(self.args.setup.output_dir, profile=self.args.setup.profile)
        self.inference = ci.Inference(self.args.setup)

    def generate(self, spec: str | os.PathLike) -> list:
        """Generate one spec json; returns the pipeline's output paths."""
        sample = self._arguments.from_files(
            [Path(spec)], overrides=self.args.overrides, setup_args=self.args.setup
        )
        return self.inference.generate(sample, output_dir=self.output_dir)

    def close(self) -> None:
        from cosmos_oss.init import cleanup_environment

        cleanup_environment()
