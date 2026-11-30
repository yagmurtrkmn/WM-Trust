"""VBench subject (DINO ViT-B/16) and background (CLIP ViT-B/32) consistency.

Each frame is embedded by the CLS token of the model's last hidden state (Hugging Face
``facebook/dino-vitb16`` with AutoImageProcessor/AutoModel, ``openai/clip-vit-base-patch32`` with
CLIPImageProcessor/CLIPVisionModel), 16 frames per batch, float32 on the CPU, L2-normalised. The
score is VBench's: for frames 1..T-1, the mean of (similarity to frame 0 + similarity to the
previous frame) / 2. compute_vbench, score_clean and score_tierA compute exactly this.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

DINO_ID = "facebook/dino-vitb16"
CLIP_ID = "openai/clip-vit-base-patch32"
BATCH = 16


def consistency_score(f: torch.Tensor) -> float:
    """VBench consistency of L2-normalised per-frame features (T, D)."""
    return float((((f[1:] * f[0:1]).sum(-1) + (f[1:] * f[:-1]).sum(-1)) / 2).mean())


class Consistency:
    """DINO and CLIP frame embeddings and the two VBench consistencies; models load on first use.

    ``device`` defaults to CUDA when available.
    """

    def __init__(self, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._models: dict[str, tuple] = {}

    def model(self, key: str) -> tuple:
        """(processor, model) for ``"dino"`` or ``"clip"``."""
        if key not in self._models:
            if key == "dino":
                from transformers import AutoImageProcessor, AutoModel

                proc, cls, mid = AutoImageProcessor, AutoModel, DINO_ID
            elif key == "clip":
                from transformers import CLIPImageProcessor, CLIPVisionModel

                proc, cls, mid = CLIPImageProcessor, CLIPVisionModel, CLIP_ID
            else:
                raise KeyError(key)
            self._models[key] = (proc.from_pretrained(mid), cls.from_pretrained(mid).to(self.device).eval())
        return self._models[key]

    def embed(self, v: np.ndarray, key: str, batch: int = BATCH) -> torch.Tensor:
        """L2-normalised CLS embeddings (T, D), float32 on the CPU."""
        import torch

        proc, model = self.model(key)
        out = []
        with torch.no_grad():
            for i in range(0, len(v), batch):
                px = proc(images=list(v[i : i + batch]), return_tensors="pt").to(self.device)
                out.append(model(**px).last_hidden_state[:, 0].float().cpu())
        return torch.nn.functional.normalize(torch.cat(out), dim=-1)

    def subject(self, v: np.ndarray) -> float:
        """Subject consistency (DINO)."""
        return consistency_score(self.embed(v, "dino"))

    def background(self, v: np.ndarray) -> float:
        """Background consistency (CLIP)."""
        return consistency_score(self.embed(v, "clip"))

    def __call__(self, v: np.ndarray) -> dict[str, float]:
        """``{"subject", "background"}`` (score_clean's Consistency)."""
        return dict(subject=self.subject(v), background=self.background(v))

    def embeddings(self, v: np.ndarray) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """``({"dino", "clip"} embeddings, {"subject", "background"})`` (score_tierA.embeddings)."""
        emb = {"dino": self.embed(v, "dino"), "clip": self.embed(v, "clip")}
        return emb, dict(subject=consistency_score(emb["dino"]), background=consistency_score(emb["clip"]))
