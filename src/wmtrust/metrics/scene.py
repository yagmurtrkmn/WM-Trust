"""Scene consistency (SceneC).

Adapted from EWMBench (Hu et al., BMVC 2025): EWMBench/scene_consistency.py, AgibotTech/EWMBench
commit 3a5531c0. License: CC BY-NC-SA 4.0, as EWMBench; this file is under the same license.
Changes: same formula, computed from DINOv2 patch tokens passed in instead of videos loaded here.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def scene_consistency_from_features(
    feature_seq: list[torch.Tensor],
) -> float:
    """Mean over frames 1..T-1 of (similarity to the previous + to the first frame) / 2; 0.0 below 2 frames."""
    if len(feature_seq) < 2:
        return 0.0

    total_sim = 0.0
    cnt = 0
    first_feat = F.normalize(feature_seq[0].float(), dim=-1, p=2)
    former_feat = first_feat

    for i in range(1, len(feature_seq)):
        feat = F.normalize(feature_seq[i].float(), dim=-1, p=2)

        sim_pre = max(0.0, F.cosine_similarity(former_feat, feat, dim=1).mean(dim=-1).item())
        sim_fir = max(0.0, F.cosine_similarity(first_feat,  feat, dim=1).mean(dim=-1).item())
        total_sim += (sim_pre + sim_fir) / 2
        cnt += 1

        former_feat = feat

    return total_sim / cnt if cnt > 0 else 0.0


def load_dino_model(
    checkpoint: str,
    config: str,
    device: str | None = None,
) -> torch.nn.Module:
    """EWMBench's DINOv2 model from its checkpoint and dino_config.yaml (needs dinov2 on sys.path)."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    from dinov2.models import build_model_from_cfg  # type: ignore[import]
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config)
    model, _ = build_model_from_cfg(cfg, only_teacher=True)
    model = model.to(device)

    ori_state_dict = model.state_dict()
    state_dict = torch.load(checkpoint, weights_only=False, map_location=device)
    state_dict_to_load = {}
    for k, v in state_dict.items():
        if k.startswith("teacher"):
            k2 = k.replace("teacher.", "").replace("backbone.", "")
            if k2 in ori_state_dict:
                state_dict_to_load[k2] = v
    model.load_state_dict(state_dict_to_load, strict=False)
    return model.eval()
