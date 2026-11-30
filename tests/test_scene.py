"""Tests for wmtrust.metrics.scene.scene_consistency_from_features (SceneC).

Two tests, no GPU, no DINOv2 checkpoint:
  1. identical frames -> SceneC == 1.0
  2. orthogonal frames -> SceneC == 0.0
"""
import torch
import torch.nn.functional as F

from wmtrust.metrics.scene import scene_consistency_from_features


def _make_feat(d=64, seed=0):
    """Return a (1, 10, d) unit-normalised patch-token tensor."""
    torch.manual_seed(seed)
    f = torch.randn(1, 10, d)
    return F.normalize(f, dim=-1, p=2)


def test_identical_frames_score_one():
    """All frames identical -> consecutive and first-frame sims are both 1.0 -> SceneC = 1.0."""
    feat = _make_feat()
    seq = [feat.clone() for _ in range(5)]
    score = scene_consistency_from_features(seq)
    assert abs(score - 1.0) < 1e-5, f"SceneC={score} for identical frames"


def test_orthogonal_frames_score_zero():
    """Consecutive frames orthogonal (and to first frame) -> both sims == 0 -> SceneC = 0."""
    d = 64
    torch.manual_seed(0)
    # Build orthogonal unit vectors: e_0, e_1, ... in R^d (standard basis after padding)
    seq = []
    for i in range(min(5, d)):
        f = torch.zeros(1, 1, d)
        f[0, 0, i] = 1.0          # e_i
        seq.append(f)
    score = scene_consistency_from_features(seq)
    assert score == 0.0, f"SceneC={score} for orthogonal frames"


def test_single_frame_returns_zero():
    """Fewer than 2 frames -> cannot compute similarity -> returns 0.0."""
    feat = _make_feat()
    assert scene_consistency_from_features([feat]) == 0.0
    assert scene_consistency_from_features([]) == 0.0
