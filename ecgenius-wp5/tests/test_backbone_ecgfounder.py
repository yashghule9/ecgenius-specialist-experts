"""ECGFounder adapter tests. Shape/behaviour tests use random init + SYNTHETIC input; the weight test needs the real file."""
import os
import pytest
import torch

from ecgenius.backbone import build_backbone
from ecgenius.preprocessing import PreprocConfig, preprocess_ecg
import numpy as np

W = r"E:\external\ecgfounder_weights\12_lead_ECGFounder.pth"
X = torch.randn(2, 12, 5000)


def test_shapes_and_unavailable():
    out = build_backbone("ecgfounder_12lead")(X)
    assert out.global_embedding.shape == (2, 1024) and out.temporal_features.shape == (2, 1024, 20)
    assert out.lead_features is None and set(out.intermediate) == {f"stage{i}" for i in range(7)}


def test_partial_finetune_and_gradients():
    bb = build_backbone("ecgfounder_12lead").unfreeze_stages(["stage6"])
    bb.train()
    bb(X).global_embedding.sum().backward()
    assert bb.net.stage_list[6].block_list[0].conv1.conv.weight.grad is not None
    assert bb.net.stage_list[5].block_list[0].conv1.conv.weight.grad is None


def test_time_mask():
    tm = torch.zeros(2, 5000, dtype=torch.bool); tm[:, :2500] = True
    fm = build_backbone("ecgfounder_12lead")(X, time_mask=tm).feature_mask["temporal"]
    assert fm.shape == (2, 20) and fm[:, :9].all() and not fm[:, 11:].any()


def test_ecgfounder_preproc_profile_runs_and_keeps_interlead_ratio():
    t = np.arange(5000) / 500
    x = np.stack([(i + 1) * np.sin(2 * np.pi * 1.2 * t) for i in range(12)])
    r = preprocess_ecg(x, 500, PreprocConfig.ecgfounder())
    s = r.signal.std(axis=1)
    assert r.signal.shape == (12, 5000) and np.isfinite(r.signal).all()
    assert s[11] / s[0] == pytest.approx(12, rel=0.05)  # scalar z-score keeps relative amplitudes


@pytest.mark.skipif(not os.path.exists(W), reason="ECGFounder weights not downloaded")
def test_real_weights_load_strict_and_sha():
    bb = build_backbone("ecgfounder_12lead", checkpoint=W)
    md = bb(X).metadata
    assert md["checkpoint"]["status"] == "loaded" and len(md["checkpoint"]["sha256"]) == 64
    assert 30e6 < md["n_params"] < 32e6
