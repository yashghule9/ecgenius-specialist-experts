"""LightECGNet adapter tests. SYNTHETIC inputs (random tensors); the checkpoint test uses the real legacy file if present."""
import os
import numpy as np
import pytest
import torch

from ecgenius.backbone import build_backbone
from ecgenius.backbone._lightecgnet_v2_legacy import LightECGNetV2

CKPT = r"E:\LightECGNet\research\baseline_frozen\lightv2_ft_fold0.pt"
X = torch.randn(2, 12, 5000)


def test_shapes_and_unavailable_fields():
    bb = build_backbone("lightecgnet_v2_legacy", freeze=True)
    out = bb(X)
    assert out.global_embedding.shape == (2, 512)
    assert out.temporal_features.shape == (2, 256, 625)
    assert out.lead_features is None  # genuinely unavailable
    assert out.intermediate["tcn2"].shape == (2, 128, 1250)
    assert out.metadata["available"]["lead_features"] is False
    assert bb(X[:, :, :4000]).global_embedding.shape == (2, 512)  # shorter input still runs


def test_hidden_embedding_dim():
    assert build_backbone("lightecgnet_v2_legacy", embedding="hidden")(X).global_embedding.shape == (2, 256)


def test_bad_input_shape():
    with pytest.raises(ValueError):
        build_backbone("lightecgnet_v2_legacy")(torch.randn(2, 8, 5000))


def test_classifier_preserved_and_matches_original():
    torch.manual_seed(0)
    bb = build_backbone("lightecgnet_v2_legacy", freeze=True)
    ref = LightECGNetV2(45).eval()
    ref.load_state_dict(bb.net.state_dict())
    with torch.no_grad():
        assert torch.allclose(bb.classify(X), ref(X), atol=1e-6)
        # embedding path must reproduce the head input: head(pooled) == logits
        pooled = bb(X).global_embedding
        assert torch.allclose(bb.net.head(pooled), ref(X), atol=1e-5)


def test_frozen_no_grad_and_eval_stays():
    bb = build_backbone("lightecgnet_v2_legacy", freeze=True)
    bb.train()
    assert not bb.training and all(not p.requires_grad for p in bb.parameters())
    bn_before = bb.net.tcn1a.bn1.running_mean.clone()
    bb(X)
    assert torch.equal(bn_before, bb.net.tcn1a.bn1.running_mean)


def test_partial_finetune_gradients_and_bn():
    bb = build_backbone("lightecgnet_v2_legacy", freeze=True).unfreeze_stages(["tcn3"])
    bb.train()
    assert bb.net.tcn3a.training and not bb.net.tcn1a.training
    bb(X).global_embedding.sum().backward()
    assert bb.net.tcn3b.pw.weight.grad is not None and bb.net.tcn3b.pw.weight.grad.abs().sum() > 0
    assert bb.net.stem_k3.pw.weight.grad is None
    assert 0 < bb.n_parameters(True) < bb.n_parameters()


def test_missing_lead_changes_nothing_for_zeroed_lead():
    bb = build_backbone("lightecgnet_v2_legacy")
    x = X.clone(); x[:, 3] = 0
    m = torch.ones(2, 12, dtype=torch.bool); m[:, 3] = False
    with torch.no_grad():
        assert torch.allclose(bb(X, lead_mask=m).global_embedding, bb(x).global_embedding, atol=1e-6)


def test_time_mask_downsampled():
    bb = build_backbone("lightecgnet_v2_legacy")
    tm = torch.zeros(2, 5000, dtype=torch.bool); tm[:, :2500] = True
    fm = bb(X, time_mask=tm).feature_mask["temporal"]
    assert fm.shape == (2, 625) and fm[:, :312].all() and not fm[:, 313:].any()


@pytest.mark.skipif(not os.path.exists(CKPT), reason="legacy checkpoint not available")
def test_real_checkpoint_loads_with_sha():
    bb = build_backbone("lightecgnet_v2_legacy", checkpoint=CKPT)
    md = bb(X).metadata
    assert md["checkpoint"]["status"] == "loaded" and len(md["checkpoint"]["sha256"]) == 64
    assert md["checkpoint"]["sha256"].startswith("7779719e")  # frozen baseline SHA256.json
    assert md["n_params"] == 376108
