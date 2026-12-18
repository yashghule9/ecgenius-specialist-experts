"""Adapter around the LEGACY LightECGNet v2 (old-split checkpoints). Model code is vendored verbatim and untouched.

Genuinely available representations (verified against the architecture):
  global_embedding   512-d  [max-pool || mean-pool] of the last TCN map   (embedding="pooled", default)
                     256-d  hidden layer of the original classifier head   (embedding="hidden")
  temporal_features  (256, 625)  last TCN map, stride 8 (16 ms / step at 500 Hz)
  intermediate       stem (64,2500), tcn1 (64,2500), tcn2 (128,1250), tcn3 (256,625)
NOT available (returned as None, never derived):
  lead_features      leads are fused by the first conv, so no per-lead representation exists.
  attention maps     LeadAttention is input-independent (weight std across samples == 0, Phase 1 audit); only its static
                     12-d gain is reported in metadata.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from ecgenius.backbone._lightecgnet_v2_legacy import LightECGNetV2
from ecgenius.backbone.base import BackboneOutput, ECGBackbone
from ecgenius.backbone.registry import register
from ecgenius.preprocessing import STANDARD_LEADS, PreprocConfig

CLASSES_45 = None  # classes.json is shipped with the checkpoints; only needed for label names


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class LightECGNetBackbone(ECGBackbone):
    name = "lightecgnet_v2_legacy"
    _STAGES = ["lead_attn", "stem", "tcn1", "tcn2", "tcn3", "head"]

    def __init__(self, num_classes: int = 45, checkpoint: str | Path | None = None, embedding: str = "pooled",
                 freeze: bool = True, map_location: str = "cpu"):
        super().__init__()
        if embedding not in ("pooled", "hidden"):
            raise ValueError("embedding in {'pooled','hidden'}")
        self.net = LightECGNetV2(num_classes)
        self.embedding = embedding
        self.ckpt_info = {"path": None, "sha256": None, "status": "random_init"}
        if checkpoint is not None:
            p = Path(checkpoint)
            self.net.load_state_dict(torch.load(p, map_location=map_location, weights_only=True))
            self.ckpt_info = {"path": str(p), "sha256": _sha256(p), "status": "loaded"}
        self._frozen = False
        if freeze:
            self.freeze()

    # ---- stages ---------------------------------------------------------------------------
    @property
    def stage_names(self):
        return list(self._STAGES)

    def _stage_modules(self, stage):
        n = self.net
        return {
            "lead_attn": [n.lead_attn],
            "stem": [n.stem_k3, n.stem_k7, n.stem_k15, n.stem_proj],
            "tcn1": [n.tcn1a, n.tcn1b], "tcn2": [n.tcn2a, n.tcn2b], "tcn3": [n.tcn3a, n.tcn3b],
            "head": [n.head],
        }[stage]

    # ---- forward --------------------------------------------------------------------------
    def _trunk(self, x):
        n = self.net
        x = n.lead_attn(x)
        x = torch.cat([n.stem_k3(x), n.stem_k7(x), n.stem_k15(x)], dim=1)
        stem = n.stem_pool(n.stem_proj(x))
        t1 = n.tcn1b(n.tcn1a(stem))
        t2 = n.tcn2b(n.tcn2a(n.pool1(t1)))
        t3 = n.tcn3b(n.tcn3a(n.pool2(t2)))
        pooled = torch.cat([t3.max(dim=-1).values, t3.mean(dim=-1)], dim=1)
        return stem, t1, t2, t3, pooled

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """Original 45-class logits; identical to `LightECGNetV2.forward` (tested)."""
        return self.net(x)

    def forward(self, x, lead_mask=None, time_mask=None) -> BackboneOutput:
        if x.ndim != 3 or x.shape[1] != 12:
            raise ValueError(f"expected (B,12,T), got {tuple(x.shape)}")
        if lead_mask is not None:
            x = x * lead_mask.to(x.dtype).unsqueeze(-1)  # invalid leads are zeroed (legacy training used zeroed-lead aug)
        stem, t1, t2, t3, pooled = self._trunk(x)
        if self.embedding == "hidden":
            g = self.net.head[2](self.net.head[1](self.net.head[0](pooled)))
        else:
            g = pooled
        fm: dict = {"lead": lead_mask, "temporal": None}
        if time_mask is not None:  # a step is valid if any of its stride-8 input samples is valid
            B, T = time_mask.shape
            stride = T // t3.shape[-1]
            fm["temporal"] = time_mask[:, : t3.shape[-1] * stride].reshape(B, t3.shape[-1], stride).any(-1)
        return BackboneOutput(g, t3, None, {"stem": stem, "tcn1": t1, "tcn2": t2, "tcn3": t3}, fm, self.metadata())

    # ---- metadata -------------------------------------------------------------------------
    def metadata(self) -> dict:
        w = self.net.lead_attn.get_weights(torch.zeros(1, 12, 8, device=next(self.parameters()).device))[0]
        return {
            "backbone": self.name, "version": "v2-legacy (old random split; NOT the improved model)",
            "legacy": True, "embedding": self.embedding,
            "embedding_dim": 512 if self.embedding == "pooled" else 256,
            "temporal_shape": [256, 625], "temporal_stride": 8,
            "intermediate_shapes": {"stem": [64, 2500], "tcn1": [64, 2500], "tcn2": [128, 1250], "tcn3": [256, 625]},
            "available": {"global": True, "temporal": True, "intermediate": True, "lead_features": False,
                          "lead_attention_maps": False},
            "static_lead_gain": [round(float(v), 4) for v in w.cpu()],
            "input": {"fs": 500, "duration_s": 10, "n_samples": 5000, "leads": list(STANDARD_LEADS), "layout": "(B,12,T)",
                      "required_preproc": PreprocConfig(filter="legacy_v2", norm="record_zscore").to_dict()},
            "checkpoint": self.ckpt_info, "n_params": self.n_parameters(),
        }


@register("lightecgnet_v2_legacy")
def _build(**kw) -> ECGBackbone:
    return LightECGNetBackbone(**kw)
