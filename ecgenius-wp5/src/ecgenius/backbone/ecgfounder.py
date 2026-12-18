"""Adapter for the official ECGFounder 12-lead Net1D (MIT; weights from huggingface.co/PKUDigitalHealth/ECGFounder).

Representations genuinely available:
  global_embedding   1024-d  mean over time of the last stage (== `deep_features` in the original code)
  temporal_features  (1024, 20) last stage, stride 250 (0.5 s / step at 500 Hz) - coarse, see docs
  intermediate       stage0..stage6 maps (64,1250) (160,625) (160,313) (400,157) (400,79) (1024,40) (1024,20)
NOT available: lead_features (first conv fuses all 12 leads), attention maps (none in the model).
Required preprocessing: PreprocConfig.ecgfounder() (notch 50 Hz, 0.67-40 Hz, median baseline removal, scalar z-score).
The original 150-class head is kept for `classify`. Pretraining data = Harvard-Emory ECG Database (per the paper);
overlap with any evaluation set must be established before an "external" claim is made.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from ecgenius.backbone._net1d_ecgfounder import Net1D
from ecgenius.backbone.base import BackboneOutput, ECGBackbone
from ecgenius.backbone.registry import register
from ecgenius.preprocessing import STANDARD_LEADS, PreprocConfig

_CFG = dict(in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
            verbose=False, use_bn=False, use_do=False)


class ECGFounderBackbone(ECGBackbone):
    name = "ecgfounder_12lead"

    def __init__(self, checkpoint: str | Path | None = None, n_classes: int = 150, freeze: bool = True,
                 map_location: str = "cpu"):
        super().__init__()
        self.net = Net1D(n_classes=n_classes, **_CFG)
        self.ckpt_info = {"path": None, "sha256": None, "status": "random_init"}
        if checkpoint is not None:
            p = Path(checkpoint)
            ck = torch.load(p, map_location=map_location, weights_only=False)
            self.net.load_state_dict(ck["state_dict"], strict=True)
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
            self.ckpt_info = {"path": str(p), "sha256": h.hexdigest(), "status": "loaded",
                              "pretrain_val_auroc": float(ck.get("val_auroc", float("nan")))}
        self._frozen = False
        if freeze:
            self.freeze()

    @property
    def stage_names(self):
        return ["first_conv"] + [f"stage{i}" for i in range(7)] + ["head"]

    def _stage_modules(self, stage):
        n = self.net
        if stage == "first_conv":
            return [n.first_conv, n.first_bn]
        if stage == "head":
            return [n.dense]
        return [n.stage_list[int(stage[5:])]]

    def classify(self, x):
        return self.net(x)

    def forward(self, x, lead_mask=None, time_mask=None) -> BackboneOutput:
        if x.ndim != 3 or x.shape[1] != 12:
            raise ValueError(f"expected (B,12,T), got {tuple(x.shape)}")
        if lead_mask is not None:
            x = x * lead_mask.to(x.dtype).unsqueeze(-1)
        n = self.net
        h = n.first_conv(x)
        if n.use_bn:
            h = n.first_bn(h)
        h = n.first_activation(h)
        inter = {}
        for i, st in enumerate(n.stage_list):
            h = st(h)
            inter[f"stage{i}"] = h
        fm: dict = {"lead": lead_mask, "temporal": None}
        if time_mask is not None:
            fm["temporal"] = F.adaptive_max_pool1d(time_mask.float().unsqueeze(1), h.shape[-1]).squeeze(1).bool()
        return BackboneOutput(h.mean(-1), h, None, inter, fm, self.metadata())

    def metadata(self) -> dict:
        return {
            "backbone": self.name, "version": "ECGFounder 12-lead pretrained (official)", "legacy": False,
            "embedding_dim": 1024, "temporal_shape": [1024, 20], "temporal_stride": 250,
            "intermediate_shapes": {"stage0": [64, 1250], "stage1": [160, 625], "stage2": [160, 313], "stage3": [400, 157],
                                    "stage4": [400, 79], "stage5": [1024, 40], "stage6": [1024, 20]},
            "available": {"global": True, "temporal": True, "intermediate": True, "lead_features": False,
                          "lead_attention_maps": False},
            "input": {"fs": 500, "duration_s": 10, "n_samples": 5000, "leads": list(STANDARD_LEADS), "layout": "(B,12,T)",
                      "required_preproc": PreprocConfig.ecgfounder().to_dict()},
            "license": "MIT (code and HF weights card)", "pretraining_data": "HEEDB (per paper arXiv:2410.04133)",
            "checkpoint": self.ckpt_info, "n_params": self.n_parameters(),
        }


@register("ecgfounder_12lead")
def _build(**kw) -> ECGBackbone:
    return ECGFounderBackbone(**kw)
