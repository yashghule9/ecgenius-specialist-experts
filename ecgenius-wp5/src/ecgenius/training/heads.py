"""Heads and training-strategy configuration. Heads are task-agnostic (n_out labels); no specialist logic here."""
from __future__ import annotations

import torch
from torch import nn

from ecgenius.backbone.base import ECGBackbone


class LinearProbe(nn.Module):
    def __init__(self, d_in: int, n_out: int):
        super().__init__()
        self.fc = nn.Linear(d_in, n_out)

    def forward(self, z):
        return self.fc(z)


class MLPHead(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_out))

    def forward(self, z):
        return self.net(z)


class BackboneClassifier(nn.Module):
    """backbone -> global_embedding -> head. forward(x[, lead_mask]) -> logits."""

    def __init__(self, backbone: ECGBackbone, head: nn.Module):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x, lead_mask=None, time_mask=None):
        return self.head(self.backbone(x, lead_mask, time_mask).global_embedding)


STRATEGIES = ("linear_probe", "mlp_probe", "partial_ft", "full_ft")


def configure_strategy(model: BackboneClassifier, strategy: str, stages: list[str] | None = None,
                       lr: float = 1e-3, backbone_lr: float = 1e-4, weight_decay: float = 1e-4) -> list[dict]:
    """Set requires_grad / eval-mode on the backbone and return optimizer param groups (trainable params only).
    linear_probe / mlp_probe: backbone frozen (permanent eval). partial_ft: only `stages` trainable (others frozen, BN fixed).
    full_ft: everything trainable. The head always trains at `lr`; backbone parameters at `backbone_lr`."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy in {STRATEGIES}")
    bb = model.backbone
    if strategy in ("linear_probe", "mlp_probe"):
        bb.freeze()
    elif strategy == "partial_ft":
        if not stages:
            raise ValueError("partial_ft needs `stages` (see backbone.stage_names)")
        bb.unfreeze_stages(stages)
    else:
        bb.unfreeze_all()
    groups = [{"params": [p for p in model.head.parameters()], "lr": lr, "weight_decay": weight_decay, "name": "head"}]
    bp = [p for p in bb.parameters() if p.requires_grad]
    if bp:
        groups.append({"params": bp, "lr": backbone_lr, "weight_decay": weight_decay, "name": "backbone"})
    return groups
