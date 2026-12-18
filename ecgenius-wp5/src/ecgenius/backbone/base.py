"""Unified backbone interface. Fields a backbone cannot genuinely provide are None (never fabricated)."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class BackboneOutput:
    global_embedding: torch.Tensor  # (B, D)
    temporal_features: torch.Tensor | None = None  # (B, C, T')
    lead_features: torch.Tensor | None = None  # (B, n_leads, F) - only if leads are kept separate by the model
    intermediate: dict[str, torch.Tensor] = field(default_factory=dict)  # name -> (B, C, T) multi-scale maps
    feature_mask: dict[str, torch.Tensor | None] = field(default_factory=dict)  # "temporal": (B,T') bool, "lead": (B,12) bool
    metadata: dict = field(default_factory=dict)  # static, JSON-serialisable


class ECGBackbone(nn.Module):
    """Subclasses implement `forward`, `stage_names`, `_stage_modules`, and set `self.meta`."""

    name = "base"
    n_leads = 12

    def forward(self, x: torch.Tensor, lead_mask: torch.Tensor | None = None,
                time_mask: torch.Tensor | None = None) -> BackboneOutput:  # pragma: no cover
        raise NotImplementedError

    # ---- training-strategy controls -------------------------------------------------------
    @property
    def stage_names(self) -> list[str]:
        raise NotImplementedError

    def _stage_modules(self, stage: str) -> list[nn.Module]:
        raise NotImplementedError

    def freeze(self) -> "ECGBackbone":
        """Frozen = no grads AND eval mode permanently (BatchNorm/Dropout must not drift)."""
        self._frozen = True
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        return self

    def unfreeze_stages(self, stages: list[str]) -> "ECGBackbone":
        """Partial fine-tuning: make only the named stages trainable (rest stay frozen, eval mode)."""
        self.freeze()
        for s in stages:
            for m in self._stage_modules(s):
                for p in m.parameters():
                    p.requires_grad_(True)
        self._trainable_stages = list(stages)
        self._frozen = False
        return self

    def unfreeze_all(self) -> "ECGBackbone":
        for p in self.parameters():
            p.requires_grad_(True)
        self._trainable_stages = list(self.stage_names)
        self._frozen = False
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_frozen", False):
            super().train(False)
        elif mode and getattr(self, "_trainable_stages", None) is not None:
            for s in self.stage_names:  # stages not being tuned keep BN statistics fixed
                if s not in self._trainable_stages:
                    for m in self._stage_modules(s):
                        m.eval()
        return self

    def n_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
