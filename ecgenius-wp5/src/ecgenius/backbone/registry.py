from __future__ import annotations

from typing import Callable

from ecgenius.backbone.base import ECGBackbone

_REG: dict[str, Callable[..., ECGBackbone]] = {}


def register(name: str):
    def deco(fn):
        _REG[name] = fn
        return fn
    return deco


def build_backbone(name: str, **kwargs) -> ECGBackbone:
    if name not in _REG:
        raise KeyError(f"unknown backbone {name!r}; registered: {sorted(_REG)}")
    return _REG[name](**kwargs)


def available() -> list[str]:
    return sorted(_REG)
