"""Frozen-feature extraction + on-disk cache (so probes train in seconds). Cache key includes backbone ckpt SHA + preproc hash."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def extract_features(backbone, loader, device="cuda", amp=True, key="global_embedding") -> np.ndarray:
    """Run `backbone` (eval) over `loader` yielding (x, ...) and return (N, D) float32 of `key`."""
    backbone.eval().to(device)
    out = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, enabled=amp and str(device) != "cpu"):
            o = backbone(x)
        out.append(getattr(o, key).float().cpu().numpy())
    return np.concatenate(out)


def cache_key(backbone_meta: dict, preproc_hash: str, split_id: str) -> str:
    blob = json.dumps({"bb": backbone_meta.get("backbone"), "emb": backbone_meta.get("embedding"),
                       "sha": backbone_meta.get("checkpoint", {}).get("sha256"), "pp": preproc_hash, "split": split_id},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_or_extract(cache_dir, key, fn):
    p = Path(cache_dir) / f"{key}.npy"
    if p.exists():
        return np.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = fn()
    np.save(p, f)
    return f
