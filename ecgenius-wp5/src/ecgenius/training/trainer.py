"""Generic trainer for multi-label / binary logits models (heads on cached features, or backbone+head end to end)."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ecgenius.evaluation.metrics import multilabel_metrics

log = logging.getLogger("ecgenius.train")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


class ArrayDataset(Dataset):
    """(x, y[, valid]) from arrays (may be np.memmap). Optional `index` selects a split without copying."""

    def __init__(self, X, Y, valid=None, index=None, transform=None):
        self.X, self.Y, self.V, self.idx, self.tf = X, Y, valid, (np.arange(len(Y)) if index is None else np.asarray(index)), transform

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = torch.from_numpy(np.ascontiguousarray(self.X[j], dtype=np.float32))
        y = torch.from_numpy(np.asarray(self.Y[j], dtype=np.float32))
        v = torch.ones_like(y, dtype=torch.bool) if self.V is None else torch.from_numpy(np.asarray(self.V[j], dtype=bool))
        return (self.tf(x) if self.tf else x), y, v


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # adamw | sgd
    scheduler: str = "cosine"  # cosine | plateau | none
    warmup_epochs: int = 0
    grad_clip: float | None = 1.0
    amp: bool = True
    patience: int = 8
    monitor: str = "val_macro_auroc"  # val_macro_auroc (max) | val_loss (min)
    seed: int = 0
    device: str = "cuda"
    out_dir: str | None = None
    pos_weight: list | None = None  # compute from TRAIN labels only

    def to_dict(self):
        return asdict(self)


def _masked_bce(logits, y, valid, pos_weight=None):
    l = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    return (l * valid).sum() / valid.sum().clamp(min=1)


@torch.no_grad()
def predict_logits(model, loader, device, amp=True):
    model.eval()
    zs, ys, vs = [], [], []
    for x, y, v in loader:
        with torch.autocast(device_type=torch.device(device).type, enabled=amp and device != "cpu"):
            z = model(x.to(device))
        zs.append(z.float().cpu()); ys.append(y); vs.append(v)
    return torch.cat(zs).numpy(), torch.cat(ys).numpy(), torch.cat(vs).numpy()


def fit(model, train_dl: DataLoader, val_dl: DataLoader, cfg: TrainConfig, param_groups=None, progress=True) -> dict:
    """Train; early-stop on val monitor; keep best weights. TEST data must never be passed here."""
    seed_everything(cfg.seed)
    dev = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    model.to(dev)
    groups = param_groups or [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr,
                               "weight_decay": cfg.weight_decay}]
    opt = (torch.optim.AdamW(groups) if cfg.optimizer == "adamw" else torch.optim.SGD(groups, momentum=0.9))
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    steps = cfg.epochs * len(train_dl)
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (min(1.0, (s + 1) / max(1, cfg.warmup_epochs * len(train_dl)))
                                                 * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, steps))))))
    elif cfg.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max" if cfg.monitor != "val_loss" else "min", patience=3)
    else:
        sched = None
    scaler = torch.amp.GradScaler(enabled=cfg.amp and dev != "cpu")
    pw = torch.tensor(cfg.pos_weight, dtype=torch.float32, device=dev) if cfg.pos_weight else None
    hist, best, best_state, bad, t0 = [], None, None, 0, time.time()
    sign = -1.0 if cfg.monitor == "val_loss" else 1.0
    status = "completed"
    for ep in range(cfg.epochs):
        model.train()
        tl, n = 0.0, 0
        for x, y, v in train_dl:
            x, y, v = x.to(dev), y.to(dev), v.to(dev)
            with torch.autocast(device_type=torch.device(dev).type, enabled=cfg.amp and dev != "cpu"):
                z = model(x)
            loss = _masked_bce(z.float(), y, v, pw)
            if not torch.isfinite(loss):
                status = "failed_nonfinite_loss"; break
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg.grad_clip)
            scaler.step(opt); scaler.update()
            if sched is not None and cfg.scheduler == "cosine":
                sched.step()
            tl += loss.item() * len(x); n += len(x)
        if status != "completed":
            break
        z, y, v = predict_logits(model, val_dl, dev, cfg.amp)
        vloss = float(_masked_bce(torch.from_numpy(z), torch.from_numpy(y), torch.from_numpy(v)))
        m = multilabel_metrics(1 / (1 + np.exp(-z)), y, valid=v)
        row = {"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vloss, "val_macro_auroc": m["macro"]["auroc"],
               "val_macro_auprc": m["macro"]["auprc"], "lr": [g["lr"] for g in opt.param_groups], "elapsed_s": time.time() - t0}
        hist.append(row)
        score = sign * (vloss if cfg.monitor == "val_loss" else row[cfg.monitor])
        if cfg.scheduler == "plateau":
            sched.step(vloss if cfg.monitor == "val_loss" else row[cfg.monitor])
        if best is None or score > best + 1e-6:
            best, bad = score, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            row["best"] = True
        else:
            bad += 1
        if progress:
            eta = (time.time() - t0) / (ep + 1) * (cfg.epochs - ep - 1)
            log.info("ep %d/%d  train %.4f  val %.4f  auroc %.4f  [%.0f%%  ETA %.0fs]", ep + 1, cfg.epochs, row["train_loss"],
                     vloss, row["val_macro_auroc"], 100 * (ep + 1) / cfg.epochs, eta)
        if bad >= cfg.patience:
            status = "early_stopped"; break
    if best_state is not None:
        model.load_state_dict(best_state)
    res = {"status": status, "history": hist, "best_epoch": int(np.argmax([sign * (h["val_loss"] if cfg.monitor == "val_loss" else h[cfg.monitor]) for h in hist])) if hist else None,
           "train_seconds": time.time() - t0, "config": cfg.to_dict()}
    if cfg.out_dir:
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "config": cfg.to_dict()}, Path(cfg.out_dir) / "best.pt")
        (Path(cfg.out_dir) / "history.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def load_checkpoint(model, path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    return ck
