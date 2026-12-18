"""Experiment records: one directory per experiment with config, environment, git rev (read-only), metrics, predictions,
logs and an explicit status + evidence grade. No patient-identifying fields are accepted: ids are pseudonymized."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

STATUSES = ("planned", "running", "completed", "failed")
GRADES = ("exploratory", "publication")


def pseudonymize(record_ids, salt: str = "ecgenius-backbone-v1") -> list[str]:
    return [hashlib.sha256((salt + str(r)).encode()).hexdigest()[:12] for r in record_ids]


def _git(args, cwd):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def environment() -> dict:
    import torch
    env = {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "numpy": np.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(0), gpu_mem_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
    return env


class ExperimentRecord:
    def __init__(self, root, exp_id: str, grade: str = "exploratory", repo_dir: str | Path = "."):
        if grade not in GRADES:
            raise ValueError(f"grade in {GRADES}")
        self.dir = Path(root) / exp_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"experiment_id": exp_id, "grade": grade, "status": "planned",
                     "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "git": {"rev": _git(["rev-parse", "HEAD"], repo_dir),
                             "dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"], repo_dir))},
                     "environment": environment()}
        self._t0 = None
        self._write()

    def _write(self):
        (self.dir / "record.json").write_text(json.dumps(self.meta, indent=1, default=str))

    def set(self, **kv):
        self.meta.update(kv); self._write()

    def start(self, **config):
        self._t0 = time.time()
        self.meta.update(status="running", config=config, started=time.strftime("%Y-%m-%dT%H:%M:%S")); self._write()

    def finish(self, metrics: dict, status: str = "completed"):
        assert status in STATUSES
        self.meta.update(status=status, metrics=metrics, duration_s=time.time() - self._t0 if self._t0 else None); self._write()

    def fail(self, exc: BaseException):
        import traceback
        (self.dir / "failure.log").write_text("".join(traceback.format_exception(exc)))
        self.meta.update(status="failed", failure=repr(exc), duration_s=time.time() - self._t0 if self._t0 else None); self._write()

    def save_predictions(self, record_ids, y, probs, valid=None, preds=None, split="val"):
        """Saves pseudonymized ids only."""
        np.savez_compressed(self.dir / f"predictions_{split}.npz", record_id_pseud=np.array(pseudonymize(record_ids)),
                            y=np.asarray(y), probs=np.asarray(probs),
                            valid=np.ones_like(np.asarray(y), bool) if valid is None else np.asarray(valid, bool),
                            pred=np.asarray(preds) if preds is not None else (np.asarray(probs) >= 0.5))
