"""CPSC-2018 loader (12-lead, 500 Hz, 6-60 s, WFDB .hea + .mat, gain 1000 adu/mV). Used for backbone smoke tests /
external evaluation only; the dataset has NO patient identifiers (one-patient-per-record is unverified)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
# SNOMED-CT -> CPSC-2018 class (official 9-class mapping; alt codes cover the Challenge-2020/21 duplicates)
CLASSES = ("Normal", "AF", "I-AVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE")
SNOMED = {"426783006": "Normal", "164889003": "AF", "270492004": "I-AVB", "164909002": "LBBB", "59118001": "RBBB",
          "284470004": "PAC", "63593006": "PAC", "164884008": "PVC", "17338001": "PVC", "429622005": "STD", "164931005": "STE"}


def list_records(root: str | Path) -> list[Path]:
    return sorted(Path(root).rglob("*.hea"))


def read_labels(hea: Path) -> np.ndarray:
    y = np.zeros(len(CLASSES), dtype=np.float32)
    for line in hea.read_text().splitlines():
        if line.replace(" ", "").startswith("#Dx:"):
            for c in line.split(":")[1].split(","):
                if c.strip() in SNOMED:
                    y[CLASSES.index(SNOMED[c.strip()])] = 1
    return y


def load_signal_mv(hea: Path) -> tuple[np.ndarray, float]:
    """Returns ((12, T) float32 in mV, fs). Gain/units are asserted from the header, not assumed."""
    lines = hea.read_text().splitlines()
    head = lines[0].split()
    fs = float(head[2])
    sig_lines = [l for l in lines[1:13]]
    assert len(sig_lines) == 12 and all("1000.0(0)/mV" in l or "1000/mV" in l for l in sig_lines), f"unexpected gain in {hea}"
    assert [l.split()[-1] for l in sig_lines] == list(LEADS), f"unexpected lead order in {hea}"
    x = loadmat(hea.with_suffix(".mat"))["val"].astype(np.float32)
    if x.shape[0] != 12:
        x = x.T
    return x / 1000.0, fs
