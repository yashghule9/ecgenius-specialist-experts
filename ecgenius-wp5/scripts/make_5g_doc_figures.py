"""Generate the figures used in docs/05_5G_explainer.tex.

These are illustration-only helpers (annotated-strip plot, 12-lead overview,
aggregate interval histograms computed straight from LUDB's expert
annotations). They are NOT the real measurement engine -- that is still a
separate, unbuilt piece of T6 (src/ecgenius/measure/).

Usage:
    python scripts/make_5g_doc_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgenius.datasets.ludb import LEADS, list_record_ids, load_record  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures" / "5g_intro"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WAVE_COLORS = {"P": "#2ca02c", "QRS": "#d62728", "T": "#1f77b4"}


def plot_annotated_strip(record, lead: str = "ii", sample_start: int = 560, sample_end: int = 2120) -> Path:
    fs = record.fs
    sig = record.signal[sample_start:sample_end, record.leads.index(lead)]
    t_ms = (np.arange(sample_start, sample_end) / fs) * 1000.0

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(t_ms, sig, color="black", linewidth=1.0)

    events = [e for e in record.fiducials[lead] if e.onset is not None and e.offset is not None
              and sample_start <= e.onset and e.offset <= sample_end]

    y_lo, y_hi = sig.min() - 0.15, sig.max() + 0.35
    for ev in events:
        on_ms, off_ms = (ev.onset / fs) * 1000.0, (ev.offset / fs) * 1000.0
        ax.axvspan(on_ms, off_ms, color=WAVE_COLORS[ev.wave], alpha=0.18, lw=0)
        ax.axvline(on_ms, color=WAVE_COLORS[ev.wave], lw=0.8, ls="--", alpha=0.7)
        ax.axvline(off_ms, color=WAVE_COLORS[ev.wave], lw=0.8, ls="--", alpha=0.7)
        ax.text((on_ms + off_ms) / 2, y_hi - 0.05, ev.wave, ha="center", va="top",
                fontsize=9, color=WAVE_COLORS[ev.wave], fontweight="bold")

    # annotate PR, QRS duration, QT for the first complete P-QRS-T group found
    by_wave = {"P": [], "QRS": [], "T": []}
    for ev in events:
        by_wave[ev.wave].append(ev)

    def _bracket(x0, x1, y, label, color):
        ax.annotate(
            "", xy=(x1, y), xytext=(x0, y),
            arrowprops=dict(arrowstyle="<->", color=color, lw=1.2),
        )
        ax.text((x0 + x1) / 2, y + 0.03, label, ha="center", va="bottom", fontsize=8, color=color)

    if by_wave["P"] and by_wave["QRS"]:
        p0, qrs0 = by_wave["P"][0], by_wave["QRS"][0]
        if qrs0.onset > p0.onset:
            _bracket(p0.onset / fs * 1000, qrs0.onset / fs * 1000, y_hi - 0.22,
                      f"PR ≈ {(qrs0.onset - p0.onset) / fs * 1000:.0f} ms", "#555555")
    if by_wave["QRS"]:
        q0 = by_wave["QRS"][0]
        _bracket(q0.onset / fs * 1000, q0.offset / fs * 1000, y_lo + 0.08,
                  f"QRS ≈ {(q0.offset - q0.onset) / fs * 1000:.0f} ms", WAVE_COLORS["QRS"])
    if by_wave["QRS"] and by_wave["T"]:
        q0, t0 = by_wave["QRS"][0], by_wave["T"][0]
        if t0.offset > q0.onset:
            _bracket(q0.onset / fs * 1000, t0.offset / fs * 1000, y_hi - 0.35,
                      f"QT ≈ {(t0.offset - q0.onset) / fs * 1000:.0f} ms", "#444444")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(f"Lead {lead.upper()} (mV)")
    ax.set_ylim(y_lo, y_hi + 0.05)
    ax.set_title(f"LUDB record {record.record_id}, lead {lead.upper()}: expert P/QRS/T annotations")
    fig.tight_layout()
    out = OUT_DIR / "annotated_strip.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_12lead_overview(record) -> Path:
    fs = record.fs
    t_s = np.arange(record.signal.shape[0]) / fs
    fig, axes = plt.subplots(4, 3, figsize=(10, 8), sharex=True)
    for ax, lead in zip(axes.flat, LEADS):
        ax.plot(t_s, record.signal[:, record.leads.index(lead)], color="black", linewidth=0.6)
        ax.set_title(lead.upper(), fontsize=9, loc="left")
        ax.set_yticks([])
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(f"LUDB record {record.record_id} — 12-lead, {fs} Hz, 10 s "
                 f"(age {record.age}, sex {record.sex})")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = OUT_DIR / "twelve_lead_overview.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _derive_intervals(record, lead: str = "ii") -> dict:
    """PR/QRS/QT/HR straight from one record's expert fiducials (no model)."""
    events = record.fiducials[lead]
    by_wave = {"P": [], "QRS": [], "T": []}
    for ev in events:
        by_wave[ev.wave].append(ev)

    qrs_list = [e for e in by_wave["QRS"] if e.onset is not None and e.offset is not None]
    qrs_durations = [(e.offset - e.onset) / record.fs * 1000.0 for e in qrs_list]

    pr_intervals = []
    for qrs in qrs_list:
        preceding_p = [p for p in by_wave["P"] if p.onset is not None and p.offset is not None
                       and p.offset <= qrs.onset]
        if preceding_p:
            p = max(preceding_p, key=lambda e: e.offset)
            gap_ms = (qrs.onset - p.onset) / record.fs * 1000.0
            if 80 <= gap_ms <= 300:
                pr_intervals.append(gap_ms)

    qt_intervals = []
    for qrs in qrs_list:
        following_t = [t for t in by_wave["T"] if t.offset is not None and t.onset is not None
                        and t.onset >= qrs.offset]
        if following_t:
            t = min(following_t, key=lambda e: e.onset)
            qt_ms = (t.offset - qrs.onset) / record.fs * 1000.0
            if 200 <= qt_ms <= 600:
                qt_intervals.append(qt_ms)

    peaks = sorted(e.peak for e in qrs_list)
    rr_ms = [(b - a) / record.fs * 1000.0 for a, b in zip(peaks, peaks[1:]) if b > a]
    heart_rates = [60000.0 / rr for rr in rr_ms if rr > 0]

    return {
        "qrs_ms": float(np.median(qrs_durations)) if qrs_durations else None,
        "pr_ms": float(np.median(pr_intervals)) if pr_intervals else None,
        "qt_ms": float(np.median(qt_intervals)) if qt_intervals else None,
        "hr_bpm": float(np.median(heart_rates)) if heart_rates else None,
    }


def plot_dataset_wide_histograms(ludb_root=None) -> Path:
    rows = []
    kwargs = {} if ludb_root is None else {"ludb_root": ludb_root}
    for rid in list_record_ids(**kwargs):
        record = load_record(rid, **kwargs)
        rows.append(_derive_intervals(record))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    specs = [("qrs_ms", "QRS duration (ms)", "#d62728"),
             ("pr_ms", "PR interval (ms)", "#2ca02c"),
             ("qt_ms", "QT interval (ms)", "#1f77b4")]
    for ax, (key, label, color) in zip(axes, specs):
        values = [r[key] for r in rows if r[key] is not None]
        ax.hist(values, bins=20, color=color, alpha=0.75)
        ax.set_xlabel(label)
        ax.set_ylabel("Records")
        ax.set_title(f"n={len(values)}/200")
    fig.suptitle("Per-record median intervals, computed directly from LUDB expert annotations\n"
                 "(what the 5G measurement engine will reproduce automatically per ECG)")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = OUT_DIR / "interval_histograms.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    record1 = load_record("1")
    p1 = plot_annotated_strip(record1)
    p2 = plot_12lead_overview(record1)
    p3 = plot_dataset_wide_histograms()
    for p in (p1, p2, p3):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
