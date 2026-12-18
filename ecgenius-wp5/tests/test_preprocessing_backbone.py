"""Preprocessing tests - SYNTHETIC signals."""
import numpy as np
import pytest

from ecgenius.preprocessing import STANDARD_LEADS, PreprocConfig, fit_global_stats, preprocess_ecg


def sig(fs, secs=10, n=12, seed=0):
    t = np.arange(int(fs * secs)) / fs
    rng = np.random.default_rng(seed)
    return np.stack([1000 * np.sin(2 * np.pi * (1 + .1 * i) * t) + 5 * rng.standard_normal(t.size) for i in range(n)])


def test_output_shape_and_masks_500hz():
    r = preprocess_ecg(sig(500), 500)
    assert r.signal.shape == (12, 5000) and r.lead_mask.all() and r.time_mask.all() and r.signal.dtype == np.float32
    assert np.allclose(r.signal.std(axis=1), 1, atol=1e-3) and r.config_hash


def test_250hz_resampled_and_matches_500hz_content():
    a = preprocess_ecg(sig(500), 500).signal
    b = preprocess_ecg(sig(250), 250).signal  # same underlying sines (noise differs)
    assert b.shape == (12, 5000)
    assert np.corrcoef(a[0], b[0])[0, 1] > 0.99


def test_missing_fs_rejected():
    with pytest.raises(ValueError):
        preprocess_ecg(sig(500), 0)


def test_short_record_padded_with_mask_and_crop_long():
    r = preprocess_ecg(sig(500, 6), 500)
    assert r.time_mask.sum() == 3000 and (r.signal[:, 3000:] == 0).all() and any("padded" in w for w in r.warnings)
    assert preprocess_ecg(sig(500, 15), 500).time_mask.all()


def test_lead_reorder_and_flat_or_nan_lead_flagged():
    x = sig(500); x[4] = 0.0; x[7, 10] = np.nan
    r = preprocess_ecg(x, 500)
    assert not r.lead_mask[4] and not r.lead_mask[7] and r.lead_mask.sum() == 10
    assert (r.signal[4] == 0).all() and np.isfinite(r.signal).all()
    names = tuple(reversed(STANDARD_LEADS))
    rr = preprocess_ecg(sig(500)[::-1].copy(), 500, lead_names=names)
    assert np.allclose(rr.signal, preprocess_ecg(sig(500), 500).signal, atol=1e-5)


def test_amplitude_preserved_in_scale():
    r = preprocess_ecg(sig(500) * 2, 500)
    r1 = preprocess_ecg(sig(500), 500)
    assert np.allclose(r.scale[:, 1], 2 * r1.scale[:, 1], rtol=1e-3) and np.allclose(r.signal, r1.signal, atol=1e-4)


def test_global_norm_requires_train_stats_and_is_deterministic():
    cfg = PreprocConfig(norm="global_zscore")
    with pytest.raises(ValueError):
        preprocess_ecg(sig(500), 500, cfg)
    tr = np.stack([preprocess_ecg(sig(500, seed=s), 500, PreprocConfig(norm="none")).signal for s in range(3)])
    st = fit_global_stats(tr)
    a = preprocess_ecg(sig(500, seed=9), 500, cfg, global_stats=st).signal
    assert np.array_equal(a, preprocess_ecg(sig(500, seed=9), 500, cfg, global_stats=st).signal)


def test_channels_last_and_bad_shape():
    x = sig(500)
    assert np.allclose(preprocess_ecg(x.T, 500, channels_first=False).signal, preprocess_ecg(x, 500).signal)
    with pytest.raises(ValueError):
        preprocess_ecg(x[:8], 500)


def test_config_hash_changes():
    assert PreprocConfig().hash() != PreprocConfig(norm="none").hash()
