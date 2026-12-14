import numpy as np
import pytest

from ecgenius.measure.preprocessing import (
    bandpass_filter,
    preprocess,
    rescale_sample_index,
    resample_signal,
    zscore_normalize,
)


def _synthetic_ecg(n_samples=5000, n_leads=12, fs=500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    baseline_wander = 0.3 * np.sin(2 * np.pi * 0.2 * t)[:, None]
    heartbeat = np.sin(2 * np.pi * 1.2 * t)[:, None]
    noise = rng.normal(scale=0.02, size=(n_samples, n_leads))
    return (baseline_wander + heartbeat + noise).astype(np.float32)


def test_bandpass_filter_preserves_shape_and_removes_baseline_wander():
    ecg = _synthetic_ecg()
    filtered = bandpass_filter(ecg, fs=500)
    assert filtered.shape == ecg.shape
    assert np.isfinite(filtered).all()
    # low-frequency wander should be attenuated well below the 1.2 Hz "heartbeat" component
    assert filtered.std() < ecg.std()


def test_bandpass_filter_rejects_invalid_band():
    ecg = _synthetic_ecg()
    with pytest.raises(ValueError):
        bandpass_filter(ecg, fs=500, low_hz=40, high_hz=0.5)
    with pytest.raises(ValueError):
        bandpass_filter(ecg, fs=100, low_hz=0.5, high_hz=60)  # above Nyquist


@pytest.mark.parametrize("fs_in,fs_out", [(500, 250), (250, 500), (500, 500)])
def test_resample_signal_produces_expected_length(fs_in, fs_out):
    duration_s = 10.0
    ecg = _synthetic_ecg(n_samples=round(duration_s * fs_in), fs=fs_in)
    resampled = resample_signal(ecg, fs_in, fs_out)
    expected_len = round(duration_s * fs_out)
    assert abs(resampled.shape[0] - expected_len) <= 1
    assert resampled.shape[1] == ecg.shape[1]


def test_resample_signal_rejects_nonpositive_rates():
    ecg = _synthetic_ecg()
    with pytest.raises(ValueError):
        resample_signal(ecg, fs_in=0, fs_out=250)


def test_rescale_sample_index_matches_resample_ratio():
    # a fiducial at sample 1000 of a 500 Hz signal should land near sample 500 at 250 Hz
    assert rescale_sample_index(1000, fs_in=500, fs_out=250) == 500
    assert rescale_sample_index(500, fs_in=250, fs_out=500) == 1000


def test_zscore_normalize_gives_zero_mean_unit_variance_per_lead():
    ecg = _synthetic_ecg()
    normed = zscore_normalize(ecg)
    assert np.allclose(normed.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(normed.std(axis=0), 1.0, atol=1e-3)


def test_preprocess_pipeline_resamples_and_normalizes():
    ecg = _synthetic_ecg(fs=500)
    out, fs_used = preprocess(ecg, fs_in=500, fs_out=250)
    assert fs_used == 250
    assert out.shape[0] == 2500
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-5)


def test_preprocess_pipeline_keeps_rate_when_fs_out_is_none():
    ecg = _synthetic_ecg(fs=500)
    out, fs_used = preprocess(ecg, fs_in=500, fs_out=None, normalize=False)
    assert fs_used == 500
    assert out.shape == ecg.shape
