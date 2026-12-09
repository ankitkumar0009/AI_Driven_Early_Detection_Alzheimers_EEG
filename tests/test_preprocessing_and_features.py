"""Tests for EEG loaders (EDF/CSV), deterministic preprocessing, and feature extraction."""

import hashlib
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from backend.app.feature_extraction.extractor import extract_epoch_features
from backend.app.preprocessing.loader import DEFAULT_19_CHANNELS, validate_recording
from backend.app.preprocessing.pipeline import preprocess_raw
from backend.app.preprocessing.synthetic import simulate_participant_eeg
from backend.app.utils.config import load_yaml


def _make_raw(data: np.ndarray, ch_names: list[str] | None = None, sfreq: float = 250.0) -> mne.io.RawArray:
    chs = ch_names or DEFAULT_19_CHANNELS
    info = mne.create_info(ch_names=chs, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_deterministic_preprocessing_and_nan_imputation() -> None:
    cfg = load_yaml("configs/preprocessing.yaml")
    rng = np.random.default_rng(7)
    data = simulate_participant_eeg(rng, group="CN", sfreq=250.0, duration_s=16.0)

    epochs_a, qc_a, _ = preprocess_raw(_make_raw(data), cfg)
    epochs_b, qc_b, _ = preprocess_raw(_make_raw(data), cfg)
    assert epochs_a.shape[0] > 0
    assert qc_a["config_hash"] == qc_b["config_hash"]
    assert hashlib.sha256(epochs_a.tobytes()).hexdigest() == hashlib.sha256(epochs_b.tobytes()).hexdigest()

    # Isolated NaN should be linearly interpolated rather than silently corrupting
    nan_data = data.copy()
    nan_data[0, 50] = np.nan
    epochs_nan, qc_nan, _ = preprocess_raw(_make_raw(nan_data), cfg)
    assert qc_nan["missing_values_imputed"] == 1
    assert np.isfinite(epochs_nan).all()


def test_csv_and_missing_channel_validation(tmp_path: Path) -> None:
    cfg = load_yaml("configs/preprocessing.yaml")
    rng = np.random.default_rng(11)
    data = simulate_participant_eeg(rng, group="AD", sfreq=250.0, duration_s=14.0)

    csv_path = tmp_path / "valid_eeg.csv"
    pd.DataFrame((data * 1e6).T, columns=DEFAULT_19_CHANNELS).to_csv(csv_path, index=False)
    rec = validate_recording(csv_path, cfg)
    assert rec["valid"] is True
    assert rec["n_channels"] == 19

    # Missing channels EDF rejected cleanly
    bad_edf = tmp_path / "missing_ch.edf"
    mne.export.export_raw(bad_edf, _make_raw(data[:4], ch_names=DEFAULT_19_CHANNELS[:4]), fmt="edf", overwrite=True, verbose="ERROR")
    bad_rec = validate_recording(bad_edf, cfg)
    assert bad_rec["valid"] is False
    assert len(bad_rec["missing_channels"]) == 15


def test_feature_sine_wave_alpha_peak() -> None:
    feat_cfg = load_yaml("configs/features.yaml")
    sfreq = 250.0
    t = np.arange(int(4.0 * sfreq)) / sfreq
    sine_epoch = np.tile(20e-6 * np.sin(2 * np.pi * 10.0 * t), (19, 1))

    vec, names = extract_epoch_features(sine_epoch, sfreq, DEFAULT_19_CHANNELS, feat_cfg)
    feat_map = dict(zip(names, vec))
    assert feat_map["O1_rel_alpha"] > 0.85
    assert abs(feat_map["O1_spec_peak_alpha_hz"] - 10.0) <= 0.6


def test_physionet_trailing_dots_channel_normalization() -> None:
    cfg = load_yaml("configs/preprocessing.yaml")
    physionet_names = [
        "Fp1.", "Fp2.", "F7..", "F3..", "Fz..", "F4..", "F8..",
        "T7..", "C3..", "Cz..", "C4..", "T8..",
        "P7..", "P3..", "Pz..", "P4..", "P8..", "O1..", "O2..",
    ]
    rng = np.random.default_rng(3)
    data = simulate_participant_eeg(rng, group="CN", sfreq=160.0, duration_s=12.0)
    raw = _make_raw(data, ch_names=physionet_names, sfreq=160.0)
    epochs, qc, _ = preprocess_raw(raw, cfg)
    assert qc["channels"] == DEFAULT_19_CHANNELS
    assert qc["sfreq"] == 250.0
    assert epochs.shape[0] > 0
