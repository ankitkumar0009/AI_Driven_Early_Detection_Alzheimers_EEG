"""Deterministic synthetic 10-20 EEG BIDS generator for verification and sample demos."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from backend.app.preprocessing.loader import DEFAULT_19_CHANNELS
from backend.app.utils.config import RAW_DIR, SAMPLES_DIR


def simulate_participant_eeg(
    rng: np.random.Generator,
    group: str,
    sfreq: float = 250.0,
    duration_s: float = 40.0,
    n_channels: int = 19,
) -> np.ndarray:
    """Simulate a (n_channels, n_times) EEG signal in Volts for CN, AD, or FTD."""
    n_times = int(sfreq * duration_s)
    t = np.arange(n_times) / sfreq

    channel_gains = rng.uniform(0.85, 1.15, size=(n_channels, 1))
    subj_phase = rng.uniform(0, 2 * np.pi, size=(n_channels, 1))
    # Moderate inter-subject overlap so participant-level vs segment-level evaluation differs realistically
    severity = rng.normal(0.0, 0.55)

    if group == "AD":
        delta_amp = max(4e-6, (9.5 + 3.0 * severity) * 1e-6)
        theta_amp = max(4e-6, (11.5 + 3.5 * severity) * 1e-6)
        alpha_amp = max(3e-6, (7.0 - 2.2 * severity) * 1e-6)
        beta_amp = 4.5e-6
        alpha_freq = rng.uniform(7.6, 9.8)
        theta_freq = rng.uniform(4.8, 6.8)
    elif group == "FTD":
        delta_amp, theta_amp, alpha_amp, beta_amp = 9e-6, 9.5e-6, 8.5e-6, 5e-6
        alpha_freq = rng.uniform(8.2, 9.8)
        theta_freq = rng.uniform(5.2, 7.0)
    else:  # CN
        delta_amp = max(3e-6, (6.5 + 2.5 * severity) * 1e-6)
        theta_amp = max(3e-6, (7.0 + 3.0 * severity) * 1e-6)
        alpha_amp = max(4e-6, (12.0 - 3.0 * severity) * 1e-6)
        beta_amp = 6e-6
        alpha_freq = rng.uniform(9.0, 11.4)
        theta_freq = rng.uniform(5.5, 7.2)

    posterior_weight = np.ones((n_channels, 1))
    posterior_weight[12:, 0] = 1.25

    white = rng.normal(0.0, 1.0, size=(n_channels, n_times))
    pink = np.zeros_like(white)
    for i in range(1, n_times):
        pink[:, i] = 0.92 * pink[:, i - 1] + white[:, i]
    pink = (pink / (np.std(pink, axis=1, keepdims=True) + 1e-8)) * 5e-6

    delta = delta_amp * np.sin(2 * np.pi * rng.uniform(1.5, 3.0) * t + subj_phase)
    theta = theta_amp * np.sin(2 * np.pi * theta_freq * t + 0.5 * subj_phase)
    alpha = alpha_amp * posterior_weight * np.sin(2 * np.pi * alpha_freq * t + subj_phase * 1.3)
    beta = beta_amp * np.sin(2 * np.pi * rng.uniform(16.0, 22.0) * t + subj_phase * 0.7)

    signal = channel_gains * (delta + theta + alpha + beta + pink)

    blink_times = rng.choice(np.arange(int(2 * sfreq), n_times - int(2 * sfreq)), size=2, replace=False)
    for bt in blink_times:
        half = int(0.15 * sfreq)
        signal[0:2, bt - half : bt + half] += 95e-6 * np.hanning(2 * half)

    return signal


def generate_synthetic_dataset(
    raw_dir: str | Path = RAW_DIR,
    samples_dir: str | Path = SAMPLES_DIR,
    n_per_class: int = 12,
    classes: tuple[str, ...] = ("CN", "AD"),
    duration_s: float = 40.0,
    sfreq: float = 250.0,
    seed: int = 42,
) -> Path:
    """Create a synthetic BIDS EDF dataset and approved demo samples (EDF + CSV)."""
    raw_root = Path(raw_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    sample_root = Path(samples_dir)
    sample_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    participants_rows = []
    idx = 1

    for group in classes:
        for k in range(n_per_class):
            sub_id = f"sub-syn{idx:03d}"
            sub_dir = raw_root / sub_id / "eeg"
            sub_dir.mkdir(parents=True, exist_ok=True)

            data = simulate_participant_eeg(
                rng, group=group, sfreq=sfreq, duration_s=duration_s, n_channels=len(DEFAULT_19_CHANNELS)
            )
            info = mne.create_info(ch_names=DEFAULT_19_CHANNELS, sfreq=sfreq, ch_types="eeg")
            raw = mne.io.RawArray(data, info, verbose="ERROR")
            edf_path = sub_dir / f"{sub_id}_task-rest_eeg.edf"
            mne.export.export_raw(edf_path, raw, fmt="edf", overwrite=True, verbose="ERROR")

            if k == 0:
                demo_path = sample_root / f"demo_sample_{group.lower()}_01.edf"
                mne.export.export_raw(demo_path, raw, fmt="edf", overwrite=True, verbose="ERROR")
                # Also provide one CSV sample for quick CSV upload testing
                if group == "AD":
                    csv_df = pd.DataFrame((data[:, : int(16 * sfreq)] * 1e6).T, columns=DEFAULT_19_CHANNELS)
                    csv_df.to_csv(sample_root / "demo_sample_ad_16s.csv", index=False)

            age = int(rng.integers(60, 84))
            sex = "F" if rng.random() < 0.5 else "M"
            mmse = int(rng.integers(27, 31) if group == "CN" else rng.integers(14, 24))
            participants_rows.append(
                {
                    "participant_id": sub_id,
                    "Group": group,
                    "Age": age,
                    "Gender": sex,
                    "MMSE": mmse,
                    "Dataset_Source": "SYNTHETIC_DEMO_ONLY",
                }
            )
            idx += 1

    tsv_path = raw_root / "participants.tsv"
    pd.DataFrame(participants_rows).to_csv(tsv_path, sep="\t", index=False)
    return tsv_path
