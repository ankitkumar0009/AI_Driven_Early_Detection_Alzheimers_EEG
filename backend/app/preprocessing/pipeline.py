"""9-step reproducible EEG preprocessing pipeline with signal-quality visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from backend.app.preprocessing.loader import (
    DEFAULT_19_CHANNELS,
    discover_dataset,
    normalize_channel_names,
    read_raw_eeg,
)
from backend.app.utils.config import INTERIM_DIR, REPORTS_DIR, config_hash


def _impute_missing_values(data: np.ndarray) -> tuple[np.ndarray, int]:
    """Linearly interpolate isolated NaN/Inf values per channel without dropping valid channels."""
    invalid_mask = ~np.isfinite(data)
    n_invalid = int(invalid_mask.sum())
    if n_invalid == 0:
        return data, 0

    cleaned = data.copy()
    x_idx = np.arange(cleaned.shape[1])
    for ch in range(cleaned.shape[0]):
        bad = ~np.isfinite(cleaned[ch])
        if bad.all():
            raise ValueError("Channel consists entirely of NaN/Inf values.")
        if bad.any():
            cleaned[ch, bad] = np.interp(x_idx[bad], x_idx[~bad], cleaned[ch, ~bad])
    return cleaned, n_invalid


def preprocess_raw(
    raw: mne.io.BaseRaw,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Run all 9 preprocessing steps and return cleaned epochs, QC metrics, and plot traces."""
    raw = raw.copy()
    dataset_cfg = cfg.get("dataset", {})
    aliases = dataset_cfg.get("channel_aliases", {})
    expected_channels = dataset_cfg.get("expected_channels", DEFAULT_19_CHANNELS)
    normalize_channel_names(raw, aliases=aliases)

    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks) > 0:
        raw.pick(eeg_picks)

    if expected_channels:
        avail_upper = {c.upper(): c for c in raw.ch_names}
        missing = [c for c in expected_channels if c.upper() not in avail_upper]
        if missing:
            raise ValueError(f"Missing required EEG channels: {', '.join(missing)}")
        raw.pick([avail_upper[c.upper()] for c in expected_channels])

    # Snapshot original signal before filtering/cleaning
    orig_data = raw.get_data()
    orig_sfreq = float(raw.info["sfreq"])
    orig_data, n_imputed = _impute_missing_values(orig_data)
    if n_imputed > 0:
        raw._data[: len(raw.ch_names)] = orig_data

    orig_rms_uv = float(np.sqrt(np.mean((orig_data * 1e6) ** 2)))

    # Handle flat channels via 10-20 spherical spline interpolation
    stds = np.std(orig_data, axis=1)
    bad_chs = [raw.ch_names[i] for i, s in enumerate(stds) if s < 1e-12]
    if bad_chs:
        raw.info["bads"] = bad_chs
        try:
            montage = mne.channels.make_standard_montage("standard_1020")
            raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
            raw.interpolate_bads(reset_bads=True, verbose="ERROR")
        except Exception:
            pass

    # Step 4: Band-pass filtering
    bp = cfg.get("bandpass", {"l_freq": 0.5, "h_freq": 45.0, "fir_design": "firwin"})
    l_freq = float(bp.get("l_freq", 0.5))
    h_freq = float(bp.get("h_freq", 45.0))
    nyquist = raw.info["sfreq"] / 2.0
    effective_h = min(h_freq, nyquist - 1.0)
    raw.filter(
        l_freq=l_freq,
        h_freq=effective_h,
        fir_design=bp.get("fir_design", "firwin"),
        verbose="ERROR",
    )

    # Step 5: Power-line notch filter
    notch_cfg = cfg.get("notch", {})
    notch_applied = False
    if notch_cfg.get("enabled", False) and effective_h >= 48.0:
        freqs = [float(f) for f in notch_cfg.get("freqs", [50.0]) if f < nyquist]
        if freqs:
            raw.notch_filter(freqs=freqs, verbose="ERROR")
            notch_applied = True

    # Step 6 & 7: Average reference & resample
    if cfg.get("reference", "average") == "average":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    target_sfreq = float(cfg.get("sampling_rate_target", raw.info["sfreq"]))
    if abs(raw.info["sfreq"] - target_sfreq) > 1e-3:
        raw.resample(target_sfreq, verbose="ERROR")

    # Step 8: Windowing into fixed epochs
    epoch_cfg = cfg.get("epoch", {"length_s": 4.0, "step_s": 2.0})
    length_s = float(epoch_cfg.get("length_s", 4.0))
    step_s = float(epoch_cfg.get("step_s", 2.0))
    overlap_s = max(0.0, length_s - step_s)

    epochs = mne.make_fixed_length_epochs(
        raw, duration=length_s, overlap=overlap_s, preload=True, verbose="ERROR"
    )
    data = epochs.get_data()

    artifact_cfg = cfg.get("artifact", {})
    max_ptp = float(artifact_cfg.get("peak_to_peak_uv", 150.0))
    min_ptp = float(artifact_cfg.get("min_ptp_uv", 0.5))
    ptp_uv = np.ptp(data, axis=2).max(axis=1) * 1e6
    min_ch_ptp_uv = np.ptp(data, axis=2).min(axis=1) * 1e6

    keep_mask = np.isfinite(data).all(axis=(1, 2)) & (ptp_uv <= max_ptp) & (min_ch_ptp_uv >= min_ptp)
    cleaned = data[keep_mask]

    clean_data = raw.get_data()
    clean_rms_uv = float(np.sqrt(np.mean((clean_data * 1e6) ** 2)))
    noise_removed_rms_uv = float(
        np.sqrt(np.mean(((orig_data[:, : min(orig_data.shape[1], clean_data.shape[1])] - clean_data[:, : min(orig_data.shape[1], clean_data.shape[1])]) * 1e6) ** 2))
    ) if abs(orig_sfreq - float(raw.info["sfreq"])) < 1e-3 else abs(orig_rms_uv - clean_rms_uv)

    rejection_rate = float((len(data) - len(cleaned)) / max(1, len(data)))
    quality_score = round(max(0.0, min(100.0, (1.0 - rejection_rate) * 100.0)), 1)

    qc_stats = {
        "n_channels": len(raw.ch_names),
        "channels": list(raw.ch_names),
        "original_sfreq": orig_sfreq,
        "sfreq": float(raw.info["sfreq"]),
        "duration_s": round(float(raw.n_times / raw.info["sfreq"]), 3),
        "missing_values_imputed": n_imputed,
        "bad_channels_interpolated": bad_chs,
        "bandpass_hz": [l_freq, effective_h],
        "notch_applied": notch_applied,
        "total_epochs": int(len(data)),
        "retained_epochs": int(len(cleaned)),
        "dropped_epochs": int(len(data) - len(cleaned)),
        "rejection_rate": round(rejection_rate, 4),
        "original_rms_uv": round(orig_rms_uv, 2),
        "cleaned_rms_uv": round(clean_rms_uv, 2),
        "noise_reduction_rms_uv": round(noise_removed_rms_uv, 2),
        "signal_quality_score": quality_score,
        "config_hash": config_hash(cfg),
    }

    traces = _build_signal_comparison_traces(orig_data, orig_sfreq, clean_data, float(raw.info["sfreq"]), list(raw.ch_names))
    return cleaned, qc_stats, traces


def _build_signal_comparison_traces(
    orig_data: np.ndarray,
    orig_sfreq: float,
    clean_data: np.ndarray,
    clean_sfreq: float,
    channel_names: list[str],
    preview_s: float = 6.0,
) -> dict[str, Any]:
    """Build aligned preview points for original, preprocessed, and noise-removed signals."""
    preview_chs = [c for c in ("Fp1", "F3", "C3", "P3", "O1", "Fz") if c in channel_names]
    if not preview_chs:
        preview_chs = channel_names[:6]
    picks = [channel_names.index(c) for c in preview_chs]

    n_orig = min(int(preview_s * orig_sfreq), orig_data.shape[1])
    n_clean = min(int(preview_s * clean_sfreq), clean_data.shape[1])
    target_pts = 240

    step_o = max(1, n_orig // target_pts)
    step_c = max(1, n_clean // target_pts)

    times = np.round(np.arange(0, n_clean, step_c) / clean_sfreq, 3).tolist()
    orig_slice = orig_data[picks, :n_orig:step_o] * 1e6
    clean_slice = clean_data[picks, :n_clean:step_c] * 1e6

    min_len = min(len(times), orig_slice.shape[1], clean_slice.shape[1])
    times = times[:min_len]

    series = []
    for t_idx in range(min_len):
        pt: dict[str, Any] = {"time_s": times[t_idx]}
        for ch_i, ch_name in enumerate(preview_chs):
            ov = round(float(orig_slice[ch_i, t_idx]), 2)
            cv = round(float(clean_slice[ch_i, t_idx]), 2)
            pt[f"{ch_name}_raw"] = ov
            pt[f"{ch_name}_clean"] = cv
            pt[f"{ch_name}_noise"] = round(ov - cv, 2)
        series.append(pt)

    return {
        "preview_channels": preview_chs,
        "points": series,
    }


def preprocess_file(
    file_path: str | Path,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], mne.io.BaseRaw]:
    """Load and preprocess an EEG file from disk."""
    target_sfreq = float(cfg.get("sampling_rate_target", 250.0))
    expected = cfg.get("dataset", {}).get("expected_channels", DEFAULT_19_CHANNELS)
    raw = read_raw_eeg(
        file_path, preload=True, default_sfreq=target_sfreq, expected_channels=expected
    )
    cleaned, qc_stats, traces = preprocess_raw(raw, cfg)
    qc_stats["file"] = Path(file_path).name
    return cleaned, qc_stats, traces, raw


def run_batch_preprocessing(
    raw_dir: str | Path,
    interim_dir: str | Path = INTERIM_DIR,
    cfg: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Preprocess all recordings in datasets/raw into datasets/interim/epochs.npz."""
    import json

    assert cfg is not None
    inv = discover_dataset(raw_dir)
    if inv.empty:
        raise FileNotFoundError(f"No supported EEG files found in {raw_dir}")

    interim_path = Path(interim_dir)
    interim_path.mkdir(parents=True, exist_ok=True)
    cfg_digest = config_hash(cfg)

    all_epochs: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []
    qc_records: list[dict[str, Any]] = []

    for _, row in inv.iterrows():
        fp = row["file_path"]
        pid = str(row["participant_id"])
        rid = str(row["recording_id"])
        grp = str(row.get("Group", "UNKNOWN"))
        try:
            epochs, qc, _, _ = preprocess_file(fp, cfg)
        except Exception as exc:
            qc_records.append(
                {"participant_id": pid, "recording_id": rid, "group": grp, "status": "excluded", "reason": str(exc)}
            )
            continue

        qc["participant_id"] = pid
        qc["recording_id"] = rid
        qc["group"] = grp
        qc["status"] = "processed"
        qc_records.append(qc)
        if len(epochs) == 0:
            continue

        max_ep = int(cfg.get("epoch", {}).get("max_epochs_per_recording", 0) or 0)
        if max_ep > 0 and len(epochs) > max_ep:
            epochs = epochs[:max_ep]

        all_epochs.append(epochs.astype(np.float32))
        for epoch_idx in range(len(epochs)):
            meta_rows.append(
                {
                    "participant_id": pid,
                    "recording_id": rid,
                    "Group": grp,
                    "Age": row.get("Age", np.nan),
                    "Gender": row.get("Gender", "UNKNOWN"),
                    "MMSE": row.get("MMSE", np.nan),
                    "epoch_index": epoch_idx,
                    "config_hash": cfg_digest,
                }
            )

    if not all_epochs:
        raise RuntimeError("No valid epochs survived preprocessing.")

    stacked = np.concatenate(all_epochs, axis=0)
    epochs_npz = interim_path / "epochs.npz"
    np.savez_compressed(
        epochs_npz,
        epochs=stacked,
        sfreq=np.array([float(cfg.get("sampling_rate_target", 250.0))]),
        config_hash=np.array([cfg_digest]),
    )
    meta_csv = interim_path / "metadata.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "preprocessing_qc.json").write_text(
        json.dumps({"config_hash": cfg_digest, "recordings": qc_records}, indent=2),
        encoding="utf-8",
    )
    return epochs_npz, meta_csv
