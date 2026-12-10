"""EEG recording loader supporting EDF, SET, BDF, FIF, CSV, and TXT formats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = (".edf", ".set", ".bdf", ".fif", ".csv", ".txt")

DEFAULT_19_CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
]


def _load_tabular_eeg(
    path: Path,
    default_sfreq: float = 250.0,
    expected_channels: list[str] | None = None,
) -> mne.io.BaseRaw:
    """Load CSV or TXT multi-channel EEG time-series into an MNE RawArray (Volts)."""
    sep = "," if path.suffix.lower() == ".csv" else None
    try:
        df = pd.read_csv(path, sep=sep, engine="python" if sep is None else "c")
    except Exception:
        df = pd.read_csv(path, sep=r"\s+|,", engine="python", header=None)

    if df.empty:
        raise ValueError("Tabular EEG file is empty.")

    # Drop optional time/timestamp/index column if non-signal
    drop_cols = [
        c for c in df.columns
        if isinstance(c, str) and c.strip().lower() in {"time", "t", "timestamp", "sample", "index"}
    ]
    if drop_cols:
        # Infer sampling rate from monotonic time column if present
        time_col = df[drop_cols[0]].to_numpy(dtype=float)
        if len(time_col) > 2:
            dt = float(np.median(np.diff(time_col)))
            if 0.0005 < dt < 0.1:
                default_sfreq = round(1.0 / dt, 2)
        df = df.drop(columns=drop_cols)

    # Convert to numeric; check if first row was actually numeric data parsed as header
    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    if numeric_df.isna().all().all():
        raise ValueError("CSV/TXT file does not contain numeric EEG channel values.")

    # Determine channel names
    fallback_chs = expected_channels or DEFAULT_19_CHANNELS
    col_names = [str(c).strip() for c in numeric_df.columns]
    if all(c.replace(".", "", 1).replace("-", "", 1).isdigit() for c in col_names):
        n_cols = numeric_df.shape[1]
        ch_names = [
            fallback_chs[i] if i < len(fallback_chs) else f"EEG{i+1}"
            for i in range(n_cols)
        ]
    else:
        ch_names = col_names

    data = numeric_df.to_numpy(dtype=np.float64).T  # (n_channels, n_times)
    # Heuristic: EEG CSVs are normally stored in microvolts (median std > 1e-3); convert to Volts
    finite_vals = data[np.isfinite(data)]
    if finite_vals.size > 0 and np.percentile(np.abs(finite_vals), 95) > 0.05:
        data = data * 1e-6

    info = mne.create_info(ch_names=ch_names, sfreq=float(default_sfreq), ch_types="eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def read_raw_eeg(
    file_path: str | Path,
    preload: bool = True,
    default_sfreq: float = 250.0,
    expected_channels: list[str] | None = None,
) -> mne.io.BaseRaw:
    """Load an EEG recording using MNE or tabular CSV/TXT parser."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".set":
        return mne.io.read_raw_eeglab(path, preload=preload, verbose="ERROR")
    if suffix == ".edf":
        return mne.io.read_raw_edf(path, preload=preload, verbose="ERROR")
    if suffix == ".bdf":
        return mne.io.read_raw_bdf(path, preload=preload, verbose="ERROR")
    if suffix == ".fif":
        return mne.io.read_raw_fif(path, preload=preload, verbose="ERROR")
    if suffix in (".csv", ".txt"):
        return _load_tabular_eeg(
            path, default_sfreq=default_sfreq, expected_channels=expected_channels
        )
    raise ValueError(f"Unsupported EEG file format: {suffix}")


def normalize_channel_names(
    raw: mne.io.BaseRaw, aliases: dict[str, str] | None = None
) -> list[str]:
    """Normalize channel names (strip 'EEG ' prefix, trailing dots, and apply 10-20 aliases)."""
    mapping: dict[str, str] = {}
    alias_map = {k.upper(): v for k, v in (aliases or {}).items()}
    canonical_19 = {c.upper(): c for c in DEFAULT_19_CHANNELS}
    for ch in raw.ch_names:
        clean = ch.strip()
        if clean.upper().startswith("EEG "):
            clean = clean[4:].strip()
        if "-" in clean:
            clean = clean.split("-")[0].strip()
        clean = clean.rstrip(".").strip()
        upper = clean.upper()
        canonical = alias_map.get(upper, canonical_19.get(upper, clean))
        if canonical != ch:
            mapping[ch] = canonical
    if mapping:
        seen = set(raw.ch_names)
        safe_map = {}
        for old, new in mapping.items():
            if new not in seen:
                safe_map[old] = new
                seen.add(new)
        if safe_map:
            raw.rename_channels(safe_map)
    return list(raw.ch_names)


def validate_recording(file_path: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate an EEG recording against supported format, montage, duration, and values."""
    path = Path(file_path)
    dataset_cfg = cfg.get("dataset", {})
    expected_channels = dataset_cfg.get("expected_channels", DEFAULT_19_CHANNELS)
    aliases = dataset_cfg.get("channel_aliases", {})
    min_duration_s = float(dataset_cfg.get("min_duration_s", 8.0))
    target_sfreq = float(cfg.get("sampling_rate_target", 250.0))

    record: dict[str, Any] = {
        "file": path.name,
        "format": path.suffix.lower(),
        "valid": False,
        "errors": [],
        "warnings": [],
        "n_channels": 0,
        "channels": [],
        "missing_channels": [],
        "sfreq": None,
        "duration_s": 0.0,
        "n_samples": 0,
        "missing_value_count": 0,
        "flat_channels": [],
    }

    if not path.exists() or path.stat().st_size == 0:
        record["errors"].append("File does not exist or is empty.")
        return record

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        record["errors"].append(
            f"Unsupported extension '{path.suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
        return record

    try:
        raw = read_raw_eeg(
            path,
            preload=True,
            default_sfreq=target_sfreq,
            expected_channels=expected_channels,
        )
    except Exception as exc:
        record["errors"].append(f"Failed to parse EEG file: {exc}")
        return record

    normalize_channel_names(raw, aliases=aliases)
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if len(eeg_picks) == 0:
        ch_names = list(raw.ch_names)
        data = raw.get_data()
    else:
        ch_names = [raw.ch_names[i] for i in eeg_picks]
        data = raw.get_data(picks=eeg_picks)

    sfreq = float(raw.info["sfreq"])
    duration_s = float(raw.n_times / sfreq) if sfreq > 0 else 0.0

    record["n_channels"] = len(ch_names)
    record["channels"] = ch_names
    record["sfreq"] = sfreq
    record["duration_s"] = round(duration_s, 3)
    record["n_samples"] = int(raw.n_times)

    if expected_channels:
        ch_upper = {c.upper(): c for c in ch_names}
        missing = [c for c in expected_channels if c.upper() not in ch_upper]
        record["missing_channels"] = missing
        if missing:
            record["errors"].append(
                f"Missing expected 10-20 channels ({len(missing)}): {', '.join(missing[:6])}"
            )

    if duration_s < min_duration_s:
        record["errors"].append(
            f"Duration {duration_s:.2f}s is below minimum {min_duration_s:.2f}s."
        )

    nan_count = int((~np.isfinite(data)).sum())
    record["missing_value_count"] = nan_count
    if nan_count > 0:
        nan_ratio = nan_count / max(1, data.size)
        if nan_ratio > 0.25:
            record["errors"].append(
                f"Too many missing/NaN/Inf values ({nan_count}, {nan_ratio:.1%})."
            )
        else:
            record["warnings"].append(
                f"Detected {nan_count} missing/NaN values; will be linearly interpolated."
            )

    if data.size > 0:
        stds = np.nanstd(data, axis=1)
        flat = [ch_names[i] for i, s in enumerate(stds) if np.isfinite(s) and s < 1e-12]
        record["flat_channels"] = flat
        if flat:
            record["warnings"].append(f"Flat channels detected: {', '.join(flat)}")

    if abs(sfreq - target_sfreq) > 1e-3:
        record["warnings"].append(
            f"Sampling rate {sfreq} Hz differs from target {target_sfreq} Hz (will resample)."
        )

    record["valid"] = len(record["errors"]) == 0
    return record


def discover_dataset(raw_dir: str | Path) -> pd.DataFrame:
    """Discover EEG files in datasets/raw and join with participants.tsv if present."""
    root = Path(raw_dir)
    if not root.exists():
        return pd.DataFrame(columns=["participant_id", "recording_id", "file_path", "Group"])

    participants_tsv = root / "participants.tsv"
    meta_df = pd.read_csv(participants_tsv, sep="\t") if participants_tsv.exists() else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for ext in (".set", ".edf", ".bdf", ".fif"):
        for fp in sorted(root.rglob(f"*{ext}")):
            if "derivatives" in fp.parts:
                continue
            pid = next((p for p in fp.parts if p.startswith("sub-")), fp.stem.split("_")[0])
            rows.append(
                {
                    "participant_id": pid,
                    "recording_id": fp.stem,
                    "file_path": str(fp),
                }
            )

    inv = pd.DataFrame(rows)
    if inv.empty:
        return pd.DataFrame(columns=["participant_id", "recording_id", "file_path", "Group"])

    if not meta_df.empty and "participant_id" in meta_df.columns:
        inv = inv.merge(meta_df, on="participant_id", how="left")
    elif "Group" not in inv.columns:
        inv["Group"] = "UNKNOWN"

    # Map OpenNeuro ds004504 group codes (A=AD, C=CN, F=FTD) to canonical labels
    group_map = {"A": "AD", "C": "CN", "F": "FTD"}
    inv["Group"] = inv["Group"].astype(str).str.strip().map(lambda g: group_map.get(g, g))
    return inv
