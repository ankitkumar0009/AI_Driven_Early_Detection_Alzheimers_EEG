"""EEG time-domain, Hjorth, frequency-band, PSD, and complexity feature extraction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationVarianceFilter(BaseEstimator, TransformerMixin):
    """Drop near-constant and highly collinear features fitted strictly on training data."""

    def __init__(self, min_var: float = 1e-8, max_corr: float = 0.98) -> None:
        self.min_var = min_var
        self.max_corr = max_corr
        self.keep_indices_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "CorrelationVarianceFilter":
        variances = np.var(X, axis=0)
        keep = np.where(variances > self.min_var)[0]
        if len(keep) > 1 and self.max_corr < 1.0:
            sub = X[:, keep]
            corr = np.abs(np.corrcoef(sub, rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            upper = np.triu(corr, k=1)
            to_drop = {j for j in range(upper.shape[1]) if np.any(upper[:, j] > self.max_corr)}
            keep = np.array([keep[i] for i in range(len(keep)) if i not in to_drop], dtype=int)
        if len(keep) == 0:
            keep = np.arange(X.shape[1], dtype=int)
        self.keep_indices_ = keep
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.keep_indices_ is not None
        return X[:, self.keep_indices_]


def _hjorth_parameters(epoch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    diff1 = np.diff(epoch, axis=-1)
    diff2 = np.diff(diff1, axis=-1)
    var0 = np.var(epoch, axis=-1) + 1e-12
    var1 = np.var(diff1, axis=-1) + 1e-12
    var2 = np.var(diff2, axis=-1) + 1e-12
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / (mobility + 1e-12)
    return activity, mobility, complexity


def _permutation_entropy_order3(signal_1d: np.ndarray) -> float:
    if len(signal_1d) < 5:
        return 0.0
    triples = np.lib.stride_tricks.sliding_window_view(signal_1d, 3)
    ranks = np.argsort(triples, axis=1)
    codes = ranks[:, 0] * 9 + ranks[:, 1] * 3 + ranks[:, 2]
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / counts.sum()
    entropy = -np.sum(probs * np.log2(probs + 1e-12))
    return float(entropy / math.log2(6.0))


def _higuchi_fd(signal_1d: np.ndarray, k_max: int = 6) -> float:
    n = len(signal_1d)
    if n < k_max * 4:
        return 1.0
    lk = np.zeros(k_max)
    x_k = np.arange(1, k_max + 1, dtype=float)
    for k in range(1, k_max + 1):
        lm = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            diffs = np.abs(np.diff(signal_1d[idx]))
            norm = (n - 1.0) / (((len(idx) - 1) * k) + 1e-12)
            lm.append(np.sum(diffs) * norm / k)
        lk[k - 1] = np.mean(lm) if lm else 1e-12
    slope, _ = np.polyfit(np.log(1.0 / x_k), np.log(lk + 1e-12), 1)
    return float(slope)


def extract_epoch_features(
    epoch: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    feat_cfg: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    """Extract time-domain, Hjorth, band-power, spectral shape, and complexity features."""
    n_channels = epoch.shape[0]
    families = feat_cfg.get("families", {})
    bands: dict[str, list[float]] = feat_cfg.get(
        "bands",
        {
            "delta": [0.5, 4.0],
            "theta": [4.0, 8.0],
            "alpha": [8.0, 13.0],
            "beta": [13.0, 30.0],
            "gamma": [30.0, 45.0],
        },
    )
    psd_cfg = feat_cfg.get("psd", {})
    nperseg = min(epoch.shape[1], max(16, int(float(psd_cfg.get("nperseg_s", 2.0)) * sfreq)))
    noverlap = int(float(psd_cfg.get("overlap_ratio", 0.5)) * nperseg)
    total_band = psd_cfg.get("total_band", [0.5, 45.0])
    log_transform = bool(psd_cfg.get("log_transform", True))

    epoch_uv = epoch * 1e6
    values: list[np.ndarray] = []
    names: list[str] = []

    def _add(vec: np.ndarray, label: str) -> None:
        values.append(np.asarray(vec, dtype=np.float64))
        names.extend(f"{ch}_{label}" for ch in channel_names)

    if families.get("time_domain", True):
        _add(np.mean(epoch_uv, axis=-1), "td_mean")
        _add(np.var(epoch_uv, axis=-1), "td_var")
        _add(np.std(epoch_uv, axis=-1), "td_std")
        _add(skew(epoch_uv, axis=-1, bias=False), "td_skew")
        _add(kurtosis(epoch_uv, axis=-1, bias=False), "td_kurtosis")
        _add(np.ptp(epoch_uv, axis=-1), "td_ptp")
        _add(np.sqrt(np.mean(epoch_uv**2, axis=-1)), "td_rms")
        _add(np.mean(np.diff(np.signbit(epoch_uv), axis=-1), axis=-1), "td_zcr")

    if families.get("hjorth", True):
        act, mob, comp = _hjorth_parameters(epoch_uv)
        _add(np.log1p(act) if log_transform else act, "hjorth_activity")
        _add(mob, "hjorth_mobility")
        _add(comp, "hjorth_complexity")

    freqs, psd = welch(
        epoch_uv,
        fs=sfreq,
        window=psd_cfg.get("window", "hann"),
        nperseg=nperseg,
        noverlap=noverlap,
        axis=-1,
    )
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_mask = (freqs >= float(total_band[0])) & (freqs <= float(total_band[1]))
    total_power = np.sum(psd[:, total_mask], axis=-1) * df + 1e-12

    abs_powers: dict[str, np.ndarray] = {}
    rel_powers: dict[str, np.ndarray] = {}
    for band_name, (lo, hi) in bands.items():
        mask = (freqs >= float(lo)) & (freqs < float(hi))
        bp = np.sum(psd[:, mask], axis=-1) * df + 1e-12
        abs_powers[band_name] = bp
        rel_powers[band_name] = bp / total_power

    if families.get("band_power_abs", True):
        for band_name, bp in abs_powers.items():
            _add(np.log10(bp + 1e-12) if log_transform else bp, f"abs_{band_name}")

    if families.get("band_power_rel", True):
        for band_name, rbp in rel_powers.items():
            _add(rbp, f"rel_{band_name}")

    if families.get("band_ratios", True) and {"delta", "theta", "alpha", "beta"}.issubset(abs_powers.keys()):
        theta_alpha = abs_powers["theta"] / (abs_powers["alpha"] + 1e-12)
        slow_fast = (abs_powers["delta"] + abs_powers["theta"]) / (
            abs_powers["alpha"] + abs_powers["beta"] + 1e-12
        )
        _add(np.log10(theta_alpha + 1e-12) if log_transform else theta_alpha, "ratio_theta_alpha")
        _add(np.log10(slow_fast + 1e-12) if log_transform else slow_fast, "ratio_slow_fast")

    if families.get("spectral_shape", True):
        psd_band = psd[:, total_mask] + 1e-12
        freqs_band = freqs[total_mask]
        norm_psd = psd_band / np.sum(psd_band, axis=-1, keepdims=True)
        spec_entropy = -np.sum(norm_psd * np.log2(norm_psd), axis=-1) / max(
            1e-12, math.log2(len(freqs_band))
        )
        cum_psd = np.cumsum(norm_psd, axis=-1)
        sef95 = freqs_band[np.argmax(cum_psd >= 0.95, axis=-1)]
        centroid = np.sum(norm_psd * freqs_band[None, :], axis=-1)
        alpha_mask = (freqs >= 7.0) & (freqs <= 13.0)
        paf = freqs[alpha_mask][np.argmax(psd[:, alpha_mask], axis=-1)] if np.any(alpha_mask) else np.zeros(n_channels)

        _add(spec_entropy, "spec_entropy")
        _add(sef95, "spec_sef95")
        _add(centroid, "spec_centroid")
        _add(paf, "spec_peak_alpha_hz")

    if families.get("complexity", True):
        _add(np.array([_permutation_entropy_order3(epoch_uv[c]) for c in range(n_channels)]), "comp_perm_entropy")
        _add(np.array([_higuchi_fd(epoch_uv[c]) for c in range(n_channels)]), "comp_higuchi_fd")

    vector = np.nan_to_num(np.concatenate(values), nan=0.0, posinf=0.0, neginf=0.0)
    return vector, names


def _extract_chunk(
    chunk: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    feat_cfg: dict[str, Any],
) -> list[np.ndarray]:
    return [extract_epoch_features(ep, sfreq, channel_names, feat_cfg)[0] for ep in chunk]


def extract_features_batch(
    epochs: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    feat_cfg: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    if len(epochs) == 0:
        raise ValueError("Cannot extract features from empty epoch array.")
    _, feat_names = extract_epoch_features(epochs[0], sfreq, channel_names, feat_cfg)
    if len(epochs) < 128:
        rows = [extract_epoch_features(ep, sfreq, channel_names, feat_cfg)[0] for ep in epochs]
        return np.vstack(rows), feat_names

    chunk_size = max(64, len(epochs) // 8)
    chunks = [epochs[i : i + chunk_size] for i in range(0, len(epochs), chunk_size)]
    nested = Parallel(n_jobs=-1)(
        delayed(_extract_chunk)(c, sfreq, channel_names, feat_cfg) for c in chunks
    )
    rows = [vec for part in nested for vec in part]
    return np.vstack(rows), feat_names


def summarize_features_for_ui(
    epochs: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    feat_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute band power charts, PSD curves, and channel-wise table for the frontend."""
    X_feat, feat_names = extract_features_batch(epochs, sfreq, channel_names, feat_cfg)
    mean_vec = X_feat.mean(axis=0)
    feat_map = dict(zip(feat_names, mean_vec.tolist()))

    band_powers = []
    for b in ("delta", "theta", "alpha", "beta", "gamma"):
        rel_vals = [v for k, v in feat_map.items() if k.endswith(f"_rel_{b}")]
        abs_vals = [v for k, v in feat_map.items() if k.endswith(f"_abs_{b}")]
        band_powers.append(
            {
                "band": b.capitalize(),
                "relative_power": round(float(np.mean(rel_vals)) * 100.0, 2) if rel_vals else 0.0,
                "log_abs_power": round(float(np.mean(abs_vals)), 3) if abs_vals else 0.0,
            }
        )

    channel_rows = []
    for ch in channel_names:
        channel_rows.append(
            {
                "channel": ch,
                "mean_uv": round(float(feat_map.get(f"{ch}_td_mean", 0.0)), 3),
                "std_uv": round(float(feat_map.get(f"{ch}_td_std", 0.0)), 3),
                "rms_uv": round(float(feat_map.get(f"{ch}_td_rms", 0.0)), 3),
                "hjorth_mobility": round(float(feat_map.get(f"{ch}_hjorth_mobility", 0.0)), 3),
                "rel_delta": round(float(feat_map.get(f"{ch}_rel_delta", 0.0)) * 100.0, 2),
                "rel_theta": round(float(feat_map.get(f"{ch}_rel_theta", 0.0)) * 100.0, 2),
                "rel_alpha": round(float(feat_map.get(f"{ch}_rel_alpha", 0.0)) * 100.0, 2),
                "rel_beta": round(float(feat_map.get(f"{ch}_rel_beta", 0.0)) * 100.0, 2),
                "peak_alpha_hz": round(float(feat_map.get(f"{ch}_spec_peak_alpha_hz", 0.0)), 2),
                "spectral_entropy": round(float(feat_map.get(f"{ch}_spec_entropy", 0.0)), 3),
                "higuchi_fd": round(float(feat_map.get(f"{ch}_comp_higuchi_fd", 0.0)), 3),
            }
        )

    # Full PSD curve for interactive frequency chart
    nperseg = min(epochs.shape[2], int(2 * sfreq))
    freqs, psd = welch(epochs * 1e6, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    mean_db = 10.0 * np.log10(psd.mean(axis=(0, 1)) + 1e-12)
    mask = (freqs >= 0.5) & (freqs <= 45.0)
    psd_curve = [
        {"freq_hz": round(float(f), 2), "power_db": round(float(p), 2)}
        for f, p in zip(freqs[mask], mean_db[mask])
    ]

    summary_scalars = {
        "theta_alpha_log_ratio": round(
            float(np.mean([v for k, v in feat_map.items() if k.endswith("_ratio_theta_alpha")])), 3
        ),
        "slow_fast_log_ratio": round(
            float(np.mean([v for k, v in feat_map.items() if k.endswith("_ratio_slow_fast")])), 3
        ),
        "mean_peak_alpha_hz": round(
            float(np.mean([v for k, v in feat_map.items() if k.endswith("_spec_peak_alpha_hz")])), 2
        ),
        "mean_spectral_entropy": round(
            float(np.mean([v for k, v in feat_map.items() if k.endswith("_spec_entropy")])), 3
        ),
        "mean_rms_uv": round(
            float(np.mean([v for k, v in feat_map.items() if k.endswith("_td_rms")])), 2
        ),
    }

    return {
        "n_features_total": len(feat_names),
        "band_powers": band_powers,
        "psd_curve": psd_curve,
        "channel_table": channel_rows,
        "summary": summary_scalars,
        "feature_vector": mean_vec.tolist(),
        "feature_names": feat_names,
    }
