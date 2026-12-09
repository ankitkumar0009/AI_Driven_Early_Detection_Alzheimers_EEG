"""SHAP and gradient-saliency explainability for EEG models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
import torch


def explain_classical_prediction(
    estimator: Any,
    X_epochs: np.ndarray,
    background: np.ndarray,
    feature_names: list[str],
    pos_idx: int,
    predicted_class: str,
    model_score: float,
) -> dict[str, Any]:
    """Compute SHAP attributions (falling back gracefully to scaled perturbation if needed)."""
    x_mean = X_epochs.mean(axis=0, keepdims=True)

    # Extract fitted filter & scaler inside pipeline so SHAP operates on kept features cleanly
    if hasattr(estimator, "named_steps") and "clf" in estimator.named_steps:
        filt = estimator.named_steps.get("filter")
        scaler = estimator.named_steps.get("scaler")
        clf = estimator.named_steps["clf"]

        x_t = filt.transform(x_mean) if filt is not None else x_mean
        bg_t = filt.transform(background) if filt is not None else background
        if scaler is not None:
            x_t = scaler.transform(x_t)
            bg_t = scaler.transform(bg_t)

        kept_names = (
            [feature_names[i] for i in filt.keep_indices_]
            if filt is not None and filt.keep_indices_ is not None
            else feature_names
        )

        shap_vals = None
        method_used = "shap"
        try:
            if hasattr(clf, "coef_"):
                explainer = shap.LinearExplainer(clf, bg_t)
                sv = explainer.shap_values(x_t)
                shap_vals = sv[pos_idx][0] if isinstance(sv, list) else (sv[0, :, pos_idx] if sv.ndim == 3 else sv[0])
                method_used = "SHAP LinearExplainer"
            elif hasattr(clf, "feature_importances_"):
                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(x_t)
                shap_vals = sv[pos_idx][0] if isinstance(sv, list) else (sv[0, :, pos_idx] if sv.ndim == 3 else sv[0])
                method_used = "SHAP TreeExplainer"
        except Exception:
            shap_vals = None

        if shap_vals is None:
            # Model-agnostic sensitivity attribution on standardized inputs
            base_prob = estimator.predict_proba(x_mean)[0, pos_idx]
            deltas = np.zeros(len(kept_names))
            bg_mean = bg_t.mean(axis=0)
            # Evaluate top variance features quickly
            top_k_idx = np.argsort(np.abs(x_t[0] - bg_mean))[::-1][:30]
            for j in top_k_idx:
                orig_idx = int(filt.keep_indices_[j]) if filt is not None and filt.keep_indices_ is not None else j
                pert = x_mean.copy()
                pert[0, orig_idx] = background[:, orig_idx].mean()
                deltas[j] = base_prob - estimator.predict_proba(pert)[0, pos_idx]
            shap_vals = deltas
            method_used = "SHAP-style Feature Perturbation"
    else:
        kept_names = feature_names
        shap_vals = np.zeros(len(kept_names))
        method_used = "Baseline (uniform)"

    shap_arr = np.asarray(shap_vals, dtype=float).ravel()
    order = np.argsort(np.abs(shap_arr))[::-1][:10]
    top_features = [
        {
            "feature": kept_names[i],
            "importance": round(float(abs(shap_arr[i])), 5),
            "shap_value": round(float(shap_arr[i]), 5),
            "direction": "towards AD" if shap_arr[i] >= 0 else "towards CN",
        }
        for i in order
    ]

    band_scores = _aggregate_band_importance(kept_names, np.abs(shap_arr))
    summary_text = _build_narrative(predicted_class, model_score, top_features, band_scores, method_used)
    return {
        "method": method_used,
        "top_features": top_features,
        "band_importance": band_scores,
        "explanation_text": summary_text,
    }


def explain_dl_prediction(
    model: torch.nn.Module,
    norm_epochs: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    pos_idx: int,
    predicted_class: str,
    model_score: float,
) -> dict[str, Any]:
    """Compute Input x Gradient saliency aggregated by EEG channel and frequency band."""
    model.eval()
    x_t = torch.from_numpy(norm_epochs).requires_grad_(True)
    logits = model(x_t)
    target_score = logits[:, pos_idx].sum()
    target_score.backward()

    grad = x_t.grad.detach().numpy()  # (n_epochs, n_ch, n_times)
    saliency = np.abs(grad * norm_epochs)
    ch_importance = saliency.mean(axis=(0, 2))
    order = np.argsort(ch_importance)[::-1][:10]
    top_features = [
        {
            "feature": f"{channel_names[i]} (temporal saliency)",
            "importance": round(float(ch_importance[i]), 5),
            "shap_value": round(float(ch_importance[i]), 5),
            "direction": "salient region",
        }
        for i in order
    ]

    # Estimate frequency spectrum of gradient saliency via FFT
    fft_mag = np.abs(np.fft.rfft(grad, axis=-1)).mean(axis=(0, 1))
    freqs = np.fft.rfftfreq(norm_epochs.shape[2], d=1.0 / sfreq)
    bands = [("Delta", 0.5, 4.0), ("Theta", 4.0, 8.0), ("Alpha", 8.0, 13.0), ("Beta", 13.0, 30.0), ("Gamma", 30.0, 45.0)]
    band_raw = []
    for name, lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        band_raw.append((name, float(fft_mag[m].mean()) if np.any(m) else 0.0))
    total = sum(v for _, v in band_raw) + 1e-12
    band_scores = [
        {"band": name, "contribution_pct": round(100.0 * val / total, 1)}
        for name, val in band_raw
    ]
    summary_text = _build_narrative(
        predicted_class, model_score, top_features, band_scores, "Input x Gradient Saliency"
    )
    return {
        "method": "Input x Gradient Saliency",
        "top_features": top_features,
        "band_importance": band_scores,
        "explanation_text": summary_text,
    }


def _aggregate_band_importance(feature_names: list[str], abs_vals: np.ndarray) -> list[dict[str, Any]]:
    bands = ["delta", "theta", "alpha", "beta", "gamma"]
    totals = {b: 0.0 for b in bands}
    for name, val in zip(feature_names, abs_vals):
        low = name.lower()
        for b in bands:
            if b in low:
                totals[b] += float(val)
    denom = sum(totals.values()) + 1e-12
    return [
        {"band": b.capitalize(), "contribution_pct": round(100.0 * totals[b] / denom, 1)}
        for b in bands
    ]


def _build_narrative(
    predicted_class: str,
    model_score: float,
    top_features: list[dict[str, Any]],
    band_scores: list[dict[str, Any]],
    method: str,
) -> str:
    top_band = max(band_scores, key=lambda x: x["contribution_pct"])["band"] if band_scores else "Alpha"
    top_feat = top_features[0]["feature"] if top_features else "spectral power"
    return (
        f"Using {method}, the experimental model assigned this recording to the '{predicted_class}' "
        f"research group (model score: {model_score:.3f}, not a clinical probability). "
        f"The strongest attribution came from the {top_band} frequency band and feature '{top_feat}'. "
        f"Feature importance indicates patterns leveraged by the model on this research dataset and "
        f"must not be interpreted as confirmed medical evidence."
    )
