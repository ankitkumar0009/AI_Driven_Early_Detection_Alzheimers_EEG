"""Unified inference, preprocessing, feature extraction, and SHAP explainability service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from backend.app.deep_learning.models import build_dl_model
from backend.app.deep_learning.trainer import standardize_epochs
from backend.app.feature_extraction.extractor import (
    extract_features_batch,
    summarize_features_for_ui,
)
from backend.app.preprocessing.loader import validate_recording
from backend.app.preprocessing.pipeline import preprocess_file
from backend.app.services.explainability import (
    explain_classical_prediction,
    explain_dl_prediction,
)
from backend.app.utils.config import MODELS_DIR, RESEARCH_NOTICE, load_all_configs


class EEGPlatformService:
    """Handles recording preprocessing, feature summaries, prediction, and explainability."""

    def __init__(self, bundle_path: str | Path = MODELS_DIR / "model_bundle.joblib") -> None:
        self.bundle_path = Path(bundle_path)
        self.bundle: dict[str, Any] | None = (
            joblib.load(self.bundle_path) if self.bundle_path.exists() else None
        )

    def reload(self) -> None:
        self.bundle = (
            joblib.load(self.bundle_path) if self.bundle_path.exists() else None
        )

    def available_models(self) -> list[str]:
        if not self.bundle:
            return []
        names = list(self.bundle.get("classical_estimators", {}).keys())
        names.extend(self.bundle.get("dl_checkpoints", {}).keys())
        return names

    def preprocess_only(
        self, file_path: str | Path, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        configs = load_all_configs()
        cfg = self.bundle["preprocessing_config"] if self.bundle else configs["preprocessing"]
        cfg = json_deep_copy(cfg)
        if overrides:
            if overrides.get("l_freq") is not None:
                cfg["bandpass"]["l_freq"] = float(overrides["l_freq"])
            if overrides.get("h_freq") is not None:
                cfg["bandpass"]["h_freq"] = float(overrides["h_freq"])
            if overrides.get("notch_enabled") is not None:
                cfg["notch"]["enabled"] = bool(overrides["notch_enabled"])
            if overrides.get("notch_freq") is not None:
                cfg["notch"]["freqs"] = [float(overrides["notch_freq"])]
            if overrides.get("epoch_length_s") is not None:
                cfg["epoch"]["length_s"] = float(overrides["epoch_length_s"])
            if overrides.get("peak_to_peak_uv") is not None:
                cfg["artifact"]["peak_to_peak_uv"] = float(overrides["peak_to_peak_uv"])

        val = validate_recording(file_path, cfg)
        if not val["valid"]:
            raise ValueError("; ".join(val["errors"]))

        epochs, qc, traces, _ = preprocess_file(file_path, cfg)
        if len(epochs) == 0:
            raise ValueError("All epochs were rejected by artifact quality filters.")

        return {
            "qc": qc,
            "traces": traces,
            "validation": val,
            "notice": RESEARCH_NOTICE,
        }

    def extract_features_only(self, file_path: str | Path) -> dict[str, Any]:
        configs = load_all_configs()
        preproc_cfg = self.bundle["preprocessing_config"] if self.bundle else configs["preprocessing"]
        feat_cfg = self.bundle["features_config"] if self.bundle else configs["features"]

        val = validate_recording(file_path, preproc_cfg)
        if not val["valid"]:
            raise ValueError("; ".join(val["errors"]))

        epochs, qc, _, _ = preprocess_file(file_path, preproc_cfg)
        if len(epochs) == 0:
            raise ValueError("All epochs were rejected by artifact quality filters.")

        summary = summarize_features_for_ui(
            epochs, float(qc["sfreq"]), qc["channels"], feat_cfg
        )
        summary.pop("feature_vector", None)
        summary.pop("feature_names", None)
        return {
            "qc": qc,
            **summary,
            "notice": RESEARCH_NOTICE,
        }

    def predict_and_explain(
        self, file_path: str | Path, model_name: str | None = None
    ) -> dict[str, Any]:
        if self.bundle is None:
            raise RuntimeError("No trained model bundle found. Train models first.")

        preproc_cfg = self.bundle["preprocessing_config"]
        feat_cfg = self.bundle["features_config"]
        val = validate_recording(file_path, preproc_cfg)
        if not val["valid"]:
            raise ValueError("; ".join(val["errors"]))

        epochs, qc, traces, _ = preprocess_file(file_path, preproc_cfg)
        if len(epochs) == 0:
            raise ValueError("All epochs were rejected by artifact quality filters.")

        chosen_model = (
            model_name
            if model_name and model_name != "auto" and model_name in self.available_models()
            else self.bundle["model_name"]
        )
        classes: list[str] = self.bundle["classes"]
        pos_class: str = self.bundle["positive_class"]
        pos_idx = classes.index(pos_class) if pos_class in classes else 1
        agg_rule: str = self.bundle["aggregation_rule"]
        threshold: float = float(self.bundle["decision_threshold"])

        feat_ui = summarize_features_for_ui(
            epochs, float(self.bundle["sfreq"]), self.bundle["channel_names"], feat_cfg
        )

        if chosen_model in self.bundle.get("dl_checkpoints", {}):
            ckpt_path = self.bundle_path.parent / self.bundle["dl_checkpoints"][chosen_model]
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = build_dl_model(
                arch=ckpt["arch"],
                n_ch=int(ckpt["n_ch"]),
                n_classes=int(ckpt["n_classes"]),
                dropout=float(ckpt["dropout"]),
            )
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            norm_ep = standardize_epochs(epochs, ckpt["channel_mean"], ckpt["channel_std"])
            with torch.no_grad():
                epoch_probs = torch.softmax(net(torch.from_numpy(norm_ep)), dim=-1).numpy()

            agg_probs = epoch_probs.mean(axis=0)
            pred_idx = pos_idx if (len(classes) == 2 and agg_probs[pos_idx] >= threshold) else int(np.argmax(agg_probs))
            explainability = explain_dl_prediction(
                net,
                norm_ep,
                self.bundle["channel_names"],
                float(self.bundle["sfreq"]),
                pos_idx,
                classes[pred_idx],
                float(agg_probs[pos_idx]),
            )
            calibrated_confidence = None
        else:
            est = self.bundle["classical_estimators"][chosen_model]
            X_feat, feat_names = extract_features_batch(
                epochs, float(self.bundle["sfreq"]), self.bundle["channel_names"], feat_cfg
            )
            epoch_probs = est.predict_proba(X_feat)
            agg_probs = epoch_probs.mean(axis=0)
            pred_idx = pos_idx if (len(classes) == 2 and agg_probs[pos_idx] >= threshold) else int(np.argmax(agg_probs))
            explainability = explain_classical_prediction(
                est,
                X_feat,
                self.bundle["shap_background"],
                feat_names,
                pos_idx,
                classes[pred_idx],
                float(agg_probs[pos_idx]),
            )
            # Only SVM_RBF uses CalibratedClassifierCV explicitly
            calibrated_confidence = round(float(agg_probs.max()), 4) if chosen_model == "SVM_RBF" else None

        feat_ui.pop("feature_vector", None)
        feat_ui.pop("feature_names", None)

        return {
            "model_used": chosen_model,
            "model_version": self.bundle["model_version"],
            "preprocessing_config_hash": self.bundle["preprocessing_config_hash"],
            "n_epochs_used": int(len(epochs)),
            "aggregation": agg_rule,
            "output": {
                "predicted_class": classes[pred_idx],
                "predicted_group_label": (
                    "Alzheimer's Disease Research Group"
                    if classes[pred_idx] == "AD"
                    else "Cognitively Healthy Control Research Group"
                ),
                "model_score": round(float(agg_probs[pos_idx]), 4),
                "calibrated_confidence": calibrated_confidence,
                "class_scores": {
                    cls_name: round(float(agg_probs[i]), 4) for i, cls_name in enumerate(classes)
                },
            },
            "per_epoch_scores": [round(float(p[pos_idx]), 4) for p in epoch_probs],
            "qc": qc,
            "traces": traces,
            "features": feat_ui,
            "explainability": explainability,
            "limitations": [
                "Experimental research output only; not a confirmed medical diagnosis.",
                "Retrospective EEG classification does not prove pre-symptomatic early detection.",
                "Scores may be affected by artifacts, age, medication, or device differences.",
            ],
            "notice": RESEARCH_NOTICE,
            "warnings": val.get("warnings", []),
        }


def json_deep_copy(obj: dict[str, Any]) -> dict[str, Any]:
    import json
    return json.loads(json.dumps(obj))
