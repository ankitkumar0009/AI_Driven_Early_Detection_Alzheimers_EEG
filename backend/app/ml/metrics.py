"""Participant-level aggregation, clinical metrics, ROC curves, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def aggregate_participant_predictions(
    epoch_probs: np.ndarray,
    participant_ids: np.ndarray,
    true_labels: np.ndarray,
    classes: list[str],
    rule: str = "mean_probability",
    threshold: float = 0.5,
    positive_class: str = "AD",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    unique_pids = []
    seen = set()
    for pid in participant_ids:
        s_pid = str(pid)
        if s_pid not in seen:
            seen.add(s_pid)
            unique_pids.append(s_pid)

    pos_idx = classes.index(positive_class) if positive_class in classes else 1
    subj_probs, subj_true, subj_pred = [], [], []

    for pid in unique_pids:
        mask = np.asarray(participant_ids, dtype=str) == pid
        p_epochs = epoch_probs[mask]
        subj_true.append(int(true_labels[mask][0]))

        if rule == "majority_vote":
            preds = np.argmax(p_epochs, axis=1)
            counts = np.bincount(preds, minlength=len(classes))
            agg_prob = counts / max(1, counts.sum())
            pred_cls = int(np.argmax(counts))
        elif rule == "median_probability":
            agg_prob = np.median(p_epochs, axis=0)
            agg_prob = agg_prob / max(1e-12, agg_prob.sum())
            pred_cls = pos_idx if (len(classes) == 2 and agg_prob[pos_idx] >= threshold) else int(np.argmax(agg_prob))
        else:
            agg_prob = p_epochs.mean(axis=0)
            pred_cls = pos_idx if (len(classes) == 2 and agg_prob[pos_idx] >= threshold) else int(np.argmax(agg_prob))

        subj_probs.append(agg_prob)
        subj_pred.append(pred_cls)

    return (
        np.asarray(subj_true, dtype=int),
        np.asarray(subj_pred, dtype=int),
        np.asarray(subj_probs, dtype=float),
        unique_pids,
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    positive_class: str = "AD",
) -> dict[str, Any]:
    n_classes = len(classes)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cls_report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "roc_curve": [],
    }

    if n_classes == 2 and positive_class in classes:
        pos_idx = classes.index(positive_class)
        neg_idx = 1 - pos_idx
        tp = int(cm[pos_idx, pos_idx])
        fn = int(cm[pos_idx, neg_idx])
        fp = int(cm[neg_idx, pos_idx])
        tn = int(cm[neg_idx, neg_idx])

        metrics["precision"] = float(tp / max(1, tp + fp))
        metrics["recall_sensitivity"] = float(tp / max(1, tp + fn))
        metrics["specificity"] = float(tn / max(1, tn + fp))
        metrics["f1"] = float(f1_score(y_true, y_pred, pos_label=pos_idx, zero_division=0))

        y_bin = (y_true == pos_idx).astype(int)
        pos_scores = y_prob[:, pos_idx]
        if len(np.unique(y_bin)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_bin, pos_scores))
            metrics["pr_auc"] = float(average_precision_score(y_bin, pos_scores))
            fpr, tpr, _ = roc_curve(y_bin, pos_scores)
            metrics["roc_curve"] = [
                {"fpr": round(float(x), 4), "tpr": round(float(y), 4)}
                for x, y in zip(fpr, tpr)
            ]
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
        metrics["brier_score"] = float(brier_score_loss(y_bin, pos_scores))
    else:
        metrics["precision"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["recall_sensitivity"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["specificity"] = None
        metrics["f1"] = metrics["macro_f1"]
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["brier_score"] = None

    return metrics


def participant_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
    positive_class: str = "AD",
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    bal_accs, f1s, sens_list, spec_list = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_prob[idx], classes, positive_class)
        bal_accs.append(m["balanced_accuracy"])
        f1s.append(m["f1"])
        sens_list.append(m["recall_sensitivity"])
        if m["specificity"] is not None:
            spec_list.append(m["specificity"])

    def _ci(arr: list[float]) -> tuple[float, float]:
        if not arr:
            return (0.0, 0.0)
        return (round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4))

    return {
        "balanced_accuracy_ci95": _ci(bal_accs),
        "f1_ci95": _ci(f1s),
        "sensitivity_ci95": _ci(sens_list),
        "specificity_ci95": _ci(spec_list),
    }
