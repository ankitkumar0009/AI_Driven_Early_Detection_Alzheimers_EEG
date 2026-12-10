"""End-to-end leakage-aware ML & Deep Learning training and evaluation pipeline."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from backend.app.deep_learning.trainer import standardize_epochs, train_dl_fold
from backend.app.feature_extraction.extractor import (
    CorrelationVarianceFilter,
    extract_features_batch,
)
from backend.app.ml.metrics import (
    aggregate_participant_predictions,
    compute_classification_metrics,
    participant_bootstrap_ci,
)
from backend.app.ml.splits import (
    assert_disjoint_participants,
    make_participant_folds,
    make_participant_holdout,
    make_segment_leakage_folds,
    save_split_manifest,
)
from backend.app.utils.config import (
    EXPERIMENTS_DIR,
    INTERIM_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
    config_hash,
    load_all_configs,
)


def _build_classical_estimator(
    name: str, exp_cfg: dict[str, Any], feat_cfg: dict[str, Any], seed: int
) -> BaseEstimator:
    sel_cfg = feat_cfg.get("selection", {})
    scaler = RobustScaler() if sel_cfg.get("scaler", "robust") == "robust" else StandardScaler()
    filt = CorrelationVarianceFilter(
        min_var=float(sel_cfg.get("drop_near_constant_var", 1e-8)),
        max_corr=float(sel_cfg.get("correlation_threshold", 0.98)),
    )

    if name == "MajorityBaseline":
        return DummyClassifier(strategy="most_frequent")
    if name == "LogisticRegression":
        lr_cfg = exp_cfg["classical_models"]["logistic_regression"]
        return Pipeline(
            [
                ("filter", filt),
                ("scaler", scaler),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight=lr_cfg.get("class_weight", "balanced"),
                        max_iter=int(lr_cfg.get("max_iter", 2000)),
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "RandomForest":
        rf_cfg = exp_cfg["classical_models"]["random_forest"]
        return Pipeline(
            [
                ("filter", filt),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=int(rf_cfg.get("n_estimators", 200)),
                        max_depth=rf_cfg.get("max_depth", 10),
                        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 3)),
                        class_weight=rf_cfg.get("class_weight", "balanced"),
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "SVM_RBF":
        svm_cfg = exp_cfg["classical_models"]["svm_rbf"]
        return Pipeline(
            [
                ("filter", filt),
                ("scaler", scaler),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            C=1.0,
                            kernel="rbf",
                            gamma=svm_cfg.get("gamma", "scale"),
                            class_weight=svm_cfg.get("class_weight", "balanced"),
                            random_state=seed,
                        ),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        )
    if name == "GradientBoosting":
        return Pipeline(
            [
                ("filter", filt),
                ("scaler", scaler),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=120,
                        learning_rate=0.06,
                        max_depth=5,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown classical estimator: {name}")


def run_training_pipeline(
    interim_dir: str | Path = INTERIM_DIR,
    models_dir: str | Path = MODELS_DIR,
    reports_dir: str | Path = REPORTS_DIR,
    experiments_dir: str | Path = EXPERIMENTS_DIR,
    splits_dir: str | Path = SPLITS_DIR,
    include_deep_learning: bool = True,
    dl_epochs: int | None = None,
    n_splits_override: int | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Train & benchmark ML + Deep Learning models with participant-level validation & held-out test."""
    configs = load_all_configs()
    preproc_cfg = configs["preprocessing"]
    feat_cfg = configs["features"]
    exp_cfg = configs["model_experiment"]

    seed = int(seed_override if seed_override is not None else exp_cfg["splits"].get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    interim_path = Path(interim_dir)
    npz = np.load(interim_path / "epochs.npz")
    epochs = npz["epochs"]
    sfreq = float(npz["sfreq"][0])
    preproc_digest = str(npz["config_hash"][0])
    meta_df = pd.read_csv(interim_path / "metadata.csv")

    task_cfg = exp_cfg["task"]
    classes = list(task_cfg["classes"])
    positive_class = str(task_cfg.get("positive_class", "AD"))
    agg_rule = str(task_cfg.get("aggregation_rule", "mean_probability"))
    threshold = float(task_cfg.get("decision_threshold", 0.5))

    mask = meta_df["Group"].isin(classes).values
    epochs = epochs[mask]
    meta_df = meta_df.loc[mask].reset_index(drop=True)
    if len(meta_df) == 0:
        raise ValueError(f"No epochs found matching configured classes: {classes}")

    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = meta_df["Group"].map(label_to_idx).to_numpy(dtype=int)
    groups = meta_df["participant_id"].astype(str).to_numpy()
    channel_names = preproc_cfg["dataset"]["expected_channels"]

    X_feat, feat_names = extract_features_batch(epochs, sfreq, channel_names, feat_cfg)

    # Separate held-out participant test set (20% participants) before CV on dev participants
    dev_idx, test_idx = make_participant_holdout(y, groups, test_ratio=0.2, seed=seed)
    assert_disjoint_participants(groups[dev_idx], groups[test_idx])

    X_dev, y_dev, g_dev, ep_dev = X_feat[dev_idx], y[dev_idx], groups[dev_idx], epochs[dev_idx]
    X_test, y_test, g_test, ep_test = X_feat[test_idx], y[test_idx], groups[test_idx], epochs[test_idx]

    n_splits = int(n_splits_override or exp_cfg["splits"].get("n_splits", 5))
    folds = make_participant_folds(y_dev, g_dev, n_splits=n_splits, seed=seed)
    heldout_pids = sorted(set(map(str, g_test)))
    split_id = f"holdout20_sgkf{len(folds)}_seed{seed}"
    save_split_manifest(
        folds,
        g_dev,
        y_dev,
        Path(splits_dir) / f"{split_id}.json",
        heldout_test_participants=heldout_pids,
    )

    classical_names = [
        "MajorityBaseline",
        "LogisticRegression",
        "RandomForest",
        "SVM_RBF",
        "GradientBoosting",
    ]
    model_results: dict[str, Any] = {}
    trained_classical: dict[str, BaseEstimator] = {}
    dl_histories: dict[str, list[dict[str, float]]] = {}

    for name in classical_names:
        oof_probs = np.zeros((len(y_dev), len(classes)), dtype=float)
        for tr_idx, val_idx in folds:
            assert_disjoint_participants(g_dev[tr_idx], g_dev[val_idx])
            est = _build_classical_estimator(name, exp_cfg, feat_cfg, seed)
            if name == "LogisticRegression" and len(np.unique(g_dev[tr_idx])) >= 3:
                inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                c_grid = exp_cfg["classical_models"]["logistic_regression"]["C_grid"]
                search = GridSearchCV(
                    est, param_grid={"clf__C": c_grid}, cv=inner_cv, scoring="balanced_accuracy"
                )
                search.fit(X_dev[tr_idx], y_dev[tr_idx], groups=g_dev[tr_idx])
                est = search.best_estimator_
            else:
                est.fit(X_dev[tr_idx], y_dev[tr_idx])
            oof_probs[val_idx] = est.predict_proba(X_dev[val_idx])

        s_true, s_pred, s_prob, _ = aggregate_participant_predictions(
            oof_probs, g_dev, y_dev, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
        )
        cv_metrics = compute_classification_metrics(s_true, s_pred, s_prob, classes, positive_class)
        boot_ci = participant_bootstrap_ci(s_true, s_pred, s_prob, classes, positive_class, seed=seed)

        # Fit on all dev participants and evaluate once on isolated held-out test participants
        dev_est = _build_classical_estimator(name, exp_cfg, feat_cfg, seed)
        dev_est.fit(X_dev, y_dev)
        test_epoch_probs = dev_est.predict_proba(X_test)
        ts_true, ts_pred, ts_prob, _ = aggregate_participant_predictions(
            test_epoch_probs, g_test, y_test, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
        )
        test_metrics = compute_classification_metrics(ts_true, ts_pred, ts_prob, classes, positive_class)

        model_results[name] = {
            "family": "classical",
            "metrics": cv_metrics,
            "test_metrics": test_metrics,
            "bootstrap_ci": boot_ci,
        }
        trained_classical[name] = dev_est
        print(
            f"[train] {name}: CV BalAcc={cv_metrics['balanced_accuracy']:.3f}, "
            f"Test BalAcc={test_metrics['balanced_accuracy']:.3f}",
            flush=True,
        )

    # Deep Learning Models: 1D CNN & CNN-LSTM
    dl_cfg = dict(exp_cfg.get("cnn", {}))
    if dl_epochs is not None:
        dl_cfg["epochs"] = int(dl_epochs)
    elif len(y_dev) > 2000:
        dl_cfg["epochs"] = min(int(dl_cfg.get("epochs", 15)), 10)
        dl_cfg["patience"] = min(int(dl_cfg.get("patience", 5)), 4)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    dl_checkpoints: dict[str, str] = {}

    if include_deep_learning and dl_cfg.get("enabled", True):
        for arch in ("SmallEEGCNN", "CNN_LSTM"):
            dl_oof = np.zeros((len(y_dev), len(classes)), dtype=float)
            last_hist: list[dict[str, float]] = []
            for fold_i, (tr_idx, val_idx) in enumerate(folds):
                assert_disjoint_participants(g_dev[tr_idx], g_dev[val_idx])
                probs, _, _, _, hist = train_dl_fold(
                    arch=arch,
                    X_train=ep_dev[tr_idx],
                    y_train=y_dev[tr_idx],
                    groups_train=g_dev[tr_idx],
                    X_eval=ep_dev[val_idx],
                    n_classes=len(classes),
                    dl_cfg=dl_cfg,
                    seed=seed + fold_i,
                )
                dl_oof[val_idx] = probs
                last_hist = hist

            s_true, s_pred, s_prob, _ = aggregate_participant_predictions(
                dl_oof, g_dev, y_dev, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
            )
            cv_metrics = compute_classification_metrics(s_true, s_pred, s_prob, classes, positive_class)
            boot_ci = participant_bootstrap_ci(s_true, s_pred, s_prob, classes, positive_class, seed=seed)

            # Final dev fit + isolated held-out test evaluation
            test_probs, trained_net, ch_mean, ch_std, dev_hist = train_dl_fold(
                arch=arch,
                X_train=ep_dev,
                y_train=y_dev,
                groups_train=g_dev,
                X_eval=ep_test,
                n_classes=len(classes),
                dl_cfg=dl_cfg,
                seed=seed,
            )
            ts_true, ts_pred, ts_prob, _ = aggregate_participant_predictions(
                test_probs, g_test, y_test, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
            )
            test_metrics = compute_classification_metrics(ts_true, ts_pred, ts_prob, classes, positive_class)

            ckpt_name = f"{arch.lower()}_checkpoint.pt"
            torch.save(
                {
                    "arch": arch,
                    "state_dict": trained_net.state_dict(),
                    "n_ch": ep_dev.shape[1],
                    "n_classes": len(classes),
                    "dropout": float(dl_cfg.get("dropout", 0.5)),
                    "channel_mean": ch_mean,
                    "channel_std": ch_std,
                },
                models_path / ckpt_name,
            )
            dl_checkpoints[arch] = ckpt_name
            dl_histories[arch] = dev_hist or last_hist

            model_results[arch] = {
                "family": "deep_learning",
                "metrics": cv_metrics,
                "test_metrics": test_metrics,
                "bootstrap_ci": boot_ci,
            }
            print(
                f"[train] {arch}: CV BalAcc={cv_metrics['balanced_accuracy']:.3f}, "
                f"Test BalAcc={test_metrics['balanced_accuracy']:.3f}",
                flush=True,
            )

    # RQ4: Segment-level random split vs participant-level split comparison
    seg_folds = make_segment_leakage_folds(y_dev, n_splits=len(folds), seed=seed)
    seg_probs = np.zeros((len(y_dev), len(classes)), dtype=float)
    for tr_idx, val_idx in seg_folds:
        est = _build_classical_estimator("LogisticRegression", exp_cfg, feat_cfg, seed)
        est.fit(X_dev[tr_idx], y_dev[tr_idx])
        seg_probs[val_idx] = est.predict_proba(X_dev[val_idx])
    seg_pred = np.argmax(seg_probs, axis=1)
    seg_metrics = compute_classification_metrics(y_dev, seg_pred, seg_probs, classes, positive_class)
    part_bal = model_results["LogisticRegression"]["metrics"]["balanced_accuracy"]
    rq4_comparison = {
        "participant_level_balanced_acc": round(part_bal, 4),
        "segment_level_balanced_acc": round(seg_metrics["balanced_accuracy"], 4),
        "inflation_gap": round(seg_metrics["balanced_accuracy"] - part_bal, 4),
    }

    # Sanity checks (label permutation + metadata-only confound check)
    rng = np.random.default_rng(seed)
    dev_pids = np.unique(g_dev)
    pid_labels = {pid: y_dev[g_dev == pid][0] for pid in dev_pids}
    shuffled = rng.permutation([pid_labels[p] for p in dev_pids])
    shuffled_map = dict(zip(dev_pids, shuffled))
    y_perm = np.array([shuffled_map[p] for p in g_dev], dtype=int)
    perm_probs = np.zeros((len(y_dev), len(classes)), dtype=float)
    for tr_idx, val_idx in folds:
        est = _build_classical_estimator("LogisticRegression", exp_cfg, feat_cfg, seed)
        est.fit(X_dev[tr_idx], y_perm[tr_idx])
        perm_probs[val_idx] = est.predict_proba(X_dev[val_idx])
    p_true, p_pred, p_prob, _ = aggregate_participant_predictions(
        perm_probs, g_dev, y_perm, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
    )
    perm_bal = compute_classification_metrics(p_true, p_pred, p_prob, classes, positive_class)["balanced_accuracy"]

    meta_bal = None
    dev_meta = meta_df.iloc[dev_idx]
    if {"Age", "Gender"}.issubset(dev_meta.columns) and not dev_meta["Age"].isna().all():
        sex_num = (dev_meta["Gender"].astype(str).str.upper() == "M").astype(float)
        X_meta = np.column_stack(
            [dev_meta["Age"].fillna(dev_meta["Age"].median()).to_numpy(), sex_num.to_numpy()]
        )
        meta_probs = np.zeros((len(y_dev), len(classes)), dtype=float)
        for tr_idx, val_idx in folds:
            clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
            clf.fit(X_meta[tr_idx], y_dev[tr_idx])
            meta_probs[val_idx] = clf.predict_proba(X_meta[val_idx])
        m_true, m_pred, m_prob, _ = aggregate_participant_predictions(
            meta_probs, g_dev, y_dev, classes, rule=agg_rule, threshold=threshold, positive_class=positive_class
        )
        meta_bal = round(
            compute_classification_metrics(m_true, m_pred, m_prob, classes, positive_class)["balanced_accuracy"],
            4,
        )

    sanity_checks = {
        "label_permutation_balanced_acc": round(perm_bal, 4),
        "metadata_only_balanced_acc": meta_bal,
    }

    # Select best model by participant-level CV balanced accuracy (never by test set!)
    candidates = [m for m in model_results if m != "MajorityBaseline"]
    selected_model = max(
        candidates,
        key=lambda m: (
            model_results[m]["metrics"]["balanced_accuracy"],
            model_results[m]["metrics"]["f1"],
        ),
    )

    # Save unified deployable bundle containing all trained models + background stats for SHAP
    bg_sample = X_dev[rng.choice(len(X_dev), size=min(40, len(X_dev)), replace=False)]
    model_version = f"{selected_model}-v2-{preproc_digest[:6]}"
    bundle = {
        "model_name": selected_model,
        "model_version": model_version,
        "classes": classes,
        "positive_class": positive_class,
        "aggregation_rule": agg_rule,
        "decision_threshold": threshold,
        "preprocessing_config": preproc_cfg,
        "preprocessing_config_hash": preproc_digest,
        "features_config": feat_cfg,
        "feature_names": feat_names,
        "sfreq": sfreq,
        "channel_names": channel_names,
        "classical_estimators": trained_classical,
        "dl_checkpoints": dl_checkpoints,
        "shap_background": bg_sample.astype(np.float32),
    }
    joblib.dump(bundle, models_path / "model_bundle.joblib")

    dataset_src = (
        "SYNTHETIC_DEMO_ONLY"
        if any("syn" in p for p in np.unique(groups))
        else preproc_cfg["dataset"]["name"]
    )
    part_counts = meta_df.drop_duplicates("participant_id")["Group"].value_counts().to_dict()
    exp_id = f"EXP-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    results = {
        "experiment_id": exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_src,
        "preproc_config_hash": preproc_digest,
        "split_strategy": split_id,
        "classes": classes,
        "positive_class": positive_class,
        "aggregation_rule": agg_rule,
        "n_participants": int(meta_df["participant_id"].nunique()),
        "n_dev_participants": int(len(dev_pids)),
        "n_test_participants": int(len(heldout_pids)),
        "participant_class_counts": part_counts,
        "n_epochs": int(len(y)),
        "selected_model": selected_model,
        "model_version": model_version,
        "models": model_results,
        "dl_histories": dl_histories,
        "rq4_leakage_comparison": rq4_comparison,
        "sanity_checks": sanity_checks,
    }

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    (reports_path / "evaluation_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Save structured experiment log
    exp_path = Path(experiments_dir)
    exp_path.mkdir(parents=True, exist_ok=True)
    log_json = exp_path / "experiment_log.json"
    existing = json.loads(log_json.read_text(encoding="utf-8")) if log_json.exists() else []
    for m_name, m_info in model_results.items():
        existing.append(
            {
                "experiment_id": f"{exp_id}-{m_name}",
                "timestamp_utc": results["timestamp_utc"],
                "dataset_version": dataset_src,
                "preproc_config_hash": preproc_digest,
                "split_id": split_id,
                "model": m_name,
                "seed": seed,
                "metrics_val": {
                    "accuracy": round(m_info["metrics"]["accuracy"], 4),
                    "balanced_accuracy": round(m_info["metrics"]["balanced_accuracy"], 4),
                    "f1": round(m_info["metrics"]["f1"], 4),
                    "roc_auc": m_info["metrics"]["roc_auc"],
                },
                "metrics_test": {
                    "balanced_accuracy": round(m_info["test_metrics"]["balanced_accuracy"], 4),
                    "f1": round(m_info["test_metrics"]["f1"], 4),
                },
                "notes": "Selected" if m_name == selected_model else "Candidate",
            }
        )
    log_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    csv_path = exp_path / "experiment_log.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "experiment_id",
            "timestamp_utc",
            "dataset_version",
            "preproc_config_hash",
            "split_id",
            "model",
            "seed",
            "metrics_val",
            "metrics_test",
            "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in existing:
            writer.writerow(
                {
                    **row,
                    "metrics_val": json.dumps(row["metrics_val"]),
                    "metrics_test": json.dumps(row["metrics_test"]),
                }
            )

    return results
