"""Leakage-aware participant-level splitting (holdout + StratifiedGroupKFold + RQ4 check)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def assert_disjoint_participants(
    train_groups: np.ndarray, eval_groups: np.ndarray
) -> None:
    overlap = set(map(str, train_groups)).intersection(set(map(str, eval_groups)))
    if overlap:
        raise AssertionError(
            f"Participant data leakage detected! Overlapping IDs: {sorted(overlap)[:5]}"
        )


def make_participant_holdout(
    y: np.ndarray,
    groups: np.ndarray,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a stratified participant-level dev/test split with zero participant overlap."""
    n_splits = max(2, int(round(1.0 / max(0.1, test_ratio))))
    unique_groups = np.unique(groups)
    _, grp_idx = np.unique(groups, return_index=True)
    _, class_counts = np.unique(y[grp_idx], return_counts=True)
    n_splits = min(n_splits, len(unique_groups), int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Need at least 2 participants per class for participant holdout split.")

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(cv.split(np.zeros(len(y)), y, groups))
    assert_disjoint_participants(groups[dev_idx], groups[test_idx])
    return dev_idx, test_idx


def make_participant_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    _, grp_idx = np.unique(groups, return_index=True)
    _, class_counts = np.unique(y[grp_idx], return_counts=True)
    effective_splits = min(n_splits, len(unique_groups), int(class_counts.min()))
    if effective_splits < 2:
        raise ValueError("Need at least 2 participants per class for stratified group CV.")

    cv = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, te_idx in cv.split(np.zeros(len(y)), y, groups):
        assert_disjoint_participants(groups[tr_idx], groups[te_idx])
        folds.append((tr_idx, te_idx))
    return folds


def make_segment_leakage_folds(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random segment-level split used ONLY to quantify leakage inflation (RQ4)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def save_split_manifest(
    folds: list[tuple[np.ndarray, np.ndarray]],
    groups: np.ndarray,
    y: np.ndarray,
    output_path: str | Path,
    heldout_test_participants: list[str] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "n_folds": len(folds),
        "heldout_test_participants": sorted(heldout_test_participants or []),
        "folds": [],
    }
    for fold_id, (tr_idx, te_idx) in enumerate(folds):
        tr_parts = sorted(set(map(str, groups[tr_idx])))
        te_parts = sorted(set(map(str, groups[te_idx])))
        assert set(tr_parts).isdisjoint(set(te_parts))
        manifest["folds"].append(
            {
                "fold": fold_id,
                "train_participants": tr_parts,
                "val_participants": te_parts,
            }
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
