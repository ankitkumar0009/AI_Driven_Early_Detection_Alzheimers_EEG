"""Tests for participant-level holdout and StratifiedGroupKFold splits."""

import numpy as np
import pytest

from backend.app.ml.splits import (
    assert_disjoint_participants,
    make_participant_folds,
    make_participant_holdout,
)


def test_participant_holdout_and_folds_zero_overlap() -> None:
    participants = [f"sub-{i:03d}" for i in range(1, 21)]
    groups = np.repeat(participants, 6)
    y = np.repeat(np.array([0] * 10 + [1] * 10), 6)

    dev_idx, test_idx = make_participant_holdout(y, groups, test_ratio=0.2, seed=42)
    assert_disjoint_participants(groups[dev_idx], groups[test_idx])
    assert len(np.unique(y[test_idx])) == 2

    folds = make_participant_folds(y[dev_idx], groups[dev_idx], n_splits=4, seed=42)
    for tr_idx, val_idx in folds:
        assert_disjoint_participants(groups[dev_idx][tr_idx], groups[dev_idx][val_idx])
        assert len(np.unique(y[dev_idx][tr_idx])) == 2
        assert len(np.unique(y[dev_idx][val_idx])) == 2


def test_assert_disjoint_detects_leakage() -> None:
    with pytest.raises(AssertionError, match="Participant data leakage detected"):
        assert_disjoint_participants(
            np.array(["sub-001", "sub-002"]),
            np.array(["sub-002", "sub-003"]),
        )
