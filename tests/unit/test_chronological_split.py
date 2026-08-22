"""Tests for the frozen Phase 5 chronological split contract."""

from __future__ import annotations

import pandas as pd

from fraud_detection.data.split import ChronologicalSplitConfig, chronological_holdout


def test_shared_boundary_timestamps_are_assigned_to_later_partition() -> None:
    """No elapsed timestamp can leak across a fitted/evaluation split boundary."""
    frame = pd.DataFrame(
        {
            "Time": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0],
            "Class": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    config = ChronologicalSplitConfig(train_fraction=0.5, validation_fraction=0.3)

    partitions, manifest = chronological_holdout(frame, config)

    assert [len(partitions[name]) for name in ("train", "validation", "test")] == [5, 2, 3]
    assert partitions["train"]["Time"].max() < partitions["validation"]["Time"].min()
    assert partitions["validation"]["Time"].max() < partitions["test"]["Time"].min()
    assert manifest["actual_row_cut_indices"] == {
        "train_end_exclusive": 5,
        "validation_end_exclusive": 7,
    }
    assert manifest["split_before_feature_engineering"] is True
