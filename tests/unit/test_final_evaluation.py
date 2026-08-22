"""Tests for Phase 10 selection and one-time test-access boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraud_detection.models.final_evaluation import (
    FinalEvaluationSafetyError,
    assert_test_access_is_available,
    load_phase10_partition,
)


def test_test_partition_requires_the_explicit_final_evaluation_path() -> None:
    """Unit tests and routine helpers cannot accidentally open held-out test data."""
    with pytest.raises(FinalEvaluationSafetyError, match="explicit final-test confirmation"):
        load_phase10_partition("test")


def test_test_access_ledger_prevents_a_second_attempt(tmp_path: Path) -> None:
    """An existing ledger blocks reuse before any test rows can be loaded."""
    guard_path = tmp_path / "test-access-ledger.json"
    guard_path.write_text("{}", encoding="utf-8")

    with pytest.raises(FinalEvaluationSafetyError, match="already exists"):
        assert_test_access_is_available(guard_path)
