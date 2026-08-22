"""Tests for Phase 9 normal-only autoencoder boundaries and utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.models.autoencoder import (
    EXPERIMENT_SPECS,
    AutoencoderSpec,
    build_autoencoder,
)
from fraud_detection.models.run_autoencoders import (
    Phase9InputError,
    load_development_partition,
    reconstruction_errors,
    split_normal_training_rows,
)


class _IdentityReconstructor:
    """Minimal prediction interface for reconstruction-score unit testing."""

    def predict(self, inputs: np.ndarray, **_: object) -> np.ndarray:
        return inputs.copy()


def test_autoencoder_spec_validates_bottleneck_and_learning_rate() -> None:
    """Invalid configurations fail before TensorFlow needs to allocate model state."""
    with pytest.raises(ValueError, match="bottleneck_units"):
        AutoencoderSpec("invalid", "amount_engineered", 0)
    with pytest.raises(ValueError, match="learning_rate"):
        AutoencoderSpec("invalid", "amount_engineered", 4, learning_rate=0.0)


def test_autoencoder_has_expected_input_and_bottleneck_dimensions() -> None:
    """The optional TensorFlow architecture matches the approved feature contract."""
    pytest.importorskip("tensorflow")
    model = build_autoencoder(EXPERIMENT_SPECS[1], input_dimensions=31)

    assert model.input_shape == (None, 31)
    assert model.get_layer("bottleneck").units == 8
    assert model.output_shape == (None, 31)


def test_reconstruction_error_is_zero_for_identity_reconstruction() -> None:
    """Reconstruction MSE has the documented higher-is-more-anomalous direction."""
    matrix = np.array([[0.0, 1.0], [2.0, 3.0]], dtype="float32")

    errors = reconstruction_errors(_IdentityReconstructor(), matrix, batch_size=2)

    assert errors.tolist() == pytest.approx([0.0, 0.0])


def test_normal_training_rows_are_split_chronologically() -> None:
    """The later normal slice is reserved only for early stopping within train data."""
    features = pd.DataFrame({"feature": range(10)})
    labels = pd.Series([0, 0, 1, 0, 0, 0, 0, 0, 0, 0])

    model_fit, early_stopping = split_normal_training_rows(features, labels)

    assert model_fit["feature"].tolist() == [0, 1, 3, 4, 5, 6, 7, 8]
    assert early_stopping["feature"].tolist() == [9]


def test_test_partition_is_rejected_before_any_read() -> None:
    """Phase 9 has no authorised code path to the untouched test partition."""
    with pytest.raises(Phase9InputError, match="not permitted"):
        load_development_partition("test")
