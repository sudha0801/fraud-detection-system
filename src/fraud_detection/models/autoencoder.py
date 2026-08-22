"""Normal-only TensorFlow autoencoder configurations for Phase 9."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from fraud_detection.features.engineering import MODEL_FEATURE_SETS, get_feature_columns

HIDDEN_UNITS = 24


class AutoencoderDependencyError(ImportError):
    """Raised when the optional deep-learning runtime is unavailable."""


@dataclass(frozen=True)
class AutoencoderSpec:
    """A small, predeclared normal-only reconstruction model configuration."""

    experiment_id: str
    feature_set: str
    bottleneck_units: int
    learning_rate: float = 0.001
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 5
    random_state: int = 42

    def __post_init__(self) -> None:
        if self.feature_set not in MODEL_FEATURE_SETS:
            available = ", ".join(MODEL_FEATURE_SETS)
            raise ValueError(
                f"Unknown feature set '{self.feature_set}'. Available sets: {available}."
            )
        if self.bottleneck_units < 1:
            raise ValueError("bottleneck_units must be a positive integer.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 0:
            raise ValueError(
                "batch_size, max_epochs, and patience must be non-negative valid values."
            )


EXPERIMENT_SPECS = (
    AutoencoderSpec("ae_normal_b4", "amount_engineered", 4),
    AutoencoderSpec("ae_normal_b8", "amount_engineered", 8),
    AutoencoderSpec("ae_normal_b12", "amount_engineered", 12),
)


def require_tensorflow() -> Any:
    """Load TensorFlow only for Phase 9 execution with a clear setup action on failure."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ModuleNotFoundError as error:
        raise AutoencoderDependencyError(
            "Phase 9 requires the optional deep-learning extra. Install it with "
            '.\\.venv\\Scripts\\python.exe -m pip install -e ".[deep-learning]".'
        ) from error
    return tf


def build_autoencoder(specification: AutoencoderSpec, input_dimensions: int) -> Any:
    """Build an untrained autoencoder with a symmetric single-hidden-layer decoder."""
    if input_dimensions < 1:
        raise ValueError("input_dimensions must be positive.")
    get_feature_columns(specification.feature_set)
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(specification.random_state)

    inputs = tf.keras.Input(shape=(input_dimensions,), name="transaction_features")
    encoded = tf.keras.layers.Dense(HIDDEN_UNITS, activation="relu", name="encoder_hidden")(
        inputs
    )
    bottleneck = tf.keras.layers.Dense(
        specification.bottleneck_units, activation="relu", name="bottleneck"
    )(encoded)
    decoded = tf.keras.layers.Dense(HIDDEN_UNITS, activation="relu", name="decoder_hidden")(
        bottleneck
    )
    outputs = tf.keras.layers.Dense(input_dimensions, activation="linear", name="reconstruction")(
        decoded
    )
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=specification.experiment_id)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=specification.learning_rate),
        loss="mse",
    )
    return model


def specification_metadata(specification: AutoencoderSpec) -> dict[str, object]:
    """Return JSON-ready details for a Phase 9 autoencoder experiment."""
    return {
        "experiment_id": specification.experiment_id,
        "model": "TensorFlow Keras dense autoencoder",
        "feature_set": specification.feature_set,
        "feature_columns": get_feature_columns(specification.feature_set),
        "training_population": "legitimate_train_rows_only",
        "architecture": {
            "input_dimensions": len(get_feature_columns(specification.feature_set)),
            "encoder_hidden_units": HIDDEN_UNITS,
            "bottleneck_units": specification.bottleneck_units,
            "decoder_hidden_units": HIDDEN_UNITS,
            "output_activation": "linear",
            "hidden_activation": "relu",
        },
        "training_hyperparameters": {
            "optimizer": "Adam",
            "learning_rate": specification.learning_rate,
            "batch_size": specification.batch_size,
            "max_epochs": specification.max_epochs,
            "early_stopping_patience": specification.patience,
            "random_state": specification.random_state,
            "loss": "mean_squared_error",
        },
        "preprocessing": {
            "scaler": "StandardScaler fitted on earlier legitimate model-fit rows only",
            "missing_value_imputation": "not required after Phase 4 validation",
        },
        "score_direction": "reconstruction_mse; higher is more anomalous/riskier",
    }
