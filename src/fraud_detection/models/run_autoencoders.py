"""Run Phase 9 normal-only autoencoder experiments without reading the test data."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fraud_detection.evaluation.metrics import evaluate_binary_scores
from fraud_detection.features.engineering import get_feature_columns
from fraud_detection.models.autoencoder import (
    EXPERIMENT_SPECS,
    AutoencoderSpec,
    build_autoencoder,
    require_tensorflow,
    specification_metadata,
)
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, REPORT_DIRECTORY

TARGET_COLUMN = "Class"
INTERNAL_NORMAL_VALIDATION_FRACTION = 0.10
PHASE9_INPUT_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
}
PHASE8_REPORT_PATH = REPORT_DIRECTORY / "phase-08-validation-isolation-forests.json"
JSON_REPORT_PATH = REPORT_DIRECTORY / "phase-09-validation-autoencoders.json"
MARKDOWN_REPORT_PATH = REPORT_DIRECTORY / "phase-09-validation-autoencoders.md"


class Phase9InputError(ValueError):
    """Raised when Phase 9 receives a disallowed or malformed data input."""


def load_development_partition(partition_name: str) -> pd.DataFrame:
    """Load only Phase 9's authorised train or validation partition."""
    try:
        filename = PHASE9_INPUT_FILENAMES[partition_name]
    except KeyError as error:
        allowed = ", ".join(PHASE9_INPUT_FILENAMES)
        raise Phase9InputError(
            f"Partition '{partition_name}' is not permitted in Phase 9. Allowed: {allowed}."
        ) from error

    path = PROCESSED_DATA_DIRECTORY / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 5 {partition_name} partition: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise Phase9InputError(f"Phase 5 {partition_name} partition has no {TARGET_COLUMN} column.")
    if frame.empty:
        raise Phase9InputError(f"Phase 5 {partition_name} partition is empty.")
    return frame


def _partition_metadata(frame: pd.DataFrame) -> dict[str, int | float]:
    """Return compact label-aware provenance for an approved development partition."""
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if not labels.isin([0, 1]).all():
        raise Phase9InputError(f"{TARGET_COLUMN} must contain binary labels.")
    fraud_count = int(labels.sum())
    return {
        "row_count": int(len(frame)),
        "fraud_count": fraud_count,
        "legitimate_count": int(len(frame) - fraud_count),
        "fraud_rate": float(fraud_count / len(frame)),
    }


def _xy(frame: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return approved predictors and validated labels without implicit columns."""
    feature_columns = get_feature_columns(feature_set)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise Phase9InputError(f"Partition is missing approved features: {missing}")
    features = frame.loc[:, feature_columns]
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if features.isna().any().any():
        raise Phase9InputError("Phase 9 does not impute missing feature values.")
    if not labels.isin([0, 1]).all():
        raise Phase9InputError(f"{TARGET_COLUMN} must contain binary labels.")
    return features, labels


def split_normal_training_rows(
    features: pd.DataFrame, labels: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split normal train rows for model fitting and early stopping.

    Phase 5 rows are chronological. The later 10% of legitimate training rows
    are held back solely to monitor reconstruction loss during model fitting.
    """
    normal_features = features.loc[labels == 0]
    if len(normal_features) < 3:
        raise Phase9InputError("Normal-only autoencoder training requires at least three rows.")
    model_fit_count = int(len(normal_features) * (1.0 - INTERNAL_NORMAL_VALIDATION_FRACTION))
    if model_fit_count == 0 or model_fit_count == len(normal_features):
        raise Phase9InputError("Internal normal validation split could not be created.")
    return normal_features.iloc[:model_fit_count], normal_features.iloc[model_fit_count:]


def reconstruction_errors(
    model: Any, scaled_features: np.ndarray, batch_size: int
) -> np.ndarray:
    """Return per-transaction reconstruction MSE, where a larger value is riskier."""
    reconstruction = np.asarray(
        model.predict(scaled_features, batch_size=batch_size, verbose=0), dtype=float
    )
    if reconstruction.shape != scaled_features.shape:
        raise Phase9InputError("Autoencoder reconstruction shape does not match input features.")
    return np.mean(np.square(scaled_features - reconstruction), axis=1)


def run_one_experiment(
    specification: AutoencoderSpec,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Fit on normal development rows and evaluate reconstruction error on validation data."""
    train_features, train_labels = _xy(train_frame, specification.feature_set)
    validation_features, validation_labels = _xy(validation_frame, specification.feature_set)
    model_fit_features, early_stopping_features = split_normal_training_rows(
        train_features, train_labels
    )
    scaler = StandardScaler()

    start = time.perf_counter()
    model_fit_matrix = scaler.fit_transform(model_fit_features).astype("float32")
    early_stopping_matrix = scaler.transform(early_stopping_features).astype("float32")
    validation_matrix = scaler.transform(validation_features).astype("float32")
    tensorflow = require_tensorflow()
    tensorflow.keras.backend.clear_session()
    model = build_autoencoder(specification, model_fit_matrix.shape[1])
    early_stopping = tensorflow.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=specification.patience,
        restore_best_weights=True,
    )
    history = model.fit(
        model_fit_matrix,
        model_fit_matrix,
        batch_size=specification.batch_size,
        callbacks=[early_stopping],
        epochs=specification.max_epochs,
        shuffle=True,
        validation_data=(early_stopping_matrix, early_stopping_matrix),
        verbose=0,
    )
    validation_scores = reconstruction_errors(model, validation_matrix, specification.batch_size)
    training_seconds = time.perf_counter() - start
    loss_history = [float(loss) for loss in history.history["loss"]]
    validation_loss_history = [float(loss) for loss in history.history["val_loss"]]
    best_epoch = int(np.argmin(validation_loss_history) + 1)
    result = specification_metadata(specification)
    result["training_seconds"] = round(training_seconds, 3)
    result["model_parameter_count"] = int(model.count_params())
    result["fit_population"] = {
        "model_fit_legitimate_count": int(len(model_fit_features)),
        "early_stopping_legitimate_count": int(len(early_stopping_features)),
        "excluded_train_fraud_count": int(train_labels.sum()),
    }
    result["training_history"] = {
        "epochs_completed": len(loss_history),
        "best_epoch_by_internal_normal_validation_loss": best_epoch,
        "best_internal_normal_validation_loss": min(validation_loss_history),
        "final_training_loss": loss_history[-1],
        "final_internal_normal_validation_loss": validation_loss_history[-1],
    }
    result["validation_metrics"] = evaluate_binary_scores(validation_labels, validation_scores)
    tensorflow.keras.backend.clear_session()
    return result


def _phase8_reference() -> dict[str, Any]:
    """Load the Phase 8 cross-track reference without recomputing its results."""
    if not PHASE8_REPORT_PATH.exists():
        raise FileNotFoundError(f"Phase 8 report is required for comparison: {PHASE8_REPORT_PATH}")
    report = json.loads(PHASE8_REPORT_PATH.read_text(encoding="utf-8"))
    reference = report.get("provisional_phase9_reference")
    if not isinstance(reference, dict):
        raise Phase9InputError("Phase 8 report has no provisional Phase 9 reference record.")
    return reference


def _best_autoencoder(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    """Select an autoencoder with the declared validation-only comparison rule."""
    return max(
        experiments,
        key=lambda experiment: (
            experiment["validation_metrics"]["validation_f1_threshold"]["f1"],
            experiment["validation_metrics"]["pr_auc"],
            experiment["validation_metrics"]["validation_f1_threshold"]["precision"],
        ),
    )


def _provisional_phase10_reference(
    best_autoencoder: dict[str, Any], phase8_reference: dict[str, Any]
) -> dict[str, Any]:
    """Retain the stronger validation reference before Phase 10 selection work."""
    autoencoder_metrics = best_autoencoder["validation_metrics"]["validation_f1_threshold"]
    autoencoder_f1 = float(autoencoder_metrics["f1"])
    current_f1 = float(phase8_reference["validation_f1"])
    if autoencoder_f1 > current_f1:
        return {
            "track": "autoencoder_anomaly_detection",
            "experiment_id": best_autoencoder["experiment_id"],
            "selection_objective": "higher_validation_f1_than_current_reference",
            "validation_f1": autoencoder_f1,
            "validation_threshold": autoencoder_metrics["threshold"],
            "status": "Phase 10 comparison reference only; not a final deployment selection.",
        }
    return {
        "track": phase8_reference["track"],
        "experiment_id": phase8_reference["experiment_id"],
        "selection_objective": "retained_higher_or_equal_validation_f1",
        "validation_f1": current_f1,
        "validation_threshold": phase8_reference["validation_threshold"],
        "best_autoencoder_id": best_autoencoder["experiment_id"],
        "best_autoencoder_validation_f1": autoencoder_f1,
        "status": "Phase 10 comparison reference only; not a final deployment selection.",
    }


def _percentage(value: float) -> str:
    """Format a rate for the compact Markdown comparison table."""
    return f"{value * 100:.2f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Phase 9 validation record."""
    lines = [
        "# Phase 9: Autoencoder Anomaly Detection",
        "",
        "## Scope",
        "",
        "Each autoencoder is fitted only on legitimate rows from the chronological training "
        "partition. The later 10% of those normal rows is held out only for early stopping; "
        "validation is scored once after fitting. The test partition was not read, scored, or "
        "used for model or threshold selection.",
        "",
        "The score is mean squared reconstruction error after scaling with parameters fitted on "
        "earlier normal training rows. Larger errors mean the transaction is more anomalous. "
        "Thresholds are selected by validation-only maximum F1, not by a default model value.",
        "",
        "## Validation comparison",
        "",
        (
            "| Experiment | Bottleneck | Parameters | Epochs | ROC-AUC | PR-AUC | "
            "Default F1 (0.5) | "
            "F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |"
        ),
        (
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |"
        ),
    ]
    for experiment in report["experiments"]:
        metrics = experiment["validation_metrics"]
        selected = metrics["validation_f1_threshold"]
        default = metrics["default_threshold_0_5"]
        architecture = experiment["architecture"]
        history = experiment["training_history"]
        lines.append(
            "| {experiment_id} | {bottleneck} | {parameters:,} | {epochs} | {roc_auc:.4f} | "
            "{pr_auc:.4f} | {default_f1:.4f} | {threshold:.6f} | {f1:.4f} | {precision:.4f} | "
            "{recall:.4f} | {flag_rate} | {seconds:.3f}s |".format(
                experiment_id=experiment["experiment_id"],
                bottleneck=architecture["bottleneck_units"],
                parameters=experiment["model_parameter_count"],
                epochs=history["epochs_completed"],
                roc_auc=metrics["roc_auc"],
                pr_auc=metrics["pr_auc"],
                default_f1=default["f1"],
                threshold=selected["threshold"],
                f1=selected["f1"],
                precision=selected["precision"],
                recall=selected["recall"],
                flag_rate=_percentage(selected["flag_rate"]),
                seconds=experiment["training_seconds"],
            )
        )

    best_autoencoder = report["best_autoencoder"]
    reference = report["provisional_phase10_reference"]
    lines.extend(
        [
            "",
            "## Phase 10 handoff",
            "",
            f"The strongest autoencoder is `{best_autoencoder['experiment_id']}` with validation "
            f"F1 {best_autoencoder['validation_f1']:.4f} at threshold "
            f"{best_autoencoder['validation_threshold']:.6f}. The current cross-track reference is "
            f"`{reference['experiment_id']}` ({reference['track']}, F1 "
            f"{reference['validation_f1']:.4f}). Phase 10 will make the documented final choice "
            "and then perform exactly one untouched-test evaluation; "
            "no test metric is present here.",
            "",
            "## Reproducibility record",
            "",
            (
                f"- Model-fit normal rows: "
                f"{report['fit_population']['model_fit_legitimate_count']:,}; internal normal "
                f"early-stopping rows: "
                f"{report['fit_population']['early_stopping_legitimate_count']:,}; "
                f"train fraud rows excluded: "
                f"{report['fit_population']['excluded_train_fraud_count']:,}."
            ),
            (
                f"- Validation: {report['partitions']['validation']['row_count']:,} rows, "
                f"{report['partitions']['validation']['fraud_count']:,} fraud "
                f"({_percentage(report['partitions']['validation']['fraud_rate'])})."
            ),
            (
                "- Threshold selection: validation-only maximum F1; exact ties prefer higher "
                "precision, then a higher threshold to avoid increasing the review queue without "
                "improving F1."
            ),
            "- The full settings, losses, and confusion counts are in "
            "`reports/phase-09-validation-autoencoders.json`.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist Phase 9 machine- and human-readable validation records."""
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    MARKDOWN_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return JSON_REPORT_PATH, MARKDOWN_REPORT_PATH


def run_autoencoders() -> dict[str, Any]:
    """Execute Phase 9 autoencoder experiments and write validation-only reports."""
    train_frame = load_development_partition("train")
    validation_frame = load_development_partition("validation")
    phase8_reference = _phase8_reference()
    experiments = [
        run_one_experiment(specification, train_frame, validation_frame)
        for specification in EXPERIMENT_SPECS
    ]
    best_experiment = _best_autoencoder(experiments)
    best_metrics = best_experiment["validation_metrics"]["validation_f1_threshold"]
    report: dict[str, Any] = {
        "manifest_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": 9,
        "model_family": "TensorFlow Keras dense autoencoder",
        "training_policy": "fit on legitimate training rows only",
        "internal_normal_validation_fraction": INTERNAL_NORMAL_VALIDATION_FRACTION,
        "input_partitions": {
            "train": f"data/processed/{PHASE9_INPUT_FILENAMES['train']}",
            "validation": f"data/processed/{PHASE9_INPUT_FILENAMES['validation']}",
        },
        "test_partition_policy": (
            "The Phase 5 test data is not an allowed Phase 9 input and was not read, "
            "resampled, scored, or used for selection."
        ),
        "partitions": {
            "train": _partition_metadata(train_frame),
            "validation": _partition_metadata(validation_frame),
        },
        "fit_population": best_experiment["fit_population"],
        "experiments": experiments,
        "best_autoencoder": {
            "experiment_id": best_experiment["experiment_id"],
            "selection_objective": "maximum_validation_f1_then_pr_auc_then_precision",
            "validation_f1": best_metrics["f1"],
            "validation_threshold": best_metrics["threshold"],
        },
        "provisional_phase10_reference": _provisional_phase10_reference(
            best_experiment, phase8_reference
        ),
    }
    write_reports(report)
    return report


if __name__ == "__main__":
    completed_report = run_autoencoders()
    print(f"Wrote {JSON_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {MARKDOWN_REPORT_PATH.relative_to(Path.cwd())}")
    print(
        "Provisional Phase 10 reference: "
        f"{completed_report['provisional_phase10_reference']['experiment_id']}"
    )
