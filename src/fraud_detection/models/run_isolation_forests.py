"""Run Phase 8 Isolation Forest experiments without accessing the test partition."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from fraud_detection.evaluation.metrics import evaluate_binary_scores
from fraud_detection.features.engineering import get_feature_columns
from fraud_detection.models.isolation_forest import (
    EXPERIMENT_SPECS,
    IsolationForestSpec,
    build_isolation_forest_pipeline,
    specification_metadata,
)
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, REPORT_DIRECTORY

TARGET_COLUMN = "Class"
PHASE8_INPUT_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
}
PHASE7_REPORT_PATH = REPORT_DIRECTORY / "phase-07-validation-random-forests.json"
JSON_REPORT_PATH = REPORT_DIRECTORY / "phase-08-validation-isolation-forests.json"
MARKDOWN_REPORT_PATH = REPORT_DIRECTORY / "phase-08-validation-isolation-forests.md"


class Phase8InputError(ValueError):
    """Raised when Phase 8 is asked to use a disallowed or invalid input."""


def load_development_partition(partition_name: str) -> pd.DataFrame:
    """Load only authorised development partitions; test is deliberately absent."""
    try:
        filename = PHASE8_INPUT_FILENAMES[partition_name]
    except KeyError as error:
        allowed = ", ".join(PHASE8_INPUT_FILENAMES)
        raise Phase8InputError(
            f"Partition '{partition_name}' is not permitted in Phase 8. Allowed: {allowed}."
        ) from error

    path = PROCESSED_DATA_DIRECTORY / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 5 {partition_name} partition: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise Phase8InputError(f"Phase 5 {partition_name} partition has no {TARGET_COLUMN} column.")
    if frame.empty:
        raise Phase8InputError(f"Phase 5 {partition_name} partition is empty.")
    return frame


def _partition_metadata(frame: pd.DataFrame) -> dict[str, int | float]:
    """Return label-aware provenance for an approved development partition."""
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if not labels.isin([0, 1]).all():
        raise Phase8InputError(f"{TARGET_COLUMN} must contain binary labels.")
    fraud_count = int(labels.sum())
    return {
        "row_count": int(len(frame)),
        "fraud_count": fraud_count,
        "legitimate_count": int(len(frame) - fraud_count),
        "fraud_rate": float(fraud_count / len(frame)),
    }


def _xy(frame: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return approved predictors and a validated evaluation label series."""
    feature_columns = get_feature_columns(feature_set)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise Phase8InputError(f"Partition is missing approved features: {missing}")
    features = frame.loc[:, feature_columns]
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if features.isna().any().any():
        raise Phase8InputError("Phase 8 does not impute missing feature values.")
    if not labels.isin([0, 1]).all():
        raise Phase8InputError(f"{TARGET_COLUMN} must contain binary labels.")
    return features, labels


def anomaly_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Map Isolation Forest normality scores to an increasing anomaly-risk score."""
    scaler = pipeline.named_steps["scaler"]
    forest = pipeline.named_steps["isolation_forest"]
    normality_scores = forest.score_samples(scaler.transform(features))
    return -np.asarray(normality_scores, dtype=float)


def run_one_experiment(
    specification: IsolationForestSpec,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Fit on legitimate training rows and score the untouched validation mixture."""
    train_features, train_labels = _xy(train_frame, specification.feature_set)
    validation_features, validation_labels = _xy(validation_frame, specification.feature_set)
    normal_train_features = train_features.loc[train_labels == 0]
    if normal_train_features.empty:
        raise Phase8InputError("Normal-only Isolation Forest training requires legitimate rows.")
    pipeline = build_isolation_forest_pipeline(specification)

    start = time.perf_counter()
    pipeline.fit(normal_train_features)
    training_seconds = time.perf_counter() - start
    validation_anomaly_scores = anomaly_scores(pipeline, validation_features)

    result = specification_metadata(specification)
    result["training_seconds"] = round(training_seconds, 3)
    result["fit_population"] = {
        "row_count": int(len(normal_train_features)),
        "legitimate_count": int(len(normal_train_features)),
        "fraud_count": 0,
        "excluded_train_fraud_count": int(train_labels.sum()),
    }
    result["validation_metrics"] = evaluate_binary_scores(
        validation_labels, validation_anomaly_scores
    )
    return result


def _phase7_reference() -> dict[str, Any]:
    """Load the prior supervised validation reference without recomputation."""
    if not PHASE7_REPORT_PATH.exists():
        raise FileNotFoundError(f"Phase 7 report is required for comparison: {PHASE7_REPORT_PATH}")
    report = json.loads(PHASE7_REPORT_PATH.read_text(encoding="utf-8"))
    reference = report.get("provisional_phase8_reference")
    if not isinstance(reference, dict):
        raise Phase8InputError("Phase 7 report has no provisional Phase 8 reference record.")
    return reference


def _best_anomaly_experiment(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the strongest Isolation Forest by the declared validation rule."""
    return max(
        experiments,
        key=lambda experiment: (
            experiment["validation_metrics"]["validation_f1_threshold"]["f1"],
            experiment["validation_metrics"]["pr_auc"],
            experiment["validation_metrics"]["validation_f1_threshold"]["precision"],
        ),
    )


def _provisional_phase9_reference(
    best_anomaly: dict[str, Any], phase7_reference: dict[str, Any]
) -> dict[str, Any]:
    """Retain the stronger current validation reference across supervised/anomaly tracks."""
    anomaly_metrics = best_anomaly["validation_metrics"]["validation_f1_threshold"]
    anomaly_f1 = float(anomaly_metrics["f1"])
    supervised_f1 = float(phase7_reference["validation_f1"])
    if anomaly_f1 > supervised_f1:
        return {
            "track": "anomaly_detection",
            "experiment_id": best_anomaly["experiment_id"],
            "selection_objective": "higher_validation_f1_than_current_supervised_reference",
            "validation_f1": anomaly_f1,
            "validation_threshold": anomaly_metrics["threshold"],
            "status": "Phase 9 autoencoder reference only; not a final deployment selection.",
        }
    return {
        "track": "supervised",
        "experiment_id": phase7_reference["experiment_id"],
        "selection_objective": "retained_higher_or_equal_validation_f1",
        "validation_f1": supervised_f1,
        "validation_threshold": phase7_reference["validation_threshold"],
        "best_isolation_forest_id": best_anomaly["experiment_id"],
        "best_isolation_forest_validation_f1": anomaly_f1,
        "status": "Phase 9 autoencoder reference only; not a final deployment selection.",
    }


def _percentage(value: float) -> str:
    """Format a rate for the compact Markdown comparison table."""
    return f"{value * 100:.2f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Phase 8 validation record."""
    lines = [
        "# Phase 8: Isolation Forest Anomaly Detection",
        "",
        "## Scope",
        "",
        "Each Isolation Forest was fitted only on legitimate rows from the earlier chronological "
        "training partition and scored against the untouched validation mixture. "
        "The test partition was not read, resampled, scored, or used for "
        "threshold/model selection.",
        "",
        "`IsolationForest.score_samples` is a normality score, so this workflow negates it before "
        "evaluation: larger reported scores always mean more anomalous/riskier transactions. "
        "Estimator contamination is `auto` and is not used as the operating threshold.",
        "",
        "## Validation comparison",
        "",
        (
            "| Experiment | Max samples | Feature fraction | ROC-AUC | PR-AUC | Default F1 (0.5) | "
            "F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for experiment in report["experiments"]:
        metrics = experiment["validation_metrics"]
        selected = metrics["validation_f1_threshold"]
        default = metrics["default_threshold_0_5"]
        hyperparameters = experiment["model_hyperparameters"]
        lines.append(
            "| {experiment_id} | {max_samples:,} | {max_features:.2f} | {roc_auc:.4f} | "
            "{pr_auc:.4f} | {default_f1:.4f} | {threshold:.6f} | {f1:.4f} | {precision:.4f} | "
            "{recall:.4f} | {flag_rate} | {seconds:.3f}s |".format(
                experiment_id=experiment["experiment_id"],
                max_samples=hyperparameters["max_samples"],
                max_features=hyperparameters["max_features"],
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

    best_anomaly = report["best_isolation_forest"]
    reference = report["provisional_phase9_reference"]
    lines.extend(
        [
            "",
            "## Phase 9 handoff",
            "",
            f"The strongest Isolation Forest is `{best_anomaly['experiment_id']}` with validation "
            f"F1 {best_anomaly['validation_f1']:.4f} at threshold "
            f"{best_anomaly['validation_threshold']:.6f}. The current cross-track reference is "
            f"`{reference['experiment_id']}` ({reference['track']}, F1 "
            f"{reference['validation_f1']:.4f}). This is not a final deployment choice. Phase 9 "
            "will add the autoencoder comparison, and Phase 10 will perform the single final "
            "untouched-test evaluation after all model and threshold selection work is complete.",
            "",
            "## Reproducibility record",
            "",
            (
                f"- Normal-only fit population: "
                f"{report['fit_population']['legitimate_count']:,} legitimate train rows; "
                f"{report['fit_population']['excluded_train_fraud_count']:,} "
                "train fraud rows excluded."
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
            "- The full settings and confusion counts are in "
            "`reports/phase-08-validation-isolation-forests.json`.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist the Phase 8 machine- and human-readable validation records."""
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    MARKDOWN_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return JSON_REPORT_PATH, MARKDOWN_REPORT_PATH


def run_isolation_forests() -> dict[str, Any]:
    """Execute Phase 8 and write validation-only anomaly-detection reports."""
    train_frame = load_development_partition("train")
    validation_frame = load_development_partition("validation")
    phase7_reference = _phase7_reference()
    experiments = [
        run_one_experiment(specification, train_frame, validation_frame)
        for specification in EXPERIMENT_SPECS
    ]
    best_experiment = _best_anomaly_experiment(experiments)
    best_metrics = best_experiment["validation_metrics"]["validation_f1_threshold"]
    fit_population = best_experiment["fit_population"]
    report: dict[str, Any] = {
        "manifest_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": 8,
        "model_family": "Isolation Forest",
        "training_policy": "fit on legitimate training rows only",
        "input_partitions": {
            "train": f"data/processed/{PHASE8_INPUT_FILENAMES['train']}",
            "validation": f"data/processed/{PHASE8_INPUT_FILENAMES['validation']}",
        },
        "test_partition_policy": (
            "The Phase 5 test data is not an allowed Phase 8 input and was not read, "
            "resampled, scored, or used for selection."
        ),
        "partitions": {
            "train": _partition_metadata(train_frame),
            "validation": _partition_metadata(validation_frame),
        },
        "fit_population": fit_population,
        "experiments": experiments,
        "best_isolation_forest": {
            "experiment_id": best_experiment["experiment_id"],
            "selection_objective": "maximum_validation_f1_then_pr_auc_then_precision",
            "validation_f1": best_metrics["f1"],
            "validation_threshold": best_metrics["threshold"],
        },
        "provisional_phase9_reference": _provisional_phase9_reference(
            best_experiment, phase7_reference
        ),
    }
    write_reports(report)
    return report


if __name__ == "__main__":
    completed_report = run_isolation_forests()
    print(f"Wrote {JSON_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {MARKDOWN_REPORT_PATH.relative_to(Path.cwd())}")
    print(
        "Provisional Phase 9 reference: "
        f"{completed_report['provisional_phase9_reference']['experiment_id']}"
    )
