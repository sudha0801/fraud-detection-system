"""Run Phase 6 Logistic Regression comparisons without reading the test data."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.evaluation.metrics import evaluate_binary_scores
from fraud_detection.features.engineering import get_feature_columns
from fraud_detection.models.baseline import (
    EXPERIMENT_SPECS,
    ExperimentSpec,
    build_logistic_pipeline,
    specification_metadata,
)
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, REPORT_DIRECTORY

TARGET_COLUMN = "Class"
PHASE6_INPUT_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
}
JSON_REPORT_PATH = REPORT_DIRECTORY / "phase-06-validation-baselines.json"
MARKDOWN_REPORT_PATH = REPORT_DIRECTORY / "phase-06-validation-baselines.md"


class Phase6InputError(ValueError):
    """Raised when Phase 6 is asked to use a disallowed or malformed partition."""


def load_development_partition(partition_name: str) -> pd.DataFrame:
    """Load only the frozen development partitions authorised for Phase 6.

    The test partition is intentionally absent from ``PHASE6_INPUT_FILENAMES``.
    A caller requesting it fails before any filesystem access.
    """
    try:
        filename = PHASE6_INPUT_FILENAMES[partition_name]
    except KeyError as error:
        allowed = ", ".join(PHASE6_INPUT_FILENAMES)
        raise Phase6InputError(
            f"Partition '{partition_name}' is not permitted in Phase 6. Allowed: {allowed}."
        ) from error

    path = PROCESSED_DATA_DIRECTORY / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 5 {partition_name} partition: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise Phase6InputError(f"Phase 5 {partition_name} partition has no {TARGET_COLUMN} column.")
    if frame.empty:
        raise Phase6InputError(f"Phase 5 {partition_name} partition is empty.")
    return frame


def _partition_metadata(frame: pd.DataFrame) -> dict[str, int | float]:
    """Return compact, label-aware partition provenance for the experiment record."""
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    if not labels.isin([0, 1]).all():
        raise Phase6InputError(f"{TARGET_COLUMN} must contain binary labels.")
    fraud_count = int(labels.sum())
    return {
        "row_count": int(len(frame)),
        "fraud_count": fraud_count,
        "legitimate_count": int(len(frame) - fraud_count),
        "fraud_rate": float(fraud_count / len(frame)),
    }


def _xy(frame: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return an approved feature matrix and binary target without implicit columns."""
    feature_columns = get_feature_columns(feature_set)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise Phase6InputError(f"Partition is missing approved features: {missing}")
    features = frame.loc[:, feature_columns]
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if features.isna().any().any():
        raise Phase6InputError("Phase 6 does not impute missing feature values.")
    return features, labels


def run_one_experiment(
    specification: ExperimentSpec, train_frame: pd.DataFrame, validation_frame: pd.DataFrame
) -> dict[str, Any]:
    """Fit on train, score validation, and record no test-set measurements."""
    train_features, train_labels = _xy(train_frame, specification.feature_set)
    validation_features, validation_labels = _xy(validation_frame, specification.feature_set)
    pipeline = build_logistic_pipeline(specification)

    start = time.perf_counter()
    pipeline.fit(train_features, train_labels)
    training_seconds = time.perf_counter() - start
    validation_scores = pipeline.predict_proba(validation_features)[:, 1]

    result = specification_metadata(specification)
    result["training_seconds"] = round(training_seconds, 3)
    result["validation_metrics"] = evaluate_binary_scores(validation_labels, validation_scores)
    return result


def _provisional_reference(experiments: list[dict[str, Any]]) -> dict[str, str | float]:
    """Choose a Phase 7 reference by the predeclared validation-only F1 objective."""
    selected = max(
        experiments,
        key=lambda experiment: (
            experiment["validation_metrics"]["validation_f1_threshold"]["f1"],
            experiment["validation_metrics"]["pr_auc"],
            experiment["validation_metrics"]["validation_f1_threshold"]["precision"],
        ),
    )
    threshold_metrics = selected["validation_metrics"]["validation_f1_threshold"]
    return {
        "experiment_id": selected["experiment_id"],
        "selection_objective": "maximum_validation_f1_then_pr_auc_then_precision",
        "validation_f1": threshold_metrics["f1"],
        "validation_threshold": threshold_metrics["threshold"],
        "status": "Phase 7 comparison reference only; not a final deployment selection.",
    }


def _percentage(value: float) -> str:
    """Format a rate for the compact human-readable comparison table."""
    return f"{value * 100:.2f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise validation-only report from the machine-readable record."""
    lines = [
        "# Phase 6: Baseline and Imbalance Learning",
        "",
        "## Scope",
        "",
        "All four Logistic Regression configurations were fitted on the frozen chronological "
        "training partition and scored once on the validation partition. The test partition was "
        "not read, resampled, scored, or used for threshold/model selection.",
        "",
        "StandardScaler is inside every fitted pipeline. The SMOTE configuration creates a 5% "
        "minority/majority training ratio after resampling and executes inside an "
        "imbalanced-learn pipeline. Validation examples are transformed only with "
        "training-fitted scaler parameters and are never resampled.",
        "",
        "## Validation comparison",
        "",
        (
            "| Experiment | Features | Imbalance treatment | ROC-AUC | PR-AUC | Default F1 (0.5) | "
            "F1-selected threshold | Selected F1 | Precision | Recall | Flag rate | Train time |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for experiment in report["experiments"]:
        metrics = experiment["validation_metrics"]
        selected = metrics["validation_f1_threshold"]
        default = metrics["default_threshold_0_5"]
        lines.append(
            "| {experiment_id} | {feature_set} | {imbalance_treatment} | {roc_auc:.4f} | "
            "{pr_auc:.4f} | {default_f1:.4f} | {threshold:.6f} | {f1:.4f} | {precision:.4f} | "
            "{recall:.4f} | {flag_rate} | {seconds:.3f}s |".format(
                experiment_id=experiment["experiment_id"],
                feature_set=experiment["feature_set"],
                imbalance_treatment=experiment["imbalance_treatment"],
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

    reference = report["provisional_phase7_reference"]
    lines.extend(
        [
            "",
            "## Phase 7 handoff",
            "",
            f"`{reference['experiment_id']}` is the provisional supervised reference because it "
            f"achieved the highest validation F1 ({reference['validation_f1']:.4f}) at threshold "
            f"{reference['validation_threshold']:.6f}. This is not a final deployment choice: "
            "Phase 7 will compare nonlinear supervised models against it, and Phase 10 will make "
            "one final untouched-test evaluation only after model and threshold selection.",
            "",
            "## Reproducibility record",
            "",
            (
                f"- Train: {report['partitions']['train']['row_count']:,} rows, "
                f"{report['partitions']['train']['fraud_count']:,} fraud "
                f"({_percentage(report['partitions']['train']['fraud_rate'])})."
            ),
            (
                f"- Validation: {report['partitions']['validation']['row_count']:,} rows, "
                f"{report['partitions']['validation']['fraud_count']:,} fraud "
                f"({_percentage(report['partitions']['validation']['fraud_rate'])})."
            ),
            (
                "- Threshold selection: validation-only maximum F1; "
                "exact ties prefer higher precision, then a higher threshold to avoid increasing "
                "the review queue without improving F1."
            ),
            "- The full settings, confusion counts, and default-threshold metrics are in "
            "`reports/phase-06-validation-baselines.json`.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist the Phase 6 machine- and human-readable validation records."""
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    MARKDOWN_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return JSON_REPORT_PATH, MARKDOWN_REPORT_PATH


def run_baselines() -> dict[str, Any]:
    """Execute the Phase 6 comparisons and write their validation-only reports."""
    train_frame = load_development_partition("train")
    validation_frame = load_development_partition("validation")
    experiments = [
        run_one_experiment(specification, train_frame, validation_frame)
        for specification in EXPERIMENT_SPECS
    ]
    report: dict[str, Any] = {
        "manifest_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": 6,
        "model_family": "Logistic Regression",
        "input_partitions": {
            "train": f"data/processed/{PHASE6_INPUT_FILENAMES['train']}",
            "validation": f"data/processed/{PHASE6_INPUT_FILENAMES['validation']}",
        },
        "test_partition_policy": (
            "The Phase 5 test data is not an allowed Phase 6 input and was not read, "
            "resampled, scored, or used for selection."
        ),
        "partitions": {
            "train": _partition_metadata(train_frame),
            "validation": _partition_metadata(validation_frame),
        },
        "experiments": experiments,
        "provisional_phase7_reference": _provisional_reference(experiments),
    }
    write_reports(report)
    return report


if __name__ == "__main__":
    completed_report = run_baselines()
    print(f"Wrote {JSON_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {MARKDOWN_REPORT_PATH.relative_to(Path.cwd())}")
    print(
        "Provisional Phase 7 reference: "
        f"{completed_report['provisional_phase7_reference']['experiment_id']}"
    )
