"""Run Phase 7 Random Forest comparisons without accessing the test partition."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.evaluation.metrics import evaluate_binary_scores
from fraud_detection.features.engineering import get_feature_columns
from fraud_detection.models.random_forest import (
    EXPERIMENT_SPECS,
    RandomForestSpec,
    build_random_forest_pipeline,
    specification_metadata,
)
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, REPORT_DIRECTORY

TARGET_COLUMN = "Class"
PHASE7_INPUT_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
}
PHASE6_REPORT_PATH = REPORT_DIRECTORY / "phase-06-validation-baselines.json"
JSON_REPORT_PATH = REPORT_DIRECTORY / "phase-07-validation-random-forests.json"
MARKDOWN_REPORT_PATH = REPORT_DIRECTORY / "phase-07-validation-random-forests.md"


class Phase7InputError(ValueError):
    """Raised when Phase 7 is asked to use an invalid development input."""


def load_development_partition(partition_name: str) -> pd.DataFrame:
    """Load only train or validation; the test file has no Phase 7 access path."""
    try:
        filename = PHASE7_INPUT_FILENAMES[partition_name]
    except KeyError as error:
        allowed = ", ".join(PHASE7_INPUT_FILENAMES)
        raise Phase7InputError(
            f"Partition '{partition_name}' is not permitted in Phase 7. Allowed: {allowed}."
        ) from error

    path = PROCESSED_DATA_DIRECTORY / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 5 {partition_name} partition: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise Phase7InputError(f"Phase 5 {partition_name} partition has no {TARGET_COLUMN} column.")
    if frame.empty:
        raise Phase7InputError(f"Phase 5 {partition_name} partition is empty.")
    return frame


def _partition_metadata(frame: pd.DataFrame) -> dict[str, int | float]:
    """Build a compact provenance record for a labelled development partition."""
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    if not labels.isin([0, 1]).all():
        raise Phase7InputError(f"{TARGET_COLUMN} must contain binary labels.")
    fraud_count = int(labels.sum())
    return {
        "row_count": int(len(frame)),
        "fraud_count": fraud_count,
        "legitimate_count": int(len(frame) - fraud_count),
        "fraud_rate": float(fraud_count / len(frame)),
    }


def _xy(frame: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Select only approved predictor columns and a validated binary target."""
    feature_columns = get_feature_columns(feature_set)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise Phase7InputError(f"Partition is missing approved features: {missing}")
    features = frame.loc[:, feature_columns]
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if features.isna().any().any():
        raise Phase7InputError("Phase 7 does not impute missing feature values.")
    if not labels.isin([0, 1]).all():
        raise Phase7InputError(f"{TARGET_COLUMN} must contain binary labels.")
    return features, labels


def run_one_experiment(
    specification: RandomForestSpec, train_frame: pd.DataFrame, validation_frame: pd.DataFrame
) -> dict[str, Any]:
    """Fit a forest on train and return its one-time validation record."""
    train_features, train_labels = _xy(train_frame, specification.feature_set)
    validation_features, validation_labels = _xy(validation_frame, specification.feature_set)
    pipeline = build_random_forest_pipeline(specification)

    start = time.perf_counter()
    pipeline.fit(train_features, train_labels)
    training_seconds = time.perf_counter() - start
    validation_scores = pipeline.predict_proba(validation_features)[:, 1]

    result = specification_metadata(specification)
    result["training_seconds"] = round(training_seconds, 3)
    result["validation_metrics"] = evaluate_binary_scores(validation_labels, validation_scores)
    return result


def _phase6_reference() -> dict[str, Any]:
    """Load the prior validation-only reference without recomputing its metrics."""
    if not PHASE6_REPORT_PATH.exists():
        raise FileNotFoundError(f"Phase 6 report is required for comparison: {PHASE6_REPORT_PATH}")
    report = json.loads(PHASE6_REPORT_PATH.read_text(encoding="utf-8"))
    reference = report.get("provisional_phase7_reference")
    if not isinstance(reference, dict):
        raise Phase7InputError("Phase 6 report has no provisional Phase 7 reference record.")
    return reference


def _provisional_reference(
    experiments: list[dict[str, Any]], phase6_reference: dict[str, Any]
) -> dict[str, Any]:
    """Choose a Phase 8 reference by validation F1, PR-AUC, then precision."""
    selected = max(
        experiments,
        key=lambda experiment: (
            experiment["validation_metrics"]["validation_f1_threshold"]["f1"],
            experiment["validation_metrics"]["pr_auc"],
            experiment["validation_metrics"]["validation_f1_threshold"]["precision"],
        ),
    )
    selected_metrics = selected["validation_metrics"]["validation_f1_threshold"]
    comparison = {
        "phase6_reference_id": phase6_reference["experiment_id"],
        "phase6_reference_validation_f1": phase6_reference["validation_f1"],
        "phase7_selected_validation_f1": selected_metrics["f1"],
    }
    return {
        "experiment_id": selected["experiment_id"],
        "selection_objective": "maximum_validation_f1_then_pr_auc_then_precision",
        "validation_f1": selected_metrics["f1"],
        "validation_threshold": selected_metrics["threshold"],
        "phase6_comparison": comparison,
        "status": "Phase 8 anomaly-detection reference only; not a final deployment selection.",
    }


def _percentage(value: float) -> str:
    """Format a rate for a compact Markdown comparison table."""
    return f"{value * 100:.2f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Phase 7 validation record."""
    lines = [
        "# Phase 7: Advanced Supervised Learning",
        "",
        "## Scope",
        "",
        "Four predeclared Random Forest configurations were fitted on the frozen chronological "
        "training partition and scored on validation data only. The test partition was not read, "
        "resampled, scored, or used for model or threshold selection.",
        "",
        "The comparison varies only maximum tree depth (14 or 20) and imbalance treatment. "
        "The SMOTE variants use the same 5% minority/majority training ratio as Phase 6; the "
        "scaler and SMOTE steps run inside the fitting pipeline, never on validation data.",
        "",
        "## Validation comparison",
        "",
        (
            "| Experiment | Imbalance treatment | Depth | ROC-AUC | PR-AUC | Default F1 (0.5) | "
            "F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for experiment in report["experiments"]:
        metrics = experiment["validation_metrics"]
        selected = metrics["validation_f1_threshold"]
        default = metrics["default_threshold_0_5"]
        hyperparameters = experiment["model_hyperparameters"]
        lines.append(
            "| {experiment_id} | {imbalance_treatment} | {depth} | {roc_auc:.4f} | "
            "{pr_auc:.4f} | {default_f1:.4f} | {threshold:.6f} | {f1:.4f} | {precision:.4f} | "
            "{recall:.4f} | {flag_rate} | {seconds:.3f}s |".format(
                experiment_id=experiment["experiment_id"],
                imbalance_treatment=experiment["imbalance_treatment"],
                depth=hyperparameters["max_depth"],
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

    reference = report["provisional_phase8_reference"]
    phase6_comparison = reference["phase6_comparison"]
    lines.extend(
        [
            "",
            "## Phase 8 handoff",
            "",
            f"`{reference['experiment_id']}` is the provisional nonlinear reference with "
            f"validation F1 {reference['validation_f1']:.4f} at threshold "
            f"{reference['validation_threshold']:.6f}. The prior Phase 6 reference "
            f"`{phase6_comparison['phase6_reference_id']}` recorded F1 "
            f"{phase6_comparison['phase6_reference_validation_f1']:.4f}. Neither result is a "
            "final model choice: Phase 8 will add an Isolation Forest comparison and Phase 10 "
            "will perform the single final untouched-test evaluation after all selection work.",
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
                "- Threshold selection: validation-only maximum F1; exact ties prefer higher "
                "precision, then a higher threshold to avoid increasing the review queue without "
                "improving F1."
            ),
            "- The full settings and confusion counts are in "
            "`reports/phase-07-validation-random-forests.json`.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_reports(report: dict[str, Any]) -> tuple[Path, Path]:
    """Persist the Phase 7 machine- and human-readable validation records."""
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    MARKDOWN_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return JSON_REPORT_PATH, MARKDOWN_REPORT_PATH


def run_random_forests() -> dict[str, Any]:
    """Execute the Phase 7 candidate set and write validation-only reports."""
    train_frame = load_development_partition("train")
    validation_frame = load_development_partition("validation")
    phase6_reference = _phase6_reference()
    experiments = [
        run_one_experiment(specification, train_frame, validation_frame)
        for specification in EXPERIMENT_SPECS
    ]
    report: dict[str, Any] = {
        "manifest_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": 7,
        "model_family": "Random Forest",
        "input_partitions": {
            "train": f"data/processed/{PHASE7_INPUT_FILENAMES['train']}",
            "validation": f"data/processed/{PHASE7_INPUT_FILENAMES['validation']}",
        },
        "test_partition_policy": (
            "The Phase 5 test data is not an allowed Phase 7 input and was not read, "
            "resampled, scored, or used for selection."
        ),
        "partitions": {
            "train": _partition_metadata(train_frame),
            "validation": _partition_metadata(validation_frame),
        },
        "experiments": experiments,
        "provisional_phase8_reference": _provisional_reference(experiments, phase6_reference),
    }
    write_reports(report)
    return report


if __name__ == "__main__":
    completed_report = run_random_forests()
    print(f"Wrote {JSON_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {MARKDOWN_REPORT_PATH.relative_to(Path.cwd())}")
    print(
        "Provisional Phase 8 reference: "
        f"{completed_report['provisional_phase8_reference']['experiment_id']}"
    )
