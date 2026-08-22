"""Phase 10 guarded final selection, refit, and one-time test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud_detection.evaluation.metrics import evaluate_fixed_threshold_scores
from fraud_detection.features.engineering import get_feature_columns
from fraud_detection.models.random_forest import RandomForestSpec, build_random_forest_pipeline
from fraud_detection.paths import (
    MODEL_DIRECTORY,
    PROCESSED_DATA_DIRECTORY,
    PROJECT_ROOT,
    REPORT_DIRECTORY,
)

TARGET_COLUMN = "Class"
PHASE10_INPUT_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
    "test": "creditcard_phase5_test.csv.gz",
}
PHASE6_REPORT_PATH = REPORT_DIRECTORY / "phase-06-validation-baselines.json"
PHASE7_REPORT_PATH = REPORT_DIRECTORY / "phase-07-validation-random-forests.json"
PHASE8_REPORT_PATH = REPORT_DIRECTORY / "phase-08-validation-isolation-forests.json"
PHASE9_REPORT_PATH = REPORT_DIRECTORY / "phase-09-validation-autoencoders.json"
SELECTION_REPORT_PATH = REPORT_DIRECTORY / "phase-10-model-selection.json"
TEST_ACCESS_GUARD_PATH = REPORT_DIRECTORY / "phase-10-test-access-ledger.json"
FINAL_REPORT_PATH = REPORT_DIRECTORY / "phase-10-final-test-evaluation.json"
FINAL_MARKDOWN_REPORT_PATH = REPORT_DIRECTORY / "phase-10-final-evaluation.md"
FINAL_MODEL_PATH = MODEL_DIRECTORY / "final" / "fraud_risk_random_forest_phase10.joblib"


class FinalEvaluationSafetyError(RuntimeError):
    """Raised when a request could invalidate the single-test-evaluation protocol."""


class FinalEvaluationInputError(ValueError):
    """Raised when a Phase 10 partition or prior selection record is invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    """Read a required prior report with a concise failure message."""
    if not path.exists():
        raise FileNotFoundError(f"Required prior-phase report is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise FinalEvaluationInputError(f"Report must contain a JSON object: {path}")
    return payload


def _experiment_by_id(report: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    """Locate an experiment result without relying on a report's list ordering."""
    experiments = report.get("experiments", [])
    for experiment in experiments:
        if experiment.get("experiment_id") == experiment_id:
            return experiment
    raise FinalEvaluationInputError(
        f"Experiment '{experiment_id}' is absent from its prior report."
    )


def _validation_summary(
    report: dict[str, Any], experiment_id: str, track: str
) -> dict[str, Any]:
    """Create a uniform comparison summary from a selected validation experiment."""
    experiment = _experiment_by_id(report, experiment_id)
    metrics = experiment["validation_metrics"]
    selected = metrics["validation_f1_threshold"]
    return {
        "track": track,
        "experiment_id": experiment_id,
        "validation_f1": selected["f1"],
        "validation_precision": selected["precision"],
        "validation_recall": selected["recall"],
        "validation_flag_rate": selected["flag_rate"],
        "validation_threshold": selected["threshold"],
        "validation_roc_auc": metrics["roc_auc"],
        "validation_pr_auc": metrics["pr_auc"],
        "training_seconds": experiment.get("training_seconds"),
    }


def build_selection_record() -> dict[str, Any]:
    """Lock the final candidate using validation records before test access is enabled."""
    phase6 = _read_json(PHASE6_REPORT_PATH)
    phase7 = _read_json(PHASE7_REPORT_PATH)
    phase8 = _read_json(PHASE8_REPORT_PATH)
    phase9 = _read_json(PHASE9_REPORT_PATH)
    phase9_reference = phase9.get("provisional_phase10_reference")
    if not isinstance(phase9_reference, dict):
        raise FinalEvaluationInputError("Phase 9 has no provisional Phase 10 reference.")

    selected_experiment_id = phase9_reference.get("experiment_id")
    selected_track = phase9_reference.get("track")
    selected_threshold = phase9_reference.get("validation_threshold")
    if selected_experiment_id != "rf_engineered_weighted_d20" or selected_track != "supervised":
        raise FinalEvaluationInputError(
            "The current Phase 9 reference is not the supported supervised final configuration."
        )
    if not isinstance(selected_threshold, (int, float)):
        raise FinalEvaluationInputError("Phase 9 reference has no numeric operating threshold.")

    phase6_id = phase6["provisional_phase7_reference"]["experiment_id"]
    phase7_id = phase7["provisional_phase8_reference"]["experiment_id"]
    phase8_id = phase8["best_isolation_forest"]["experiment_id"]
    phase9_id = phase9["best_autoencoder"]["experiment_id"]
    candidate_summaries = [
        _validation_summary(phase6, phase6_id, "Logistic Regression"),
        _validation_summary(phase7, phase7_id, "Random Forest"),
        _validation_summary(phase8, phase8_id, "Isolation Forest"),
        _validation_summary(phase9, phase9_id, "Normal-only autoencoder"),
    ]
    selected_summary = next(
        summary
        for summary in candidate_summaries
        if summary["experiment_id"] == selected_experiment_id
    )
    if float(selected_summary["validation_threshold"]) != float(selected_threshold):
        raise FinalEvaluationInputError(
            "Phase 9 reference threshold disagrees with the Phase 7 result."
        )

    return {
        "manifest_schema_version": 1,
        "phase": 10,
        "selection_timestamp_utc": datetime.now(UTC).isoformat(),
        "selection_data_scope": "Validation-only records from Phases 6-9",
        "test_data_used_for_selection": False,
        "selection_rule": (
            "Retain the Phase 9 provisional reference: maximum validation F1, with PR-AUC and "
            "precision as documented tie-breakers in the prior candidate comparisons."
        ),
        "candidate_summaries": candidate_summaries,
        "selected_model": {
            "track": "supervised",
            "experiment_id": selected_experiment_id,
            "feature_set": "amount_engineered",
            "threshold": float(selected_threshold),
            "selection_rationale": (
                "Highest retained cross-track validation F1 (0.8713); the depth-20 class-weighted "
                "Random Forest also won the Phase 7 PR-AUC tie-break against the depth-14 forest."
            ),
            "model_refit_policy": (
                "Refit this fixed configuration on combined train and validation data before the "
                "single test evaluation; do not alter configuration or threshold after test access."
            ),
        },
        "test_evaluation_policy": (
            "Evaluate exactly once on the frozen test partition at the fixed validation threshold. "
            "No test result may change model, hyperparameters, feature set, or threshold."
        ),
    }


def load_phase10_partition(
    partition_name: str, *, test_access_confirmed: bool = False
) -> pd.DataFrame:
    """Load an authorised Phase 10 partition, requiring explicit test confirmation."""
    try:
        filename = PHASE10_INPUT_FILENAMES[partition_name]
    except KeyError as error:
        allowed = ", ".join(PHASE10_INPUT_FILENAMES)
        raise FinalEvaluationInputError(
            f"Partition '{partition_name}' is not available in Phase 10. Allowed: {allowed}."
        ) from error
    if partition_name == "test" and not test_access_confirmed:
        raise FinalEvaluationSafetyError(
            "The frozen test partition requires the explicit final-test confirmation path."
        )

    path = PROCESSED_DATA_DIRECTORY / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 5 {partition_name} partition: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns or frame.empty:
        raise FinalEvaluationInputError(f"Invalid Phase 5 {partition_name} partition: {path}")
    return frame


def _xy(frame: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Select the approved features and validate the binary target contract."""
    feature_columns = get_feature_columns(feature_set)
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise FinalEvaluationInputError(f"Partition is missing approved features: {missing}")
    features = frame.loc[:, feature_columns]
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    if features.isna().any().any() or not labels.isin([0, 1]).all():
        raise FinalEvaluationInputError(
            "Phase 10 input violates the validated feature/label contract."
        )
    return features, labels


def _partition_metadata(frame: pd.DataFrame) -> dict[str, int | float]:
    """Return compact class-balance provenance without exposing transaction-level data."""
    labels = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(int)
    fraud_count = int(labels.sum())
    return {
        "row_count": int(len(frame)),
        "fraud_count": fraud_count,
        "legitimate_count": int(len(frame) - fraud_count),
        "fraud_rate": float(fraud_count / len(frame)),
    }


def _sha256_file(path: Path) -> str:
    """Calculate an artefact checksum without loading its complete bytes into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        while chunk := artifact.read(1_048_576):
            digest.update(chunk)
    return digest.hexdigest()


def assert_test_access_is_available(guard_path: Path = TEST_ACCESS_GUARD_PATH) -> None:
    """Stop before any test read if a prior final-evaluation attempt is recorded."""
    if guard_path.exists() or FINAL_REPORT_PATH.exists():
        raise FinalEvaluationSafetyError(
            "A Phase 10 test-evaluation ledger or final report already exists. "
            "Do not rerun or retune from held-out test data."
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a stable JSON report owned by this phase."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _selected_specification() -> RandomForestSpec:
    """Return the configuration frozen by the validation-only Phase 7 selection."""
    return RandomForestSpec(
        experiment_id="rf_engineered_weighted_d20",
        feature_set="amount_engineered",
        imbalance_treatment="balanced_subsample",
        max_depth=20,
    )


def _relative_to_project(path: Path) -> str:
    """Return a portable project-relative path for reports."""
    return path.relative_to(PROJECT_ROOT).as_posix()


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render the final selection and one-time test result for review."""
    selection = report["selection"]
    selected_model = selection["selected_model"]
    operating_point = report["test_metrics"]["fixed_threshold"]
    lines = [
        "# Phase 10: Final Evaluation and Model Selection",
        "",
        "## Decision before test access",
        "",
        f"The selected candidate is `{selected_model['experiment_id']}` using the "
        f"`{selected_model['feature_set']}` feature set and a fixed threshold of "
        f"{selected_model['threshold']:.6f}. This decision was locked from validation-only "
        "records before the test partition was accessed.",
        "",
        "| Track | Validation F1 | Precision | Recall | PR-AUC | ROC-AUC | Selected threshold |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for candidate in selection["candidate_summaries"]:
        lines.append(
            "| {track} ({experiment_id}) | {f1:.4f} | {precision:.4f} | {recall:.4f} | "
            "{pr_auc:.4f} | {roc_auc:.4f} | {threshold:.6f} |".format(
                track=candidate["track"],
                experiment_id=candidate["experiment_id"],
                f1=candidate["validation_f1"],
                precision=candidate["validation_precision"],
                recall=candidate["validation_recall"],
                pr_auc=candidate["validation_pr_auc"],
                roc_auc=candidate["validation_roc_auc"],
                threshold=candidate["validation_threshold"],
            )
        )
    lines.extend(
        [
            "",
            "The two selected class-weighted forests tied on validation F1. The depth-20 "
            "configuration was retained because it had the higher validation PR-AUC under the "
            "predeclared F1 → PR-AUC → precision rule. The autoencoder and Isolation Forest "
            "remain documented comparisons but did not meet the selected forest's validation F1.",
            "",
            "## One-time untouched-test result",
            "",
            "The chosen fixed configuration was then refitted on combined train and validation "
            "rows. The test threshold was not tuned, and no test result changed the selection.",
            "",
            (
                "| ROC-AUC | PR-AUC | Threshold | F1 | Precision | Recall | Flagged | Flag rate | "
                "TP | FP | FN | TN |"
            ),
            (
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: |"
            ),
            "| {roc_auc:.4f} | {pr_auc:.4f} | {threshold:.6f} | {f1:.4f} | {precision:.4f} | "
            "{recall:.4f} | {flagged_count} | {flag_rate:.2%} | {true_positive} | "
            "{false_positive} | "
            "{false_negative} | {true_negative} |".format(
                roc_auc=report["test_metrics"]["roc_auc"],
                pr_auc=report["test_metrics"]["pr_auc"],
                threshold=operating_point["threshold"],
                f1=operating_point["f1"],
                precision=operating_point["precision"],
                recall=operating_point["recall"],
                flagged_count=operating_point["flagged_count"],
                flag_rate=operating_point["flag_rate"],
                true_positive=operating_point["true_positive"],
                false_positive=operating_point["false_positive"],
                false_negative=operating_point["false_negative"],
                true_negative=operating_point["true_negative"],
            ),
            "",
            "## Deployment handoff",
            "",
            f"The refit model is stored locally at `{report['model_artifact']['path']}` and is "
            "ignored by Git. Phase 11 must load this artefact with the exact feature ordering in "
            "the selection record, return a review signal rather than an automated decision, and "
            "display the score separately from the fixed review threshold.",
            "",
            "The test-access ledger blocks an accidental second final evaluation. Any future model "
            "change, retraining, or threshold update needs a new independently governed evaluation "
            "dataset rather than reuse of this test set.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_final_evaluation() -> dict[str, Any]:
    """Lock selection, refit on development data, then evaluate the test set exactly once."""
    assert_test_access_is_available()
    if FINAL_MODEL_PATH.exists():
        raise FinalEvaluationSafetyError(
            f"Final model artefact already exists and will not be overwritten: {FINAL_MODEL_PATH}"
        )

    selection = build_selection_record()
    _write_json(SELECTION_REPORT_PATH, selection)
    selected_model = selection["selected_model"]
    train_frame = load_phase10_partition("train")
    validation_frame = load_phase10_partition("validation")
    development_frame = pd.concat([train_frame, validation_frame], ignore_index=True)
    development_features, development_labels = _xy(development_frame, selected_model["feature_set"])
    specification = _selected_specification()
    model = build_random_forest_pipeline(specification)

    start = time.perf_counter()
    model.fit(development_features, development_labels)
    model_training_seconds = time.perf_counter() - start
    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, FINAL_MODEL_PATH, compress=3)
    artifact = {
        "path": _relative_to_project(FINAL_MODEL_PATH),
        "sha256": _sha256_file(FINAL_MODEL_PATH),
        "size_bytes": FINAL_MODEL_PATH.stat().st_size,
    }
    test_access_ledger = {
        "phase": 10,
        "test_access_started_at_utc": datetime.now(UTC).isoformat(),
        "selected_experiment_id": selected_model["experiment_id"],
        "fixed_validation_threshold": selected_model["threshold"],
        "test_partition_path": f"data/processed/{PHASE10_INPUT_FILENAMES['test']}",
        "model_artifact": artifact,
        "status": "test_evaluation_started_no_retuning_permitted",
    }
    _write_json(TEST_ACCESS_GUARD_PATH, test_access_ledger)

    test_frame = load_phase10_partition("test", test_access_confirmed=True)
    test_features, test_labels = _xy(test_frame, selected_model["feature_set"])
    test_scores = model.predict_proba(test_features)[:, 1]
    test_metrics = evaluate_fixed_threshold_scores(
        test_labels, test_scores, float(selected_model["threshold"])
    )
    report: dict[str, Any] = {
        "manifest_schema_version": 1,
        "phase": 10,
        "finalized_at_utc": datetime.now(UTC).isoformat(),
        "selection": selection,
        "model_refit": {
            "dataset": "combined_frozen_train_and_validation_partitions",
            "row_count": int(len(development_frame)),
            "fraud_count": int(development_labels.sum()),
            "legitimate_count": int(len(development_labels) - development_labels.sum()),
            "training_seconds": round(model_training_seconds, 3),
            "model_hyperparameters": {
                "n_estimators": 300,
                "max_depth": 20,
                "class_weight": "balanced_subsample",
                "criterion": "log_loss",
                "max_features": "sqrt",
                "random_state": 42,
                "n_jobs": 1,
            },
        },
        "model_artifact": artifact,
        "test_partition": _partition_metadata(test_frame),
        "test_metrics": test_metrics,
        "test_protocol": (
            "Single held-out evaluation after validation-only selection and fixed-threshold refit. "
            "No test metric was used to tune the model, feature set, or threshold."
        ),
        "test_access_ledger_path": _relative_to_project(TEST_ACCESS_GUARD_PATH),
    }
    _write_json(FINAL_REPORT_PATH, report)
    FINAL_MARKDOWN_REPORT_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    """Require an explicit acknowledgement before the irreversible test evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="Confirm that this command will consume the one final held-out test evaluation.",
    )
    arguments = parser.parse_args()
    if not arguments.confirm_final_test:
        parser.error("--confirm-final-test is required to access the frozen test partition.")
    report = run_final_evaluation()
    print(f"Wrote {SELECTION_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {FINAL_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Wrote {FINAL_MARKDOWN_REPORT_PATH.relative_to(Path.cwd())}")
    print(f"Selected model: {report['selection']['selected_model']['experiment_id']}")


if __name__ == "__main__":
    main()
