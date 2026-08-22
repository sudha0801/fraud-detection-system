"""Leakage-safe Logistic Regression configurations for Phase 6."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.features.engineering import MODEL_FEATURE_SETS, get_feature_columns

ImbalanceTreatment = Literal["none", "class_weight_balanced", "smote_5_percent"]


@dataclass(frozen=True)
class ExperimentSpec:
    """A documented Phase 6 comparison configuration."""

    experiment_id: str
    feature_set: str
    imbalance_treatment: ImbalanceTreatment

    def __post_init__(self) -> None:
        if self.feature_set not in MODEL_FEATURE_SETS:
            available = ", ".join(MODEL_FEATURE_SETS)
            raise ValueError(
                f"Unknown feature set '{self.feature_set}'. Available sets: {available}."
            )


EXPERIMENT_SPECS = (
    ExperimentSpec("lr_source_unweighted", "baseline_source", "none"),
    ExperimentSpec("lr_engineered_unweighted", "amount_engineered", "none"),
    ExperimentSpec("lr_engineered_class_weighted", "amount_engineered", "class_weight_balanced"),
    ExperimentSpec("lr_engineered_smote_5pct", "amount_engineered", "smote_5_percent"),
)


def build_logistic_pipeline(specification: ExperimentSpec) -> SklearnPipeline | ImbalancedPipeline:
    """Build an unfitted pipeline that learns all state from its fit rows only."""
    get_feature_columns(specification.feature_set)
    class_weight = (
        "balanced" if specification.imbalance_treatment == "class_weight_balanced" else None
    )
    classifier = LogisticRegression(
        class_weight=class_weight,
        max_iter=2_000,
        random_state=42,
        solver="lbfgs",
    )
    scaling_step = ("scaler", StandardScaler())
    classifier_step = ("classifier", classifier)

    if specification.imbalance_treatment == "smote_5_percent":
        return ImbalancedPipeline(
            steps=[
                scaling_step,
                (
                    "smote",
                    SMOTE(k_neighbors=5, random_state=42, sampling_strategy=0.05),
                ),
                classifier_step,
            ]
        )
    return SklearnPipeline(steps=[scaling_step, classifier_step])


def specification_metadata(specification: ExperimentSpec) -> dict[str, object]:
    """Return JSON-ready experiment settings for reports and review."""
    metadata: dict[str, object] = {
        "experiment_id": specification.experiment_id,
        "model": "LogisticRegression",
        "feature_set": specification.feature_set,
        "feature_columns": get_feature_columns(specification.feature_set),
        "preprocessing": {
            "scaler": "StandardScaler fitted inside the training pipeline",
            "missing_value_imputation": "not required after Phase 4 validation",
        },
        "model_hyperparameters": {
            "solver": "lbfgs",
            "max_iter": 2_000,
            "random_state": 42,
            "class_weight": (
                "balanced" if specification.imbalance_treatment == "class_weight_balanced" else None
            ),
        },
        "imbalance_treatment": specification.imbalance_treatment,
    }
    if specification.imbalance_treatment == "smote_5_percent":
        metadata["smote"] = {
            "sampling_strategy": 0.05,
            "k_neighbors": 5,
            "random_state": 42,
            "scope": "training rows only, inside the imbalanced-learn pipeline",
        }
    return metadata
