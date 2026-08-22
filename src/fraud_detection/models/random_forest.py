"""Leakage-safe Random Forest configurations for Phase 7."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from fraud_detection.features.engineering import MODEL_FEATURE_SETS, get_feature_columns

ImbalanceTreatment = Literal["balanced_subsample", "smote_5_percent"]


@dataclass(frozen=True)
class RandomForestSpec:
    """A fully specified Phase 7 nonlinear supervised experiment."""

    experiment_id: str
    feature_set: str
    imbalance_treatment: ImbalanceTreatment
    max_depth: int

    def __post_init__(self) -> None:
        if self.feature_set not in MODEL_FEATURE_SETS:
            available = ", ".join(MODEL_FEATURE_SETS)
            raise ValueError(
                f"Unknown feature set '{self.feature_set}'. Available sets: {available}."
            )
        if self.max_depth < 1:
            raise ValueError("max_depth must be a positive integer.")


EXPERIMENT_SPECS = (
    RandomForestSpec("rf_engineered_weighted_d14", "amount_engineered", "balanced_subsample", 14),
    RandomForestSpec("rf_engineered_weighted_d20", "amount_engineered", "balanced_subsample", 20),
    RandomForestSpec("rf_engineered_smote_5pct_d14", "amount_engineered", "smote_5_percent", 14),
    RandomForestSpec("rf_engineered_smote_5pct_d20", "amount_engineered", "smote_5_percent", 20),
)


def _classifier(specification: RandomForestSpec) -> RandomForestClassifier:
    """Create the common forest with only the documented treatment variation."""
    class_weight = (
        "balanced_subsample"
        if specification.imbalance_treatment == "balanced_subsample"
        else None
    )
    return RandomForestClassifier(
        bootstrap=True,
        class_weight=class_weight,
        criterion="log_loss",
        max_depth=specification.max_depth,
        max_features="sqrt",
        min_samples_leaf=1,
        n_estimators=300,
        n_jobs=1,
        random_state=42,
    )


def build_random_forest_pipeline(
    specification: RandomForestSpec,
) -> RandomForestClassifier | ImbalancedPipeline:
    """Build an unfitted estimator whose resampling, when used, occurs only at fit time."""
    get_feature_columns(specification.feature_set)
    classifier = _classifier(specification)
    if specification.imbalance_treatment == "smote_5_percent":
        return ImbalancedPipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "smote",
                    SMOTE(k_neighbors=5, random_state=42, sampling_strategy=0.05),
                ),
                ("classifier", classifier),
            ]
        )
    return classifier


def specification_metadata(specification: RandomForestSpec) -> dict[str, object]:
    """Return JSON-ready, reviewable settings for a Phase 7 experiment."""
    metadata: dict[str, object] = {
        "experiment_id": specification.experiment_id,
        "model": "RandomForestClassifier",
        "feature_set": specification.feature_set,
        "feature_columns": get_feature_columns(specification.feature_set),
        "preprocessing": {
            "missing_value_imputation": "not required after Phase 4 validation",
            "scaler": (
                "StandardScaler fitted inside the SMOTE training pipeline"
                if specification.imbalance_treatment == "smote_5_percent"
                else "not required by tree splits"
            ),
        },
        "imbalance_treatment": specification.imbalance_treatment,
        "model_hyperparameters": {
            "bootstrap": True,
            "class_weight": (
                "balanced_subsample"
                if specification.imbalance_treatment == "balanced_subsample"
                else None
            ),
            "criterion": "log_loss",
            "max_depth": specification.max_depth,
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "n_estimators": 300,
            "n_jobs": 1,
            "random_state": 42,
        },
    }
    if specification.imbalance_treatment == "smote_5_percent":
        metadata["smote"] = {
            "sampling_strategy": 0.05,
            "k_neighbors": 5,
            "random_state": 42,
            "scope": "training rows only, inside the imbalanced-learn pipeline",
        }
    return metadata
