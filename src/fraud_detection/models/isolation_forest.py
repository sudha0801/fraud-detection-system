"""Normal-only Isolation Forest configurations for Phase 8."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.features.engineering import MODEL_FEATURE_SETS, get_feature_columns


@dataclass(frozen=True)
class IsolationForestSpec:
    """A predeclared Phase 8 anomaly-detection configuration."""

    experiment_id: str
    feature_set: str
    max_samples: int
    max_features: float

    def __post_init__(self) -> None:
        if self.feature_set not in MODEL_FEATURE_SETS:
            available = ", ".join(MODEL_FEATURE_SETS)
            raise ValueError(
                f"Unknown feature set '{self.feature_set}'. Available sets: {available}."
            )
        if self.max_samples < 2:
            raise ValueError("max_samples must be at least 2.")
        if not 0.0 < self.max_features <= 1.0:
            raise ValueError("max_features must be greater than 0 and at most 1.")


EXPERIMENT_SPECS = (
    IsolationForestSpec("if_normal_16k_full", "amount_engineered", 16_384, 1.0),
    IsolationForestSpec("if_normal_32k_full", "amount_engineered", 32_768, 1.0),
    IsolationForestSpec("if_normal_16k_75pct", "amount_engineered", 16_384, 0.75),
)


def build_isolation_forest_pipeline(specification: IsolationForestSpec) -> Pipeline:
    """Build an unfitted pipeline whose state comes only from normal train rows."""
    get_feature_columns(specification.feature_set)
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    bootstrap=False,
                    contamination="auto",
                    max_features=specification.max_features,
                    max_samples=specification.max_samples,
                    n_estimators=300,
                    n_jobs=1,
                    random_state=42,
                ),
            ),
        ]
    )


def specification_metadata(specification: IsolationForestSpec) -> dict[str, object]:
    """Return JSON-ready details for a Phase 8 configuration."""
    return {
        "experiment_id": specification.experiment_id,
        "model": "IsolationForest",
        "feature_set": specification.feature_set,
        "feature_columns": get_feature_columns(specification.feature_set),
        "training_population": "legitimate_train_rows_only",
        "preprocessing": {
            "scaler": "StandardScaler fitted on legitimate training rows only",
            "missing_value_imputation": "not required after Phase 4 validation",
        },
        "model_hyperparameters": {
            "bootstrap": False,
            "contamination": "auto",
            "max_features": specification.max_features,
            "max_samples": specification.max_samples,
            "n_estimators": 300,
            "n_jobs": 1,
            "random_state": 42,
        },
        "score_direction": "anomaly_score = -IsolationForest.score_samples; higher is riskier",
    }
