"""Generate repeatable exploratory analysis from the clean transaction dataset."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # isort: skip

import numpy as np
import pandas as pd
import seaborn as sns

from fraud_detection.data.clean import CLEAN_FILENAME, TARGET_COLUMN, load_clean_dataset
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, REPORT_DIRECTORY


def _class_name(class_value: int) -> str:
    """Provide a presentation label without changing the stored binary target."""
    return "Fraud" if class_value == 1 else "Legitimate"


def _amount_summary(amounts: pd.Series) -> dict[str, float | int]:
    """Return compact, JSON-safe distribution facts for one target class."""
    return {
        "count": int(len(amounts)),
        "zero_amount_count": int((amounts == 0).sum()),
        "mean": float(amounts.mean()),
        "median": float(amounts.median()),
        "p95": float(amounts.quantile(0.95)),
        "p99": float(amounts.quantile(0.99)),
        "maximum": float(amounts.max()),
    }


def _hourly_fraud_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the two-day elapsed-time field into descriptive one-hour bins."""
    hourly = frame.assign(elapsed_hour=(frame["Time"] // 3600).astype("int16"))
    return (
        hourly.groupby("elapsed_hour", as_index=False)
        .agg(transaction_count=(TARGET_COLUMN, "size"), fraud_count=(TARGET_COLUMN, "sum"))
        .assign(fraud_rate=lambda grouped: grouped["fraud_count"] / grouped["transaction_count"])
    )


def build_eda_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Calculate factual, compact observations used by figures and documentation."""
    target_counts = frame[TARGET_COLUMN].value_counts().sort_index()
    row_count = int(len(frame))
    hourly = _hourly_fraud_rates(frame)
    highest_hour = hourly.loc[hourly["fraud_rate"].idxmax()]

    candidate_features = [column for column in frame.columns if column != TARGET_COLUMN]
    target_correlations = frame[candidate_features + [TARGET_COLUMN]].corr(numeric_only=True)[
        TARGET_COLUMN
    ]
    target_correlations = target_correlations.drop(TARGET_COLUMN).sort_values(
        key=lambda values: values.abs(), ascending=False
    )

    amount_by_class = {
        str(class_value): _amount_summary(
            frame.loc[frame[TARGET_COLUMN] == class_value, "Amount"]
        )
        for class_value in (0, 1)
    }
    return {
        "summary_schema_version": 1,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "row_count": row_count,
        "target_counts": {
            str(class_value): int(target_counts.get(class_value, 0)) for class_value in (0, 1)
        },
        "fraud_rate": float(target_counts.get(1, 0) / row_count),
        "time_window_seconds": {
            "minimum": float(frame["Time"].min()),
            "maximum": float(frame["Time"].max()),
        },
        "amount_by_class": amount_by_class,
        "hour_with_highest_observed_fraud_rate": {
            "elapsed_hour": int(highest_hour["elapsed_hour"]),
            "transaction_count": int(highest_hour["transaction_count"]),
            "fraud_count": int(highest_hour["fraud_count"]),
            "fraud_rate": float(highest_hour["fraud_rate"]),
        },
        "top_absolute_target_correlations": [
            {"feature": feature, "correlation": float(correlation)}
            for feature, correlation in target_correlations.head(12).items()
        ],
    }


def _save_class_distribution(frame: pd.DataFrame, figure_path: Path) -> None:
    """Plot class counts on a log axis so the fraud bar remains visible."""
    counts = frame[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    labels = [_class_name(class_value) for class_value in counts.index]
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(labels, counts.values, color=["#4C78A8", "#E45756"])
    axis.set_yscale("log")
    axis.set_ylabel("Transaction count (log scale)")
    axis.set_title("Class distribution after exact-duplicate removal")
    for bar, count in zip(bars, counts.values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, count, f"{count:,}", ha="center", va="bottom")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def _save_amount_distribution(frame: pd.DataFrame, figure_path: Path) -> None:
    """Compare log-transformed amounts by class while retaining zero-value rows."""
    plot_frame = frame.loc[:, ["Amount", TARGET_COLUMN]].copy()
    plot_frame["log1p_amount"] = np.log1p(plot_frame["Amount"])
    plot_frame["Class"] = plot_frame[TARGET_COLUMN].map(_class_name)

    figure, axis = plt.subplots(figsize=(9, 5))
    sns.histplot(
        data=plot_frame,
        x="log1p_amount",
        hue="Class",
        hue_order=["Legitimate", "Fraud"],
        bins=60,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        palette={"Legitimate": "#4C78A8", "Fraud": "#E45756"},
        ax=axis,
    )
    axis.set_xlabel("log(1 + transaction amount)")
    axis.set_ylabel("Density within class")
    axis.set_title("Amount distributions by class")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def _save_hourly_fraud_rate(frame: pd.DataFrame, figure_path: Path) -> None:
    """Plot hourly volume and descriptive fraud rate over the available time window."""
    hourly = _hourly_fraud_rates(frame)
    figure, (volume_axis, rate_axis) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    volume_axis.bar(hourly["elapsed_hour"], hourly["transaction_count"], color="#4C78A8")
    volume_axis.set_ylabel("Transactions")
    volume_axis.set_title("Transaction volume and observed fraud rate by elapsed hour")

    rate_axis.plot(
        hourly["elapsed_hour"],
        hourly["fraud_rate"] * 100,
        marker="o",
        color="#E45756",
        linewidth=1.5,
    )
    rate_axis.set_xlabel("Elapsed hour since first recorded transaction")
    rate_axis.set_ylabel("Fraud rate (%)")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def _save_target_correlations(frame: pd.DataFrame, figure_path: Path) -> None:
    """Plot the strongest linear component/target associations without causal claims."""
    features = [column for column in frame.columns if column != TARGET_COLUMN]
    correlations = frame[features + [TARGET_COLUMN]].corr(numeric_only=True)[TARGET_COLUMN]
    correlations = correlations.drop(TARGET_COLUMN).sort_values(
        key=lambda values: values.abs()
    ).tail(12)
    colors = ["#E45756" if value < 0 else "#4C78A8" for value in correlations.values]

    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(correlations.index, correlations.values, color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Pearson correlation with Class (1 = fraud)")
    axis.set_ylabel("Anonymised component")
    axis.set_title("Strongest absolute linear associations with target")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160)
    plt.close(figure)


def generate_eda_figures(frame: pd.DataFrame, figure_directory: Path) -> list[Path]:
    """Create the four Phase 4 figures and return their paths in display order."""
    figure_directory.mkdir(parents=True, exist_ok=True)
    figures = [
        ("01_class_distribution.png", _save_class_distribution),
        ("02_amount_distribution_by_class.png", _save_amount_distribution),
        ("03_fraud_by_elapsed_hour.png", _save_hourly_fraud_rate),
        ("04_top_target_correlations.png", _save_target_correlations),
    ]
    figure_paths: list[Path] = []
    for filename, function in figures:
        figure_path = figure_directory / filename
        function(frame, figure_path)
        figure_paths.append(figure_path)
    return figure_paths


def write_eda_summary(
    summary: dict[str, Any], figure_paths: list[Path], summary_path: Path
) -> None:
    """Persist facts and relative figure locations in a reviewable JSON record."""
    serialisable = summary | {
        "figure_paths": [str(path).replace("\\", "/") for path in figure_paths]
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(serialisable, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Create figures and the JSON EDA summary from the clean dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-data-path",
        type=Path,
        default=PROCESSED_DATA_DIRECTORY / CLEAN_FILENAME,
        help="Validated derived CSV input created by the cleaning workflow.",
    )
    parser.add_argument(
        "--figure-directory",
        type=Path,
        default=REPORT_DIRECTORY / "figures",
        help="Directory for generated PNG figures.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=REPORT_DIRECTORY / "eda_summary.json",
        help="JSON EDA-summary output path.",
    )
    arguments = parser.parse_args()

    if not arguments.clean_data_path.exists():
        parser.error("Clean data is missing. Run `python -m fraud_detection.data.clean` first.")

    frame = load_clean_dataset(arguments.clean_data_path)
    summary = build_eda_summary(frame)
    figure_paths = generate_eda_figures(frame, arguments.figure_directory)
    write_eda_summary(summary, figure_paths, arguments.summary_path)
    print(f"EDA summary written: {arguments.summary_path}")
    print(f"Figures written: {arguments.figure_directory}")


if __name__ == "__main__":
    main()
