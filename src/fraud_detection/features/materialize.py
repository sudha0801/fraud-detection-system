"""Build Phase 5 feature partitions from Phase 4 clean data, split first."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from fraud_detection.data.acquire import file_checksum
from fraud_detection.data.clean import CLEAN_FILENAME, load_clean_dataset
from fraud_detection.data.split import SPLIT_NAMES, chronological_holdout
from fraud_detection.features.engineering import (
    DERIVED_FEATURE_COLUMNS,
    MODEL_FEATURE_SETS,
    SOURCE_FEATURE_COLUMNS,
    create_features,
    feature_catalog,
)
from fraud_detection.paths import PROCESSED_DATA_DIRECTORY, PROJECT_ROOT, REPORT_DIRECTORY

PHASE5_PARTITION_FILENAMES = {
    "train": "creditcard_phase5_train.csv.gz",
    "validation": "creditcard_phase5_validation.csv.gz",
    "test": "creditcard_phase5_test.csv.gz",
}


def _project_relative(path: Path) -> str:
    """Return a portable project-relative POSIX path."""
    return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")


def _write_partition(frame: pd.DataFrame, destination: Path) -> None:
    """Write a compressed partition without adding a CSV index feature."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        destination,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )


def _verify_materialized_partitions(
    partitions: dict[str, pd.DataFrame], split_manifest: dict[str, Any]
) -> None:
    """Assert the featured partitions retain the frozen temporal split boundaries."""
    total_rows = sum(len(partition) for partition in partitions.values())
    manifest_rows = sum(
        details["row_count"] for details in split_manifest["partitions"].values()
    )
    if total_rows != manifest_rows:
        raise RuntimeError("Feature partitions do not contain the frozen split's complete row set.")

    train, validation, test = (partitions[name] for name in SPLIT_NAMES)
    if train["Time"].max() >= validation["Time"].min():
        raise RuntimeError("Featured train and validation partitions share a timestamp.")
    if validation["Time"].max() >= test["Time"].min():
        raise RuntimeError("Featured validation and test partitions share a timestamp.")


def build_feature_manifest(
    *,
    clean_data_path: Path,
    featured_partitions: dict[str, pd.DataFrame],
    split_manifest: dict[str, Any],
    output_paths: dict[str, Path],
) -> dict[str, Any]:
    """Build an auditable record of data lineage and Phase 5 feature definitions."""
    return {
        "manifest_schema_version": 2,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "input_dataset": {
            "path": _project_relative(clean_data_path),
            "sha256": file_checksum(clean_data_path),
        },
        "pipeline_order": [
            "load validated Phase 4 clean data",
            "create frozen chronological train/validation/test partitions",
            "apply stateless feature transforms to each partition independently",
            "write versioned Phase 5 partition outputs",
        ],
        "fitted_or_target_dependent_transforms": [],
        "resampling": "not applied",
        "source_feature_columns": SOURCE_FEATURE_COLUMNS,
        "derived_feature_columns": DERIVED_FEATURE_COLUMNS,
        "model_feature_sets": MODEL_FEATURE_SETS,
        "target_handling": "Class is a label only and is excluded from every feature set.",
        "feature_catalog": feature_catalog(),
        "rejected_feature_families": [
            "Customer, merchant, device, location, and category fields are absent from this data.",
            "Historical/frequency features require entities not present in the source schema.",
            (
                "Calendar cycles are invalid because Time is elapsed seconds, not a calendar "
                "timestamp."
            ),
            (
                "Target encodings, supervised selection, scaling, and SMOTE are deferred to "
                "later phases."
            ),
        ],
        "split_manifest_path": "reports/phase-05-chronological-split.json",
        "split_protocol": split_manifest["protocol"],
        "partition_outputs": {
            name: {
                "path": _project_relative(output_paths[name]),
                "row_count": int(len(featured_partitions[name])),
                "file_sha256": file_checksum(output_paths[name]),
            }
            for name in SPLIT_NAMES
        },
    }


def _write_json(payload: dict[str, Any], destination: Path) -> None:
    """Write a deterministic, human-readable JSON file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    """Materialise the Phase 5 split-first feature artefacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-data-path",
        type=Path,
        default=PROCESSED_DATA_DIRECTORY / CLEAN_FILENAME,
        help="Validated clean CSV created by Phase 4.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=PROCESSED_DATA_DIRECTORY,
        help="Destination for named Phase 5 feature partitions.",
    )
    parser.add_argument(
        "--feature-manifest-path",
        type=Path,
        default=REPORT_DIRECTORY / "phase-05-feature-manifest.json",
        help="Destination for the Phase 5 feature-lineage manifest.",
    )
    parser.add_argument(
        "--split-manifest-path",
        type=Path,
        default=REPORT_DIRECTORY / "phase-05-chronological-split.json",
        help="Destination for the frozen Phase 5 chronological split manifest.",
    )
    arguments = parser.parse_args()
    if not arguments.clean_data_path.exists():
        parser.error("Clean data is missing. Run `python -m fraud_detection.data.clean` first.")

    clean_frame = load_clean_dataset(arguments.clean_data_path)
    source_partitions, split_manifest = chronological_holdout(clean_frame)
    featured_partitions = {
        name: create_features(source_partitions[name]) for name in SPLIT_NAMES
    }
    _verify_materialized_partitions(featured_partitions, split_manifest)

    output_paths = {
        name: arguments.output_directory / PHASE5_PARTITION_FILENAMES[name] for name in SPLIT_NAMES
    }
    for name in SPLIT_NAMES:
        _write_partition(featured_partitions[name], output_paths[name])

    feature_manifest = build_feature_manifest(
        clean_data_path=arguments.clean_data_path,
        featured_partitions=featured_partitions,
        split_manifest=split_manifest,
        output_paths=output_paths,
    )
    _write_json(split_manifest, arguments.split_manifest_path)
    _write_json(feature_manifest, arguments.feature_manifest_path)

    print(f"Feature manifest written: {arguments.feature_manifest_path}")
    print(f"Split manifest written: {arguments.split_manifest_path}")
    for name in SPLIT_NAMES:
        print(f"{name.title()} partition written: {output_paths[name]}")


if __name__ == "__main__":
    main()
