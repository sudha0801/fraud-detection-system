"""Smoke tests for the repository foundation."""

from fraud_detection import __version__
from fraud_detection.paths import (
    EXTERNAL_DATA_DIRECTORY,
    MODEL_DIRECTORY,
    PROCESSED_DATA_DIRECTORY,
    PROJECT_ROOT,
    RAW_DATA_DIRECTORY,
    REPORT_DIRECTORY,
)


def test_package_has_initial_version() -> None:
    """The installable package exposes its declared initial version."""
    assert __version__ == "0.1.0"


def test_expected_project_directories_exist() -> None:
    """Repository-relative paths resolve to the planned project directories."""
    assert PROJECT_ROOT.name == "fraud-detection-system"
    for directory in (
        RAW_DATA_DIRECTORY,
        PROCESSED_DATA_DIRECTORY,
        EXTERNAL_DATA_DIRECTORY,
        MODEL_DIRECTORY,
        REPORT_DIRECTORY,
    ):
        assert directory.is_dir()
