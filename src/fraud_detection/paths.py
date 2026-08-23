"""Central filesystem locations used by the project.

The module intentionally has no side effects: directories are created by setup or
the feature that owns them, not merely by importing application code.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"
RAW_DATA_DIRECTORY = DATA_DIRECTORY / "raw"
PROCESSED_DATA_DIRECTORY = DATA_DIRECTORY / "processed"
EXTERNAL_DATA_DIRECTORY = DATA_DIRECTORY / "external"
MODEL_DIRECTORY = PROJECT_ROOT / "models"
REPORT_DIRECTORY = PROJECT_ROOT / "reports"
