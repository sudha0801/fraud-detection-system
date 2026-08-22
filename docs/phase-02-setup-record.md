# Phase 2: Setup Record

## Completed foundation

- Initialised a local Git repository with `main` as its default branch.
- Created a Python 3.12 virtual environment at `.venv` (deliberately ignored by Git).
- Adopted a `src` package layout with importable `fraud_detection` modules.
- Added core data-science dependencies and optional groups for API, Streamlit, TensorFlow/Keras, SHAP, and XGBoost.
- Added Pytest, Ruff, coverage configuration, VS Code recommendations, EditorConfig, safe environment-variable template, and Git data/model/secret exclusions.
- Created the planned data, notebook, experiment, report, model, application, API, source, and test directories.

## Verification performed

| Check | Result |
| --- | --- |
| Python interpreter | Python 3.12.10 |
| Editable development install | Installed `fraud-detection-system==0.1.0` successfully |
| Dependency consistency | `pip check` completed with no broken requirements |
| Unit tests | 2 passed |
| Lint | `ruff check src tests` passed |
| Git exclusions | `.venv` confirmed ignored; data and model artefacts are excluded by default |

## Dependency decisions

The core install contains only the libraries needed for data work, classical ML, imbalance treatment, visualisation, and tests. Web/API, Streamlit, TensorFlow/Keras, SHAP, and XGBoost are opt-in groups so that early work stays reproducible and lightweight.

The TensorFlow extra starts at version 2.21 because the currently published package declares Python 3.12/3.13 support and a NumPy requirement of at least 1.26. Python 3.12 remains the recommended project interpreter. See the [published TensorFlow package metadata](https://pypi.org/pypi/tensorflow/json).

## Phase 3 entry criteria

Phase 3 may now select a dataset. It must follow the Phase 1 data gates:

1. Record source, licence, download date/version, schema, and target definition in a data card.
2. Keep raw data immutable under `data/raw/` and out of Git by default.
3. Establish the class distribution, quality profile, feature availability, and split strategy before any model is trained.
4. Do not design app fields or engineer features until the selected schema has been inspected.

No dataset has been acquired and no model has been trained in this phase.
