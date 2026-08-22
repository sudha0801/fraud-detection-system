# Project Structure

```text
fraud-detection-system/
├── .github/                     # CI quality and dependency-update workflows (Phase 12)
├── .dockerignore                # Excludes data, artifacts, and development-only files from images
├── api/                         # FastAPI service (Phase 11)
├── app/                         # Streamlit interface (Phase 11)
├── data/
│   ├── external/                # Approved externally sourced data, never committed by default
│   ├── processed/               # Derived datasets, never committed by default
│   └── raw/                     # Immutable source data, never committed by default
├── docs/                        # Planning, setup, data cards, and technical documentation
├── experiments/                 # Experiment records and reproducible run metadata
├── models/                      # Local trained artefacts, never committed by default
├── notebooks/                   # Exploration only; reusable logic belongs in src/
├── reports/
│   └── figures/                 # Reproducible PNG figures retained for documentation
├── src/
│   └── fraud_detection/
│       ├── data/                # Ingestion and validation
│       ├── evaluation/          # Metrics, threshold selection, comparisons
│       ├── features/            # Leakage-safe feature definitions and materialisation
│       ├── models/              # Training and inference components
│       ├── utils/               # Shared utilities
│       └── paths.py             # Repository-relative paths
├── tests/
│   ├── integration/             # End-to-end and API checks
│   └── unit/                    # Fast, isolated behaviour checks
├── .env.example                 # Safe configuration template
├── .gitignore                   # Data, model, secret, and cache exclusions
├── compose.yaml                  # Local-only API + UI deployment (Phase 12)
├── Dockerfile                    # Non-root runtime image; model stays outside the image
├── pyproject.toml               # Package metadata, dependencies, pytest, Ruff
├── requirements-dev.txt         # Development install shorthand
└── requirements.txt             # Runtime app install shorthand
```

The `src` layout prevents accidentally importing project code from the repository root during tests. It keeps the installation/import path used in development aligned with the one used later by the API and application. Raw/processed data and model artefacts are excluded from Git; the small, reproducible PNG EDA figures are retained for documentation and portfolio review.

Phase 11 adds `src/fraud_detection/serving/` for the verified model-loading, input-validation, and prediction contract shared by the FastAPI service and local Streamlit client. The `api/` and `app/` directories contain their thin delivery interfaces; neither replaces the reusable package code. Phase 12 adds the Docker Compose package and CI workflows. The approved model remains a local, read-only file mount; it is never copied into the image. The safe local deployment evidence lives in `reports/phase-12-local-release-verification.json`.
