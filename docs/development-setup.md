# Development Setup

## Supported runtime

Use Python **3.12** or **3.13**. This project has been verified with Python 3.12, including the TensorFlow/Keras autoencoder phase. Do not use Python 3.14 for this repository until all selected ML dependencies explicitly support it.

## Create the local environment (Windows PowerShell)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,api,app]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check src api app tests
```

`-e` installs the project in editable mode: later source-code changes are immediately available to tests and notebooks without reinstalling. VS Code is configured to discover `.venv\\Scripts\\python.exe` automatically when the project root is opened.

## Dependency groups

`pyproject.toml` is the source of truth for dependencies.

| Need | Command |
| --- | --- |
| Core data science and development | `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` |
| Full local Phase 11/12 API and Streamlit flow | `.\.venv\Scripts\python.exe -m pip install -e ".[dev,api,app]"` |
| API dependencies | `.\.venv\Scripts\python.exe -m pip install -e ".[api]"` |
| Streamlit interface | `.\.venv\Scripts\python.exe -m pip install -e ".[app]"` |
| Autoencoder phase | `.\.venv\Scripts\python.exe -m pip install -e ".[deep-learning]"` |
| Explainability phase | `.\.venv\Scripts\python.exe -m pip install -e ".[explainability]"` |
| XGBoost comparison | `.\.venv\Scripts\python.exe -m pip install -e ".[advanced-models]"` |

`requirements.txt` is provided for runtime app installs and `requirements-dev.txt` installs the development, API, and Streamlit groups used by the local Phase 11/12 flow. Both defer to the same `pyproject.toml` dependency definitions, preventing separate version lists from drifting.

## Run the native Phase 11 API and interface

The selected Phase 10 artifact must be available locally before serving:

```text
models/final/fraud_risk_random_forest_phase10.joblib
```

Start FastAPI from the repository root in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Use `http://127.0.0.1:8000/docs` to inspect the local interactive API documentation. In a second PowerShell window, start Streamlit:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The Streamlit client defaults to `http://127.0.0.1:8000/predict`. To point it at another approved local or HTTPS endpoint, set the full prediction URL in the shell before starting Streamlit:

```powershell
$env:FRAUD_API_URL = "http://127.0.0.1:8000/predict"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Likewise, set `FRAUD_MODEL_ARTIFACT_PATH` in the API process only when the verified final artifact is stored somewhere else. Relative paths resolve from the repository root. `FRAUD_PROJECT_ROOT` is an advanced deployment-only absolute path that tells an installed package where its approved provenance reports live; leave it unset for native development. Compose sets it to `/app` because its wheel is installed outside the source tree. `.env.example` is a safe reference template; this project does not automatically load a `.env` file, so export overrides through the shell or your process runner.

The API accepts exactly `Time`, `V1` through `V28`, and non-negative `Amount`. It rejects `Class`, which is a historical training/evaluation label rather than a live scoring input. See the [Phase 11 application and API guide](phase-11-application-and-api.md) for endpoint details and responsible-use limits.

## Project checks

Run these commands before a commit:

```powershell
.\.venv\Scripts\ruff.exe check src api app tests
.\.venv\Scripts\python.exe -m pytest
```

## Run the local Phase 12 Docker Compose demonstrator

Docker Engine 29.7.2 and Compose 5.4.0 have been verified locally. After checking the
approved model SHA-256 as described in the [Phase 12 runbook](phase-12-quality-packaging-and-deployment.md), run:

```powershell
docker compose config --quiet
docker compose up --build --detach
docker compose ps
```

The API is bound only to `http://127.0.0.1:8000` and the Streamlit interface only to
`http://127.0.0.1:8501`. When finished, stop the temporary local stack with
`docker compose down`. See the [local verification record](../reports/phase-12-local-release-verification.json)
for the completed evidence and the runbook for release boundaries.

## Data and secrets hygiene

- Do not commit raw, processed, external transaction data, trained model artefacts, or notebook checkpoints.
- Copy `.env.example` to `.env` only when required by a later phase; `.env` is ignored by Git.
- Do not put credentials, access tokens, or personal financial information in notebooks, code, tests, issues, or commits.
- Record permitted dataset provenance and licence in a Phase 3 data card.
