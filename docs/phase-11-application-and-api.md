# Phase 11: Local Application and API

## Purpose

Phase 11 makes the Phase 10 deployment candidate usable as a **local review-support demonstrator**. It does not retrain a model, tune a threshold, or access the frozen test partition. FastAPI serves the locked model contract, and Streamlit provides a small form that sends one current transaction to that API.

Every result is a recommendation for a qualified human reviewer. It is not an automated fraud finding, transaction block, approval, decline, or other adverse action.

## Locked model contract

The service uses only the model selected in Phase 10:

| Item | Locked value |
| --- | --- |
| Candidate | `rf_engineered_weighted_d20` |
| Artifact | `models/final/fraud_risk_random_forest_phase10.joblib` |
| SHA-256 | `114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf` |
| Feature set | `amount_engineered` |
| Review threshold | `0.15` |
| Score | `predict_proba(...)[1]` model risk score, not a calibrated fraud probability |

At load time, the service reads the Phase 10 selection/evaluation records and verifies the artifact checksum before using it. If the artifact is missing, altered, or does not match the finalized contract, the service refuses to produce a prediction.

The API receives source fields, then derives `Amount_log1p` and `Amount_is_zero` internally with the existing feature function. It never asks callers to construct model-only features themselves.

## Install and start locally

From the repository root, install the development, API, and Streamlit dependency groups:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,api,app]"
```

Confirm that the final local artifact exists at the path shown above. It is intentionally ignored by Git, so a fresh clone needs the approved generated artifact restored before the API can score a request.

Start FastAPI in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The interactive API documentation is then available at `http://127.0.0.1:8000/docs`.

Start Streamlit in a second PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

By default, Streamlit sends requests to `http://127.0.0.1:8000/predict`. To use another approved HTTP(S) endpoint, export the complete prediction URL before launching Streamlit:

```powershell
$env:FRAUD_API_URL = "http://127.0.0.1:8000/predict"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

`FRAUD_MODEL_ARTIFACT_PATH` may similarly override the artifact path for the API process. Its default is the locked relative path above. The service accepts a relative path from the repository root or an absolute local path, but checksum validation still applies. `.env.example` is a reference template only; export values in the shell or configure them through the process runner because `.env` is not loaded automatically.

## API endpoints

| Method and path | Purpose | Safe response content |
| --- | --- | --- |
| `GET /health` | Check that the selected verified model is available. | Status, model version, review threshold. |
| `GET /metadata` | Inspect the public serving contract. | Feature names, threshold, artifact SHA-256, score interpretation, and decision policy. |
| `POST /predict` | Score one valid current transaction. | Request ID, model version, score, review recommendation, threshold, and human-review policy. |

Use `/health` first when diagnosing a local start-up problem. A missing or invalid model artifact yields an unavailable response instead of silently falling back to a different model.

## Prediction request contract

`POST /predict` accepts one JSON object with **exactly** these numeric source fields, in the benchmark’s source-feature order:

```text
Time, V1, V2, ..., V28, Amount
```

Validation rules:

- Every field is required and must be finite numeric data.
- `Time` and `Amount` must be non-negative.
- `V1` through `V28` are anonymised PCA source components from the approved benchmark dataset.
- `Class` is forbidden. It is a historical label used for training and evaluation, not data available for a live prediction.
- Extra fields are rejected rather than ignored.

The API computes the two amount-derived model features itself and supplies the fixed 31-column `amount_engineered` model order. Callers must not submit `Amount_log1p`, `Amount_is_zero`, or the historical `Class` label.

For a valid request, the response includes a `score`, `review_recommended`, `review_threshold`, `model_version`, and a human-readable `message`. It also includes `human_review_required: true` and a decision-policy reminder. `review_recommended` is `true` when `score >= 0.15`.

The score is a ranking-oriented model output, not a calibrated likelihood that a transaction is fraudulent. A result below the review threshold does not prove legitimacy; a result at or above it does not prove fraud.

## Privacy, logging, and responsible use

- The application does not read raw, processed, training, validation, or frozen-test data while serving a request.
- The API intentionally does not log raw transaction fields. Its completion log contains only a request ID, model version, recommendation state, and score.
- Keep the local server bound to `127.0.0.1` for this demonstrator. Any broader exposure, authentication, authorization, TLS, rate limits, input-retention policy, and operational security review belong to a deliberate deployment design.
- The Streamlit interface omits `Class` and clearly shows each result as decision support for human review.
- The benchmark’s anonymised inputs and historical labels do not make this a production banking system. Do not send personal financial information to the demonstrator or use it to make automated adverse decisions.

## Phase 12 packaging follow-up

Phase 12 adds the local Docker Compose packaging and deployment runbook while preserving this exact artifact, checksum, input schema, threshold, and human-review policy. See the [Phase 12 quality, packaging, and deployment runbook](phase-12-quality-packaging-and-deployment.md) for the required preflight integrity check, Compose commands, health and synthetic smoke verification, rollback guidance, and known production boundaries.

The Docker CLI was not available in the development environment, so container build/run validation remains a required check on a Docker-enabled machine. Phase 12 does not use the frozen Phase 10 test data to change the model, feature set, or `0.15` threshold. Any future model iteration needs a separately governed evaluation dataset and deployment review.
