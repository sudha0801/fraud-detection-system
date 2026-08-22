# Phase 12: Quality, Packaging, and Local Deployment

## Verification status

Docker Engine and Compose are available on the development machine. The repository's
Dockerfile, `compose.yaml`, and `.dockerignore` have now passed local packaging
verification for the **local-only** API and Streamlit demonstrator: the images built,
both services reached their health checks, the API contract and validation failures were
smoke-tested with synthetic input, the UI boundary was exercised, and focused logs were
reviewed for raw-input privacy.

The detailed command evidence belongs in
[`reports/phase-12-local-release-verification.json`](../reports/phase-12-local-release-verification.json).
Local verification does not create a source commit or tag, and it does not authorize a
public deployment. The [release checklist](phase-12-release-checklist.md) remains the
promotion checklist for a later formally versioned release.

Phase 12 packages the locked Phase 10 model and Phase 11 application. It does not retrain a model, alter a threshold, make a new model-selection decision, or access the frozen final-test partition.

## Locked serving contract

| Item | Locked value |
| --- | --- |
| Selected candidate | `rf_engineered_weighted_d20` |
| Model version | `phase10-rf_engineered_weighted_d20` |
| Artifact | `models/final/fraud_risk_random_forest_phase10.joblib` |
| SHA-256 | `114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf` |
| Feature set | `amount_engineered` |
| External request fields | `Time`, `V1` through `V28`, and `Amount` only |
| Derived features | `Amount_log1p` and `Amount_is_zero`, created inside the service |
| Forbidden request field | `Class` |
| Review threshold | `0.15` |
| Output policy | Human-review recommendation only; never an automated adverse action |

The API verifies the artifact checksum against the Phase 10 provenance reports before loading it. Do not submit `Class`, `Amount_log1p`, or `Amount_is_zero`; they are not live request fields. A score is a ranking-oriented model output, not proof of fraud or a calibrated probability. A result at or above `0.15` asks for human review; it does not block, approve, decline, or otherwise decide a transaction.

The one guarded Phase 10 final-test evaluation has already been consumed. Never rerun `fraud_detection.models.final_evaluation --confirm-final-test`, copy final-test rows into a smoke request, or use the frozen test partition for monitoring or threshold tuning.

## What Docker Compose runs locally

Compose creates two services:

| Service | What it does | Host address |
| --- | --- | --- |
| `api` | Loads the checksum-verified model and serves FastAPI endpoints. | `http://127.0.0.1:8000` |
| `ui` | Shows the Streamlit human-review interface and calls the API. | `http://127.0.0.1:8501` |

The flow is intentionally local:

```text
Your browser
  -> http://127.0.0.1:8501 -> ui container
                                  -> http://api:8000/predict -> api container
Your browser
  -> http://127.0.0.1:8000 -> api container -> read-only Phase 10 model mount
```

`127.0.0.1` in a browser means the host computer. Inside a container, `127.0.0.1` means that same container, not the other service. For that reason, the Streamlit service uses the Compose service name `api` to reach `http://api:8000/predict`.

The model is not included in the image. Compose mounts only
`models/final/fraud_risk_random_forest_phase10.joblib` into the API container as a
read-only file. The UI has no model mount and does not load a model. Both published host
ports are bound to loopback, so the current configuration is not intended to expose the
demonstrator to a LAN or the public internet.

## Before starting

Run all commands from the repository root, the directory containing `compose.yaml`.

1. Confirm Docker Engine or Docker Desktop is running. Docker being installed is not enough if its engine is stopped.

   ```powershell
   docker version
   docker compose version
   ```

2. Confirm the approved artifact exists and has the locked checksum. This reads only the artifact; it does not read any dataset.

   ```powershell
   $artifact = "models\final\fraud_risk_random_forest_phase10.joblib"
   $expectedSha256 = "114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf"

   if (-not (Test-Path -LiteralPath $artifact -PathType Leaf)) {
       throw "Missing approved Phase 10 artifact: $artifact"
   }

   $actualSha256 = (Get-FileHash -LiteralPath $artifact -Algorithm SHA256).Hash.ToLowerInvariant()
   if ($actualSha256 -ne $expectedSha256) {
       throw "Artifact checksum mismatch. Do not start Compose."
   }
   ```

3. Validate the resolved Compose configuration before building.

   ```powershell
   docker compose config
   ```

If a preflight command fails, stop there and fix the Docker engine, path, file-sharing setting, or artifact problem. Do not bypass the checksum, replace the artifact in place, or remove the read-only mount to force a start.

## Start the local demonstrator

Build the image and start both services in the background:

```powershell
docker compose up --build --detach
docker compose ps
```

The first build can take several minutes because it downloads the base image and Python dependencies. Wait for the API to show `healthy` in `docker compose ps` before using the API or opening the UI. If it does not become healthy, inspect the focused logs:

```powershell
docker compose logs --tail 100 api
docker compose logs --tail 100 ui
```

Once the services are ready, open:

- Streamlit interface: `http://127.0.0.1:8501`
- API health endpoint: `http://127.0.0.1:8000/health`
- Interactive API documentation: `http://127.0.0.1:8000/docs`

Do not change the published port mappings from `127.0.0.1` to `0.0.0.0` or a public host address without a separate security, privacy, and deployment review.

## Health and synthetic smoke checks

After the API is healthy, verify its health and locked metadata:

```powershell
$health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
$metadata = Invoke-RestMethod -Uri "http://127.0.0.1:8000/metadata"
$health
$metadata | Select-Object model_version, review_threshold, artifact_sha256
```

Then send a synthetic unlabelled request. It is a contract and connectivity check, not a performance evaluation. Do not substitute real financial information or any row from training, validation, or the frozen test data.

```powershell
$payload = [ordered]@{ Time = 0.0 }
1..28 | ForEach-Object { $payload["V$_"] = 0.0 }
$payload["Amount"] = 0.0

$prediction = Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8000/predict" `
    -ContentType "application/json" `
    -Body ($payload | ConvertTo-Json -Compress)

$prediction | Select-Object request_id, model_version, score, review_recommended, review_threshold, human_review_required
```

Check that the response has the locked model version, the `0.15` review threshold, a score from 0 to 1, and `human_review_required` set to `true`. Do not expect a particular score from this synthetic request. Treat `review_recommended` only as a request for a qualified person to review the transaction.

Also confirm the API rejects invalid request shapes rather than scoring them. For example, a request containing `Class`, missing one of `V1` through `V28`, or with a negative `Time` or `Amount` should return HTTP 422.

The Streamlit UI boundary has also been exercised locally: the form exposes `Time`,
`V1` through `V28`, and `Amount`, does not collect `Class`, and frames results as a
human-review recommendation. Repeat a visual browser check before a person relies on a
new build or configuration.

## Stop the stack

Stop the local services when validation is complete:

```powershell
docker compose down
```

This removes the Compose containers and network. It does not remove the host file at `models/final/fraud_risk_random_forest_phase10.joblib`. Keep the artifact in trusted storage and do not change it while the API is running.

## Verification record

The completed local verification is recorded in
[`reports/phase-12-local-release-verification.json`](../reports/phase-12-local-release-verification.json).
It records only safe, non-dataset evidence. Do not add raw transaction fields, real
financial information, or data-partition contents to that record.

| Evidence item | Local verification status | Evidence location |
| --- | --- | --- |
| Docker Engine and Compose availability | Verified | Local release verification record |
| Approved artifact checksum | Verified against the locked SHA-256 | Local release verification record |
| Resolved Compose configuration | Verified | Local release verification record |
| Image build | Verified locally | Local release verification record; retain the actual image identifier there |
| API health and metadata lock | Verified | Local release verification record |
| Synthetic prediction and validation failures | Verified with synthetic input only | Local release verification record |
| Streamlit UI wording and input boundary | Verified locally | Local release verification record |
| Local-only port bindings and log privacy | Verified | Local release verification record |
| Source quality checks | Verified locally | Local release verification record |
| Source revision/tag and public deployment | Not performed | Required before formal promotion, not part of this local verification |

## Quality, security, and release boundaries

- Run source quality checks separately from Docker validation. They must not trigger data acquisition, training, retraining, threshold tuning, or the guarded final evaluation.
- The API and model-service tests may use synthetic source records. They must not load raw, processed, training, validation, or frozen-test data.
- Keep only the approved artifact mounted read-only. A filename match does not approve a different artifact; the checksum and Phase 10 provenance records must match.
- Do not put credentials, personal financial information, raw transaction data, test rows, or raw request payloads in images, Docker arguments, environment files, source control, or general-purpose logs.
- This Compose setup has no authentication, authorization, TLS termination, rate limiting, secret management, durable audit store, case-management workflow, public ingress, high availability, or monitoring backend. It is a local educational demonstrator, not a production deployment.
- A model change requires a separately governed data, evaluation, approval, artifact, and release process. Replacing only the mounted `.joblib` file is not a valid rollout or rollback.

## Phase 12 exit criteria

The local Phase 12 packaging and verification work is complete once the completed record
contains real evidence for the approved artifact checksum, Compose validation, image
build, API health, metadata contract, synthetic API smoke check, Streamlit UI boundary,
local-only exposure, source quality checks, and image identifier. The record must also
state explicitly that no raw, processed, training, validation, or frozen Phase 10 test
partition was read during packaging or local release validation.

A formal release or any non-local deployment remains a separate gate: it needs a
committed and tagged source revision, an approved image identifier, and the security,
privacy, and operational controls listed above.
