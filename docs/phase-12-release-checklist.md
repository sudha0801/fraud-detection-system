# Phase 12: Packaging and Local Release Checklist

Use this checklist to preserve the completed local verification and to prepare any later
formal promotion of the Docker Compose demonstrator. It is deliberately evidence-driven:
leave a formal-promotion item unchecked until its command or observation has actually
happened, and attach or link the resulting output in the release record.

## Local verification status

- Docker Engine and Compose availability, resolved Compose configuration, local image builds,
  service health, API metadata, synthetic API checks, invalid-input handling, UI boundary,
  local-only port bindings, focused-log privacy, and source quality checks have been
  verified locally.
- The evidence is recorded in
  [`reports/phase-12-local-release-verification.json`](../reports/phase-12-local-release-verification.json).
  It contains safe operational results only; it must never contain raw transaction fields
  or dataset rows.
- This is local verification, not a tagged source release or a public deployment. A
  committed/tagged revision and the remaining promotion controls below are still required
  before broader use.
- The Phase 10 final test is frozen and its one guarded evaluation has already been used.
  Phase 12 did not read it and must never rerun it.

## Locked release contract

| Item | Required value |
| --- | --- |
| Artifact | `models/final/fraud_risk_random_forest_phase10.joblib` |
| Artifact SHA-256 | `114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf` |
| Model version | `phase10-rf_engineered_weighted_d20` |
| Source request fields | `Time`, `V1` through `V28`, and `Amount` only |
| Derived model fields | `Amount_log1p` and `Amount_is_zero`, created by the service |
| Forbidden field | `Class` |
| Review threshold | `0.15` |
| Decision policy | Human-review recommendation only; no automated adverse action |

The service must fail closed if the approved artifact or either Phase 10 provenance report is missing or inconsistent. Do not treat a matching filename as approval for a different model.

## Local release record

The local verification record is
[`reports/phase-12-local-release-verification.json`](../reports/phase-12-local-release-verification.json).
It is the source of truth for the actual Docker/Compose versions, artifact checksum,
image identifier, command results, and data-boundary statement. Do not invent an image
digest, commit ID, command result, score, or timestamp.

| Field | Local verification state | Needed for formal promotion |
| --- | --- | --- |
| Release owner | Recorded in the local record when assigned | Accountable release owner |
| Source revision and tag | No formal tagged release | Exact committed revision and tag |
| Docker Engine and Compose versions | Verified locally | Carry forward or reverify in the target environment |
| Artifact path and SHA-256 | Verified against the locked contract | Reverify before promotion |
| Compose configuration output | Verified locally | Preserve target-environment output |
| Image name and identifier | Verified locally | Approved immutable image identifier |
| API health and metadata evidence | Verified locally | Re-run in the target environment |
| Synthetic prediction evidence | Verified locally | Re-run with synthetic input only |
| UI boundary | Verified programmatically and via local endpoint | Human visual acceptance if a user-facing deployment is approved |
| Data-boundary statement | Confirmed for local verification | Reconfirm for every promotion |

## 1. Formal promotion preflight

The unchecked items in this section are intentionally for a later formal release. They
do not negate the completed local verification recorded above.

- [ ] Work from the repository root, which contains `compose.yaml`.
- [ ] Record the exact source state before packaging. A clean, committed, tagged revision is preferred for a release or rollback target.

  ```powershell
  git status --short
  git rev-parse HEAD
  ```

- [ ] Confirm Docker Engine is running and Compose v2 is available. Installation alone is not a runtime check.

  ```powershell
  docker version
  docker compose version
  ```

- [ ] Install the declared Python dependencies when source quality checks are part of this release.

  ```powershell
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -e ".[dev,api,app]"
  .\.venv\Scripts\python.exe -m pip check
  ```

- [ ] Run the source quality gate separately from container validation, and record its real output. Do not run acquisition, training, or final-evaluation commands as part of this step.

  ```powershell
  .\.venv\Scripts\python.exe -m ruff check src api app tests
  .\.venv\Scripts\python.exe -m pytest
  ```

## 2. Artifact and provenance preflight

- [ ] Confirm the approved artifact exists and its SHA-256 exactly matches the locked contract.

  ```powershell
  $artifactPath = "models/final/fraud_risk_random_forest_phase10.joblib"
  $expectedSha256 = "114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf"

  if (-not (Test-Path -LiteralPath $artifactPath -PathType Leaf)) {
      throw "Final model artifact is missing."
  }

  $actualSha256 = (Get-FileHash -LiteralPath $artifactPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actualSha256 -ne $expectedSha256) {
      throw "Final model checksum mismatch."
  }

  Get-Item -LiteralPath $artifactPath | Select-Object FullName, Length
  ```

- [ ] Confirm both required non-data provenance reports are present and unchanged:

  - `reports/phase-10-model-selection.json`
  - `reports/phase-10-final-test-evaluation.json`

- [ ] Confirm only `models/final/fraud_risk_random_forest_phase10.joblib` is mounted read-only into `api`, not copied into the image or mounted into `ui`.
- [ ] Stop if any artifact or provenance check fails. Do not introduce a fallback model, change the checksum, or edit a report to make the service start.

## 3. Compose configuration and build

- [ ] Validate the resolved local Compose configuration before building.

  ```powershell
  docker compose config
  ```

- [ ] Confirm the intended localhost-only ports in the resolved output:

  - API: `127.0.0.1:8000:8000`
  - Streamlit: `127.0.0.1:8501:8501`

- [ ] Confirm the Streamlit environment points to `http://api:8000/predict`, not `127.0.0.1`. Within a container, `127.0.0.1` means that same container, so it cannot reach the API service.
- [ ] Build and start the local stack.

  ```powershell
  docker compose up --build --detach
  docker compose ps
  ```

- [ ] Save build output and record the actual image name/digest. If the API does not become healthy, inspect logs instead of guessing.

  ```powershell
  docker compose logs --tail 100 api
  docker compose logs --tail 100 ui
  ```

## 4. Runtime verification

Run these only after `docker compose ps` shows `api` as healthy. The requests below are synthetic and unlabelled; they must not be replaced with raw financial data or project dataset rows.

- [ ] Verify the local API health and metadata endpoints.

  ```powershell
  Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
  Invoke-RestMethod -Uri "http://127.0.0.1:8000/metadata"
  ```

- [ ] Confirm metadata reports `phase10-rf_engineered_weighted_d20`, threshold `0.15`, and the locked artifact checksum.
- [ ] Send a synthetic source-shaped request.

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

- [ ] Confirm the response has a bounded score, `review_threshold` `0.15`, and `human_review_required` set to `true`. It is not necessary or appropriate to expect a particular synthetic score.
- [ ] Confirm invalid requests are rejected with HTTP 422: one with `Class`, one missing a required field, and one with a negative `Time` or `Amount`.
- [ ] Open `http://127.0.0.1:8501` in a local browser before approving a person-facing deployment. Confirm the form does not collect `Class` and frames every result as a human-review recommendation, never an automatic decision. The local Phase 12 verification already exercised this boundary programmatically and through the UI endpoint.
- [ ] Inspect focused container logs. They may contain operational metadata such as request ID, model version, recommendation state, and score, but they must not contain raw transaction field values.

## 5. Data-boundary and final-test protection

- [ ] Confirm the Docker image and Compose mounts exclude `data/raw`, `data/processed`, and `data/external`.
- [ ] Do not run `fraud_detection.models.final_evaluation --confirm-final-test`, alter the test-access ledger, or copy test rows into a smoke request.
- [ ] Do not use packaging results to retrain, tune the `0.15` threshold, select a feature set, or revise Phase 10 test metrics.
- [ ] State explicitly in the release record that no raw, processed, training, validation, or frozen final-test partition was read during Phase 12 verification.

## 6. Stop, rollback, and exposure controls

- [ ] Stop the local stack after validation unless an approved local operator is actively using it.

  ```powershell
  docker compose down
  ```

- [ ] Record a rollback bundle: source revision/tag, image digest, Compose configuration, Phase 10 provenance-report versions, approved artifact checksum, and verification evidence.
- [ ] Never point an older image at a different model just because the filename is familiar. A rollback must use its matching approved artifact and provenance reports.
- [ ] Keep host port bindings local. Broader exposure requires separately approved authentication, authorization, TLS, rate limiting, monitoring, incident handling, privacy, and security controls.

## Formal promotion gate

Local Phase 12 verification is complete and evidenced in the local release record. Do
not promote it to a formal release or any non-local deployment until every applicable
item above has real evidence recorded by the Phase 12 owner, including a committed/tagged
source revision, artifact checksum, target Compose configuration, approved immutable image
identifier, API health, metadata, synthetic API result, UI wording, focused-log review,
and data-boundary confirmation. A passing image build alone is never evidence that the
model may make automated fraud decisions.
