# Phase 12 local release verification

Verified locally on 2026-08-22 with Docker Engine 29.7.2 and Docker Compose 5.4.0. This record covers packaging and local deployment readiness; it is not a tagged, published, or remote production release.

## Result

- The API and Streamlit services built successfully and reached healthy status on loopback-only ports `127.0.0.1:8000` and `127.0.0.1:8501`.
- The API loaded `phase10-rf_engineered_weighted_d20` at the fixed `0.15` review threshold and verified the approved artifact SHA-256: `114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf`.
- A synthetic transaction completed through the UI container to the API container. Scores were bounded, the recommendation matched the threshold rule, and `Class` and negative `Amount` requests were rejected with HTTP 422.
- Both containers run as the non-root `fraudapp` user, have read-only root filesystems, drop all Linux capabilities, set `no-new-privileges`, and mount only the approved model file read-only.
- API completion logs record the request ID, model version, recommendation, and score without raw transaction-field assignments.

## Evidence

The machine-readable record is [phase-12-local-release-verification.json](phase-12-local-release-verification.json). It includes the local image IDs, service checks, model provenance, and release gates.

## Boundary

The service remains decision support only: it recommends human review and never makes an automated fraud decision or adverse action. The locked Phase 10 final-test evaluation was not rerun in this phase.

Before any remote release, create a source-control commit and tag, publish immutable images to an approved registry, and add environment-appropriate HTTPS, authentication, secrets handling, and centralized monitoring.
