# Phase 1: Delivery Roadmap and Exit Criteria

## Delivery roadmap

| Phase | Outcome | Key artefacts | Exit criterion |
| --- | --- | --- | --- |
| 1. Planning and requirements | Agreed problem, scope, evaluation, and delivery path. | Charter, requirements, data/evaluation plan, roadmap. | These documents reviewed; open decisions identified. |
| 2. Environment and repository | Reproducible local development foundation. | Folder structure, virtual environment guidance, dependency files, `.gitignore`, project tooling. | Clean install and starter tests/notebooks run. |
| 3. Dataset acquisition and understanding | Approved data source with a documented schema and baseline quality profile. | Data card, ingestion code, schema/quality report. | Dataset gates pass; target and split strategy confirmed. |
| 4. Cleaning and EDA | Evidence-backed understanding of data quality and fraud patterns. | Cleaning module, EDA notebook/report, figures. | Cleaning decisions and leakage audit documented. |
| 5. Feature engineering | Reusable, time-valid predictive features. | Feature module/catalogue and tests. | Features pass availability/leakage checks. |
| 6. Baseline and imbalance learning | Defensible supervised reference performance. | Logistic Regression, SMOTE/class-weight experiments. | Validation baselines recorded. |
| 7. Advanced supervised learning | Tuned nonlinear comparison. | Random Forest, optionally XGBoost, experiment records. | Candidate performance and complexity trade-off documented. |
| 8. Anomaly detection | Required unsupervised comparison. | Isolation Forest code, anomaly threshold protocol. | Score mapping and labelled evaluation completed. |
| 9. Autoencoder | Required deep anomaly comparison. | Keras model, reconstruction-error analysis. | Normal-training and threshold choices documented. |
| 10. Evaluation and selection | Final, honest model decision. | Metrics table, plots, model card, selection record. | One untouched-test evaluation and deployment contract approved. |
| 11. Application and API | Usable local fraud-risk demonstrator. | Streamlit app, FastAPI API, schemas, logging. | Valid/invalid requests tested end to end. |
| 12. Quality, packaging, and deployment | Portable, documented project ready for hosting. | Pytest suite, Docker files, deployment guide, final README. | Container build, test suite, and deployment runbook verified. |

## Phase 1 outcomes achieved

- The project purpose and limits are defined.
- Mandatory course requirements are translated into testable project requirements.
- The future dataset is constrained by quality, provenance, and leakage rules before selection.
- The evaluation procedure prevents the common errors of test-set SMOTE, threshold tuning on the test set, and accuracy-only claims.
- Later development has clear exit criteria rather than an unstructured list of technologies.

## Open decisions carried to later phases

| Decision | When it will be made | Basis |
| --- | --- | --- |
| Dataset selection | Phase 3 | Dataset gates, feature availability, licence, and fraud-label quality. |
| Time-based vs. stratified split | Phase 3 | Timestamp reliability and entity identifiers. |
| Exact feature catalogue/UI fields | Phases 3–5 | Actual data schema and time-of-prediction availability. |
| Whether to use XGBoost/SHAP/PySpark | Phases 7, 10, and 12 | Demonstrated added value, compatibility, and scope. |
| Deployment provider | Phase 12 | Final artefact size, service needs, cost, and user preference. |
| Numeric operating threshold | Phase 10 | Validation-only metric and review-capacity analysis. |

## Phase 2 entry checklist

- [x] Project outcome and scope agreed in writing.
- [x] Required methods and metrics identified.
- [x] Data, leakage, and evaluation principles set.
- [x] Delivery phases and ownership boundaries set.
- [x] Create repository structure and Python 3.12 virtual environment.
- [x] Select initial dependency versions based on the verified local runtime.
- [x] Add developer tooling, `.gitignore`, and test configuration.

Phase 2 does **not** acquire a dataset or train a model; those actions begin only after the environment and repository foundation are in place.
