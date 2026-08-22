# Phase 1: Project Charter and Requirements

## 1. Project definition

| Item | Decision |
| --- | --- |
| Project name | Intelligent Financial Fraud Detection System |
| Problem | Identify transactions that warrant fraud investigation while keeping unnecessary reviews manageable. |
| Primary users | Fraud analysts and a demonstration user entering a transaction in the web application. |
| Primary output | Fraud probability/anomaly score, `legitimate` or `suspicious` label, risk tier, and (where supported) explanation. |
| Business value | Earlier review of likely fraud, reduced missed fraud, and a transparent comparison of detection strategies. |
| Delivery style | Incremental, reproducible, documented Python project. |

### Problem statement

Fraud is rare, dynamic, and costly. A model that predicts every transaction as legitimate may be highly accurate yet operationally useless. This project will use labelled transaction data to assess fraud risk and will also evaluate anomaly detection for situations where labels are incomplete or delayed.

### Technical objective

Build a reproducible pipeline that cleans and transforms transaction data, engineers defensible features, trains multiple fraud-detection approaches, evaluates them without leakage, and exposes the selected model through an API and interface.

## 2. Scope

### In scope

- Dataset provenance, profiling, cleaning, EDA, and fraud-pattern analysis.
- Feature engineering appropriate to the fields actually available in the chosen dataset.
- A stratified baseline classifier (Logistic Regression) and at least one nonlinear supervised model (Random Forest; XGBoost is conditional).
- Imbalance handling using SMOTE within the training process, plus comparison with class weighting where useful.
- Isolation Forest and a TensorFlow/Keras autoencoder for anomaly detection.
- Evaluation using F1-score and ROC-AUC, plus precision, recall, PR-AUC, confusion matrices, threshold analysis, and training time.
- A documented model-selection decision, explainability appropriate to the selected model, FastAPI, Streamlit, tests, Docker, and deployment guidance.

### Out of scope for the first release

- Connecting to a live bank, payment processor, or customer account.
- Automated transaction blocking, credit decisions, or human-free adverse action.
- Handling real personally identifiable information, PCI-DSS certification, or production-grade authentication.
- Promising real-time streaming infrastructure or distributed processing unless a justified later phase demonstrates it.
- Inventing data fields, performance figures, or explanations absent from the selected dataset/model.

## 3. Functional requirements

| ID | Requirement | Acceptance evidence |
| --- | --- | --- |
| FR-01 | Load a versioned raw dataset and record its source, licence, schema, and target definition. | Data card and repeatable load command/notebook. |
| FR-02 | Profile missing values, duplicates, invalid ranges, data types, class prevalence, and possible leakage features. | Data-quality report and tests where applicable. |
| FR-03 | Transform raw fields through a reusable preprocessing pipeline. | Saved/fitted pipeline used consistently in training and inference. |
| FR-04 | Build fraud-relevant features only from information available at prediction time. | Feature catalogue with availability and leakage rationale. |
| FR-05 | Train and compare Logistic Regression, a nonlinear classifier, Isolation Forest, and an autoencoder. | Experiment records and comparison table. |
| FR-06 | Apply SMOTE only after splitting and inside training/cross-validation folds. | Pipeline/code review and tests proving the hold-out set is untouched. |
| FR-07 | Produce probability or calibrated/normalised risk outputs when the technique supports them; map them to documented risk tiers. | Prediction contract and sample responses. |
| FR-08 | Provide a `POST /predict` API and an interactive Streamlit form with clear validation errors. | Automated API tests and manual UI check. |
| FR-09 | Explain selected supervised predictions with feature-level evidence when technically valid. | Global feature importance and an individual-prediction explanation or documented limitation. |

## 4. Non-functional requirements

| Area | Requirement |
| --- | --- |
| Reproducibility | Fixed random seeds, pinned dependencies, versioned data references, and a single documented run path. |
| Reliability | Invalid, missing, or out-of-range API inputs return actionable 4xx responses; application errors are logged without exposing internals. |
| Performance | For the demo, a single local prediction should normally complete in under one second after model load; training time is measured rather than assumed. |
| Security/privacy | No credentials in source control; use environment variables for secrets; keep only approved/sanitised data; validate all external inputs. |
| Maintainability | Separate notebooks for exploration from modules used by the application; add formatting, tests, and clear interfaces. |
| Explainability | Treat every flag as a review recommendation, retain model/version metadata, and document limitations and false-positive harm. |

## 5. Assumptions and constraints

- A suitable labelled, legally usable tabular dataset will be selected before modelling begins.
- Dataset-specific fields determine the final feature set and UI fields; this plan will not assume merchant, location, device, or customer history exists.
- The fraud label is historical ground truth with possible noise or delay; it is not a guarantee of future fraud.
- Development uses local Python tools initially. Hosting and any paid/cloud service require a separate choice in the deployment phase.
- Evaluation will prioritise a temporally realistic split when timestamps exist; otherwise, a stratified hold-out split will be used and its limitation stated.

## 6. Stakeholder and operational considerations

False negatives can leave fraud unreviewed; false positives can inconvenience legitimate customers and overwhelm analysts. Therefore, no single metric represents success. F1-score is the initial selection metric required by the project brief, ROC-AUC measures ranking across thresholds, and precision/recall plus PR-AUC express the operational review trade-off. The final classification threshold will be selected on validation data using a documented rationale—not adjusted after seeing the test outcome.

## 7. Initial architecture

```text
Approved raw dataset
        |
        v
Data quality + EDA --> Feature engineering --> Train/validation workflow
                                                   |
                         +-------------------------+-------------------------+
                         |                         |                         |
                  Supervised models         Isolation Forest           Autoencoder
                         \                         |                         /
                          \---------------- Model evaluation ----------/
                                             |
                                      Selected, versioned artefact
                                             |
                         +-------------------+-------------------+
                         |                                       |
                    FastAPI `/predict`                    Streamlit interface
```

## 8. Deliverables

1. Project repository, environment specification, and Git hygiene.
2. Data card, EDA report, feature catalogue, and reproducible preprocessing.
3. Training/evaluation code, experiment results, and model-selection record.
4. Saved deployment artefacts and prediction schema.
5. FastAPI service, Streamlit application, tests, Docker files, and deployment instructions.
6. README, technical documentation, architecture diagram, limitations, and portfolio-ready summary.

## 9. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Severe imbalance masks weak fraud detection | Use stratification, SMOTE within training only, PR metrics, and threshold analysis. |
| Data leakage inflates results | Audit feature timing, split before fitting/resampling, and keep an untouched test set. |
| Dataset lacks realistic fields | Build only features supported by data; disclose the limitation and keep the app schema aligned. |
| Autoencoder is difficult to compare fairly | Train on normal transactions where appropriate, select its threshold on validation data, and report its protocol separately. |
| Model drift/adaptive fraud | Document monitoring, drift checks, feedback labels, and periodic retraining as a future operational requirement. |
| High false-positive cost | Analyse precision/recall at thresholds and present flags as human-review recommendations. |

## 10. Phase 1 approval decisions

This phase is complete when the scope above is accepted, the data/evaluation plan is agreed, and Phase 2 can create the repository without changing these commitments. The selected dataset and numeric performance targets remain intentionally open until Phase 3 establishes the data baseline.
