# Phase 1: Data, Evaluation, and Model-Selection Plan

## 1. Dataset selection requirements

The final dataset must meet the following gates before it becomes the project dataset.

| Gate | Required condition |
| --- | --- |
| Provenance | Public, documented source with a licence/terms suitable for educational portfolio use. |
| Target | A clearly defined binary fraud label, or a documented anomaly proxy for the anomaly-only comparison. |
| Size | Prefer at least 10,000 transactions and enough positive examples for a stable hold-out evaluation. |
| Schema | Contains numerical or categorical transaction attributes that are available before the fraud decision. |
| Time | Timestamp is strongly preferred for behavioural features and realistic split design. |
| Safety | No unapproved personal, payment-card, or secret information. |
| Documentation | Feature definitions, known transformations, and dataset limitations are available or can be recorded. |

Candidate sources will be evaluated during Phase 3. No candidate is selected in this planning phase, which prevents the project from committing to a data schema it has not inspected.

## 2. Data management rules

- Keep raw data immutable and excluded from Git unless its licence and size allow inclusion.
- Record download URL, download date, version/checksum if available, licence, and any manual transformations in a data card.
- Use `data/raw`, `data/processed`, and `data/external` folders when the repository is created.
- Never use a post-event investigation field, chargeback outcome, or future data as a predictive feature.
- Fit imputers, encoders, scalers, SMOTE, and learned aggregations using training data only.
- Define a feature's availability timestamp. A feature is eligible only if it exists when `/predict` is called.

## 3. Split and validation protocol

1. Reserve an untouched test set before choosing algorithms or thresholds.
2. If reliable event timestamps exist, use an earlier training period and later test period. If not, use a stratified split with a fixed random seed and document the weaker temporal realism.
3. Perform tuning and threshold selection using cross-validation or a validation partition derived from training data.
4. Construct preprocessing and SMOTE inside an `imblearn` pipeline used only during fitting/cross-validation.
5. Evaluate the chosen configuration once on the untouched test set; do not use that result to retune it.
6. Report uncertainty or variability across validation folds where dataset size permits.

If customer/entity identifiers exist, we will assess grouped splitting to avoid the same customer's historical pattern appearing in both training and test data. If only anonymised PCA-like features exist, this limitation will be explicit.

## 4. Model plan

| Track | Required approach | Purpose | Fair-comparison rule |
| --- | --- | --- | --- |
| Baseline | Logistic Regression | Simple, interpretable supervised benchmark. | Same split and applicable preprocessor as other supervised models. |
| Supervised | Random Forest | Nonlinear benchmark robust to interactions. | Tune only on training/validation data. |
| Optional supervised | XGBoost | Consider only if it adds a clearly justified benchmark and environment support. | Document its configuration and added value. |
| Anomaly | Isolation Forest | Detect unusual patterns with limited label reliance. | Fit using training data; map score direction and threshold from validation protocol. |
| Deep anomaly | Autoencoder | Learn normal-transaction reconstruction and flag high reconstruction error. | Prefer normal-only training when valid; choose reconstruction threshold on validation data. |

Model complexity is not an objective. The deployment candidate may be the simplest model that meets the documented operating goal and is supportable in the application.

## 5. Evaluation plan

### Primary measures

| Measure | Why it matters |
| --- | --- |
| F1-score | Required; balances precision and recall at a specific operating threshold. |
| ROC-AUC | Required; measures rank separation across thresholds. |

### Supporting measures

- Precision: proportion of fraud flags that are genuine fraud; proxy for reviewer workload.
- Recall: proportion of actual fraud captured; proxy for missed-fraud risk.
- PR-AUC: more informative than ROC-AUC when fraud is rare.
- Confusion matrix: makes false positives and false negatives concrete.
- Calibration check: assesses whether claimed probabilities are trustworthy for supervised probability models.
- Training/inference time and model size: practical deployment considerations.

Metrics will be reported for validation and the untouched test set, including class prevalence and the decision threshold. Accuracy may be included only as context and will never be used as the primary success claim.

## 6. Threshold and risk-tier policy

For each model capable of producing a score, determine the threshold using only validation data. The selection record will state the objective (for example, highest F1 subject to a minimum precision or recall agreed after data inspection), threshold, and resulting review rate.

Risk tiers are a user-interface communication aid, not a legal decision. Initial labels are:

| Score/rule | Tier | Meaning |
| --- | --- | --- |
| Below selected review threshold | Low | No model-triggered review signal. |
| At/above selected threshold, below high-risk cut-off | Medium | Review recommended. |
| At/above high-risk cut-off | High | Prioritised human review recommended. |

Exact boundaries depend on calibrated supervised scores or explicitly normalised anomaly scores. If score calibration is unsupported for a model, the UI will say “anomaly score” rather than misrepresent it as a probability.

## 7. Success criteria

The project succeeds when all of the following are true:

1. Each required method—SMOTE, Isolation Forest, autoencoder, F1-score, and ROC-AUC—is implemented and evaluated under the documented protocol.
2. All preprocessing and resampling are demonstrably fitted only on training data.
3. The selected model is chosen by a written comparison of validation metrics and operational trade-offs, then reported on an untouched test set.
4. No fabricated performance target is used. Numeric targets will be established only after the Phase 3 data baseline is measured.
5. The deployed prediction path uses the same feature/preprocessing contract as model evaluation.
6. Documentation identifies limitations, false-positive/false-negative impact, privacy boundaries, and drift/retraining needs.

## 8. Experiment record template

Every material experiment will record:

```text
Experiment ID:
Dataset version and split:
Feature set:
Preprocessing and imbalance treatment:
Model and hyperparameters:
Threshold-selection method:
Validation precision / recall / F1 / ROC-AUC / PR-AUC:
Test precision / recall / F1 / ROC-AUC / PR-AUC (finalised runs only):
Training time and environment:
Decision / notes:
```

## 9. Responsible ML and monitoring plan

The final report will state that fraud patterns, customer behaviour, and labelling quality change over time. A production successor would log model version, score distributions, flag rate, delayed labels, precision/recall by segment where appropriate and lawful, feature/data drift, latency, and input-validation failures. It would use this feedback for monitored retraining, not silent automatic retraining.
