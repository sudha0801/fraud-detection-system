# Phase 10: Final Evaluation and Model Selection

## Decision before test access

The selected candidate is `rf_engineered_weighted_d20` using the `amount_engineered` feature set and a fixed threshold of 0.150000. This decision was locked from validation-only records before the test partition was accessed.

| Track | Validation F1 | Precision | Recall | PR-AUC | ROC-AUC | Selected threshold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (lr_engineered_smote_5pct) | 0.8000 | 0.8000 | 0.8000 | 0.8100 | 0.9792 | 0.934872 |
| Random Forest (rf_engineered_weighted_d20) | 0.8713 | 0.9565 | 0.8000 | 0.8748 | 0.9606 | 0.150000 |
| Isolation Forest (if_normal_32k_full) | 0.2621 | 0.1788 | 0.4909 | 0.0941 | 0.9604 | 0.539813 |
| Normal-only autoencoder (ae_normal_b12) | 0.5405 | 0.4301 | 0.7273 | 0.3182 | 0.9517 | 3.313599 |

The two selected class-weighted forests tied on validation F1. The depth-20 configuration was retained because it had the higher validation PR-AUC under the predeclared F1 → PR-AUC → precision rule. The autoencoder and Isolation Forest remain documented comparisons but did not meet the selected forest's validation F1.

## One-time untouched-test result

The chosen fixed configuration was then refitted on combined train and validation rows. The test threshold was not tuned, and no test result changed the selection.

| ROC-AUC | PR-AUC | Threshold | F1 | Precision | Recall | Flagged | Flag rate | TP | FP | FN | TN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9381 | 0.7806 | 0.150000 | 0.7723 | 0.7959 | 0.7500 | 49 | 0.12% | 39 | 10 | 13 | 42499 |

## Deployment handoff

The refit model is stored locally at `models/final/fraud_risk_random_forest_phase10.joblib` and is ignored by Git. Phase 11 must load this artefact with the exact feature ordering in the selection record, return a review signal rather than an automated decision, and display the score separately from the fixed review threshold.

The test-access ledger blocks an accidental second final evaluation. Any future model change, retraining, or threshold update needs a new independently governed evaluation dataset rather than reuse of this test set.
