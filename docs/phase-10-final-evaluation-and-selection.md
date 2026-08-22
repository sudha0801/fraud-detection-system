# Phase 10: Final Evaluation and Model Selection

## Final decision

The deployment candidate is `rf_engineered_weighted_d20`: a 300-tree, class-weighted Random Forest using the 31-column `amount_engineered` feature set. Its review threshold is fixed at **0.15**.

This choice was locked from the validation-only records before the test data was accessed. The selection rule was maximum validation F1, followed by PR-AUC and precision as documented tie-breakers. The selected forest had validation F1 0.8713, precision 0.9565, recall 0.8000, and PR-AUC 0.8748. It tied the depth-14 class-weighted forest on F1, then won the PR-AUC tie-break.

The chosen configuration was refit on the combined chronological train and validation partitions (241,165 rows; 421 frauds) before its one test evaluation. This uses all available development data without using the test set to fit, choose, or tune anything.

## Validation-only comparison used for selection

| Track | Selected candidate | Validation F1 | Precision | Recall | PR-AUC | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | `lr_engineered_smote_5pct` | 0.8000 | 0.8000 | 0.8000 | 0.8100 | 0.9792 |
| Random Forest | `rf_engineered_weighted_d20` | **0.8713** | **0.9565** | **0.8000** | **0.8748** | 0.9606 |
| Isolation Forest | `if_normal_32k_full` | 0.2621 | 0.1788 | 0.4909 | 0.0941 | 0.9604 |
| Normal-only autoencoder | `ae_normal_b12` | 0.5405 | 0.4301 | 0.7273 | 0.3182 | 0.9517 |

These values are the evidence used for model selection. No other model was tested after this choice, and test data was not used to revisit the candidate comparison.

## One-time untouched-test result

| Test rows | Fraud | ROC-AUC | PR-AUC | Threshold | F1 | Precision | Recall | TP | FP | FN | TN | Review flags |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42,561 | 52 | 0.9381 | 0.7806 | 0.150000 | 0.7723 | 0.7959 | 0.7500 | 39 | 10 | 13 | 42,499 | 49 (0.12%) |

The test F1 is lower than the validation F1 (0.7723 vs. 0.8713). That gap is reported rather than tuned away: it is a realistic reminder that the later held-out period may differ and that 52 test fraud cases provide limited precision around point estimates. The model caught 39 of 52 frauds at the selected review threshold and generated 10 false-positive review signals. Phase 10 does not make any subsequent selection change based on these numbers.

The test-access ledger prevents accidental re-evaluation. A later model, feature, threshold, or retraining change must use a newly governed evaluation dataset; this test set cannot be reused for iterative development.

## Persisted model and Phase 11 contract

The locally persisted artefact is `models/final/fraud_risk_random_forest_phase10.joblib` (SHA-256 `114adb3fe16ec9c00be94474cc2d36fd84e048e9a569436d21393532a3098acf`). It is ignored by Git because it is a generated model artefact.

Phase 11 must use this contract:

| Item | Required value |
| --- | --- |
| Input transformation | Apply the existing stateless `create_features` function to current-transaction source fields. |
| Model input order | `amount_engineered`: `Time`, `V1`-`V28`, `Amount_log1p`, `Amount_is_zero`. |
| Not an input | `Class`; it is a historical label only. |
| Score | `predict_proba(...)[1]`, described as a model risk score rather than a calibrated fraud probability. |
| Review rule | `score >= 0.15` means review recommended. |
| Decision safeguard | Show a human-review signal only; do not automatically block a customer or make an adverse decision. |

## Artefacts

- [Validation-only selection record](../reports/phase-10-model-selection.json)
- [Final one-time test record](../reports/phase-10-final-test-evaluation.json)
- [Rendered final evaluation](../reports/phase-10-final-evaluation.md)
- `reports/phase-10-test-access-ledger.json` - permanent guard against a second final test evaluation.
- `src/fraud_detection/models/final_evaluation.py` - selection lock, refit, fixed-threshold evaluation, persistence, and safety guard.
