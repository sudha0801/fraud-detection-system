# Phase 7: Advanced Supervised Learning

## Outcome

Phase 7 compares a small, predeclared Random Forest candidate grid against the Phase 6 supervised reference. Every forest was trained on the frozen earlier train partition and evaluated only on the later validation partition. The test partition was neither read nor made available as an input to the runner.

Run the comparison with:

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.models.run_random_forests
```

## Candidate protocol

The grid changes only tree depth and imbalance handling, keeping all other choices fixed. This makes the nonlinear comparison interpretable instead of turning the validation partition into an unrestricted search surface.

| Setting | Fixed value |
| --- | --- |
| Model | `RandomForestClassifier` |
| Trees | 300 |
| Criterion | `log_loss` |
| Candidate depths | 14 and 20 |
| Feature subset per split | `sqrt` |
| Minimum leaf size | 1 |
| Bootstrap | Enabled |
| Seed / workers | `random_state=42`, `n_jobs=1` |
| Inputs | Phase 5 `amount_engineered` feature set (31 predictors) |

The two imbalance alternatives are `class_weight="balanced_subsample"` and a 5% SMOTE minority/majority ratio. The weighted forests do not need scaling because tree splits are invariant to monotonic feature scaling. For SMOTE, the sequence is `StandardScaler -> SMOTE -> RandomForest` inside an `imblearn` pipeline; both learned scaling and synthetic rows are restricted to fitting data.

## Validation results

| Experiment | Imbalance treatment | Depth | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | F1 | Precision | Recall | Flags | Fit time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rf_engineered_weighted_d14` | Balanced bootstrap weights | 14 | 0.9669 | 0.8707 | 0.8298 | 0.162325 | **0.8713** | 0.9565 | 0.8000 | 46 | 353.405s |
| `rf_engineered_weighted_d20` | Balanced bootstrap weights | 20 | 0.9606 | 0.8748 | 0.8298 | 0.150000 | **0.8713** | 0.9565 | 0.8000 | 46 | 371.535s |
| `rf_engineered_smote_5pct_d14` | Training-only 5% SMOTE | 14 | 0.9879 | 0.8737 | 0.8454 | 0.488980 | 0.8571 | **0.9767** | 0.7636 | 43 | 513.785s |
| `rf_engineered_smote_5pct_d20` | Training-only 5% SMOTE | 20 | **0.9896** | **0.8754** | **0.8454** | 0.480000 | 0.8571 | **0.9767** | 0.7636 | 43 | 502.807s |

Thresholds maximise F1 on the validation partition only. Exact F1 ties prefer higher precision, then a higher threshold, so a tied option does not expand the review queue. The selected threshold is an operating cut-off; it should not be interpreted as a calibrated fraud probability.

## Decision and limits

The selection rule was fixed as maximum validation F1, then PR-AUC, then precision. Both class-weighted forests achieve the top F1 (0.8713), capture 44 of 55 validation frauds, and generate two false-positive review flags. The depth-20 forest therefore becomes the provisional Phase 8 reference because its PR-AUC (0.8748) is slightly higher than the depth-14 candidate's 0.8707 at the same F1, precision, recall, and review count.

The SMOTE depth-20 forest has the highest ROC-AUC and PR-AUC, a smaller review queue, and a lower F1 (0.8571) because it captures 42 rather than 44 validation frauds. It remains an important operational alternative; it is not discarded merely because it does not win the F1-first rule.

Compared with the Phase 6 selected Logistic Regression (`lr_engineered_smote_5pct`, F1 0.8000), the selected forest improves validation F1 by 0.0713. It is also much slower to fit (about 6.2 minutes on this machine versus a few seconds for the logistic baselines). This result is preliminary: the 55 validation fraud cases are a small sample, model and threshold selection are still ongoing, and no final model can be claimed before Phase 10's one-time untouched-test evaluation.

## Phase 8 handoff

Phase 8 will add the required Isolation Forest anomaly-detection comparison on the same frozen train/validation timeline. The Phase 7 reference is useful for comparison only. It must not be retrained with or evaluated on the Phase 5 test partition until final model and threshold selection is complete.

## Artefacts

- [Machine-readable validation record](../reports/phase-07-validation-random-forests.json)
- [Rendered validation comparison](../reports/phase-07-validation-random-forests.md)
- `src/fraud_detection/models/random_forest.py` - candidate specifications and safe estimator pipelines.
- `src/fraud_detection/models/run_random_forests.py` - validation-only runner that explicitly rejects the test partition.
