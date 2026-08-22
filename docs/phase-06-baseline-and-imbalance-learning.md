# Phase 6: Baseline and Imbalance Learning

## Outcome

Phase 6 establishes a supervised reference with Logistic Regression and records how feature choice and imbalance treatment change the validation operating point. Every configuration was trained on the earlier chronological Phase 5 training partition (198,607 rows; 366 frauds) and evaluated once on the later validation partition (42,558 rows; 55 frauds).

The Phase 5 test partition was not loaded by the runner and is not listed as an authorised Phase 6 input. It was not resampled, scored, used for threshold selection, or used for model selection.

Run the comparison with:

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.models.run_baselines
```

## Experiment protocol

| Experiment | Features | Imbalance treatment |
| --- | --- | --- |
| `lr_source_unweighted` | `baseline_source` (30 direct source predictors) | None |
| `lr_engineered_unweighted` | `amount_engineered` (31 predictors) | None |
| `lr_engineered_class_weighted` | `amount_engineered` | `class_weight="balanced"` |
| `lr_engineered_smote_5pct` | `amount_engineered` | SMOTE to a 5% minority/majority training ratio |

All models use `StandardScaler` followed by `LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)`. The scaler is fitted when its training pipeline is fitted. For the SMOTE experiment, the sequence is scaler → SMOTE → classifier inside `imblearn.pipeline.Pipeline`; validation rows are transformed using only training-fitted scaling parameters and are never synthetically resampled.

The modest 5% SMOTE ratio deliberately avoids manufacturing a near-balanced training population from a 0.18% fraud rate. It supplies more minority examples while keeping a realistic majority class for the baseline comparison.

## Validation results

| Experiment | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | F1 | Precision | Recall | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lr_source_unweighted` | 0.9824 | 0.7740 | 0.6154 | 0.097101 | 0.7869 | 0.7164 | 0.8727 | 67 |
| `lr_engineered_unweighted` | 0.9834 | 0.7555 | 0.5977 | 0.090850 | 0.7520 | 0.6714 | 0.8545 | 70 |
| `lr_engineered_class_weighted` | 0.9816 | **0.8152** | 0.0908 | 0.999996 | 0.7835 | **0.9048** | 0.6909 | 42 |
| `lr_engineered_smote_5pct` | 0.9792 | 0.8100 | 0.6528 | 0.934872 | **0.8000** | 0.8000 | 0.8000 | 55 |

The threshold in each F1 column maximises F1 on the validation set only. Exact ties prefer higher precision and then a higher threshold, so an equal-F1 alternative does not enlarge the review queue. The full record includes confusion counts, feature lists, hyperparameters, elapsed training times, and both the default and selected operating points.

## Interpretation and Phase 7 handoff

- `lr_engineered_smote_5pct` is the provisional Phase 7 reference because it has the highest validation F1 (0.8000), with 44 of 55 frauds detected and 11 false-positive review flags at its selected threshold.
- `lr_engineered_class_weighted` has the best PR-AUC and stronger selected-threshold precision, but lower recall and F1. It remains a useful operational comparison rather than a discarded result.
- Replacing raw `Amount` with `log1p(Amount)` plus the zero-amount flag did not improve the unweighted Logistic Regression result by itself. The observed uplift comes from the imbalance strategy, not a proven amount-feature benefit.
- The class-weighted and SMOTE probability scales differ from the unweighted model because their training objectives alter class prevalence/cost. Their selected thresholds are operating cut-offs, not calibrated fraud probabilities.

Phase 7 should compare nonlinear supervised models against the SMOTE Logistic Regression reference, using the same frozen train/validation data and validation-only selection. Phase 10 will make the final model and threshold decision, then report exactly one untouched-test evaluation. Phase 6 does not persist a deployable candidate model.

## Artefacts

- [Machine-readable validation record](../reports/phase-06-validation-baselines.json)
- [Rendered validation comparison](../reports/phase-06-validation-baselines.md)
- `src/fraud_detection/models/baseline.py` — experiment definitions and leak-safe pipeline construction.
- `src/fraud_detection/models/run_baselines.py` — train/validation-only runner; explicitly rejects the `test` partition.
- `src/fraud_detection/evaluation/metrics.py` — ranking metrics, fixed-threshold metrics, and deterministic validation F1 threshold selection.
