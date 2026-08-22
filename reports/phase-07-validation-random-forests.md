# Phase 7: Advanced Supervised Learning

## Scope

Four predeclared Random Forest configurations were fitted on the frozen chronological training partition and scored on validation data only. The test partition was not read, resampled, scored, or used for model or threshold selection.

The comparison varies only maximum tree depth (14 or 20) and imbalance treatment. The SMOTE variants use the same 5% minority/majority training ratio as Phase 6; the scaler and SMOTE steps run inside the fitting pipeline, never on validation data.

## Validation comparison

| Experiment | Imbalance treatment | Depth | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rf_engineered_weighted_d14 | balanced_subsample | 14 | 0.9669 | 0.8707 | 0.8298 | 0.162325 | 0.8713 | 0.9565 | 0.8000 | 0.11% | 353.405s |
| rf_engineered_weighted_d20 | balanced_subsample | 20 | 0.9606 | 0.8748 | 0.8298 | 0.150000 | 0.8713 | 0.9565 | 0.8000 | 0.11% | 371.535s |
| rf_engineered_smote_5pct_d14 | smote_5_percent | 14 | 0.9879 | 0.8737 | 0.8454 | 0.488980 | 0.8571 | 0.9767 | 0.7636 | 0.10% | 513.785s |
| rf_engineered_smote_5pct_d20 | smote_5_percent | 20 | 0.9896 | 0.8754 | 0.8454 | 0.480000 | 0.8571 | 0.9767 | 0.7636 | 0.10% | 502.807s |

## Phase 8 handoff

`rf_engineered_weighted_d20` is the provisional nonlinear reference with validation F1 0.8713 at threshold 0.150000. The prior Phase 6 reference `lr_engineered_smote_5pct` recorded F1 0.8000. Neither result is a final model choice: Phase 8 will add an Isolation Forest comparison and Phase 10 will perform the single final untouched-test evaluation after all selection work.

## Reproducibility record

- Train: 198,607 rows, 366 fraud (0.18%).
- Validation: 42,558 rows, 55 fraud (0.13%).
- Threshold selection: validation-only maximum F1; exact ties prefer higher precision, then a higher threshold to avoid increasing the review queue without improving F1.
- The full settings and confusion counts are in `reports/phase-07-validation-random-forests.json`.
