# Phase 6: Baseline and Imbalance Learning

## Scope

All four Logistic Regression configurations were fitted on the frozen chronological training partition and scored once on the validation partition. The test partition was not read, resampled, scored, or used for threshold/model selection.

StandardScaler is inside every fitted pipeline. The SMOTE configuration creates a 5% minority/majority training ratio after resampling and executes inside an imbalanced-learn pipeline. Validation examples are transformed only with training-fitted scaler parameters and are never resampled.

## Validation comparison

| Experiment | Features | Imbalance treatment | ROC-AUC | PR-AUC | Default F1 (0.5) | F1-selected threshold | Selected F1 | Precision | Recall | Flag rate | Train time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lr_source_unweighted | baseline_source | none | 0.9824 | 0.7740 | 0.6154 | 0.097101 | 0.7869 | 0.7164 | 0.8727 | 0.16% | 0.801s |
| lr_engineered_unweighted | amount_engineered | none | 0.9834 | 0.7555 | 0.5977 | 0.090850 | 0.7520 | 0.6714 | 0.8545 | 0.16% | 1.027s |
| lr_engineered_class_weighted | amount_engineered | class_weight_balanced | 0.9816 | 0.8152 | 0.0908 | 0.999996 | 0.7835 | 0.9048 | 0.6909 | 0.10% | 1.084s |
| lr_engineered_smote_5pct | amount_engineered | smote_5_percent | 0.9792 | 0.8100 | 0.6528 | 0.934872 | 0.8000 | 0.8000 | 0.8000 | 0.13% | 1.848s |

## Phase 7 handoff

`lr_engineered_smote_5pct` is the provisional supervised reference because it achieved the highest validation F1 (0.8000) at threshold 0.934872. This is not a final deployment choice: Phase 7 will compare nonlinear supervised models against it, and Phase 10 will make one final untouched-test evaluation only after model and threshold selection.

## Reproducibility record

- Train: 198,607 rows, 366 fraud (0.18%).
- Validation: 42,558 rows, 55 fraud (0.13%).
- Threshold selection: validation-only maximum F1; exact ties prefer higher precision, then a higher threshold to avoid increasing the review queue without improving F1.
- The full settings, confusion counts, and default-threshold metrics are in `reports/phase-06-validation-baselines.json`.
