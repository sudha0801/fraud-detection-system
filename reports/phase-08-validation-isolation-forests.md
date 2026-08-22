# Phase 8: Isolation Forest Anomaly Detection

## Scope

Each Isolation Forest was fitted only on legitimate rows from the earlier chronological training partition and scored against the untouched validation mixture. The test partition was not read, resampled, scored, or used for threshold/model selection.

`IsolationForest.score_samples` is a normality score, so this workflow negates it before evaluation: larger reported scores always mean more anomalous/riskier transactions. Estimator contamination is `auto` and is not used as the operating threshold.

## Validation comparison

| Experiment | Max samples | Feature fraction | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| if_normal_16k_full | 16,384 | 1.00 | 0.9592 | 0.0877 | 0.1501 | 0.553834 | 0.2432 | 0.1617 | 0.4909 | 0.39% | 4.123s |
| if_normal_32k_full | 32,768 | 1.00 | 0.9604 | 0.0941 | 0.1798 | 0.539813 | 0.2621 | 0.1788 | 0.4909 | 0.35% | 5.029s |
| if_normal_16k_75pct | 16,384 | 0.75 | 0.9620 | 0.0839 | 0.1583 | 0.538653 | 0.2288 | 0.1492 | 0.4909 | 0.43% | 5.874s |

## Phase 9 handoff

The strongest Isolation Forest is `if_normal_32k_full` with validation F1 0.2621 at threshold 0.539813. The current cross-track reference is `rf_engineered_weighted_d20` (supervised, F1 0.8713). This is not a final deployment choice. Phase 9 will add the autoencoder comparison, and Phase 10 will perform the single final untouched-test evaluation after all model and threshold selection work is complete.

## Reproducibility record

- Normal-only fit population: 198,241 legitimate train rows; 366 train fraud rows excluded.
- Validation: 42,558 rows, 55 fraud (0.13%).
- Threshold selection: validation-only maximum F1; exact ties prefer higher precision, then a higher threshold to avoid increasing the review queue without improving F1.
- The full settings and confusion counts are in `reports/phase-08-validation-isolation-forests.json`.
