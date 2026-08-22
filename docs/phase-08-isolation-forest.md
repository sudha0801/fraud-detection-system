# Phase 8: Isolation Forest Anomaly Detection

## Outcome

Phase 8 adds the required unsupervised anomaly-detection track. Each Isolation Forest learns only from the 198,241 legitimate transactions in the chronological training partition; the 366 labelled training frauds are excluded from fitting. Labels are used only to define that normal-only fit population and to evaluate/choose an operating threshold on validation data.

The test partition is not an allowed runner input. It was not read, scored, resampled, or used for model or threshold selection.

Run the comparison with:

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.models.run_isolation_forests
```

## Score and threshold protocol

`IsolationForest.score_samples` returns a normality-oriented score. The project stores its negative as `anomaly_score`, so a higher score always means a transaction is more anomalous and more likely to merit review. This direction is recorded in every experiment output.

The estimator's `contamination="auto"` setting is not an operating-policy choice. Its internal prediction cutoff is ignored. Instead, every candidate is scored against the chronological validation partition, and a validation-only threshold is selected by maximum F1. This avoids pretending that a default contamination fraction represents an appropriate fraud-review capacity.

All candidates use 300 trees, `random_state=42`, `n_jobs=1`, and the Phase 5 `amount_engineered` input set. `StandardScaler` is fitted only on legitimate train rows inside each pipeline. The candidate grid changes only subsample size and feature fraction.

## Validation results

| Experiment | Max samples | Feature fraction | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | F1 | Precision | Recall | Flags | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `if_normal_16k_full` | 16,384 | 1.00 | 0.9592 | 0.0877 | 0.1501 | 0.553834 | 0.2432 | 0.1617 | 0.4909 | 167 | 3.855s |
| `if_normal_32k_full` | 32,768 | 1.00 | 0.9604 | **0.0941** | **0.1798** | 0.539813 | **0.2621** | **0.1788** | 0.4909 | 151 | 4.782s |
| `if_normal_16k_75pct` | 16,384 | 0.75 | **0.9620** | 0.0839 | 0.1583 | 0.538653 | 0.2288 | 0.1492 | 0.4909 | 181 | 7.076s |

`if_normal_32k_full` is the strongest anomaly candidate under the fixed selection rule: maximum validation F1, then PR-AUC, then precision. At its validation threshold, it catches 27 of 55 frauds but creates 124 false-positive review flags.

## Interpretation and limits

The high ROC-AUC values (about 0.96) show that the anomaly score has some global ranking ability. They do not imply a usable fraud-review policy on their own. Under the severe 0.13% validation fraud rate, PR-AUC is only 0.0941 and the selected model precision is 0.1788; most anomaly flags would therefore be non-fraud transactions. PR-AUC and the confusion counts make this limitation visible in a way ROC-AUC alone would not.

The best Isolation Forest F1 (0.2621) is far below the current supervised Random Forest reference (0.8713). The project therefore retains `rf_engineered_weighted_d20` as the current cross-track reference for Phase 9. This does not invalidate the anomaly track: it demonstrates a legitimate normal-only baseline and explains why it is not the leading candidate for this labelled, anonymised benchmark.

Isolation Forest scores are anomaly rankings, not calibrated fraud probabilities. The selected threshold is provisional and must not be used for autonomous blocking or adverse decisions.

## Phase 9 handoff

Phase 9 will implement the required normal-only autoencoder comparison with the same frozen train/validation timeline, validation-only threshold selection, and untouched-test policy. The current supervised and best Isolation Forest records remain comparison points; no candidate is final until Phase 10's one-time untouched-test evaluation.

## Artefacts

- [Machine-readable validation record](../reports/phase-08-validation-isolation-forests.json)
- [Rendered validation comparison](../reports/phase-08-validation-isolation-forests.md)
- `src/fraud_detection/models/isolation_forest.py` - candidate grid and pipeline construction.
- `src/fraud_detection/models/run_isolation_forests.py` - normal-only runner with score-direction mapping and explicit test rejection.
