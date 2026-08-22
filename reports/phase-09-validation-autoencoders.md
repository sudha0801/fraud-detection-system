# Phase 9: Autoencoder Anomaly Detection

## Scope

Each autoencoder is fitted only on legitimate rows from the chronological training partition. The later 10% of those normal rows is held out only for early stopping; validation is scored once after fitting. The test partition was not read, scored, or used for model or threshold selection.

The score is mean squared reconstruction error after scaling with parameters fitted on earlier normal training rows. Larger errors mean the transaction is more anomalous. Thresholds are selected by validation-only maximum F1, not by a default model value.

## Validation comparison

| Experiment | Bottleneck | Parameters | Epochs | ROC-AUC | PR-AUC | Default F1 (0.5) | F1 threshold | Selected F1 | Precision | Recall | Flag rate | Train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ae_normal_b4 | 4 | 1,763 | 40 | 0.9508 | 0.0922 | 0.0057 | 8.096182 | 0.2488 | 0.1688 | 0.4727 | 0.36% | 28.315s |
| ae_normal_b8 | 8 | 1,959 | 40 | 0.9547 | 0.1289 | 0.0114 | 5.734746 | 0.3093 | 0.2158 | 0.5455 | 0.33% | 26.496s |
| ae_normal_b12 | 12 | 2,155 | 40 | 0.9517 | 0.3182 | 0.0189 | 3.313599 | 0.5405 | 0.4301 | 0.7273 | 0.22% | 29.098s |

## Phase 10 handoff

The strongest autoencoder is `ae_normal_b12` with validation F1 0.5405 at threshold 3.313599. The current cross-track reference is `rf_engineered_weighted_d20` (supervised, F1 0.8713). Phase 10 will make the documented final choice and then perform exactly one untouched-test evaluation; no test metric is present here.

## Reproducibility record

- Model-fit normal rows: 178,416; internal normal early-stopping rows: 19,825; train fraud rows excluded: 366.
- Validation: 42,558 rows, 55 fraud (0.13%).
- Threshold selection: validation-only maximum F1; exact ties prefer higher precision, then a higher threshold to avoid increasing the review queue without improving F1.
- The full settings, losses, and confusion counts are in `reports/phase-09-validation-autoencoders.json`.
