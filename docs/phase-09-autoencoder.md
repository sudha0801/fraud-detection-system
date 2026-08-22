# Phase 9: Autoencoder Anomaly Detection

## Outcome

Phase 9 implements the required normal-only neural anomaly-detection comparison using TensorFlow/Keras. Autoencoders learn to reconstruct legitimate transactions; their mean squared reconstruction error becomes the anomaly score, where a larger error means a more unusual transaction.

Install the optional deep-learning dependency once, then run the comparison:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[deep-learning]"
.\.venv\Scripts\python.exe -m fraud_detection.models.run_autoencoders
```

TensorFlow 2.21.0 was installed for this run on native Windows CPU. Native Windows TensorFlow after 2.10 does not use NVIDIA GPU acceleration, so the measured training times are CPU timings.

## Training and leakage protocol

The Phase 5 chronological training partition contains 198,241 legitimate and 366 fraud rows. Only legitimate rows are eligible to train the autoencoders:

| Role | Rows | Use |
| --- | ---: | --- |
| Earlier normal model-fit data | 178,416 | Fits `StandardScaler` and autoencoder weights. |
| Later normal early-stopping data | 19,825 | Monitors reconstruction loss during training only. |
| Labelled train fraud rows | 366 | Excluded from autoencoder/scaler fitting. |
| Chronological validation mixture | 42,558 | Scored once; labels select the threshold and report metrics. |
| Chronological test mixture | 42,561 | Not loaded or used in Phase 9. |

The internal early-stopping split is chronological: the later 10% of normal train rows is never used to update model weights. It avoids using the labelled validation partition to decide when to stop fitting. Each candidate uses `StandardScaler` fitted on the earlier normal model-fit data only.

The architecture is deliberately small and symmetric: 31 input features → 24 ReLU units → bottleneck → 24 ReLU units → 31 linear reconstruction outputs. Candidates vary only bottleneck width (4, 8, or 12); all use Adam (learning rate 0.001), batch size 512, maximum 40 epochs, early-stopping patience 5, and seed 42. All three candidates reached the 40-epoch training cap, so early stopping did not terminate a run early.

## Validation results

| Experiment | Bottleneck | Parameters | ROC-AUC | PR-AUC | F1 threshold | F1 | Precision | Recall | Flags | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ae_normal_b4` | 4 | 1,763 | 0.9508 | 0.0922 | 8.096182 | 0.2488 | 0.1688 | 0.4727 | 154 | 28.519s |
| `ae_normal_b8` | 8 | 1,959 | **0.9547** | 0.1289 | 5.734746 | 0.3093 | 0.2158 | 0.5455 | 139 | 26.920s |
| `ae_normal_b12` | 12 | 2,155 | 0.9517 | **0.3182** | 3.313599 | **0.5405** | **0.4301** | **0.7273** | 93 | 27.698s |

Thresholds maximise F1 on validation data only; exact ties prefer higher precision and then a higher threshold. The fixed default score threshold of 0.5 is retained in the machine-readable record as scale context, but it is not an operating recommendation—reconstruction-MSE score scales are architecture-specific.

## Interpretation and Phase 10 handoff

`ae_normal_b12` is the strongest autoencoder. It catches 40 of 55 validation frauds with 53 false-positive review flags, outperforming the best Isolation Forest F1 of 0.2621 and PR-AUC of 0.0941. Its F1 of 0.5405 remains well below the current supervised Random Forest reference, `rf_engineered_weighted_d20`, at 0.8713.

The project therefore retains the Random Forest as the provisional Phase 10 comparison reference. This is not a deployment decision: Phase 10 must document the complete cross-track selection rationale, preserve the chosen model/threshold contract, then perform exactly one final evaluation on the untouched test partition.

Reconstruction errors are anomaly rankings, not calibrated fraud probabilities. Neither the autoencoder threshold nor any Phase 9 outcome should autonomously block a customer or trigger an adverse decision.

## Artefacts

- [Machine-readable validation record](../reports/phase-09-validation-autoencoders.json)
- [Rendered validation comparison](../reports/phase-09-validation-autoencoders.md)
- `src/fraud_detection/models/autoencoder.py` - optional TensorFlow dependency loading and candidate architecture.
- `src/fraud_detection/models/run_autoencoders.py` - normal-only training, reconstruction scoring, and explicit test rejection.
