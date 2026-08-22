# Phase 3: Data Understanding and Phase 4 Handoff

## Confirmed source facts

- The raw source passed checksum validation against OpenML's published MD5.
- The source contains 284,807 transactions and 31 columns: `Time`, `V1`–`V28`, `Amount`, and `Class`.
- The target has 492 fraud rows (0.1727%) and 284,315 legitimate rows, a 577.88:1 majority/minority ratio.
- All 30 non-target fields are numeric. The 28 `V` fields are anonymised PCA components; only `Time` and `Amount` have supplied meanings.
- No missing values, infinite numeric values, or constant columns were found. There are 1,081 exact duplicate rows in the raw data.

The complete machine-readable profile is [data_profile.json](../reports/data_profile.json).

## Split feasibility

`Time` gives elapsed seconds within the two-day collection period, so it preserves a local sequence but not an absolute calendar time. The chronological 70/15/15 feasibility diagnostic is:

| Partition | Time range (seconds) | Rows | Fraud rows | Fraud rate |
| --- | ---: | ---: | ---: | ---: |
| Train | 0–132,928 | 199,364 | 384 | 0.1926% |
| Validation | 132,929–151,328 | 42,721 | 56 | 0.1311% |
| Test | 151,328–172,792 | 42,722 | 52 | 0.1217% |

Every partition has fraud examples, so a chronological evaluation is feasible. However, the validation and test partitions have only 56 and 52 fraud cases; confidence intervals and per-fold variability will matter. A fixed stratified split will be reported as a secondary sensitivity comparison because its random mixing is less realistic.

The selected final split protocol will be frozen before fitting any model. Threshold selection, SMOTE, scaling, feature fitting, and hyperparameter tuning remain training/validation-only activities; the test partition stays untouched until final evaluation.

## Phase 4 work plan

1. Load and validate the raw ARFF schema; convert the nominal `Class` values to binary integer labels.
2. Investigate the 1,081 duplicates: quantify their class makeup and whether retaining/removing them affects only the training partition. Record a decision; never edit the raw source.
3. Retain raw `Time` and `Amount`, then create a clean working dataset through a reproducible script rather than hand-edited files.
4. Evaluate an amount log transform that preserves zero values and scaling choices appropriate to Logistic Regression, Isolation Forest, and the autoencoder.
5. Produce EDA focused on class imbalance, amount/time distributions by class, component distributions, and correlations—without attributing business meaning to anonymised PCA components.

## Explicit limitations carried forward

- The data spans only two days in 2013, so it cannot demonstrate genuine long-term drift monitoring or day-of-week/seasonality patterns.
- No customer, merchant, device, location, or transaction-category fields are present; those features and explanations are not part of this dataset's valid scope.
- The benchmark label is historical and does not turn model output into a production fraud decision.
