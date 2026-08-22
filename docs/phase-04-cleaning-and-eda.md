# Phase 4: Data Cleaning and Exploratory Data Analysis

## Outcome

The immutable OpenML ARFF source is now converted into a validated derived dataset for later experimentation:

- **Raw source:** 284,807 rows, unchanged in `data/raw/`.
- **Clean derived dataset:** 283,726 rows in `data/processed/creditcard_clean.csv.gz`.
- **Rows removed:** 1,081 exact duplicates only.
- **Target after cleaning:** 283,253 legitimate and 473 fraud rows; fraud prevalence is **0.1667%**.

No model, feature selection, scaling, SMOTE, or threshold selection has happened in this phase.

## Reproducible workflow

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.data.clean
.\.venv\Scripts\python.exe -m fraud_detection.data.eda
```

The first command validates the source schema/value contract, converts `Class` from OpenML's nominal strings to an `int8` binary target, writes the clean compressed CSV, and records the audit. The second command reads that clean CSV, produces four figures, and writes a factual EDA summary.

- [Cleaning audit](../reports/cleaning_audit.json)
- [EDA summary](../reports/eda_summary.json)

## Cleaning decisions

| Check | Result | Decision and rationale |
| --- | --- | --- |
| Schema | Exact approved 31-column schema. | Reject schema drift rather than silently accepting it. |
| Target | Nominal ARFF values `"0"` / `"1"`. | Validate and convert to `int8`; `Class` remains excluded from all future feature sets. |
| Missing values | None. | Do not add an imputer unnecessarily. |
| Non-finite values / constants | None. | Enforce finite numeric values in the reusable validator. |
| Time / amount validity | Neither contains negative values. | Preserve raw values; revalidate this contract whenever data is loaded. |
| Exact duplicates | 773 groups; 1,854 rows belong to those groups; 1,081 are excess copies. | Drop only excess full-row copies in the derived dataset. |
| Feature-level label conflicts | None. | Exact deduplication is safe for this source. A conflict would halt the pipeline for review. |

The removed copies include 1,062 legitimate and 19 fraud rows. Because those 19 fraud copies represent 3.86% of the original 492 fraud labels, while the legitimate copies represent 0.37% of the original legitimate class, deduplication lowers the fraud prevalence from 0.1727% to 0.1667%. This is a data-quality correction—not an imbalance remedy—and its effect is retained in the audit.

Exact records contain the same time, amount, components, and label, so treating excess copies as separate transactions could put the same record in both training and evaluation partitions. The raw data is never edited; every removal occurs only in the reproducible derived file.

## Exploratory findings

### 1. Class imbalance is extreme

![Class distribution](../reports/figures/01_class_distribution.png)

The 283,253:473 class count is about **599:1** after cleaning. The chart uses a logarithmic y-axis so the fraud class remains visible. Accuracy alone would be misleading; later evaluation will prioritise F1-score, ROC-AUC, PR-AUC, precision, recall, and review rate.

### 2. Amount is strongly skewed, not a stand-alone rule

![Amount distribution](../reports/figures/02_amount_distribution_by_class.png)

| Class | Median | Mean | 95th percentile | 99th percentile | Maximum | Zero-amount rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legitimate | 22.00 | 88.41 | 365.00 | 1,018.06 | 25,691.16 | 1,783 |
| Fraud | 9.82 | 123.87 | 655.82 | 1,364.14 | 2,125.87 | 25 |

`Amount` has a long right tail in both classes. Fraud has a lower median but a higher mean and upper quantiles, while legitimate transactions include the largest observed amount. Therefore, a simple “large amount means fraud” rule would be invalid. The figure uses `log(1 + Amount)` only for visualisation, preserving zero-amount rows; Phase 5 will decide whether to include a stateless `log1p_amount` feature after the train/validation/test design is frozen.

### 3. Fraud rate changes over the two-day window

![Hourly transaction volume and fraud rate](../reports/figures/03_fraud_by_elapsed_hour.png)

The largest observed hourly fraud rate occurs in elapsed hour 26: 27 fraud records among 1,735 transactions (**1.556%**). This is descriptive clustering within a short two-day benchmark, not evidence of a real clock-time or causal pattern: `Time` is elapsed seconds, not a calendar timestamp. The chart keeps transaction volume visible because rate estimates need their denominators.

### 4. Some anonymised components have stronger linear target association

![Top target correlations](../reports/figures/04_top_target_correlations.png)

The largest absolute Pearson correlations with `Class` are `V17` (-0.313), `V14` (-0.293), `V12` (-0.251), `V10` (-0.207), and `V16` (-0.187). These are useful modelling signals to test, but the components are anonymised PCA dimensions. They cannot be translated into claims such as merchant behaviour, geography, device risk, or a causal reason for fraud.

## Preprocessing boundary for later modelling

- The clean file preserves all approved source features; it does **not** yet contain scaled, resampled, or engineered fields.
- `log1p(Amount)` is a justified candidate because it handles zero and reduces visual skew. Its inclusion will be tested as a feature in Phase 5.
- Scaling must be fitted on training data only. Logistic Regression and the autoencoder will need scaling; Isolation Forest and tree-based models will be evaluated with preprocessing appropriate to each method.
- SMOTE must occur inside the training pipeline/folds only, never on validation or test data.
- `Time` can support elapsed-time features, but it must not be presented as hour-of-day, day-of-week, or seasonality information the dataset does not contain.

## Phase 5 handoff: feature engineering

The selected model-development base is `creditcard_clean.csv.gz`. The chronological 70/15/15 feasibility check **after cleaning** has 198,608/42,559/42,559 rows and 366/55/52 fraud cases in train/validation/test respectively. It will be frozen before model fitting, with a stratified split retained as a documented sensitivity comparison.

Phase 5 has been completed in the [feature-engineering report](phase-05-feature-engineering.md). It creates only time-valid, schema-supported amount features and records every formula, availability condition, and leakage rationale. No user, merchant, device, location, category, day-of-week, or behavioural-history feature is fabricated from this benchmark.
