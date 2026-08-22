# Data Card: ULB/Worldline Credit-Card Fraud Benchmark

## Identity and provenance

| Field | Value |
| --- | --- |
| Local raw filename | `data/raw/creditcard_1597.arff` |
| Distributor | [OpenML dataset 1597](https://www.openml.org/d/1597) |
| Dataset name/version | `creditcard`, version 1 (`V1_250615`) |
| Dataset format | ARFF |
| OpenML status/licence | Active / Public |
| Published raw-file MD5 | `178bcf9bb1f31a3dfe12d0e577884add` |
| Original collaboration | Worldline and the Machine Learning Group, Université Libre de Bruxelles (ULB) |
| Event period | Two days in September 2013 |
| Citation | Dal Pozzolo, Caelen, Johnson, and Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015. |
| Local acquisition date | 2026-08-21 |

The project downloads the published raw ARFF from OpenML and validates its MD5 checksum before retaining it. Raw data is ignored by Git; the source URL and checksum remain in version-controlled code and this card for reproducibility.

## Intended use

Educational development of binary fraud-risk classifiers and anomaly detectors. This source supports analysis of highly imbalanced credit-card transactions. It must not be used to make real customer, account, credit, or transaction decisions.

## Target and schema contract

| Field group | Fields | Meaning |
| --- | --- | --- |
| Target | `Class` | `1` means fraud; `0` means legitimate. |
| Time | `Time` | Seconds elapsed from the first transaction in the dataset. It is not a calendar timestamp. |
| Amount | `Amount` | Original transaction amount; currency is not specified in the available metadata. |
| Anonymised components | `V1`–`V28` | PCA-transformed numerical components supplied for privacy/confidentiality. Their business semantics are unavailable. |

The expected raw schema is exactly `Time`, `V1` through `V28`, `Amount`, and `Class` (31 columns). The profiling workflow rejects an unexpected schema rather than silently proceeding.

## Population and representation limitations

- Transactions cover only two days and a historical 2013 European-cardholder context.
- The class distribution is extremely imbalanced; results must focus on F1, ROC-AUC, PR-AUC, precision, recall, and review rate rather than accuracy.
- `V1`–`V28` are anonymised, so the project cannot claim merchant-, geography-, customer-, or device-based fraud reasoning.
- The data is a benchmark, not a complete view of a financial institution's fraud operations. It does not represent current fraud patterns, label delays, analyst workflows, or production feedback loops.
- `Time` orders events within the supplied period but does not give an absolute calendar date. A time-ordered train/test evaluation is possible but has a short horizon; stratified evaluation will be reported alongside its limitations.

## Data handling and controls

- Keep the raw ARFF immutable in `data/raw/`.
- Do not commit raw data, processed data, trained artefacts, or embedded record samples unless provenance and policy are separately reviewed.
- Perform all fitted transformations, scaling, resampling, and feature aggregates on training data only.
- Treat `Class` strictly as a training/evaluation label, never as a feature.
- Regenerate factual counts, missingness, duplicates, and numerical summaries with `python -m fraud_detection.data.profile`; see `reports/data_profile.json` after acquisition.

## Initial quality findings (profiled 2026-08-21)

| Check | Observation | Phase 4 handling decision |
| --- | --- | --- |
| File integrity | OpenML MD5 matched; local SHA-256 is `fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a`. | Retain the raw file unchanged. |
| Shape | 284,807 rows, 31 columns, and 30 candidate features. | Suitable for local development and held-out evaluation. |
| Target distribution | 284,315 legitimate rows and 492 fraud rows (0.1727%; 577.88:1 legitimate-to-fraud ratio). | Use stratification where appropriate; fit SMOTE only inside training folds/data. |
| Missing values | None. | No imputation is planned unless a later derived feature introduces missingness. |
| Numeric validity | No infinite values or constant columns; `Amount` has no negative values. | Validate these assumptions in reusable preprocessing tests. |
| Duplicates | 773 exact-duplicate groups contain 1,081 excess rows; feature-identical groups have no conflicting labels. | Remove only exact duplicates in `data/processed/`; retain the immutable raw source. |
| Target type after ARFF load | Nominal/object values `"0"` and `"1"`. | Validate and convert to an integer binary target in the Phase 4 clean-data step. |
| Amount distribution | Median 22.00, mean 88.35, 99th percentile 1,017.97, max 25,691.16; 1,825 rows have zero amount. | Assess log transformation and robust scaling; preserve zero amounts safely. |
