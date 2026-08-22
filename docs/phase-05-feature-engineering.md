# Phase 5: Feature Engineering

## Outcome

Phase 5 creates model-ready candidate columns and freezes the chronological train/validation/test partition **before** applying any transformation. Its workflow is:

```text
Validated Phase 4 clean data
        ↓
Chronological split with timestamp-boundary protection
        ↓
Independent stateless feature transformation per partition
        ↓
Versioned Phase 5 partitions + provenance manifests
```

The implementation contains no model fitting, scaling, target encoding, feature selection, resampling, or SMOTE. These are deliberately deferred to the training pipelines in later phases.

Run the complete phase with:

```powershell
.\.venv\Scripts\python.exe -m fraud_detection.features.materialize
```

## Frozen chronological hold-out

The clean data is first sorted by `Time` (elapsed seconds). The nominal 70/15/15 cuts intersect equal-time records, so every record sharing a boundary timestamp is assigned to the later partition. This avoids representing exactly the same elapsed event time in both a fitting and an evaluation partition.

| Partition | Rows | Legitimate | Fraud | Fraud rate | Time interval (seconds) |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 198,607 | 198,241 | 366 | 0.1843% | 0–132,905 |
| Validation | 42,558 | 42,503 | 55 | 0.1292% | 132,906–151,319 |
| Test | 42,561 | 42,509 | 52 | 0.1222% | 151,320–172,792 |

At the nominal boundaries, the train cut moves from row 198,608 to 198,607 and the validation cut moves from 241,167 to 241,165. The small allocation change is intentional: temporal isolation is more important than an exact row fraction. The test partition is now frozen for one final evaluation after model and threshold selection.

## Feature contract

Every candidate is either supplied on the current transaction or is a stateless transformation of it. The transformation function works without `Class`, which is required for a future API prediction path.

| Feature group | Definition | Sets | Leakage decision |
| --- | --- | --- | --- |
| `V1`–`V28` | Anonymised PCA components from the source. | Both | Retained unchanged. Their business meaning is unknown. |
| `Time` | Seconds elapsed from the dataset's first record. | Both | Retained as elapsed time only; never relabelled as hour of day, weekday, or calendar seasonality. |
| `Amount` | Source transaction amount. | `baseline_source` | Direct source field. |
| `Amount_log1p` | `log(1 + Amount)`. | `amount_engineered` | Deterministic current-transaction transform; preserves zero values and uses no learned statistic. |
| `Amount_is_zero` | `1` when `Amount == 0`, otherwise `0`. | `amount_engineered` | Deterministic current-transaction indicator. |
| `Class` | Historical fraud label. | Neither | Retained only as the supervised-learning target. |

The two approved experiment inputs are intentionally explicit:

| Feature set | Predictors | Purpose |
| --- | ---: | --- |
| `baseline_source` | 30 | Direct source benchmark: `Time`, `V1`–`V28`, `Amount`. |
| `amount_engineered` | 31 | Replaces raw `Amount` with `Amount_log1p` and `Amount_is_zero`, retaining `Time` and `V1`–`V28`. |

There are 1,808 zero-amount rows in the clean dataset: 1,371/254/183 in train/validation/test, including 16/7/2 fraud rows. The zero-indicator feature records this fact without asserting it is a causal fraud signal.

## Explicitly rejected feature families

- Customer, merchant, device, location, and category fields: absent from the source.
- Transaction-frequency and behavioural-history features: no entity identifiers are available.
- Calendar cycles/day-of-week: `Time` is elapsed seconds across only two days, not a calendar timestamp.
- Target encoding, supervised feature selection, scaling, SMOTE, or learned aggregations: would be fitted transformations and must occur inside later training/validation workflows.

## Artefacts and lineage

- [Feature manifest](../reports/phase-05-feature-manifest.json) — input checksum, feature catalogue, model sets, exclusions, output hashes, and pipeline order.
- [Chronological split manifest](../reports/phase-05-chronological-split.json) — allocation, time ranges, fraud counts, and boundary policy.
- `data/processed/creditcard_phase5_train.csv.gz`
- `data/processed/creditcard_phase5_validation.csv.gz`
- `data/processed/creditcard_phase5_test.csv.gz`

The three CSV files remain Git-ignored because they contain derived transaction-level data. The manifests are small, versionable provenance records. A post-write check reloads the three files and verifies their hashes, complete row coverage (283,726 rows), time isolation, class counts, and derived-feature formulas.

## Phase 6 handoff: baseline and imbalance learning

Phase 6 will consume the named Phase 5 partitions, beginning with Logistic Regression. It will compare `baseline_source` and `amount_engineered` using validation data only. For models that need scaling, the scaler will be fitted on training rows only. SMOTE will be placed inside an `imblearn` training pipeline or training folds, never applied to validation or test data. The untouched test partition will not be used for model choice, threshold tuning, or resampling.
