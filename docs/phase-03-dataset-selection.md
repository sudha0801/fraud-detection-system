# Phase 3: Dataset Selection Decision

## Decision

**Selected dataset:** OpenML dataset 1597, `creditcard` (the ULB/Worldline credit-card fraud benchmark).

**Access path:** [OpenML dataset metadata](https://www.openml.org/api/v1/json/data/1597) and the dataset's published ARFF download URL. OpenML marks the dataset active and public, identifies `Class` as the default target, provides the source collaboration and citation, and publishes an MD5 checksum for the raw file.

## Candidate assessment

| Candidate | Strengths | Constraints | Decision |
| --- | --- | --- | --- |
| ULB/Worldline credit-card benchmark | 284,807 labelled transactions, 492 frauds, severe 0.172% fraud prevalence, manageable download size, established research benchmark, direct public OpenML mirror with checksum. | `V1`–`V28` are anonymised PCA components; only `Time` and `Amount` retain direct semantics. | **Selected** |
| PaySim synthetic mobile-money transactions | Richer transactional fields and more natural feature engineering. | 6.36 million simulated rows; much larger footprint and its usual public distribution is Kaggle-based. It would expand the first release's data-processing scope materially. | Deferred as a possible scalability extension. |
| IEEE-CIS Fraud Detection | Rich mixed-type e-commerce attributes and stronger application-field realism. | Competition data has a larger, more complex multi-table schema and access/terms overhead. It would make first-release data cleaning and identity joins the dominant task. | Deferred as a future extension. |

## Why this is the right first dataset

The selected data directly exercises all mandatory project requirements: it has binary labels for supervised learning, extreme imbalance for SMOTE and precision/recall trade-offs, and a strong normal-majority regime for Isolation Forest and autoencoder experiments. It is large enough for a held-out evaluation while still practical on the configured local environment.

## Implications for later phases

- **Feature engineering:** limited to time-derived features, amount transformations, and transformations/interactions of anonymised components. We must not invent customer, merchant, location, device, or category fields.
- **Application:** the initial Streamlit/API contract will accept `Time`, `Amount`, and `V1`–`V28`, ideally through a sample-transaction/paste workflow. It cannot present a misleading business-friendly merchant form.
- **Explainability:** model explanations can identify influential component names, but cannot map an individual `V` component to a real-world business cause. This limitation will be prominent in the model card.
- **Future scope:** a second, schema-rich dataset could be added later to demonstrate behavioural, geographic, device, and category-based features without invalidating the core benchmark.
