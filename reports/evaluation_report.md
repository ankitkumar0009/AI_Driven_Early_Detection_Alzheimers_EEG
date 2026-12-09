# Evaluation Report (Measured Experiment Results)

> **Research Notice:** All metrics below are experimental measurements from a research prototype. They do not establish clinical readiness or diagnostic utility.

## Study Configuration
- **Dataset:** `SYNTHETIC_VERIFICATION_ONLY`
- **Participants evaluated:** 24 (`{"CN": 12, "AD": 12}`)
- **Epochs evaluated:** 450
- **Split strategy:** `sgkf_5f_seed42` (zero participant overlap verified)
- **Aggregation rule:** `mean_probability`
- **Preprocessing config hash:** `63cab6adc23e`
- **Selected model:** `LogisticRegression`

## Model Comparison (Participant-Level)

| Model | Accuracy | Balanced Accuracy (95% CI) | Precision | Recall / Sensitivity | Specificity | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MajorityBaseline | 0.417 | 0.417 ([0.225, 0.630]) | 0.400 | 0.333 | 0.500 | 0.364 | 0.417 |
| LogisticRegression | 1.000 | 1.000 ([1.000, 1.000]) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM_RBF | 1.000 | 1.000 ([1.000, 1.000]) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| RandomForest | 1.000 | 1.000 ([1.000, 1.000]) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SmallEEGCNN | 0.833 | 0.833 ([0.700, 0.962]) | 1.000 | 0.667 | 1.000 | 0.800 | 0.917 |

## RQ4: Segment-Level vs. Participant-Level Leakage Comparison
- **Participant-level balanced accuracy:** 1.0
- **Random segment-level balanced accuracy (cautionary):** 1.0
- **Estimated optimistic inflation gap:** 0.0

## Sanity Checks (Section 15.5)
- **Label permutation balanced accuracy:** 0.25
- **Metadata-only (Age/Gender) balanced accuracy:** 0.4583
