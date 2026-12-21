# 6-minute demonstration

0:00–0:45: Explain the 1,000-applicant historical dataset, good-credit positive class, age boundary and limited sex mapping. Show dataset counts; point out small intersection groups.

0:45–1:30: Define selection rate, TPR and FPR. Show seed-42 baseline group denominators and confidence intervals. Explain that a small negative-label denominator makes FPR uncertain.

1:30–2:15: Open direct gap intervals. A zero-containing interval permits no-gap sampling variation; it does not prove fairness. Explain 1,000 within-group bootstrap samples, conditional on each fitted model.

2:15–3:15: Show joint weights: N/(K*n_cell), equal total per observed group-label cell (and note the 70/30 → 50/50 effective class-prior shift). Compare before-vs-after per-group metrics and paired effect intervals. Read the actual numeric tables below; distinguish uncertain point improvements from intervals entirely above zero.

3:15–4:15: Show paired split variability for 20 overlapping splits. Explain dependence and why one split can mislead (e.g., seed 42 vs. seed 43). Compare predictive performance costs.

4:15–5:00: Use the sample-size calculator. Required counts are good-credit applicants per group; compare equal-allocation and unequal-allocation audit sizes and note the 70/30 split multiplier.

5:00–6:00: Show MLflow's 80 runs and four registered primary versions in Docker Compose (`http://localhost:5001`). Open a run's fairness metrics, predictions, training-derived signature and weights. Conclude with metric-specific evidence and historical-data limitations.

## Actual primary results
| variant | accuracy | balanced_accuracy | roc_auc | accuracy_cost |
| --- | --- | --- | --- | --- |
| baseline | 0.740 | 0.662 | 0.772 | 0.000 |
| age | 0.700 | 0.675 | 0.739 | 0.040 |
| sex | 0.703 | 0.693 | 0.770 | 0.037 |
| joint | 0.707 | 0.683 | 0.739 | 0.033 |

| attribute | metric | reduction | lower | upper | interpretation |
| --- | --- | --- | --- | --- | --- |
| age_group | selection_rate | 0.049 | -0.082 | 0.131 | uncertain change |
| age_group | tpr | 0.043 | -0.100 | 0.132 | uncertain change |
| age_group | fpr | -0.079 | -0.246 | 0.130 | uncertain change |
| sex | selection_rate | 0.042 | -0.101 | 0.113 | uncertain change |
| sex | tpr | 0.041 | -0.100 | 0.092 | uncertain change |
| sex | fpr | -0.093 | -0.240 | 0.191 | uncertain change |

| scenario | attribute | p1 | p2 | positive_per_group | total_applicants | unequal_audit_applicants |
| --- | --- | --- | --- | --- | --- | --- |
| representative | age_group | 0.700 | 0.800 | 294 | 3341 | 1819 |
| representative | sex | 0.700 | 0.800 | 294 | 1463 | 1000 |
| conservative | age_group | 0.450 | 0.550 | 392 | 4455 | 2535 |
| conservative | sex | 0.450 | 0.550 | 392 | 1951 | 1369 |

## Oral implementation defense
- `data.py` validates source categories and SHA-256 checksum, creates aligned sensitive columns and excludes them from predictors without mutating disk on reads.
- `preprocessing.py` fits a ColumnTransformer inside each training pipeline; it cannot learn test scaling or categories.
- `reweighting.py` assigns inverse cell-frequency weights normalized to mean one. This is equal-cell weighting (`N/(K*n_cell)`), not the alternative independence formula.
- `fairness.py` computes per-group selection rate, TPR, FPR, and counts via Fairlearn `MetricFrame` (preserving `NaN` for undefined zero-denominator rates).
- `bootstrap.py` combines Fairlearn `MetricFrame` point metrics with 1,000 within-group paired bootstrap resamples; one index matrix is shared by all variants. Undefined rates remain missing and intervals need 950 valid replicates.
- `experiments.py` orchestrates each split and all four variants, preserving row IDs and training-only weights.
- `tracking.py` respects `MLFLOW_TRACKING_URI` (Docker Compose HTTP server or local SQLite), logs training-derived model signatures, registers only primary models and verifies reload probability/prediction equivalence.
- `power_analysis.py` computes both equal-allocation and exact unequal-allocation two-proportion normal approximations and converts to audit-set and full-dataset recruitment counts.
- `report.py` derives all tables, narrative highlights and figures directly from experiment outputs. The Streamlit dashboard reads saved artifacts without retraining.
