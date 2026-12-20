# 6-minute demonstration

0:00–0:45: Explain the 1,000-applicant historical dataset, good-credit positive class, age boundary and limited sex mapping. Show dataset counts; point out small intersection groups.

0:45–1:30: Define selection rate, TPR and FPR. Show seed-42 baseline group denominators and confidence intervals. Explain that a small negative-label denominator makes FPR uncertain.

1:30–2:15: Open direct gap intervals. A zero-containing interval permits no-gap sampling variation; it does not prove fairness. Explain 1,000 within-group bootstrap samples, conditional on each fitted model.

2:15–3:15: Show joint weights: N/(K*n_cell), equal total per observed group-label cell. Compare baseline and joint metrics and paired effect intervals. Read the actual numeric tables below; distinguish uncertain point improvements from intervals entirely above zero.

3:15–4:15: Show paired split variability for 20 overlapping splits. Explain dependence and why one split can mislead. Compare predictive performance costs.

4:15–5:00: Use the sample-size calculator. Required counts are good-credit applicants per group; natural demographic proportions inflate total recruitment.

5:00–6:00: Show MLflow's 80 final runs and four registered primary versions. Open a run's fairness metrics, predictions, signature and weights. Conclude with metric-specific evidence and historical-data limitations.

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

| scenario | attribute | p1 | p2 | positive_per_group | total_applicants |
| --- | --- | --- | --- | --- | --- |
| representative | age_group | 0.700 | 0.800 | 294 | 3341 |
| representative | sex | 0.700 | 0.800 | 294 | 1463 |
| conservative | age_group | 0.450 | 0.550 | 392 | 4455 |
| conservative | sex | 0.450 | 0.550 | 392 | 1951 |

## Oral implementation defense
- data.py validates source categories, creates aligned sensitive columns and excludes them from predictors.
- preprocessing.py fits a ColumnTransformer inside each training pipeline; it cannot learn test scaling or categories.
- reweighting.py assigns inverse cell-frequency weights normalized to mean one. This is equal-cell weighting, not the alternative independence formula.
- bootstrap.py resamples indices within each group; one index matrix is shared by all variants, preserving paired comparisons. Undefined rates remain missing and intervals need 950 valid replicates.
- experiments.py orchestrates each split and all four variants, preserving row IDs and training-only weights.
- tracking.py logs models and audit artifacts to SQLite, registers only primary models and checks reload equivalence.
- power_analysis.py computes a two-proportion normal approximation; total recruitment uses group prevalence and positive-label prevalence.
- report.py derives results and figures from CSV-equivalent experiment tables. The Streamlit application reads saved results without retraining.
