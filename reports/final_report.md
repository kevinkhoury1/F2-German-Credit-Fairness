# Small Groups, Wide Intervals

## Research problem and data
We audit favorable predictions of good credit in the historical UCI Statlog German Credit dataset: 1,000 applicants, 20 original features, 700 good and 300 bad credit labels. Original 1 is encoded as good (1), and original 2 as bad (0). Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (CC BY 4.0). Personal status codes A92/A95 map to women; A91/A93/A94 to men, as required by the assignment. This historical combined-status variable is a limited representation of sex. Age 25 belongs to the older group.

| attribute | group | n | positive | negative | positive_prevalence |
| --- | --- | --- | --- | --- | --- |
| age_group | under_25 | 149 | 88 | 61 | 0.591 |
| age_group | 25_and_over | 851 | 612 | 239 | 0.719 |
| sex | women | 310 | 201 | 109 | 0.648 |
| sex | men | 690 | 499 | 191 | 0.723 |
| intersection | women_under_25 | 84 | 48 | 36 | 0.571 |
| intersection | women_25_and_over | 226 | 153 | 73 | 0.677 |
| intersection | men_under_25 | 65 | 40 | 25 | 0.615 |
| intersection | men_25_and_over | 625 | 459 | 166 | 0.734 |

![Demographics](figures/01_demographics.png)

## Methods
We use 20 stratified 70/30 splits (seeds 42–61), with seed 42 primary. Each split trains four logistic regressions: baseline, age, sex and joint re-weighting. All use C=1, lbfgs, max_iter=2000 and threshold 0.5. StandardScaler and OneHotEncoder fit on training data only. The 18 predictors exclude raw age and personal status; derived sensitive fields and labels are also excluded. Proxy information can remain. No test tuning or class balancing is performed.

Weights are N/(K*n_cell), equalizing total training weight in each observed group-label cell; the mean weight is one. Joint weighting uses eight intersection-by-label cells. Missing cells are flagged, never synthesized. Test rows are unweighted.

Selection rate measures demographic parity; TPR measures equal opportunity; TPR and FPR together assess equalized odds. TPR denominators contain actual good-credit applicants, FPR denominators contain actual bad-credit applicants. Undefined rates stay missing. Age gaps are under-25 minus 25-and-over; sex gaps are women minus men.

Exactly 1,000 non-parametric bootstrap replicates resample test rows within each group. Model predictions and labels remain paired. The 95% percentile intervals are withheld if fewer than 950 replicates are valid. Gap intervals come from differences of replicate rates, not overlap of separate intervals. Mitigation uses the same sampled row indices for both models and estimates abs(baseline gap)-abs(mitigated gap). These are conditional-on-model test-sample intervals; they do not include training or deployment uncertainty. Absolute-gap estimates can be unstable near zero. Intervals are nominal and unadjusted for multiple comparisons; this is exploratory evidence.

## 1. Which gaps exceed uncertainty?
Primary baseline results:

| attribute | metric | signed_gap | absolute_gap | lower | upper | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| age_group | selection_rate | -0.094 | 0.094 | -0.237 | 0.047 | compatible with zero; not proof of fairness |
| age_group | tpr | -0.144 | 0.144 | -0.325 | 0.024 | compatible with zero; not proof of fairness |
| age_group | fpr | 0.112 | 0.112 | -0.118 | 0.352 | compatible with zero; not proof of fairness |
| sex | selection_rate | -0.061 | 0.061 | -0.162 | 0.047 | compatible with zero; not proof of fairness |
| sex | tpr | -0.045 | 0.045 | -0.148 | 0.054 | compatible with zero; not proof of fairness |
| sex | fpr | -0.029 | 0.029 | -0.232 | 0.185 | compatible with zero; not proof of fairness |

![Baseline rates and denominators](figures/03_baseline_rates.png)
![Direct gap intervals](figures/05_gaps.png)

Across baseline TPR/FPR intervals, denominator versus interval-width Spearman correlation is -0.919. This descriptive association connects small denominators to imprecise estimates; rate values also affect interval width. Degenerate percentile intervals in tiny samples can understate uncertainty.

## 2. How sensitive is the conclusion to the split?
The following summarizes baseline gaps across the 20 overlapping splits. Positive_pct is the percentage with positive signed gaps; excludes_zero_pct is the percentage of nominal intervals excluding zero. These splits are dependent, so their variability is descriptive, not an independent-sample confidence interval.

| attribute | metric | mean_gap | median_gap | std_gap | min_gap | max_gap | iqr | positive_pct | excludes_zero_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | fpr | -0.003 | -0.038 | 0.113 | -0.201 | 0.226 | 0.118 | 40.000 | 0.000 |
| age_group | selection_rate | -0.128 | -0.123 | 0.060 | -0.258 | 0.016 | 0.074 | 5.000 | 40.000 |
| age_group | tpr | -0.125 | -0.129 | 0.061 | -0.234 | -0.023 | 0.061 | 0.000 | 25.000 |
| sex | fpr | -0.044 | -0.027 | 0.090 | -0.250 | 0.057 | 0.126 | 40.000 | 10.000 |
| sex | selection_rate | -0.052 | -0.056 | 0.047 | -0.154 | 0.044 | 0.056 | 15.000 | 10.000 |
| sex | tpr | -0.025 | -0.030 | 0.043 | -0.100 | 0.038 | 0.069 | 35.000 | 0.000 |

| attribute | metric | signed_gap | mean_gap | seed42_percentile |
| --- | --- | --- | --- | --- |
| age_group | selection_rate | -0.094 | -0.128 | 70.000 |
| age_group | tpr | -0.144 | -0.125 | 40.000 |
| age_group | fpr | 0.112 | -0.003 | 85.000 |
| sex | selection_rate | -0.061 | -0.052 | 50.000 |
| sex | tpr | -0.045 | -0.025 | 35.000 |
| sex | fpr | -0.029 | -0.044 | 50.000 |

The seed-42 percentile places the single-split estimate in the observed split distribution. A single split would support only the nominal decisions in section 1; direction changes and changing interval significance across splits limit generalization. Full four-variant summaries are in outputs/repeated_split_summary.csv.

![Paired split variability](figures/08_splits.png)

## 3. Did re-weighting improve gaps beyond uncertainty?
Joint mitigation is the main comparison. Positive reductions indicate smaller absolute gaps.

| attribute | metric | reduction | lower | upper | interpretation |
| --- | --- | --- | --- | --- | --- |
| age_group | selection_rate | 0.049 | -0.082 | 0.131 | uncertain change |
| age_group | tpr | 0.043 | -0.100 | 0.132 | uncertain change |
| age_group | fpr | -0.079 | -0.246 | 0.130 | uncertain change |
| sex | selection_rate | 0.042 | -0.101 | 0.113 | uncertain change |
| sex | tpr | 0.041 | -0.100 | 0.092 | uncertain change |
| sex | fpr | -0.093 | -0.240 | 0.191 | uncertain change |

| attribute | metric | mean_reduction | median_reduction | improved_count | improved_pct | evidence_count | evidence_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | fpr | 0.013 | 0.011 | 10 | 50.000 | 0 | 0.000 |
| age_group | selection_rate | 0.036 | 0.039 | 16 | 80.000 | 0 | 0.000 |
| age_group | tpr | 0.026 | 0.025 | 12 | 60.000 | 0 | 0.000 |
| sex | fpr | -0.012 | -0.005 | 9 | 45.000 | 0 | 0.000 |
| sex | selection_rate | 0.016 | 0.026 | 15 | 75.000 | 0 | 0.000 |
| sex | tpr | -0.013 | -0.016 | 9 | 45.000 | 0 | 0.000 |

| variant | accuracy | balanced_accuracy | roc_auc | accuracy_cost |
| --- | --- | --- | --- | --- |
| baseline | 0.740 | 0.662 | 0.772 | 0.000 |
| age | 0.700 | 0.675 | 0.739 | 0.040 |
| sex | 0.703 | 0.693 | 0.770 | 0.037 |
| joint | 0.707 | 0.683 | 0.739 | 0.033 |

Accuracy cost is baseline accuracy minus model accuracy. Conclusions are metric-specific: point improvements with intervals containing zero are uncertain, and any interval below zero indicates deterioration. No global fairness claim follows from a favorable metric. Age-only and sex-only controlled comparisons are retained in all CSV outputs and the dashboard.

![Mitigation uncertainty](figures/06_effects.png)

## 4. How large an audit is needed for a 0.10 TPR gap?
Two-sided independent-proportion normal approximation, alpha=0.05, power=0.80. Required equal positive-label counts per group are rounded upward. Total applicants are estimated as max_group(n_positive/(group_fraction*positive_prevalence)), using full-dataset observed proportions. This is a conservative planning approximation for natural unequal group sizes: it targets at least the equal-allocation count in each group in expectation, not a probability guarantee of realized counts or an exact unequal-allocation power analysis.

| scenario | attribute | p1 | p2 | positive_per_group | total_applicants |
| --- | --- | --- | --- | --- | --- |
| representative | age_group | 0.700 | 0.800 | 294 | 3341 |
| representative | sex | 0.700 | 0.800 | 294 | 1463 |
| conservative | age_group | 0.450 | 0.550 | 392 | 4455 |
| conservative | sex | 0.450 | 0.550 | 392 | 1951 |

These positive counts refer to genuinely good-credit applicants per demographic group, not all applicants. Total estimates substantially exceed the 300-row test set and should be compared with the full 1,000-row dataset. Targeted sampling could change these requirements. Population proportions are estimated and may not transport to a new population.

![Audit sample size](figures/10_power.png)

## Limitations and conclusion
Historical sampling and label bias, limited sex encoding, proxy features, tiny subgroups, bootstrap limitations, and no external validation prevent deployment or legal-compliance claims. Removing sensitive predictors does not ensure fairness. Repeated splits reuse the same people. The defensible conclusion is the metric-specific evidence above, with explicit uncertainty; neither a zero-containing interval nor re-weighting alone proves fairness.

## Reproducibility and supplementary material
The configuration, dataset checksum, row IDs, all predictions, group denominators, weights, gap/effect intervals, and 80 model runs are retained. MLflow stores each pipeline with signature and input example; all four primary registry versions were reloaded and predictions compared. See outputs/run_manifest.csv. Supplementary figures include labels, joint rates, weight totals, performance trade-offs, target/age/intersection distributions and denominator-width relationships. Full counts for every train/test split appear in outputs/partition_counts.csv.
