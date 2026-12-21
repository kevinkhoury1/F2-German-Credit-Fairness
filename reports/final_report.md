# Small Groups, Wide Intervals

## Research problem and data
We audit favorable predictions of good credit in the historical UCI Statlog German Credit dataset: 1,000 applicants, 20 original features, 700 good and 300 bad credit labels. Original 1 is encoded as good (1), and original 2 as bad (0). Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (CC BY 4.0). Personal status codes A92/A95 map to women; A91/A93/A94 to men, as required by the assignment (note that code A95 has 0 rows in UCI German Credit, so all 310 women come from A92). This historical combined-status variable is a limited representation of sex. Age 25 belongs to the older group.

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
We use 20 stratified 70/30 splits (seeds 42–61, 700 train / 300 test), with seed 42 as primary. Each split trains four logistic regressions: baseline, age, sex and joint re-weighting. All use C=1.0, lbfgs, max_iter=2000 and threshold 0.5. StandardScaler and OneHotEncoder fit on training data only. The 18 predictors exclude raw age and personal status ("fairness through unawareness"); derived sensitive fields and labels are also excluded. Proxy information can remain through correlated financial and housing attributes. No test tuning or extra class balancing is performed.

Weights are N/(K*n_cell), equalizing total training weight in each observed (group, label) cell; the mean weight is one. Joint weighting uses eight intersection-by-label cells (each summing to 87.5). Because every (group, label) cell gets equal total weight, the effective training class prior shifts from 70/30 to 50/50. Missing cells are flagged, never synthesized. Test rows are unweighted.

Selection rate measures demographic parity; TPR measures equal opportunity; TPR and FPR together assess equalized odds. Per-group point rates and counts are computed via Fairlearn `MetricFrame`. TPR denominators contain actual good-credit applicants, FPR denominators contain actual bad-credit applicants. Undefined rates stay missing. Age gaps are under-25 minus 25-and-over; sex gaps are women minus men.

Exactly 1,000 non-parametric bootstrap replicates resample test rows within each group. Model predictions and labels remain paired. The 95% percentile intervals are withheld if fewer than 950 replicates are valid. Gap intervals come from differences of replicate rates, not overlap of separate intervals. Mitigation uses the same sampled row indices for both models and estimates abs(baseline gap)-abs(mitigated gap). These are conditional-on-model test-sample intervals; they do not include training or deployment uncertainty. Absolute-gap estimates can be unstable near zero. Intervals are nominal and unadjusted for multiple comparisons; this is exploratory evidence.

## 1. Which gaps exceed uncertainty?
Primary baseline per-group rates, sample sizes, positive counts, and 95% bootstrap intervals (seed 42):

| attribute | group | metric | n | positive | negative | denominator | value | lower | upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | under_25 | selection_rate | 47 | 26 | 21 | 47 | 0.681 | 0.532 | 0.809 |
| age_group | under_25 | tpr | 47 | 26 | 21 | 26 | 0.731 | 0.560 | 0.885 |
| age_group | under_25 | fpr | 47 | 26 | 21 | 21 | 0.619 | 0.409 | 0.821 |
| age_group | 25_and_over | selection_rate | 253 | 184 | 69 | 253 | 0.775 | 0.719 | 0.822 |
| age_group | 25_and_over | tpr | 253 | 184 | 69 | 184 | 0.875 | 0.824 | 0.921 |
| age_group | 25_and_over | fpr | 253 | 184 | 69 | 69 | 0.507 | 0.391 | 0.619 |
| sex | women | selection_rate | 96 | 63 | 33 | 96 | 0.719 | 0.625 | 0.802 |
| sex | women | tpr | 96 | 63 | 33 | 63 | 0.825 | 0.731 | 0.914 |
| sex | women | fpr | 96 | 63 | 33 | 33 | 0.515 | 0.355 | 0.684 |
| sex | men | selection_rate | 204 | 147 | 57 | 204 | 0.779 | 0.716 | 0.833 |
| sex | men | tpr | 204 | 147 | 57 | 147 | 0.871 | 0.818 | 0.924 |
| sex | men | fpr | 204 | 147 | 57 | 57 | 0.544 | 0.412 | 0.675 |

Primary baseline fairness gaps (seed 42):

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

On the primary split (seed 42), **none** of the six baseline 95% gap intervals exclude zero—every single-split baseline gap is compatible with sampling noise, largely because the small subgroup denominators (e.g., `under_25` has only 26 positive and 21 negative test applicants) yield interval widths of 0.28–0.47. Looking across all 20 splits adds nuance: `age_group` TPR is negative in 100% of splits (20/20) and excludes zero in 25% of splits, and `age_group` selection rate excludes zero in 40% of splits, suggesting real directional age disparities that a single 300-row test set is underpowered to separate reliably from noise; by contrast, `age_group` FPR and all three `sex` metrics flip sign repeatedly across splits and are much closer to noise.

Across all baseline TPR/FPR intervals (8 groups including intersections × 20 splits), denominator versus interval-width Spearman correlation is -0.919 (-0.930 across the 4 main age/sex groups alone). This descriptive association connects small denominators to wide intervals; rate values also affect width, and degenerate percentile intervals in tiny intersection cells (e.g. denominator 4–6) can understate uncertainty.

## 2. How sensitive is the conclusion to the split?
The following summarizes baseline gaps across the 20 overlapping splits. `positive_pct` is the percentage with positive signed gaps; `excludes_zero_pct` is the percentage of nominal intervals excluding zero. These splits share the same 1,000 applicants and are dependent, so their variability measures split sensitivity, not an independent-sample confidence interval.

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

**What you would have concluded from a single split:** Conclusions depend heavily on which random split you inspect. On primary seed 42, you would conclude that **zero** baseline gaps are statistically distinguishable from zero (and observe a positive `age_group` FPR gap of `+0.112`, at the 85th percentile of the split distribution). By contrast, on seed 43, you would conclude that 2 baseline gap(s) clearly exceed uncertainty: age_group selection_rate (-0.197, 95% CI [-0.344, -0.055]), age_group tpr (-0.188, 95% CI [-0.352, -0.020])—while `age_group` FPR flips sign to `-0.156`. Across the 20 splits, five of the six baseline metrics flip sign between negative and positive (all except `age_group` TPR), and `age_group` FPR alone spans `0.427` (`-0.201` to `+0.226`). Relying on any single 70/30 split of 1,000 rows can easily reverse both direction and significance claims. Full four-variant summaries are in `outputs/repeated_split_summary.csv`.

![Paired split variability](figures/08_splits.png)

## 3. Did re-weighting improve gaps beyond uncertainty?
### Before vs. after per-group metrics and 95% intervals (seed 42)
Equal-cell re-weighting equalizes total training weight in every observed `(group, label)` cell (Figure `07_weights`). Because it simultaneously rebalances the effective training class prior from 70/30 to 50/50 while keeping threshold `0.5`, **every** group's selection rate, TPR, and FPR decrease after re-weighting—reducing raw accuracy while increasing balanced accuracy:

| variant | attribute | group | metric | n | positive | negative | denominator | value | lower | upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | age_group | under_25 | selection_rate | 47 | 26 | 21 | 47 | 0.681 | 0.532 | 0.809 |
| baseline | age_group | under_25 | tpr | 47 | 26 | 21 | 26 | 0.731 | 0.560 | 0.885 |
| baseline | age_group | under_25 | fpr | 47 | 26 | 21 | 21 | 0.619 | 0.409 | 0.821 |
| joint | age_group | under_25 | selection_rate | 47 | 26 | 21 | 47 | 0.596 | 0.468 | 0.723 |
| joint | age_group | under_25 | tpr | 47 | 26 | 21 | 26 | 0.654 | 0.480 | 0.833 |
| joint | age_group | under_25 | fpr | 47 | 26 | 21 | 21 | 0.524 | 0.316 | 0.727 |
| baseline | age_group | 25_and_over | selection_rate | 253 | 184 | 69 | 253 | 0.775 | 0.719 | 0.822 |
| baseline | age_group | 25_and_over | tpr | 253 | 184 | 69 | 184 | 0.875 | 0.824 | 0.921 |
| baseline | age_group | 25_and_over | fpr | 253 | 184 | 69 | 69 | 0.507 | 0.391 | 0.619 |
| joint | age_group | 25_and_over | selection_rate | 253 | 184 | 69 | 253 | 0.640 | 0.577 | 0.692 |
| joint | age_group | 25_and_over | tpr | 253 | 184 | 69 | 184 | 0.755 | 0.689 | 0.818 |
| joint | age_group | 25_and_over | fpr | 253 | 184 | 69 | 69 | 0.333 | 0.220 | 0.433 |
| baseline | sex | women | selection_rate | 96 | 63 | 33 | 96 | 0.719 | 0.625 | 0.802 |
| baseline | sex | women | tpr | 96 | 63 | 33 | 63 | 0.825 | 0.731 | 0.914 |
| baseline | sex | women | fpr | 96 | 63 | 33 | 33 | 0.515 | 0.355 | 0.684 |
| joint | sex | women | selection_rate | 96 | 63 | 33 | 96 | 0.646 | 0.552 | 0.740 |
| joint | sex | women | tpr | 96 | 63 | 33 | 63 | 0.746 | 0.633 | 0.850 |
| joint | sex | women | fpr | 96 | 63 | 33 | 33 | 0.455 | 0.294 | 0.625 |
| baseline | sex | men | selection_rate | 204 | 147 | 57 | 204 | 0.779 | 0.716 | 0.833 |
| baseline | sex | men | tpr | 204 | 147 | 57 | 147 | 0.871 | 0.818 | 0.924 |
| baseline | sex | men | fpr | 204 | 147 | 57 | 57 | 0.544 | 0.412 | 0.675 |
| joint | sex | men | selection_rate | 204 | 147 | 57 | 204 | 0.627 | 0.564 | 0.696 |
| joint | sex | men | tpr | 204 | 147 | 57 | 147 | 0.741 | 0.673 | 0.811 |
| joint | sex | men | fpr | 204 | 147 | 57 | 57 | 0.333 | 0.211 | 0.455 |

![Joint re-weighted rates and denominators](figures/04_joint_rates.png)
![Joint re-weighting cell totals](figures/07_weights.png)

### Fairness gaps across all four variants (seed 42)
| variant | attribute | metric | signed_gap | absolute_gap | lower | upper |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | age_group | selection_rate | -0.094 | 0.094 | -0.237 | 0.047 |
| age | age_group | selection_rate | 0.006 | 0.006 | -0.140 | 0.152 |
| sex | age_group | selection_rate | -0.135 | 0.135 | -0.291 | 0.024 |
| joint | age_group | selection_rate | -0.045 | 0.045 | -0.194 | 0.100 |
| baseline | age_group | tpr | -0.144 | 0.144 | -0.325 | 0.024 |
| age | age_group | tpr | -0.096 | 0.096 | -0.290 | 0.103 |
| sex | age_group | tpr | -0.162 | 0.162 | -0.368 | 0.046 |
| joint | age_group | tpr | -0.102 | 0.102 | -0.299 | 0.098 |
| baseline | age_group | fpr | 0.112 | 0.112 | -0.118 | 0.352 |
| age | age_group | fpr | 0.300 | 0.300 | 0.071 | 0.526 |
| sex | age_group | fpr | 0.062 | 0.062 | -0.162 | 0.289 |
| joint | age_group | fpr | 0.190 | 0.190 | -0.042 | 0.416 |
| baseline | sex | selection_rate | -0.061 | 0.061 | -0.162 | 0.047 |
| age | sex | selection_rate | 0.018 | 0.018 | -0.101 | 0.129 |
| sex | sex | selection_rate | -0.014 | 0.014 | -0.137 | 0.102 |
| joint | sex | selection_rate | 0.018 | 0.018 | -0.100 | 0.129 |
| baseline | sex | tpr | -0.045 | 0.045 | -0.148 | 0.054 |
| age | sex | tpr | 0.011 | 0.011 | -0.131 | 0.130 |
| sex | sex | tpr | -0.007 | 0.007 | -0.148 | 0.116 |
| joint | sex | tpr | 0.005 | 0.005 | -0.136 | 0.126 |
| baseline | sex | fpr | -0.029 | 0.029 | -0.232 | 0.185 |
| age | sex | fpr | 0.104 | 0.104 | -0.097 | 0.306 |
| sex | sex | fpr | 0.048 | 0.048 | -0.150 | 0.255 |
| joint | sex | fpr | 0.121 | 0.121 | -0.081 | 0.318 |

Notably, across all four variants on primary seed 42, the only gap whose 95% interval excludes zero is: `age` age_group fpr = +0.300 (95% CI [+0.071, +0.526]). Equal-cell weighting on age alone lowers `25_and_over` FPR much faster than `under_25` FPR, actually widening the age FPR disparity.

### Paired mitigation effect intervals (joint vs. baseline)
Positive reductions indicate smaller absolute gaps (`|baseline_gap| - |mitigated_gap|`):

| attribute | metric | reduction | lower | upper | interpretation |
| --- | --- | --- | --- | --- | --- |
| age_group | selection_rate | 0.049 | -0.082 | 0.131 | uncertain change |
| age_group | tpr | 0.043 | -0.100 | 0.132 | uncertain change |
| age_group | fpr | -0.079 | -0.246 | 0.130 | uncertain change |
| sex | selection_rate | 0.042 | -0.101 | 0.113 | uncertain change |
| sex | tpr | 0.041 | -0.100 | 0.092 | uncertain change |
| sex | fpr | -0.093 | -0.240 | 0.191 | uncertain change |

20-split joint mitigation summary:

| attribute | metric | mean_reduction | median_reduction | improved_count | improved_pct | evidence_count | evidence_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | fpr | 0.013 | 0.011 | 10 | 50.000 | 0 | 0.000 |
| age_group | selection_rate | 0.036 | 0.039 | 16 | 80.000 | 0 | 0.000 |
| age_group | tpr | 0.026 | 0.025 | 12 | 60.000 | 0 | 0.000 |
| sex | fpr | -0.012 | -0.005 | 9 | 45.000 | 0 | 0.000 |
| sex | selection_rate | 0.016 | 0.026 | 15 | 75.000 | 0 | 0.000 |
| sex | tpr | -0.013 | -0.016 | 9 | 45.000 | 0 | 0.000 |

Predictive performance trade-off (seed 42; `accuracy_cost = baseline - variant`):

| variant | accuracy | balanced_accuracy | roc_auc | accuracy_cost |
| --- | --- | --- | --- | --- |
| baseline | 0.740 | 0.662 | 0.772 | 0.000 |
| age | 0.700 | 0.675 | 0.739 | 0.040 |
| sex | 0.703 | 0.693 | 0.770 | 0.037 |
| joint | 0.707 | 0.683 | 0.739 | 0.033 |

**Answer:** No—re-weighting did **not** reduce any gap by more than the uncertainty. Across all 20 splits and all three re-weighting variants (`age`, `sex`, `joint`), **0/360** paired mitigation effect intervals are strictly above zero (and 0/360 are strictly below zero). Joint re-weighting gives small, uncertain point reductions in selection-rate gaps (improved in 16/20 splits for age and 15/20 for sex), mixed results for age TPR (12/20) and age FPR (10/20), and worsens sex TPR on average (mean reduction `-0.013`, improved in only 9/20 splits), at an accuracy cost of `0.033` on seed 42 (`0.046` mean across 20 splits) while improving balanced accuracy (`0.662 → 0.683`).

![Mitigation uncertainty](figures/06_effects.png)
![Performance vs fairness trade-offs](figures/09_tradeoffs.png)

## 4. How large an audit is needed for a 0.10 TPR gap?
Using a two-sided independent-proportion normal approximation (`alpha=0.05`, `power=0.8`, target TPR gap `0.10`), we report **both**:
1. **Conservative equal-allocation planning size:** `positive_per_group` genuinely good-credit applicants required in *each* group, scaled to audit-set total applicants via `max_group(n_pos / (group_fraction * positive_prevalence))`.
2. **Exact unequal-allocation audit size:** accounts for German Credit's natural positive-count ratio (`612/88 ≈ 6.95:1` for age; `499/201 ≈ 2.48:1` for sex) so the majority group contributes extra precision.
3. **Implied full dataset size under a 70/30 split:** because the numbers above are **audit (held-out test) set** sizes, achieving them inside a 30% test split requires dividing by `0.30`.

| scenario | attribute | p1 | p2 | positive_per_group | total_applicants | unequal_positive_minority | unequal_audit_applicants | full_dataset_70_30_equal | full_dataset_70_30_unequal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| representative | age_group | 0.700 | 0.800 | 294 | 3341 | 160 | 1819 | 11137 | 6064 |
| representative | sex | 0.700 | 0.800 | 294 | 1463 | 201 | 1000 | 4877 | 3334 |
| conservative | age_group | 0.450 | 0.550 | 392 | 4455 | 223 | 2535 | 14850 | 8450 |
| conservative | sex | 0.450 | 0.550 | 392 | 1951 | 275 | 1369 | 6504 | 4564 |

Even under the tighter unequal-allocation calculation for the representative 0.70 vs. 0.80 scenario, detecting a 0.10 TPR gap at 80% power requires roughly **1,819 audit applicants for age** (or **3,341** under conservative equal allocation) and **1,000 audit applicants for sex** (**1,463** equal allocation)—roughly **3× to 11×** the 300-row test split (and exceeding or matching the entire 1,000-row dataset). Under the worst-case 0.45 vs. 0.55 scenario, the audit set requires **2,535–4,455** applicants for age and **1,369–1,951** for sex. Targeted oversampling of under-25 applicants or using cross-validated out-of-fold auditing would reduce total recruitment needs.

![Audit sample size](figures/10_power.png)

## Limitations and conclusion
Historical sampling and label bias, limited sex encoding (A92 only for women; A95 absent), proxy features, tiny subgroups, bootstrap limitations, and no external validation prevent deployment or legal-compliance claims. Removing raw `age` and `personal_status` does not eliminate correlated proxies. Repeated splits reuse the same applicants. The defensible conclusion is the metric-specific evidence above, with explicit uncertainty: with only 300 held-out test rows (and 26 young good-credit applicants on seed 42), single-split gaps are mostly indistinguishable from noise, gap estimates swing widely across splits, and equal-cell re-weighting does not achieve a statistically reliable gap reduction beyond uncertainty.

## Reproducibility and supplementary material
The configuration, verified dataset checksum, row IDs, all predictions, group denominators, weights, gap/effect intervals, and 80 MLflow runs are retained. MLflow stores each pipeline with training-derived signature and input example; all four primary registry versions were reloaded and verified against held-out probabilities and thresholded predictions. See `outputs/run_manifest.csv`. Supplementary figures include `02_labels.png`, `11_target.png`, `12_age.png`, `13_intersections.png`, and `14_denominators.png`. Full counts for every train/test split appear in `outputs/partition_counts.csv`.
