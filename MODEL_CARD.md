# Model card: German Credit Fairness

## Model details
Version 1.0 academic experiment; logistic regression pipelines, four variants, C=1.0, lbfgs, max_iter=2000, threshold 0.5. UCI German Credit, 20 original features; 18 predictors (raw age and personal_status excluded). Stratified 700/300 train/test partitions over seeds 42–61; primary seed 42. MLflow registered model `german-credit-fairness`; aliases baseline, age, sex, joint. Exact run and version IDs are in `outputs/run_manifest.csv`.

## Intended use
Academic fairness auditing, uncertainty demonstration and comparison of equal-cell training re-weighting.

## Out-of-scope use
Real loan approval, legal-compliance claims and deployment to populations lacking external validation.

## Training data
UCI Statlog German Credit (CC BY 4.0), https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data. Original target 1=good, 2=bad, mapped to 1 and 0. Under-25 versus 25-and-over; A92/A95 women and A91/A93/A94 men. Historical personal-status encoding is limited.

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

## Predictive performance
Primary split (seed 42):

| variant | accuracy | balanced_accuracy | roc_auc | accuracy_cost |
| --- | --- | --- | --- | --- |
| baseline | 0.740 | 0.662 | 0.772 | 0.000 |
| age | 0.700 | 0.675 | 0.739 | 0.040 |
| sex | 0.703 | 0.693 | 0.770 | 0.037 |
| joint | 0.707 | 0.683 | 0.739 | 0.033 |

## Fairness

### Fairness definitions chosen and why
In loan screening, both denying creditworthy applicants (false negatives) and approving risky applicants (false positives) carry concrete financial and social consequences, while overall approval rates capture demographic disparity:
- **Equal opportunity (TPR gap):** primary criterion—measures whether creditworthy applicants (`y = 1`) are approved at equal rates across age and sex groups.
- **Equalized odds (TPR and FPR gaps):** jointly evaluates creditworthy approval rates (`TPR`) and erroneous bad-credit approvals (`FPR`), checking that neither group bears disproportionate screening errors.
- **Demographic parity (selection-rate gap):** tracks overall approval-rate differences across groups regardless of historical label prevalence.

Per-group point metrics and group sizes are computed with **Fairlearn `MetricFrame`** (`selection_rate`, `true_positive_rate`, `false_positive_rate`, `count`) and logged to MLflow for every model version. Gaps are defined as `under_25 - 25_and_over` and `women - men`. Uncertainty is quantified via 1,000 group-stratified paired bootstrap resamples (95% percentile intervals).

### Per-group results (primary seed 42)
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

Direct signed and absolute gaps across all four variants (seed 42):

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

### Mitigation applied and its cost
- **Mitigation method (pre-processing re-weighting):** training sample weights $w_i = N / (K \cdot n_{\text{cell}})$ assign equal total training weight to every observed `(group, label)` combination (`age`: 4 cells × 175.0; `sex`: 4 cells × 175.0; `joint`: 8 intersection × label cells × 87.5; test rows remain unweighted). Equalizing every `(group, label)` cell also shifts the effective training class prior from 70/30 to 50/50 at threshold `0.5`, lowering selection rates, TPR, and FPR for all groups.
- **Fairness effect:** Paired bootstrap gap reductions (`|baseline_gap| - |joint_gap|`, seed 42):

| attribute | metric | reduction | lower | upper | interpretation |
| --- | --- | --- | --- | --- | --- |
| age_group | selection_rate | 0.049 | -0.082 | 0.131 | uncertain change |
| age_group | tpr | 0.043 | -0.100 | 0.132 | uncertain change |
| age_group | fpr | -0.079 | -0.246 | 0.130 | uncertain change |
| sex | selection_rate | 0.042 | -0.101 | 0.113 | uncertain change |
| sex | tpr | 0.041 | -0.100 | 0.092 | uncertain change |
| sex | fpr | -0.093 | -0.240 | 0.191 | uncertain change |

Across all 20 splits and all three re-weighting variants (`age`, `sex`, `joint`), **0/360** paired mitigation effect intervals are strictly above zero—re-weighting does not establish a statistically reliable gap reduction beyond sampling uncertainty (and on seed 42, `age`-only re-weighting widens the `age_group` FPR gap to `+0.300`, 95% CI `[+0.071, +0.526]`).

- **Performance cost (20-split mean; `cost = baseline - variant`, negative = improvement):**

| variant | accuracy | balanced_accuracy | roc_auc | accuracy_cost | balanced_accuracy_cost | roc_auc_cost |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.755 | 0.674 | 0.788 | 0.000 | 0.000 | 0.000 |
| age | 0.716 | 0.705 | 0.770 | 0.039 | -0.032 | 0.018 |
| sex | 0.711 | 0.708 | 0.785 | 0.044 | -0.034 | 0.003 |
| joint | 0.709 | 0.700 | 0.766 | 0.046 | -0.027 | 0.021 |

On primary seed 42, joint re-weighting incurs an accuracy cost of `0.033` (`0.740 → 0.707`) and ROC-AUC drop of `0.033` (`0.772 → 0.739`), while improving balanced accuracy (`0.662 → 0.683`, because the 50/50 weighted training prior boosts specificity). Across all 20 splits, mean accuracy cost is `0.046` (`0.039` for `age`, `0.044` for `sex`, `0.046` for `joint`).

## Limitations
Small total and subgroup samples yield wide or unstable intervals; historical labels and sampling may be biased. Derived sex is limited; proxy information persists. Percentile bootstrap may under-cover very small or boundary samples. Intervals are conditional on fitted models and unadjusted for multiple comparisons. Overlapping repeated splits are dependent. No external validation. An interval containing zero is not proof of fairness. See `reports/final_report.md` for robustness and sample-size calculations.
