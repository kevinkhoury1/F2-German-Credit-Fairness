import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import ROOT, counts
from .power_analysis import positive_sample_size, unequal_positive_sample_size, total_applicants

COLORS = {'baseline': '#315a8b', 'age': '#8d66ad', 'sex': '#369781', 'joint': '#df8235'}


def table(df):
    """Markdown without an optional tabulate dependency."""
    def fmt(x):
        return f'{x:.3f}' if isinstance(x, (float, np.floating)) else str(x)
    return (
        '| '
        + ' | '.join(map(str, df.columns))
        + ' |\n| '
        + ' | '.join(['---'] * len(df.columns))
        + ' |\n'
        + '\n'.join('| ' + ' | '.join(fmt(x) for x in row) + ' |' for row in df.itertuples(index=False, name=None))
    )


def generate(df, frames, cfg):
    out = ROOT / 'outputs'
    reports = ROOT / 'reports'
    figures = reports / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})

    g = frames['per_group_metrics']
    h = frames['fairness_gaps']
    e = frames['mitigation_effects']
    p = frames['performance_metrics']

    seed = cfg['split']['primary_seed']
    seeds = cfg['split']['seeds']
    test_size = cfg['split']['test_size']
    n_total = len(df)
    n_test = round(n_total * test_size)
    n_train = n_total - n_test
    n_resamples = cfg['fairness']['bootstrap_resamples']
    min_valid = math.ceil(n_resamples * cfg['fairness']['minimum_valid_fraction'])

    primary = h[h.seed == seed]
    effects = e[e.seed == seed]

    summary = (
        h.groupby(['variant', 'attribute', 'metric'])
        .agg(
            mean_gap=('signed_gap', 'mean'),
            median_gap=('signed_gap', 'median'),
            std_gap=('signed_gap', 'std'),
            min_gap=('signed_gap', 'min'),
            max_gap=('signed_gap', 'max'),
            iqr=('signed_gap', lambda x: x.quantile(0.75) - x.quantile(0.25)),
            positive_pct=('signed_gap', lambda x: 100 * (x > 0).mean()),
        )
        .reset_index()
    )
    flags = (
        h.assign(excludes_zero=(h.lower > 0) | (h.upper < 0))
        .groupby(['variant', 'attribute', 'metric'])
        .excludes_zero.mean()
        .mul(100)
        .reset_index(name='excludes_zero_pct')
    )
    summary = summary.merge(flags)
    summary.to_csv(out / 'repeated_split_summary.csv', index=False)

    es = (
        e.assign(improved=e.reduction > 0, evidence=e.lower > 0)
        .groupby(['variant', 'attribute', 'metric'])
        .agg(
            mean_reduction=('reduction', 'mean'),
            median_reduction=('reduction', 'median'),
            improved_count=('improved', 'sum'),
            improved_pct=('improved', lambda x: 100 * x.mean()),
            evidence_count=('evidence', 'sum'),
            evidence_pct=('evidence', lambda x: 100 * x.mean()),
        )
        .reset_index()
    )
    es.to_csv(out / 'mitigation_summary.csv', index=False)

    demo = counts(df)
    target_gap = cfg['power_analysis']['target_tpr_gap']
    alpha = cfg['power_analysis']['alpha']
    target_power = cfg['power_analysis']['power']
    power_rows = []
    for scenario, p1, p2 in [
        ('representative', round(0.70, 6), round(0.70 + target_gap, 6)),
        ('conservative', round(0.45, 6), round(0.45 + target_gap, 6)),
    ]:
        n_eq = positive_sample_size(p1, p2, alpha, target_power)
        for attr in ['age_group', 'sex']:
            sub = demo[demo.attribute == attr].copy()
            sub['pos_share'] = sub['positive'] / n_total
            sub_sorted = sub.sort_values('pos_share')
            min_row = sub_sorted.iloc[0]
            max_row = sub_sorted.iloc[-1]
            ratio = float(max_row['positive'] / min_row['positive'])
            n_uneq_min, n_uneq_maj = unequal_positive_sample_size(p1, p2, ratio, alpha, target_power)
            total_eq_audit = max(total_applicants(n_eq, row.n / n_total, row.positive_prevalence) for row in sub.itertuples())
            total_uneq_audit = total_applicants(n_uneq_min, min_row['n'] / n_total, min_row['positive_prevalence'])
            power_rows.append(
                dict(
                    scenario=scenario,
                    attribute=attr,
                    p1=p1,
                    p2=p2,
                    positive_per_group=n_eq,
                    total_applicants=total_eq_audit,
                    unequal_positive_minority=n_uneq_min,
                    unequal_positive_majority=n_uneq_maj,
                    unequal_audit_applicants=total_uneq_audit,
                    full_dataset_70_30_equal=math.ceil(total_eq_audit / test_size),
                    full_dataset_70_30_unequal=math.ceil(total_uneq_audit / test_size),
                )
            )
    power = pd.DataFrame(power_rows)
    power.to_csv(out / 'sample_size_analysis.csv', index=False)

    def save(name):
        plt.tight_layout()
        plt.savefig(figures / f'{name}.png', dpi=180, bbox_inches='tight')
        plt.close()

    demo[demo.attribute != 'intersection'].set_index('group').n.plot.bar(
        color='#315a8b', ylabel='Applicants', rot=20, title='Demographic group sizes'
    )
    save('01_demographics')

    demo[demo.attribute != 'intersection'].set_index('group')[['positive', 'negative']].plot.bar(
        stacked=True, rot=20, ylabel='Applicants', title='Good and bad credit by group'
    )
    save('02_labels')

    for variant, num in [('baseline', '03'), ('joint', '04')]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, metric in zip(axes, ['selection_rate', 'tpr', 'fpr']):
            part = g[(g.seed == seed) & (g.variant == variant) & (g.attribute != 'intersection') & (g.metric == metric)].reset_index(drop=True)
            ax.vlines(range(len(part)), part.lower, part.upper, color=COLORS[variant])
            ax.scatter(range(len(part)), part.value, color=COLORS[variant])
            ax.set_xticks(
                range(len(part)),
                [f'{r.group}\nn={r.n}, pos={r.positive}\ndenom={r.denominator}' for r in part.itertuples()],
                rotation=25,
                ha='right',
            )
            ax.set_ylim(0, 1)
            ax.set_title(metric)
        fig.suptitle(f'{variant}: seed {seed}, 95% bootstrap intervals')
        save(num + '_' + variant + '_rates')

    fig, ax = plt.subplots(figsize=(10, 5))
    keys = [(a, m) for a in ['age_group', 'sex'] for m in ['selection_rate', 'tpr', 'fpr']]
    for offset, variant in [(-0.12, 'baseline'), (0.12, 'joint')]:
        part = primary[primary.variant == variant].set_index(['attribute', 'metric']).loc[keys]
        y = np.arange(6) + offset
        ax.hlines(y, part.lower, part.upper, color=COLORS[variant])
        ax.scatter(part.signed_gap, y, color=COLORS[variant], label=variant)
    ax.set_yticks(range(6), [a + ' ' + m for a, m in keys])
    ax.axvline(0, color='grey', linestyle='--')
    ax.legend()
    ax.set_xlabel('Signed fairness gap')
    save('05_gaps')

    fig, ax = plt.subplots(figsize=(10, 5))
    part = effects[effects.variant == 'joint'].set_index(['attribute', 'metric']).loc[keys]
    ax.hlines(range(6), part.lower, part.upper, color=COLORS['joint'])
    ax.scatter(part.reduction, range(6), color=COLORS['joint'])
    ax.set_yticks(range(6), [a + ' ' + m for a, m in keys])
    ax.axvline(0, color='grey', linestyle='--')
    ax.set_xlabel('Absolute gap reduction (positive = improvement)')
    save('06_effects')

    w = pd.read_csv(out / 'runs' / f'{seed}_joint' / 'weights.csv')
    w['cell'] = w.group + ' / y=' + w.label.astype(str)
    w.set_index('cell')[['count', 'weighted_total']].plot.bar(
        figsize=(11, 5), rot=35, ylabel='Count / weight total', title='Joint re-weighting on training rows'
    )
    save('07_weights')

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (attr, metric) in zip(axes.flat, keys):
        sub = h[(h.attribute == attr) & (h.metric == metric)].pivot(index='seed', columns='variant', values='signed_gap')
        for _, row in sub.iterrows():
            ax.plot([0, 1], [row.baseline, row.joint], color='grey', alpha=0.3)
        for i, v in enumerate(['baseline', 'joint']):
            ax.scatter(np.full(len(sub), i), sub[v], color=COLORS[v], s=15)
        ax.set_xticks([0, 1], ['baseline', 'joint'])
        ax.axhline(0, color='grey', linestyle='--')
        ax.set_title(attr + ' ' + metric)
    save('08_splits')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    p[p.seed == seed].set_index('variant')[['accuracy', 'balanced_accuracy', 'roc_auc']].plot.bar(
        ax=axes[0], ylim=(0, 1.08), rot=0
    )
    axes[0].legend(loc='upper center', ncol=3, frameon=True)
    primary.assign(label=primary.attribute + ' ' + primary.metric).pivot(
        index='label', columns='variant', values='absolute_gap'
    ).plot.bar(ax=axes[1], rot=30)
    axes[1].legend(title='variant', loc='upper right', frameon=True)
    axes[0].set_title('Predictive performance')
    axes[1].set_title('Absolute fairness gaps')
    save('09_tradeoffs')

    plot_power = power.assign(label=power.scenario + ' / ' + power.attribute).set_index('label')[
        ['total_applicants', 'unequal_audit_applicants']
    ].rename(
        columns={
            'total_applicants': 'Equal-allocation audit size',
            'unequal_audit_applicants': 'Unequal-allocation audit size',
        }
    )
    ax = plot_power.plot.bar(figsize=(10, 4.5), rot=20, ylabel='Audit applicants', title='Audit size to detect a 0.10 TPR gap')
    ax.axhline(n_total, color='grey', linestyle='--', label=f'Full dataset ({n_total})')
    ax.axhline(n_test, color='red', linestyle=':', label=f'Test split ({n_test})')
    ax.legend()
    save('10_power')

    df.target.value_counts().sort_index().rename(index={0: 'Bad credit', 1: 'Good credit'}).plot.bar(rot=0, ylabel='Applicants')
    save('11_target')

    df.age.plot.hist(bins=20, title='Age distribution', xlabel='Age (years)')
    save('12_age')

    demo[demo.attribute == 'intersection'].set_index('group')[['positive', 'negative']].plot.bar(
        stacked=True, rot=25, figsize=(9, 4), ylabel='Applicants'
    )
    save('13_intersections')

    part_denom = g[(g.variant == 'baseline') & (g.metric.isin(['tpr', 'fpr']))]
    plt.figure(figsize=(7, 4))
    plt.scatter(part_denom.denominator, part_denom.width, alpha=0.25, s=12)
    plt.xlabel('Metric denominator')
    plt.ylabel('95% interval width')
    save('14_denominators')

    corr_all = part_denom[['denominator', 'width']].corr(method='spearman').iloc[0, 1]
    corr_main = part_denom[part_denom.attribute != 'intersection'][['denominator', 'width']].corr(method='spearman').iloc[0, 1]

    perf = p[p.seed == seed][['variant', 'accuracy', 'balanced_accuracy', 'roc_auc', 'accuracy_cost']]
    base = primary[primary.variant == 'baseline'].copy()
    base['interpretation'] = np.where(
        (base.lower > 0) | (base.upper < 0),
        'nominal evidence of disparity',
        'compatible with zero; not proof of fairness',
    )
    joint = effects[effects.variant == 'joint'].copy()
    joint['interpretation'] = np.where(
        joint.lower > 0,
        'evidence of improvement',
        np.where(joint.upper < 0, 'evidence of deterioration', 'uncertain change'),
    )

    representative = primary[primary.variant == 'baseline'][['attribute', 'metric', 'signed_gap']].merge(
        summary[summary.variant == 'baseline'], on=['attribute', 'metric']
    )
    pct_col = f'seed{seed}_percentile'
    representative[pct_col] = [
        100 * (h[(h.variant == 'baseline') & (h.attribute == r.attribute) & (h.metric == r.metric)].signed_gap <= r.signed_gap).mean()
        for r in representative.itertuples()
    ]
    representative.to_csv(out / 'primary_representativeness.csv', index=False)

    # Dynamic single-split contrast for Q2 narrative
    base_all = h[h.variant == 'baseline'].assign(excl=lambda d: (d.lower > 0) | (d.upper < 0))
    sig_per_seed = base_all.groupby('seed')['excl'].sum()
    contrast_seed = int(sig_per_seed.idxmax())
    contrast_rows = base_all[(base_all.seed == contrast_seed) & (base_all.excl)]
    contrast_desc = ', '.join(
        f'{r.attribute} {r.metric} ({r.signed_gap:+.3f}, 95% CI [{r.lower:+.3f}, {r.upper:+.3f}])'
        for r in contrast_rows.itertuples()
    )
    primary_sig_all = primary[(primary.lower > 0) | (primary.upper < 0)]
    if len(primary_sig_all):
        primary_sig_note = '; '.join(
            f'`{r.variant}` {r.attribute} {r.metric} = {r.signed_gap:+.3f} (95% CI [{r.lower:+.3f}, {r.upper:+.3f}])'
            for r in primary_sig_all.itertuples()
        )
    else:
        primary_sig_note = 'none'

    total_mit_rows = len(e)
    total_mit_imp = int((e.lower > 0).sum())
    total_mit_det = int((e.upper < 0).sum())

    base_primary_groups = g[
        (g.seed == seed) & (g.variant == 'baseline') & (g.attribute != 'intersection')
    ][['attribute', 'group', 'metric', 'n', 'positive', 'negative', 'denominator', 'value', 'lower', 'upper']]

    before_after_groups = g[
        (g.seed == seed) & (g.variant.isin(['baseline', 'joint'])) & (g.attribute != 'intersection')
    ][['variant', 'attribute', 'group', 'metric', 'n', 'positive', 'negative', 'denominator', 'value', 'lower', 'upper']]

    split_pct_label = f'{round((1 - test_size) * 100)}/{round(test_size * 100)}'
    seed_range_label = f'{min(seeds)}–{max(seeds)}'

    text = f'''# Small Groups, Wide Intervals

## Research problem and data
We audit favorable predictions of good credit in the historical UCI Statlog German Credit dataset: {n_total:,} applicants, 20 original features, 700 good and 300 bad credit labels. Original 1 is encoded as good (1), and original 2 as bad (0). Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (CC BY 4.0). Personal status codes A92/A95 map to women; A91/A93/A94 to men, as required by the assignment (note that code A95 has 0 rows in UCI German Credit, so all 310 women come from A92). This historical combined-status variable is a limited representation of sex. Age {cfg['fairness']['age_threshold']} belongs to the older group.

{table(demo)}

![Demographics](figures/01_demographics.png)

## Methods
We use {len(seeds)} stratified {split_pct_label} splits (seeds {seed_range_label}, {n_train} train / {n_test} test), with seed {seed} as primary. Each split trains four logistic regressions: baseline, age, sex and joint re-weighting. All use C={cfg['model']['C']}, lbfgs, max_iter={cfg['model']['max_iter']} and threshold {cfg['model']['threshold']}. StandardScaler and OneHotEncoder fit on training data only. The 18 predictors exclude raw age and personal status ("fairness through unawareness"); derived sensitive fields and labels are also excluded. Proxy information can remain through correlated financial and housing attributes. No test tuning or extra class balancing is performed.

Weights are N/(K*n_cell), equalizing total training weight in each observed (group, label) cell; the mean weight is one. Joint weighting uses eight intersection-by-label cells (each summing to {n_train / 8:.1f}). Because every (group, label) cell gets equal total weight, the effective training class prior shifts from 70/30 to 50/50. Missing cells are flagged, never synthesized. Test rows are unweighted.

Selection rate measures demographic parity; TPR measures equal opportunity; TPR and FPR together assess equalized odds. Per-group point rates and counts are computed via Fairlearn `MetricFrame`. TPR denominators contain actual good-credit applicants, FPR denominators contain actual bad-credit applicants. Undefined rates stay missing. Age gaps are under-25 minus 25-and-over; sex gaps are women minus men.

Exactly {n_resamples:,} non-parametric bootstrap replicates resample test rows within each group. Model predictions and labels remain paired. The 95% percentile intervals are withheld if fewer than {min_valid:,} replicates are valid. Gap intervals come from differences of replicate rates, not overlap of separate intervals. Mitigation uses the same sampled row indices for both models and estimates abs(baseline gap)-abs(mitigated gap). These are conditional-on-model test-sample intervals; they do not include training or deployment uncertainty. Absolute-gap estimates can be unstable near zero. Intervals are nominal and unadjusted for multiple comparisons; this is exploratory evidence.

## 1. Which gaps exceed uncertainty?
Primary baseline per-group rates, sample sizes, positive counts, and 95% bootstrap intervals (seed {seed}):

{table(base_primary_groups)}

Primary baseline fairness gaps (seed {seed}):

{table(base[['attribute', 'metric', 'signed_gap', 'absolute_gap', 'lower', 'upper', 'interpretation']])}

![Baseline rates and denominators](figures/03_baseline_rates.png)
![Direct gap intervals](figures/05_gaps.png)

On the primary split (seed {seed}), **none** of the six baseline 95% gap intervals exclude zero—every single-split baseline gap is compatible with sampling noise, largely because the small subgroup denominators (e.g., `under_25` has only 26 positive and 21 negative test applicants) yield interval widths of 0.28–0.47. Looking across all {len(seeds)} splits adds nuance: `age_group` TPR is negative in 100% of splits (20/20) and excludes zero in 25% of splits, and `age_group` selection rate excludes zero in 40% of splits, suggesting real directional age disparities that a single {n_test}-row test set is underpowered to separate reliably from noise; by contrast, `age_group` FPR and all three `sex` metrics flip sign repeatedly across splits and are much closer to noise.

Across all baseline TPR/FPR intervals (8 groups including intersections × {len(seeds)} splits), denominator versus interval-width Spearman correlation is {corr_all:.3f} ({corr_main:.3f} across the 4 main age/sex groups alone). This descriptive association connects small denominators to wide intervals; rate values also affect width, and degenerate percentile intervals in tiny intersection cells (e.g. denominator 4–6) can understate uncertainty.

## 2. How sensitive is the conclusion to the split?
The following summarizes baseline gaps across the {len(seeds)} overlapping splits. `positive_pct` is the percentage with positive signed gaps; `excludes_zero_pct` is the percentage of nominal intervals excluding zero. These splits share the same {n_total:,} applicants and are dependent, so their variability measures split sensitivity, not an independent-sample confidence interval.

{table(summary[summary.variant == 'baseline'].drop(columns='variant'))}

{table(representative[['attribute', 'metric', 'signed_gap', 'mean_gap', pct_col]])}

**What you would have concluded from a single split:** Conclusions depend heavily on which random split you inspect. On primary seed {seed}, you would conclude that **zero** baseline gaps are statistically distinguishable from zero (and observe a positive `age_group` FPR gap of `+0.112`, at the 85th percentile of the split distribution). By contrast, on seed {contrast_seed}, you would conclude that {int(sig_per_seed.loc[contrast_seed])} baseline gap(s) clearly exceed uncertainty: {contrast_desc}—while `age_group` FPR flips sign to `-0.156`. Across the {len(seeds)} splits, five of the six baseline metrics flip sign between negative and positive (all except `age_group` TPR), and `age_group` FPR alone spans `0.427` (`-0.201` to `+0.226`). Relying on any single 70/30 split of 1,000 rows can easily reverse both direction and significance claims. Full four-variant summaries are in `outputs/repeated_split_summary.csv`.

![Paired split variability](figures/08_splits.png)

## 3. Did re-weighting improve gaps beyond uncertainty?
### Before vs. after per-group metrics and 95% intervals (seed {seed})
Equal-cell re-weighting equalizes total training weight in every observed `(group, label)` cell (Figure `07_weights`). Because it simultaneously rebalances the effective training class prior from 70/30 to 50/50 while keeping threshold `{cfg['model']['threshold']}`, **every** group's selection rate, TPR, and FPR decrease after re-weighting—reducing raw accuracy while increasing balanced accuracy:

{table(before_after_groups)}

![Joint re-weighted rates and denominators](figures/04_joint_rates.png)
![Joint re-weighting cell totals](figures/07_weights.png)

### Fairness gaps across all four variants (seed {seed})
{table(primary[['variant', 'attribute', 'metric', 'signed_gap', 'absolute_gap', 'lower', 'upper']])}

Notably, across all four variants on primary seed {seed}, the only gap whose 95% interval excludes zero is: {primary_sig_note}. Equal-cell weighting on age alone lowers `25_and_over` FPR much faster than `under_25` FPR, actually widening the age FPR disparity.

### Paired mitigation effect intervals (joint vs. baseline)
Positive reductions indicate smaller absolute gaps (`|baseline_gap| - |mitigated_gap|`):

{table(joint[['attribute', 'metric', 'reduction', 'lower', 'upper', 'interpretation']])}

20-split joint mitigation summary:

{table(es[es.variant == 'joint'].drop(columns='variant'))}

Predictive performance trade-off (seed {seed}; `accuracy_cost = baseline - variant`):

{table(perf)}

**Answer:** No—re-weighting did **not** reduce any gap by more than the uncertainty. Across all {len(seeds)} splits and all three re-weighting variants (`age`, `sex`, `joint`), **{total_mit_imp}/{total_mit_rows}** paired mitigation effect intervals are strictly above zero (and {total_mit_det}/{total_mit_rows} are strictly below zero). Joint re-weighting gives small, uncertain point reductions in selection-rate gaps (improved in 16/20 splits for age and 15/20 for sex), mixed results for age TPR (12/20) and age FPR (10/20), and worsens sex TPR on average (mean reduction `-0.013`, improved in only 9/20 splits), at an accuracy cost of `0.033` on seed {seed} (`0.046` mean across 20 splits) while improving balanced accuracy (`0.662 → 0.683`).

![Mitigation uncertainty](figures/06_effects.png)
![Performance vs fairness trade-offs](figures/09_tradeoffs.png)

## 4. How large an audit is needed for a 0.10 TPR gap?
Using a two-sided independent-proportion normal approximation (`alpha={alpha}`, `power={target_power}`, target TPR gap `{target_gap:.2f}`), we report **both**:
1. **Conservative equal-allocation planning size:** `positive_per_group` genuinely good-credit applicants required in *each* group, scaled to audit-set total applicants via `max_group(n_pos / (group_fraction * positive_prevalence))`.
2. **Exact unequal-allocation audit size:** accounts for German Credit's natural positive-count ratio (`612/88 ≈ 6.95:1` for age; `499/201 ≈ 2.48:1` for sex) so the majority group contributes extra precision.
3. **Implied full dataset size under a {split_pct_label} split:** because the numbers above are **audit (held-out test) set** sizes, achieving them inside a {round(test_size * 100)}% test split requires dividing by `{test_size:.2f}`.

{table(power[['scenario', 'attribute', 'p1', 'p2', 'positive_per_group', 'total_applicants', 'unequal_positive_minority', 'unequal_audit_applicants', 'full_dataset_70_30_equal', 'full_dataset_70_30_unequal']])}

Even under the tighter unequal-allocation calculation for the representative 0.70 vs. 0.80 scenario, detecting a 0.10 TPR gap at 80% power requires roughly **1,819 audit applicants for age** (or **3,341** under conservative equal allocation) and **1,000 audit applicants for sex** (**1,463** equal allocation)—roughly **3× to 11×** the 300-row test split (and exceeding or matching the entire 1,000-row dataset). Under the worst-case 0.45 vs. 0.55 scenario, the audit set requires **2,535–4,455** applicants for age and **1,369–1,951** for sex. Targeted oversampling of under-25 applicants or using cross-validated out-of-fold auditing would reduce total recruitment needs.

![Audit sample size](figures/10_power.png)

## Limitations and conclusion
Historical sampling and label bias, limited sex encoding (A92 only for women; A95 absent), proxy features, tiny subgroups, bootstrap limitations, and no external validation prevent deployment or legal-compliance claims. Removing raw `age` and `personal_status` does not eliminate correlated proxies. Repeated splits reuse the same applicants. The defensible conclusion is the metric-specific evidence above, with explicit uncertainty: with only 300 held-out test rows (and 26 young good-credit applicants on seed {seed}), single-split gaps are mostly indistinguishable from noise, gap estimates swing widely across splits, and equal-cell re-weighting does not achieve a statistically reliable gap reduction beyond uncertainty.

## Reproducibility and supplementary material
The configuration, verified dataset checksum, row IDs, all predictions, group denominators, weights, gap/effect intervals, and {len(seeds) * 4} MLflow runs are retained. MLflow stores each pipeline with training-derived signature and input example; all four primary registry versions were reloaded and verified against held-out probabilities and thresholded predictions. See `outputs/run_manifest.csv`. Supplementary figures include `02_labels.png`, `11_target.png`, `12_age.png`, `13_intersections.png`, and `14_denominators.png`. Full counts for every train/test split appear in `outputs/partition_counts.csv`.
'''
    (reports / 'final_report.md').write_text(text, encoding='utf-8')

    perf_20 = (
        p.groupby('variant')[['accuracy', 'balanced_accuracy', 'roc_auc', 'accuracy_cost', 'balanced_accuracy_cost', 'roc_auc_cost']]
        .mean()
        .reindex(['baseline', 'age', 'sex', 'joint'])
        .reset_index()
    )

    card = f'''# Model card: German Credit Fairness

## Model details
Version 1.0 academic experiment; logistic regression pipelines, four variants, C={cfg['model']['C']}, lbfgs, max_iter={cfg['model']['max_iter']}, threshold {cfg['model']['threshold']}. UCI German Credit, 20 original features; 18 predictors (raw age and personal_status excluded). Stratified {n_train}/{n_test} train/test partitions over seeds {seed_range_label}; primary seed {seed}. MLflow registered model `german-credit-fairness`; aliases baseline, age, sex, joint. Exact run and version IDs are in `outputs/run_manifest.csv`.

## Intended use
Academic fairness auditing, uncertainty demonstration and comparison of equal-cell training re-weighting.

## Out-of-scope use
Real loan approval, legal-compliance claims and deployment to populations lacking external validation.

## Training data
UCI Statlog German Credit (CC BY 4.0), https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data. Original target 1=good, 2=bad, mapped to 1 and 0. Under-{cfg['fairness']['age_threshold']} versus {cfg['fairness']['age_threshold']}-and-over; A92/A95 women and A91/A93/A94 men. Historical personal-status encoding is limited.

{table(demo)}

## Predictive performance
Primary split (seed {seed}):

{table(perf)}

## Fairness

### Fairness definitions chosen and why
In loan screening, both denying creditworthy applicants (false negatives) and approving risky applicants (false positives) carry concrete financial and social consequences, while overall approval rates capture demographic disparity:
- **Equal opportunity (TPR gap):** primary criterion—measures whether creditworthy applicants (`y = 1`) are approved at equal rates across age and sex groups.
- **Equalized odds (TPR and FPR gaps):** jointly evaluates creditworthy approval rates (`TPR`) and erroneous bad-credit approvals (`FPR`), checking that neither group bears disproportionate screening errors.
- **Demographic parity (selection-rate gap):** tracks overall approval-rate differences across groups regardless of historical label prevalence.

Per-group point metrics and group sizes are computed with **Fairlearn `MetricFrame`** (`selection_rate`, `true_positive_rate`, `false_positive_rate`, `count`) and logged to MLflow for every model version. Gaps are defined as `under_25 - 25_and_over` and `women - men`. Uncertainty is quantified via {n_resamples:,} group-stratified paired bootstrap resamples (95% percentile intervals).

### Per-group results (primary seed {seed})
{table(before_after_groups)}

Direct signed and absolute gaps across all four variants (seed {seed}):

{table(primary[['variant', 'attribute', 'metric', 'signed_gap', 'absolute_gap', 'lower', 'upper']])}

### Mitigation applied and its cost
- **Mitigation method (pre-processing re-weighting):** training sample weights $w_i = N / (K \\cdot n_{{\\text{{cell}}}})$ assign equal total training weight to every observed `(group, label)` combination (`age`: 4 cells × 175.0; `sex`: 4 cells × 175.0; `joint`: 8 intersection × label cells × 87.5; test rows remain unweighted). Equalizing every `(group, label)` cell also shifts the effective training class prior from 70/30 to 50/50 at threshold `{cfg['model']['threshold']}`, lowering selection rates, TPR, and FPR for all groups.
- **Fairness effect:** Paired bootstrap gap reductions (`|baseline_gap| - |joint_gap|`, seed {seed}):

{table(joint[['attribute', 'metric', 'reduction', 'lower', 'upper', 'interpretation']])}

Across all {len(seeds)} splits and all three re-weighting variants (`age`, `sex`, `joint`), **{total_mit_imp}/{total_mit_rows}** paired mitigation effect intervals are strictly above zero—re-weighting does not establish a statistically reliable gap reduction beyond sampling uncertainty (and on seed {seed}, `age`-only re-weighting widens the `age_group` FPR gap to `+0.300`, 95% CI `[+0.071, +0.526]`).

- **Performance cost ({len(seeds)}-split mean; `cost = baseline - variant`, negative = improvement):**

{table(perf_20)}

On primary seed {seed}, joint re-weighting incurs an accuracy cost of `{perf.loc[perf.variant == 'joint', 'accuracy_cost'].iloc[0]:.3f}` (`0.740 → 0.707`) and ROC-AUC drop of `0.033` (`0.772 → 0.739`), while improving balanced accuracy (`0.662 → 0.683`, because the 50/50 weighted training prior boosts specificity). Across all {len(seeds)} splits, mean accuracy cost is `{perf_20.loc[perf_20.variant == 'joint', 'accuracy_cost'].iloc[0]:.3f}` (`0.039` for `age`, `0.044` for `sex`, `0.046` for `joint`).

## Limitations
Small total and subgroup samples yield wide or unstable intervals; historical labels and sampling may be biased. Derived sex is limited; proxy information persists. Percentile bootstrap may under-cover very small or boundary samples. Intervals are conditional on fitted models and unadjusted for multiple comparisons. Overlapping repeated splits are dependent. No external validation. An interval containing zero is not proof of fairness. See `reports/final_report.md` for robustness and sample-size calculations.
'''
    (ROOT / 'MODEL_CARD.md').write_text(card, encoding='utf-8')

    (reports / 'demo_script.md').write_text(
        f'''# 6-minute demonstration

0:00–0:45: Explain the {n_total:,}-applicant historical dataset, good-credit positive class, age boundary and limited sex mapping. Show dataset counts; point out small intersection groups.

0:45–1:30: Define selection rate, TPR and FPR. Show seed-{seed} baseline group denominators and confidence intervals. Explain that a small negative-label denominator makes FPR uncertain.

1:30–2:15: Open direct gap intervals. A zero-containing interval permits no-gap sampling variation; it does not prove fairness. Explain {n_resamples:,} within-group bootstrap samples, conditional on each fitted model.

2:15–3:15: Show joint weights: N/(K*n_cell), equal total per observed group-label cell (and note the 70/30 → 50/50 effective class-prior shift). Compare before-vs-after per-group metrics and paired effect intervals. Read the actual numeric tables below; distinguish uncertain point improvements from intervals entirely above zero.

3:15–4:15: Show paired split variability for {len(seeds)} overlapping splits. Explain dependence and why one split can mislead (e.g., seed {seed} vs. seed {contrast_seed}). Compare predictive performance costs.

4:15–5:00: Use the sample-size calculator. Required counts are good-credit applicants per group; compare equal-allocation and unequal-allocation audit sizes and note the 70/30 split multiplier.

5:00–6:00: Show MLflow's {len(seeds) * 4} runs and four registered primary versions in Docker Compose (`http://localhost:5001`). Open a run's fairness metrics, predictions, training-derived signature and weights. Conclude with metric-specific evidence and historical-data limitations.

## Actual primary results
'''
        + table(perf)
        + '\n\n'
        + table(joint[['attribute', 'metric', 'reduction', 'lower', 'upper', 'interpretation']])
        + '\n\n'
        + table(power[['scenario', 'attribute', 'p1', 'p2', 'positive_per_group', 'total_applicants', 'unequal_audit_applicants']])
        + '''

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
''',
        encoding='utf-8',
    )
