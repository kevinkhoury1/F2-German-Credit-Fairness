import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import ROOT,counts
from .power_analysis import positive_sample_size,total_applicants

COLORS={'baseline':'#315a8b','age':'#8d66ad','sex':'#369781','joint':'#df8235'}

def table(df):
    """Markdown without an optional tabulate dependency."""
    def fmt(x):
        return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def generate(df,frames,cfg):
    out=ROOT/'outputs'; reports=ROOT/'reports'; figures=reports/'figures'; figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'figure.dpi':120,'axes.spines.top':False,'axes.spines.right':False})
    g=frames['per_group_metrics']; h=frames['fairness_gaps']; e=frames['mitigation_effects']; p=frames['performance_metrics']
    seed=cfg['split']['primary_seed']; primary=h[h.seed==seed]; effects=e[e.seed==seed]
    summary=h.groupby(['variant','attribute','metric']).agg(mean_gap=('signed_gap','mean'),median_gap=('signed_gap','median'),std_gap=('signed_gap','std'),min_gap=('signed_gap','min'),max_gap=('signed_gap','max'),iqr=('signed_gap',lambda x:x.quantile(.75)-x.quantile(.25)),positive_pct=('signed_gap',lambda x:100*(x>0).mean())).reset_index()
    flags=h.assign(excludes_zero=(h.lower>0)|(h.upper<0)).groupby(['variant','attribute','metric']).excludes_zero.mean().mul(100).reset_index(name='excludes_zero_pct')
    summary=summary.merge(flags); summary.to_csv(out/'repeated_split_summary.csv',index=False)
    es=e.assign(improved=e.reduction>0,evidence=e.lower>0).groupby(['variant','attribute','metric']).agg(mean_reduction=('reduction','mean'),median_reduction=('reduction','median'),improved_count=('improved','sum'),improved_pct=('improved',lambda x:100*x.mean()),evidence_count=('evidence','sum'),evidence_pct=('evidence',lambda x:100*x.mean())).reset_index()
    es.to_csv(out/'mitigation_summary.csv',index=False)
    demo=counts(df); power=[]
    for scenario,p1,p2 in [('representative',.7,.7+cfg['power_analysis']['target_tpr_gap']),('conservative',.45,.45+cfg['power_analysis']['target_tpr_gap'])]:
        n=positive_sample_size(p1,p2,cfg['power_analysis']['alpha'],cfg['power_analysis']['power'])
        for attr in ['age_group','sex']:
            sub=demo[demo.attribute==attr]
            total=max(total_applicants(n,row.n/len(df),row.positive_prevalence) for row in sub.itertuples())
            power.append(dict(scenario=scenario,attribute=attr,p1=p1,p2=p2,positive_per_group=n,total_applicants=total))
    power=pd.DataFrame(power); power.to_csv(out/'sample_size_analysis.csv',index=False)
    def save(name):
        plt.tight_layout(); plt.savefig(figures/f'{name}.png',dpi=180,bbox_inches='tight'); plt.close()
    demo[demo.attribute!='intersection'].set_index('group').n.plot.bar(color='#315a8b',ylabel='Applicants',rot=20,title='Demographic group sizes'); save('01_demographics')
    demo[demo.attribute!='intersection'].set_index('group')[['positive','negative']].plot.bar(stacked=True,rot=20,ylabel='Applicants',title='Good and bad credit by group'); save('02_labels')
    for variant,num in [('baseline','03'),('joint','04')]:
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,metric in zip(axes,['selection_rate','tpr','fpr']):
            part=g[(g.seed==seed)&(g.variant==variant)&(g.attribute!='intersection')&(g.metric==metric)].reset_index(drop=True)
            ax.vlines(range(len(part)),part.lower,part.upper,color=COLORS[variant]); ax.scatter(range(len(part)),part.value,color=COLORS[variant])
            ax.set_xticks(range(len(part)),[f'{r.group}\nn={r.n}; denom={r.denominator}' for r in part.itertuples()],rotation=30,ha='right'); ax.set_ylim(0,1); ax.set_title(metric)
        fig.suptitle(f'{variant}: seed {seed}, 95% bootstrap intervals'); save(num+'_'+variant+'_rates')
    fig,ax=plt.subplots(figsize=(10,5))
    keys=[(a,m) for a in ['age_group','sex'] for m in ['selection_rate','tpr','fpr']]
    for offset,variant in [(-.12,'baseline'),(.12,'joint')]:
        part=primary[primary.variant==variant].set_index(['attribute','metric']).loc[keys]
        y=np.arange(6)+offset; ax.hlines(y,part.lower,part.upper,color=COLORS[variant]); ax.scatter(part.signed_gap,y,color=COLORS[variant],label=variant)
    ax.set_yticks(range(6),[a+' '+m for a,m in keys]); ax.axvline(0,color='grey',linestyle='--'); ax.legend(); ax.set_xlabel('Signed fairness gap'); save('05_gaps')
    fig,ax=plt.subplots(figsize=(10,5)); part=effects[effects.variant=='joint'].set_index(['attribute','metric']).loc[keys]
    ax.hlines(range(6),part.lower,part.upper,color=COLORS['joint']); ax.scatter(part.reduction,range(6),color=COLORS['joint']); ax.set_yticks(range(6),[a+' '+m for a,m in keys]); ax.axvline(0,color='grey',linestyle='--'); ax.set_xlabel('Absolute gap reduction (positive = improvement)'); save('06_effects')
    w=pd.read_csv(out/'runs'/f'{seed}_joint'/'weights.csv'); w['cell']=w.group+' / y='+w.label.astype(str)
    w.set_index('cell')[['count','weighted_total']].plot.bar(figsize=(11,5),rot=35,ylabel='Count / weight total',title='Joint re-weighting on training rows'); save('07_weights')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,(attr,metric) in zip(axes.flat,keys):
        sub=h[(h.attribute==attr)&(h.metric==metric)].pivot(index='seed',columns='variant',values='signed_gap')
        for _,row in sub.iterrows(): ax.plot([0,1],[row.baseline,row.joint],color='grey',alpha=.3)
        for i,v in enumerate(['baseline','joint']): ax.scatter(np.full(len(sub),i),sub[v],color=COLORS[v],s=15)
        ax.set_xticks([0,1],['baseline','joint']); ax.axhline(0,color='grey',linestyle='--'); ax.set_title(attr+' '+metric)
    save('08_splits')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    p[p.seed==seed].set_index('variant')[['accuracy','balanced_accuracy','roc_auc']].plot.bar(ax=axes[0],ylim=(0,1),rot=0)
    primary.assign(label=primary.attribute+' '+primary.metric).pivot(index='label',columns='variant',values='absolute_gap').plot.bar(ax=axes[1],rot=30)
    axes[0].set_title('Predictive performance'); axes[1].set_title('Absolute fairness gaps'); save('09_tradeoffs')
    power.assign(label=power.scenario+' / '+power.attribute).set_index('label').total_applicants.plot.bar(figsize=(9,4),rot=20,ylabel='Total applicants',title='Planning size to detect a 0.10 TPR gap'); plt.axhline(1000,color='grey',linestyle='--',label='Full dataset'); plt.axhline(300,color='red',linestyle=':',label='Test split'); plt.legend(); save('10_power')
    df.target.value_counts().sort_index().rename(index={0:'Bad credit',1:'Good credit'}).plot.bar(rot=0,ylabel='Applicants'); save('11_target')
    df.age.plot.hist(bins=20,title='Age distribution',xlabel='Age (years)'); save('12_age')
    demo[demo.attribute=='intersection'].set_index('group')[['positive','negative']].plot.bar(stacked=True,rot=25,figsize=(9,4),ylabel='Applicants'); save('13_intersections')
    part=g[(g.variant=='baseline')&(g.metric.isin(['tpr','fpr']))]; plt.figure(figsize=(7,4)); plt.scatter(part.denominator,part.width,alpha=.25,s=12); plt.xlabel('Metric denominator'); plt.ylabel('95% interval width'); save('14_denominators')
    corr=part[['denominator','width']].corr(method='spearman').iloc[0,1]
    perf=p[p.seed==seed][['variant','accuracy','balanced_accuracy','roc_auc','accuracy_cost']]
    base=primary[primary.variant=='baseline'].copy(); base['interpretation']=np.where((base.lower>0)|(base.upper<0),'nominal evidence of disparity','compatible with zero; not proof of fairness')
    joint=effects[effects.variant=='joint'].copy(); joint['interpretation']=np.where(joint.lower>0,'evidence of improvement',np.where(joint.upper<0,'evidence of deterioration','uncertain change'))
    representative=primary[primary.variant=='baseline'][['attribute','metric','signed_gap']].merge(summary[summary.variant=='baseline'],on=['attribute','metric'])
    representative['seed42_percentile']=[100*(h[(h.variant=='baseline')&(h.attribute==r.attribute)&(h.metric==r.metric)].signed_gap<=r.signed_gap).mean() for r in representative.itertuples()]
    representative.to_csv(out/'primary_representativeness.csv',index=False)
    text=f'''# Small Groups, Wide Intervals

## Research problem and data
We audit favorable predictions of good credit in the historical UCI Statlog German Credit dataset: 1,000 applicants, 20 original features, 700 good and 300 bad credit labels. Original 1 is encoded as good (1), and original 2 as bad (0). Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (CC BY 4.0). Personal status codes A92/A95 map to women; A91/A93/A94 to men, as required by the assignment. This historical combined-status variable is a limited representation of sex. Age 25 belongs to the older group.

{table(demo)}

![Demographics](figures/01_demographics.png)

## Methods
We use 20 stratified 70/30 splits (seeds 42–61), with seed 42 primary. Each split trains four logistic regressions: baseline, age, sex and joint re-weighting. All use C=1, lbfgs, max_iter=2000 and threshold 0.5. StandardScaler and OneHotEncoder fit on training data only. The 18 predictors exclude raw age and personal status; derived sensitive fields and labels are also excluded. Proxy information can remain. No test tuning or class balancing is performed.

Weights are N/(K*n_cell), equalizing total training weight in each observed group-label cell; the mean weight is one. Joint weighting uses eight intersection-by-label cells. Missing cells are flagged, never synthesized. Test rows are unweighted.

Selection rate measures demographic parity; TPR measures equal opportunity; TPR and FPR together assess equalized odds. TPR denominators contain actual good-credit applicants, FPR denominators contain actual bad-credit applicants. Undefined rates stay missing. Age gaps are under-25 minus 25-and-over; sex gaps are women minus men.

Exactly 1,000 non-parametric bootstrap replicates resample test rows within each group. Model predictions and labels remain paired. The 95% percentile intervals are withheld if fewer than 950 replicates are valid. Gap intervals come from differences of replicate rates, not overlap of separate intervals. Mitigation uses the same sampled row indices for both models and estimates abs(baseline gap)-abs(mitigated gap). These are conditional-on-model test-sample intervals; they do not include training or deployment uncertainty. Absolute-gap estimates can be unstable near zero. Intervals are nominal and unadjusted for multiple comparisons; this is exploratory evidence.

## 1. Which gaps exceed uncertainty?
Primary baseline results:

{table(base[['attribute','metric','signed_gap','absolute_gap','lower','upper','interpretation']])}

![Baseline rates and denominators](figures/03_baseline_rates.png)
![Direct gap intervals](figures/05_gaps.png)

Across baseline TPR/FPR intervals, denominator versus interval-width Spearman correlation is {corr:.3f}. This descriptive association connects small denominators to imprecise estimates; rate values also affect interval width. Degenerate percentile intervals in tiny samples can understate uncertainty.

## 2. How sensitive is the conclusion to the split?
The following summarizes baseline gaps across the 20 overlapping splits. Positive_pct is the percentage with positive signed gaps; excludes_zero_pct is the percentage of nominal intervals excluding zero. These splits are dependent, so their variability is descriptive, not an independent-sample confidence interval.

{table(summary[summary.variant=='baseline'].drop(columns='variant'))}

{table(representative[['attribute','metric','signed_gap','mean_gap','seed42_percentile']])}

The seed-42 percentile places the single-split estimate in the observed split distribution. A single split would support only the nominal decisions in section 1; direction changes and changing interval significance across splits limit generalization. Full four-variant summaries are in outputs/repeated_split_summary.csv.

![Paired split variability](figures/08_splits.png)

## 3. Did re-weighting improve gaps beyond uncertainty?
Joint mitigation is the main comparison. Positive reductions indicate smaller absolute gaps.

{table(joint[['attribute','metric','reduction','lower','upper','interpretation']])}

{table(es[es.variant=='joint'].drop(columns='variant'))}

{table(perf)}

Accuracy cost is baseline accuracy minus model accuracy. Conclusions are metric-specific: point improvements with intervals containing zero are uncertain, and any interval below zero indicates deterioration. No global fairness claim follows from a favorable metric. Age-only and sex-only controlled comparisons are retained in all CSV outputs and the dashboard.

![Mitigation uncertainty](figures/06_effects.png)

## 4. How large an audit is needed for a 0.10 TPR gap?
Two-sided independent-proportion normal approximation, alpha=0.05, power=0.80. Required equal positive-label counts per group are rounded upward. Total applicants are estimated as max_group(n_positive/(group_fraction*positive_prevalence)), using full-dataset observed proportions. This is a conservative planning approximation for natural unequal group sizes: it targets at least the equal-allocation count in each group in expectation, not a probability guarantee of realized counts or an exact unequal-allocation power analysis.

{table(power)}

These positive counts refer to genuinely good-credit applicants per demographic group, not all applicants. Total estimates substantially exceed the 300-row test set and should be compared with the full 1,000-row dataset. Targeted sampling could change these requirements. Population proportions are estimated and may not transport to a new population.

![Audit sample size](figures/10_power.png)

## Limitations and conclusion
Historical sampling and label bias, limited sex encoding, proxy features, tiny subgroups, bootstrap limitations, and no external validation prevent deployment or legal-compliance claims. Removing sensitive predictors does not ensure fairness. Repeated splits reuse the same people. The defensible conclusion is the metric-specific evidence above, with explicit uncertainty; neither a zero-containing interval nor re-weighting alone proves fairness.

## Reproducibility and supplementary material
The configuration, dataset checksum, row IDs, all predictions, group denominators, weights, gap/effect intervals, and 80 model runs are retained. MLflow stores each pipeline with signature and input example; all four primary registry versions were reloaded and predictions compared. See outputs/run_manifest.csv. Supplementary figures include labels, joint rates, weight totals, performance trade-offs, target/age/intersection distributions and denominator-width relationships. Full counts for every train/test split appear in outputs/partition_counts.csv.
'''
    (reports/'final_report.md').write_text(text,encoding='utf-8')
    card=f'''# Model card: German Credit Fairness

## Model details
Version 1.0 academic experiment; logistic regression pipelines, four variants, C=1, lbfgs, max_iter=2000, threshold .5. UCI German Credit, 20 original features; 18 predictors. Stratified 700/300 train/test partitions over seeds 42–61; primary seed 42. MLflow registered model `german-credit-fairness`; aliases baseline, age, sex, joint. Exact run and version IDs are in outputs/run_manifest.csv.

## Intended use
Academic fairness auditing, uncertainty demonstration and comparison of equal-cell training re-weighting.

## Out-of-scope use
Real loan approval, legal-compliance claims and deployment to populations lacking external validation.

## Training data
UCI Statlog German Credit (CC BY 4.0), https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data. Original target 1=good, 2=bad, mapped to 1 and 0. Under-25 versus 25-and-over; A92/A95 women and A91/A93/A94 men. Historical personal-status encoding is limited.

{table(demo)}

## Predictive performance
{table(perf)}

## Fairness
Equal opportunity (TPR) and equalized odds (TPR/FPR) are central because favorable decisions and errors both matter. Selection rate also measures demographic parity; these criteria need not coincide. Gaps use younger-minus-older and women-minus-men. 95% intervals use 1,000 group-stratified test-row bootstrap resamples. Paired model comparisons reuse indices. Joint weights equalize all observed intersection-label cell totals; test distribution is unchanged.

{table(g[(g.seed==seed)&g.variant.isin(['baseline','joint'])&(g.attribute!='intersection')][['variant','attribute','group','metric','n','positive','negative','denominator','value','lower','upper']])}

{table(primary[['variant','attribute','metric','signed_gap','absolute_gap','lower','upper']])}

{table(joint[['attribute','metric','reduction','lower','upper','interpretation']])}

## Limitations
Small total and subgroup samples yield wide or unstable intervals; historical labels and sampling may be biased. Derived sex is limited; proxy information persists. Percentile bootstrap may under-cover very small or boundary samples. Intervals are conditional on fitted models and unadjusted for multiple comparisons. Overlapping repeated splits are dependent. No external validation. An interval containing zero is not proof of fairness. See reports/final_report.md for robustness and sample-size calculations.
'''
    (ROOT/'MODEL_CARD.md').write_text(card,encoding='utf-8')
    (reports/'demo_script.md').write_text('''# 6-minute demonstration

0:00–0:45: Explain the 1,000-applicant historical dataset, good-credit positive class, age boundary and limited sex mapping. Show dataset counts; point out small intersection groups.

0:45–1:30: Define selection rate, TPR and FPR. Show seed-42 baseline group denominators and confidence intervals. Explain that a small negative-label denominator makes FPR uncertain.

1:30–2:15: Open direct gap intervals. A zero-containing interval permits no-gap sampling variation; it does not prove fairness. Explain 1,000 within-group bootstrap samples, conditional on each fitted model.

2:15–3:15: Show joint weights: N/(K*n_cell), equal total per observed group-label cell. Compare baseline and joint metrics and paired effect intervals. Read the actual numeric tables below; distinguish uncertain point improvements from intervals entirely above zero.

3:15–4:15: Show paired split variability for 20 overlapping splits. Explain dependence and why one split can mislead. Compare predictive performance costs.

4:15–5:00: Use the sample-size calculator. Required counts are good-credit applicants per group; natural demographic proportions inflate total recruitment.

5:00–6:00: Show MLflow's 80 final runs and four registered primary versions. Open a run's fairness metrics, predictions, signature and weights. Conclude with metric-specific evidence and historical-data limitations.

## Actual primary results
'''+table(perf)+'\n\n'+table(joint[['attribute','metric','reduction','lower','upper','interpretation']])+'\n\n'+table(power)+'''

## Oral implementation defense
- data.py validates source categories, creates aligned sensitive columns and excludes them from predictors.
- preprocessing.py fits a ColumnTransformer inside each training pipeline; it cannot learn test scaling or categories.
- reweighting.py assigns inverse cell-frequency weights normalized to mean one. This is equal-cell weighting, not the alternative independence formula.
- bootstrap.py resamples indices within each group; one index matrix is shared by all variants, preserving paired comparisons. Undefined rates remain missing and intervals need 950 valid replicates.
- experiments.py orchestrates each split and all four variants, preserving row IDs and training-only weights.
- tracking.py logs models and audit artifacts to SQLite, registers only primary models and checks reload equivalence.
- power_analysis.py computes a two-proportion normal approximation; total recruitment uses group prevalence and positive-label prevalence.
- report.py derives results and figures from CSV-equivalent experiment tables. The Streamlit application reads saved results without retraining.
''',encoding='utf-8')
