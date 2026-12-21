import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from credit_fairness.data import ROOT, config
from credit_fairness.power_analysis import positive_sample_size, unequal_positive_sample_size, total_applicants

st.set_page_config(page_title='Small Groups, Wide Intervals', layout='wide')
st.title('Small Groups, Wide Intervals')
st.caption('German Credit • academic fairness audit • favorable outcome = good-credit prediction')

if not (ROOT / 'outputs/performance_metrics.csv').exists():
    st.info('Run python scripts/run_experiments.py (or docker compose up) first.')
    st.stop()


@st.cache_data
def read(name):
    return pd.read_csv(ROOT / 'outputs' / f'{name}.csv')


perf_all = read('performance_metrics')
counts_all = read('dataset_counts')
cfg = config()
available_seeds = sorted(int(s) for s in perf_all['seed'].unique())
available_variants = [v for v in ['baseline', 'age', 'sex', 'joint'] if v in set(perf_all['variant'].unique())]
n_total = int(counts_all[counts_all.attribute == 'age_group']['n'].sum())
test_size = float(cfg['split']['test_size'])

variant = st.sidebar.selectbox('Model', available_variants)
seed = st.sidebar.selectbox('Random seed', available_seeds)
attribute = st.sidebar.selectbox('Sensitive attribute', ['age_group', 'sex'])
metric = st.sidebar.selectbox('Fairness metric', ['selection_rate', 'tpr', 'fpr'])

tabs = st.tabs(['Dataset', 'Model comparison', 'Fairness audit', 'Mitigation', 'Repeated splits', 'Sample size', 'MLflow & runs'])

with tabs[0]:
    st.metric('Applicants', n_total)
    st.write('20 original features; 18 predictors (raw age and personal_status excluded). Labels: 700 good-credit and 300 bad-credit applicants.')
    st.dataframe(counts_all, use_container_width=True)
    fig_path = ROOT / 'reports/figures/13_intersections.png'
    if fig_path.exists():
        st.image(str(fig_path))

with tabs[1]:
    st.dataframe(perf_all[perf_all.seed == seed], use_container_width=True)
    st.caption('Cost = baseline performance minus mitigated performance; negative costs indicate improvement.')

with tabs[2]:
    g = read('per_group_metrics')
    audit_attr = st.radio('Group breakdown', [attribute, 'intersection'], horizontal=True)
    subset = g[(g.seed == seed) & (g.variant == variant) & (g.attribute == audit_attr) & (g.metric == metric)]
    st.dataframe(
        subset[['group', 'value', 'lower', 'upper', 'width', 'n', 'positive', 'negative', 'denominator', 'valid_replicates', 'status']],
        use_container_width=True,
    )
    if audit_attr != 'intersection':
        h = read('fairness_gaps')
        st.dataframe(
            h[(h.seed == seed) & (h.variant == variant) & (h.attribute == audit_attr) & (h.metric == metric)],
            use_container_width=True,
        )
    st.write('Age gap: younger minus older. Sex gap: women minus men. An interval containing zero does not prove fairness.')

with tabs[3]:
    mitigation = st.selectbox('Compare baseline with', [v for v in ['joint', 'age', 'sex'] if v in available_variants])
    st.subheader(f'Before vs. after per-group metrics (seed {seed})')
    g = read('per_group_metrics')
    comp = g[
        (g.seed == seed)
        & (g.variant.isin(['baseline', mitigation]))
        & (g.attribute == attribute)
        & (g.metric == metric)
    ][['variant', 'group', 'value', 'lower', 'upper', 'width', 'n', 'positive', 'negative', 'denominator']]
    st.dataframe(comp, use_container_width=True)

    st.subheader('Paired absolute-gap reduction')
    e = read('mitigation_effects')
    subset = e[(e.seed == seed) & (e.variant == mitigation) & (e.attribute == attribute) & (e.metric == metric)]
    st.dataframe(subset, use_container_width=True)
    if len(subset):
        r = subset.iloc[0]
        st.info(
            'Evidence of improvement'
            if r.lower > 0
            else 'Evidence of deterioration'
            if r.upper < 0
            else 'Change is uncertain: paired interval includes zero.'
        )
    st.caption('Positive reduction = smaller absolute gap. Both models use the same resampled test rows.')

with tabs[4]:
    h = read('fairness_gaps')
    sub = h[(h.attribute == attribute) & (h.metric == metric)]
    piv = sub.pivot(index='seed', columns='variant', values='signed_gap')
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = {'baseline': '#315a8b', 'age': '#8d66ad', 'sex': '#369781', 'joint': '#df8235'}
    offsets = {'baseline': -0.24, 'age': -0.08, 'sex': 0.08, 'joint': 0.24}
    for v in available_variants:
        if v in piv.columns:
            ax.scatter(piv.index + offsets[v], piv[v], label=v, color=colors[v], s=35)
    ax.axhline(0, color='grey', linestyle='--')
    ax.set_xticks(available_seeds)
    ax.set_xlabel('Random split seed (independent labels, not a time series)')
    ax.set_ylabel('Signed fairness gap')
    ax.set_title(f'{attribute} {metric} signed gap across {len(available_seeds)} splits')
    ax.legend(ncol=len(available_variants))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    s = read('repeated_split_summary')
    st.dataframe(s[(s.attribute == attribute) & (s.metric == metric)], use_container_width=True)
    st.warning('Splits overlap and are dependent. This describes sensitivity to partitioning, not independent studies.')

with tabs[5]:
    p1 = st.slider('Expected baseline TPR', 0.05, 0.90, 0.70, 0.01)
    gap = st.slider('TPR gap to detect', 0.01, 0.30, 0.10, 0.01)
    power = st.slider('Desired power', 0.60, 0.99, 0.80, 0.01)
    alpha = st.selectbox('Significance level', [0.05, 0.01, 0.10])
    if p1 + gap >= 1:
        st.warning('Baseline TPR plus gap must be below 1.')
    else:
        n_eq = positive_sample_size(p1, p1 + gap, alpha, power)
        sub = counts_all[counts_all.attribute == attribute].copy()
        sub['pos_share'] = sub['positive'] / n_total
        sub_sorted = sub.sort_values('pos_share')
        min_row, max_row = sub_sorted.iloc[0], sub_sorted.iloc[-1]
        ratio = float(max_row['positive'] / min_row['positive'])
        n_uneq_min, n_uneq_maj = unequal_positive_sample_size(p1, p1 + gap, ratio, alpha, power)
        total_eq_audit = max(total_applicants(n_eq, r.n / n_total, r.positive_prevalence) for r in sub.itertuples())
        total_uneq_audit = total_applicants(n_uneq_min, min_row['n'] / n_total, min_row['positive_prevalence'])

        c1, c2 = st.columns(2)
        with c1:
            st.metric('Equal-allocation: positives per group', n_eq)
            st.metric('Equal-allocation: audit (test) applicants', total_eq_audit)
            st.metric(f'Implied full dataset ({round((1 - test_size) * 100)}/{round(test_size * 100)} split)', math.ceil(total_eq_audit / test_size))
        with c2:
            st.metric(f'Unequal-allocation ({ratio:.2f}:1): minority positives', n_uneq_min)
            st.metric('Unequal-allocation: audit (test) applicants', total_uneq_audit)
            st.metric(f'Implied full dataset ({round((1 - test_size) * 100)}/{round(test_size * 100)} split)', math.ceil(total_uneq_audit / test_size))
        st.caption(
            'Two-sided normal approximation. Audit-set sizes reflect held-out evaluation rows needed at observed German Credit group & label proportions.'
        )

with tabs[6]:
    manifest = read('run_manifest')
    uri = os.environ.get('MLFLOW_TRACKING_URI', 'sqlite:///mlflow/mlflow.db')
    st.write(f'Configured MLflow tracking URI: `{uri}`')
    st.metric('Total tracked runs', len(manifest))
    st.metric('Registered & reload-verified models', int(manifest['registry_load_verified'].sum()))
    st.dataframe(manifest, use_container_width=True)
