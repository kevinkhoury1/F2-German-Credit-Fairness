from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import streamlit as st
from credit_fairness.data import ROOT
from credit_fairness.power_analysis import positive_sample_size,total_applicants

st.set_page_config(page_title='Small Groups, Wide Intervals',layout='wide')
st.title('Small Groups, Wide Intervals')
st.caption('German Credit • academic fairness audit • favorable outcome = good-credit prediction')
if not (ROOT/'outputs/performance_metrics.csv').exists():
    st.info('Run python scripts/run_experiments.py first.'); st.stop()

@st.cache_data
def read(name):
    return pd.read_csv(ROOT/'outputs'/f'{name}.csv')

variant=st.sidebar.selectbox('Model',['baseline','age','sex','joint'])
seed=st.sidebar.selectbox('Random seed',list(range(42,62)))
attribute=st.sidebar.selectbox('Sensitive attribute',['age_group','sex'])
metric=st.sidebar.selectbox('Fairness metric',['selection_rate','tpr','fpr'])
tabs=st.tabs(['Dataset','Model comparison','Fairness audit','Mitigation','Repeated splits','Sample size'])
with tabs[0]:
    st.metric('Applicants',1000); st.write('20 original features; 18 predictors. Labels: 700 good-credit and 300 bad-credit applicants.')
    st.dataframe(read('dataset_counts'),use_container_width=True)
    st.image(str(ROOT/'reports/figures/13_intersections.png'))
with tabs[1]:
    p=read('performance_metrics'); st.dataframe(p[p.seed==seed],use_container_width=True)
    st.caption('Cost = baseline performance minus mitigated performance; negative costs indicate improvement.')
with tabs[2]:
    g=read('per_group_metrics'); subset=g[(g.seed==seed)&(g.variant==variant)&(g.attribute==attribute)&(g.metric==metric)]
    st.dataframe(subset[['group','value','lower','upper','width','n','positive','negative','denominator','valid_replicates','status']],use_container_width=True)
    h=read('fairness_gaps'); st.dataframe(h[(h.seed==seed)&(h.variant==variant)&(h.attribute==attribute)&(h.metric==metric)],use_container_width=True)
    st.write('Age gap: younger minus older. Sex gap: women minus men. An interval containing zero does not prove fairness.')
with tabs[3]:
    mitigation=st.selectbox('Compare baseline with',['joint','age','sex'])
    e=read('mitigation_effects'); subset=e[(e.seed==seed)&(e.variant==mitigation)&(e.attribute==attribute)&(e.metric==metric)]
    st.dataframe(subset,use_container_width=True)
    if len(subset):
        r=subset.iloc[0]
        st.info('Evidence of improvement' if r.lower>0 else 'Evidence of deterioration' if r.upper<0 else 'Change is uncertain: paired interval includes zero.')
    st.caption('Positive reduction = smaller absolute gap. Both models use the same resampled test rows.')
with tabs[4]:
    h=read('fairness_gaps'); sub=h[(h.attribute==attribute)&(h.metric==metric)]
    st.line_chart(sub.pivot(index='seed',columns='variant',values='signed_gap'))
    s=read('repeated_split_summary'); st.dataframe(s[(s.attribute==attribute)&(s.metric==metric)],use_container_width=True)
    st.warning('Splits overlap and are dependent. This describes sensitivity to partitioning, not 20 independent studies.')
with tabs[5]:
    p1=st.slider('Expected baseline TPR',.05,.90,.70,.01)
    gap=st.slider('TPR gap to detect',.01,.30,.10,.01)
    power=st.slider('Desired power',.60,.99,.80,.01)
    alpha=st.selectbox('Significance level',[.05,.01,.10])
    if p1+gap>=1: st.warning('Baseline TPR plus gap must be below 1.')
    else:
        n=positive_sample_size(p1,p1+gap,alpha,power); st.metric('Good-credit applicants needed per group',n)
        d=read('dataset_counts'); sub=d[d.attribute==attribute]
        total=max(total_applicants(n,r.n/1000,r.positive_prevalence) for r in sub.itertuples())
        st.metric('Estimated total applicants at observed proportions',total)
        st.caption('Two-sided normal approximation, equal positive counts per group. Total recruitment conservatively targets these counts in expectation, using observed population and label proportions.')
