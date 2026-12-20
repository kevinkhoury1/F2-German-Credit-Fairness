import numpy as np
import pandas as pd
import pytest
from credit_fairness.data import ROOT

@pytest.fixture
def outputs():
    if not (ROOT/'outputs/run_manifest.csv').exists(): pytest.skip('Full experiments not yet run')
    return ROOT/'outputs'

def test_final_experiment_completeness(outputs):
    manifest=pd.read_csv(outputs/'run_manifest.csv')
    assert len(manifest)==80 and manifest.run_id.nunique()==80
    assert set(manifest.seed)==set(range(42,62))
    assert manifest.registry_load_verified.sum()==4
    p=pd.read_csv(outputs/'performance_metrics.csv'); assert len(p)==80
    g=pd.read_csv(outputs/'per_group_metrics.csv'); assert len(g)==80*8*3
    assert g.status.eq('ok').all(); assert g.valid_replicates.between(950,1000).all()
    assert g.lower.between(0,1).all() and g.upper.between(0,1).all()
    assert len(pd.read_csv(outputs/'fairness_gaps.csv'))==480
    assert len(pd.read_csv(outputs/'mitigation_effects.csv'))==360

def test_saved_predictions_and_weights(outputs):
    for seed in range(42,62):
        base=pd.read_csv(outputs/'runs'/f'{seed}_baseline/predictions.csv')
        assert len(base)==300
        for variant in ['age','sex','joint']:
            folder=outputs/'runs'/f'{seed}_{variant}'
            pred=pd.read_csv(folder/'predictions.csv')
            assert pred.row_id.equals(base.row_id) and pred.target.equals(base.target)
            w=pd.read_csv(folder/'weights.csv'); assert np.allclose(w.weighted_total,700/len(w))
            assert not w.missing.any()

def test_tracking_registry(outputs):
    import mlflow
    mlflow.set_tracking_uri('sqlite:///'+(ROOT/'mlflow/mlflow.db').as_posix())
    client=mlflow.MlflowClient()
    for row in pd.read_csv(outputs/'run_manifest.csv').itertuples():
        run=client.get_run(row.run_id)
        assert run.info.status=='FINISHED'
        assert run.data.params['bootstrap_resamples']=='1000'
        assert 'age_group_under_25_tpr_lower' in run.data.metrics
        assert 'sex_women_fpr_denominator' in run.data.metrics
        if row.seed==42:
            version=client.get_model_version('german-credit-fairness',str(int(row.registry_version)))
            assert version.run_id==row.run_id and version.tags['variant']==row.variant

def test_dashboard(outputs):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/'demo/app.py')).run(timeout=30)
    assert not app.exception
    app.sidebar.selectbox[0].select('joint').run()
    app.sidebar.selectbox[1].select(61).run()
    app.sidebar.selectbox[2].select('sex').run()
    app.sidebar.selectbox[3].select('fpr').run()
    assert not app.exception
