import json
import numpy as np
import pandas as pd
import pytest
from credit_fairness.data import ROOT, config


@pytest.fixture
def outputs():
    if not (ROOT / 'outputs/run_manifest.csv').exists():
        pytest.skip('Full experiments not yet run')
    return ROOT / 'outputs'


@pytest.fixture
def run_cfg(outputs):
    cfg_path = outputs / 'configuration.json'
    return json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else config()


def test_final_experiment_completeness(outputs, run_cfg):
    seeds = run_cfg['split']['seeds']
    n_runs = len(seeds) * 4
    manifest = pd.read_csv(outputs / 'run_manifest.csv')
    assert len(manifest) == n_runs and manifest.run_id.nunique() == n_runs
    assert set(manifest.seed) == set(seeds)
    assert manifest.registry_load_verified.sum() == 4
    p = pd.read_csv(outputs / 'performance_metrics.csv')
    assert len(p) == n_runs
    g = pd.read_csv(outputs / 'per_group_metrics.csv')
    assert len(g) == n_runs * 8 * 3
    assert g.status.eq('ok').all()
    min_valid = int(np.ceil(run_cfg['fairness']['bootstrap_resamples'] * run_cfg['fairness']['minimum_valid_fraction']))
    assert g.valid_replicates.between(min_valid, run_cfg['fairness']['bootstrap_resamples']).all()
    assert g.lower.between(0, 1).all() and g.upper.between(0, 1).all()
    assert len(pd.read_csv(outputs / 'fairness_gaps.csv')) == len(seeds) * 4 * 2 * 3
    assert len(pd.read_csv(outputs / 'mitigation_effects.csv')) == len(seeds) * 3 * 2 * 3
    power = pd.read_csv(outputs / 'sample_size_analysis.csv')
    assert {'positive_per_group', 'total_applicants', 'unequal_audit_applicants', 'full_dataset_70_30_equal'}.issubset(power.columns)


def test_saved_predictions_and_weights(outputs, run_cfg):
    seeds = run_cfg['split']['seeds']
    n_test = round(1000 * run_cfg['split']['test_size'])
    n_train = 1000 - n_test
    for seed in seeds:
        base = pd.read_csv(outputs / 'runs' / f'{seed}_baseline/predictions.csv')
        assert len(base) == n_test
        for variant in ['age', 'sex', 'joint']:
            folder = outputs / 'runs' / f'{seed}_{variant}'
            pred = pd.read_csv(folder / 'predictions.csv')
            assert pred.row_id.equals(base.row_id) and pred.target.equals(base.target)
            w = pd.read_csv(folder / 'weights.csv')
            assert np.allclose(w.weighted_total, n_train / len(w))
            assert not w.missing.any()


def test_tracking_registry(outputs, run_cfg):
    pytest.importorskip('mlflow.sklearn')
    import mlflow
    from credit_fairness.tracking import get_tracking_uri, is_local_sqlite

    uri = get_tracking_uri()
    if is_local_sqlite(uri) and not (ROOT / 'mlflow/mlflow.db').exists():
        pytest.skip('Local MLflow database not generated yet; run scripts/run_experiments.py or docker compose up')

    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    primary_seed = run_cfg['split']['primary_seed']
    expected_resamples = str(run_cfg['fairness']['bootstrap_resamples'])
    for row in pd.read_csv(outputs / 'run_manifest.csv').itertuples():
        run = client.get_run(row.run_id)
        assert run.info.status == 'FINISHED'
        assert run.data.params['bootstrap_resamples'] == expected_resamples
        assert 'age_group_under_25_tpr_lower' in run.data.metrics
        assert 'sex_women_fpr_denominator' in run.data.metrics
        if row.seed == primary_seed:
            version = client.get_model_version('german-credit-fairness', str(int(row.registry_version)))
            assert version.run_id == row.run_id and version.tags['variant'] == row.variant
            aliased = client.get_model_version_by_alias('german-credit-fairness', row.variant)
            assert aliased.version == version.version


def test_dashboard(outputs):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / 'demo/app.py')).run(timeout=30)
    assert not app.exception
    app.sidebar.selectbox[0].select('joint').run()
    app.sidebar.selectbox[1].select(61).run()
    app.sidebar.selectbox[2].select('sex').run()
    app.sidebar.selectbox[3].select('fpr').run()
    assert not app.exception
