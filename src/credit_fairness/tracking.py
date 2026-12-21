import os
from importlib.metadata import version as pkg_version
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from .data import ROOT


def get_tracking_uri():
    """Respect MLFLOW_TRACKING_URI env var (for Docker Compose); fallback to local SQLite."""
    env_uri = os.environ.get('MLFLOW_TRACKING_URI', '').strip()
    if env_uri:
        return env_uri
    folder = ROOT / 'mlflow'
    folder.mkdir(exist_ok=True)
    return 'sqlite:///' + (folder / 'mlflow.db').as_posix()


def is_local_sqlite(uri=None):
    target = uri if uri is not None else get_tracking_uri()
    return target.startswith('sqlite:///')


def _runtime_pip_requirements():
    pkgs = ['scikit-learn', 'numpy', 'pandas', 'scipy', 'fairlearn']
    reqs = []
    for pkg in pkgs:
        try:
            reqs.append(f'{pkg}=={pkg_version(pkg)}')
        except Exception:
            if pkg != 'fairlearn':
                reqs.append(pkg)
    return reqs


def setup(smoke=False):
    uri = get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    name = 'F2_German_Credit_Fairness' + ('_smoke' if smoke else '')
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(name)
    if exp is None:
        if is_local_sqlite(uri):
            folder = ROOT / 'mlflow'
            folder.mkdir(exist_ok=True)
            eid = client.create_experiment(name, artifact_location=(folder / 'artifacts').as_uri())
        else:
            eid = client.create_experiment(name)
    else:
        eid = exp.experiment_id
    return eid


def log(
    eid,
    seed,
    variant,
    model,
    X_train,
    X_eval,
    train_size,
    test_size,
    performance,
    groups,
    gaps,
    effects,
    folder,
    cfg,
    fingerprint,
    diagnostics,
    smoke=False,
):
    primary = seed == cfg['split']['primary_seed']
    threshold = cfg['model']['threshold']
    with mlflow.start_run(experiment_id=eid, run_name=f'{seed}_{variant}') as run:
        mlflow.set_tags(
            {
                'primary_split': str(primary),
                'variant': variant,
                'project': 'F2',
                'purpose': 'smoke' if smoke else 'final',
            }
        )
        mlflow.log_params(
            dict(
                project='F2',
                dataset_id=cfg['dataset_id'],
                seed=seed,
                variant=variant,
                mitigation='none' if variant == 'baseline' else 'equal_cell_total',
                sensitive_attribute={'baseline': 'none', 'age': 'age_group', 'sex': 'sex', 'joint': 'intersection'}[
                    variant
                ],
                train_size=int(train_size),
                test_size=int(test_size),
                bootstrap_seed=seed + 100000,
                bootstrap_resamples=cfg['fairness']['bootstrap_resamples'],
                confidence_level=cfg['fairness']['confidence_level'],
                minimum_valid_fraction=cfg['fairness']['minimum_valid_fraction'],
                preprocessing='train-only StandardScaler + OneHotEncoder(ignore); sensitive columns excluded',
                dataset_sha256=fingerprint,
                solver='lbfgs',
                **cfg['model'],
            )
        )
        metrics = {**performance, **diagnostics}
        for row in groups.to_dict('records'):
            prefix = f"{row['attribute']}_{row['group']}_{row['metric']}"
            for col in [
                'value',
                'lower',
                'upper',
                'width',
                'valid_replicates',
                'n',
                'positive',
                'negative',
                'denominator',
                'tp',
                'tn',
                'fp',
                'fn',
                'predicted_positive',
            ]:
                metrics[f'{prefix}_{col}'] = row[col]
        for frame, kind in [(gaps, 'gap'), (effects, 'effect')]:
            for row in frame.to_dict('records'):
                prefix = f"{kind}_{row['attribute']}_{row['metric']}"
                for col in ['signed_gap', 'absolute_gap', 'reduction', 'lower', 'upper', 'width', 'valid_replicates']:
                    if col in row:
                        metrics[f'{prefix}_{col}'] = row[col]
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
        mlflow.log_artifacts(str(folder), 'audit')
        # Infer signature & input_example from training rows (never held-out test rows)
        train_probs = model.predict_proba(X_train)[:, 1]
        train_preds = (train_probs >= threshold).astype(int)
        info = mlflow.sklearn.log_model(
            model,
            'model',
            signature=infer_signature(X_train, train_preds),
            input_example=X_train.head(3),
            pip_requirements=_runtime_pip_requirements(),
        )
        version = None
        if primary and not smoke:
            v = mlflow.register_model(info.model_uri, 'german-credit-fairness')
            client = mlflow.MlflowClient()
            for k, value in {
                'variant': variant,
                'seed': str(seed),
                'mitigation': 'none' if variant == 'baseline' else 'equal_cell_total',
                'threshold': str(threshold),
            }.items():
                client.set_model_version_tag(v.name, v.version, k, value)
            client.set_registered_model_alias(v.name, variant, v.version)
            restored = mlflow.sklearn.load_model(f'models:/{v.name}/{v.version}')
            orig_prob = model.predict_proba(X_eval)[:, 1]
            restored_prob = restored.predict_proba(X_eval)[:, 1]
            assert np.allclose(restored_prob, orig_prob, atol=1e-12)
            assert np.array_equal((restored_prob >= threshold).astype(int), (orig_prob >= threshold).astype(int))
            version = int(v.version)
        return dict(
            seed=seed,
            variant=variant,
            run_id=run.info.run_id,
            registry_version=version,
            registry_load_verified=bool(version),
        )
