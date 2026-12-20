import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from .data import ROOT

def setup(smoke=False):
    folder=ROOT/'mlflow'; folder.mkdir(exist_ok=True)
    uri='sqlite:///'+(folder/'mlflow.db').as_posix()
    mlflow.set_tracking_uri(uri)
    name='F2_German_Credit_Fairness'+('_smoke' if smoke else '')
    client=mlflow.MlflowClient()
    exp=client.get_experiment_by_name(name)
    if exp is None:
        eid=client.create_experiment(name,artifact_location=(folder/'artifacts').as_uri())
    else: eid=exp.experiment_id
    return eid

def log(eid,seed,variant,model,X,performance,groups,gaps,effects,folder,cfg,fingerprint,diagnostics,smoke=False):
    primary=seed==cfg['split']['primary_seed']
    with mlflow.start_run(experiment_id=eid,run_name=f'{seed}_{variant}') as run:
        mlflow.set_tags({'primary_split':str(primary),'variant':variant,'project':'F2','purpose':'smoke' if smoke else 'final'})
        mlflow.log_params(dict(project='F2',dataset_id=cfg['dataset_id'],seed=seed,variant=variant,
           mitigation='none' if variant=='baseline' else 'equal_cell_total',sensitive_attribute={'baseline':'none','age':'age_group','sex':'sex','joint':'intersection'}[variant],
           train_size=700,test_size=300,bootstrap_seed=seed+100000,bootstrap_resamples=cfg['fairness']['bootstrap_resamples'],
           confidence_level=cfg['fairness']['confidence_level'],minimum_valid_fraction=cfg['fairness']['minimum_valid_fraction'],
           preprocessing='train-only StandardScaler + OneHotEncoder(ignore); sensitive columns excluded',dataset_sha256=fingerprint,
           solver='lbfgs',**cfg['model']))
        metrics={**performance,**diagnostics}
        for row in groups.to_dict('records'):
            prefix=f"{row['attribute']}_{row['group']}_{row['metric']}"
            for col in ['value','lower','upper','width','valid_replicates','n','positive','negative','denominator','tp','tn','fp','fn','predicted_positive']:
                metrics[f'{prefix}_{col}']=row[col]
        for frame,kind in [(gaps,'gap'),(effects,'effect')]:
            for row in frame.to_dict('records'):
                prefix=f"{kind}_{row['attribute']}_{row['metric']}"
                for col in ['signed_gap','absolute_gap','reduction','lower','upper','width','valid_replicates']:
                    if col in row: metrics[f'{prefix}_{col}']=row[col]
        mlflow.log_metrics({k:float(v) for k,v in metrics.items() if np.isfinite(v)})
        mlflow.log_artifacts(str(folder),'audit')
        info=mlflow.sklearn.log_model(model,'model',signature=infer_signature(X,model.predict(X)),input_example=X.head(3),
             pip_requirements=['scikit-learn==1.5.2','numpy==1.26.4','pandas==2.2.3','scipy==1.14.1'])
        version=None
        if primary and not smoke:
            v=mlflow.register_model(info.model_uri,'german-credit-fairness')
            client=mlflow.MlflowClient()
            for k,value in {'variant':variant,'seed':str(seed),'mitigation':'none' if variant=='baseline' else 'equal_cell_total'}.items():
                client.set_model_version_tag(v.name,v.version,k,value)
            client.set_registered_model_alias(v.name,variant,v.version)
            restored=mlflow.sklearn.load_model(f'models:/{v.name}/{v.version}')
            assert np.array_equal(restored.predict(X),model.predict(X))
            version=v.version
        return dict(seed=seed,variant=variant,run_id=run.info.run_id,registry_version=version,registry_load_verified=bool(version))
