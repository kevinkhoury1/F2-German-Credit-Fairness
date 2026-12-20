"""Regenerate reports and attach audit figures without retraining models."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
from credit_fairness.data import ROOT,load_data,config
from credit_fairness.report import generate

def main(regenerate=True):
    out=ROOT/'outputs'
    names=['per_group_metrics','fairness_gaps','mitigation_effects','performance_metrics','partition_counts','run_manifest']
    frames={name:pd.read_csv(out/f'{name}.csv') for name in names}
    if regenerate:
        df,_=load_data(); generate(df,frames,config())
    mlflow.set_tracking_uri('sqlite:///'+(ROOT/'mlflow/mlflow.db').as_posix())
    client=mlflow.MlflowClient()
    for run in frames['run_manifest'].itertuples():
        part=frames['fairness_gaps']; part=part[(part.seed==run.seed)&(part.variant==run.variant)]
        fig,ax=plt.subplots(figsize=(8,4))
        ax.hlines(range(len(part)),part.lower,part.upper,color='#315a8b')
        ax.scatter(part.signed_gap,range(len(part)),color='#315a8b')
        ax.set_yticks(range(len(part)),part.attribute+' '+part.metric)
        ax.axvline(0,color='grey',linestyle='--'); ax.set_xlabel('Signed gap with 95% bootstrap interval')
        ax.set_title(f'Seed {run.seed}: {run.variant}'); fig.tight_layout()
        file=out/'runs'/f'{run.seed}_{run.variant}'/'gap_intervals.png'; fig.savefig(file,dpi=120); plt.close(fig)
        client.log_artifact(run.run_id,str(file),'audit')
        counts=frames['partition_counts']; counts=counts[counts.seed==run.seed]
        path=file.parent/'partition_counts.csv'; counts.to_csv(path,index=False); client.log_artifact(run.run_id,str(path),'audit')
        if run.seed==42:
            client.log_artifacts(run.run_id,str(ROOT/'reports/figures'),'report_figures')
    print('Regenerated report and attached audit figures/counts to all 80 runs.')

if __name__=='__main__': main()
