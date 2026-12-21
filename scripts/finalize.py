"""Regenerate reports and attach audit figures without retraining models."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from credit_fairness.data import ROOT, load_data, config
from credit_fairness.report import generate


def _attach_to_mlflow(frames, out, primary_seed, require_mlflow=False):
    import mlflow
    from credit_fairness.tracking import get_tracking_uri, is_local_sqlite

    uri = get_tracking_uri()
    if is_local_sqlite(uri) and not (ROOT / 'mlflow/mlflow.db').exists():
        if require_mlflow:
            raise FileNotFoundError('Local MLflow database mlflow/mlflow.db not found.')
        print('Skipping MLflow attachment: mlflow/mlflow.db not found (run scripts/run_experiments.py first).')
        return 0
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    attached = 0
    for run in frames['run_manifest'].itertuples():
        folder = out / 'runs' / f'{run.seed}_{run.variant}'
        try:
            client.get_run(run.run_id)
        except Exception:
            if require_mlflow:
                raise
            print(f'Skipping MLflow attachment: run {run.run_id} not found in {uri}.')
            return attached
        client.log_artifact(run.run_id, str(folder / 'gap_intervals.png'), 'audit')
        client.log_artifact(run.run_id, str(folder / 'partition_counts.csv'), 'audit')
        if run.seed == primary_seed:
            client.log_artifacts(run.run_id, str(ROOT / 'reports/figures'), 'report_figures')
        attached += 1
    return attached


def main(regenerate=True, attach_mlflow=True, require_mlflow=False):
    cfg = config()
    primary_seed = cfg['split']['primary_seed']
    out = ROOT / 'outputs'
    names = [
        'per_group_metrics',
        'fairness_gaps',
        'mitigation_effects',
        'performance_metrics',
        'partition_counts',
        'run_manifest',
    ]
    frames = {name: pd.read_csv(out / f'{name}.csv') for name in names}
    if regenerate:
        df, _ = load_data(save_processed=False)
        generate(df, frames, cfg)
    for run in frames['run_manifest'].itertuples():
        part = frames['fairness_gaps']
        part = part[(part.seed == run.seed) & (part.variant == run.variant)]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hlines(range(len(part)), part.lower, part.upper, color='#315a8b')
        ax.scatter(part.signed_gap, range(len(part)), color='#315a8b')
        ax.set_yticks(range(len(part)), part.attribute + ' ' + part.metric)
        ax.axvline(0, color='grey', linestyle='--')
        ax.set_xlabel('Signed gap with 95% bootstrap interval')
        ax.set_title(f'Seed {run.seed}: {run.variant}')
        fig.tight_layout()
        folder = out / 'runs' / f'{run.seed}_{run.variant}'
        file = folder / 'gap_intervals.png'
        fig.savefig(file, dpi=120)
        plt.close(fig)
        counts = frames['partition_counts']
        counts = counts[counts.seed == run.seed]
        counts.to_csv(folder / 'partition_counts.csv', index=False)
    attached = 0
    if attach_mlflow:
        attached = _attach_to_mlflow(frames, out, primary_seed, require_mlflow=require_mlflow)
    print(f'Finalized reports and per-run figures (MLflow runs updated: {attached}).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-mlflow', action='store_true', help='Regenerate reports/figures without MLflow calls')
    args = parser.parse_args()
    main(regenerate=True, attach_mlflow=not args.no_mlflow, require_mlflow=False)
