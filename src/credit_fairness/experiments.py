import json
import pandas as pd
from sklearn.model_selection import train_test_split
from .data import ROOT, config, load_data, predictors, counts
from .preprocessing import build_pipeline
from .reweighting import weights, VARIANTS
from .bootstrap import audit
from .evaluation import evaluate
from . import tracking


def run(smoke=False):
    cfg = config()
    df, fingerprint = load_data(save_processed=not smoke)
    out = ROOT / ('outputs_smoke' if smoke else 'outputs')
    out.mkdir(exist_ok=True)
    counts(df).to_csv(out / 'dataset_counts.csv', index=False)
    (out / 'configuration.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    eid = tracking.setup(smoke)
    allgroups = []
    allgaps = []
    alleffects = []
    allperformance = []
    allcounts = []
    manifest = []
    seeds = [cfg['split']['primary_seed']] if smoke else cfg['split']['seeds']
    n_resamples = cfg['fairness']['bootstrap_resamples']
    for seed in seeds:
        train, test = train_test_split(
            df, test_size=cfg['split']['test_size'], random_state=seed, stratify=df.target
        )
        X = predictors(train)
        Xt = predictors(test)
        for part, name in [(train, 'train'), (test, 'test')]:
            allcounts.append(counts(part).assign(seed=seed, partition=name))
        models = {}
        predictions = {}
        probabilities = {}
        perf = {}
        matrices = {}
        diagnostics = {}
        weight_tables = {}
        for variant, attribute in VARIANTS.items():
            model = build_pipeline(X, seed, cfg['model'])
            fit = {}
            diagnostics[variant] = {}
            if attribute:
                w, table, diag = weights(train, attribute)
                fit['classifier__sample_weight'] = w
                diagnostics[variant] = diag
                weight_tables[variant] = table
            model.fit(X, train.target, **fit)
            prob = model.predict_proba(Xt)[:, 1]
            pred = (prob >= cfg['model']['threshold']).astype(int)
            models[variant] = model
            predictions[variant] = pred
            probabilities[variant] = prob
            perf[variant], matrices[variant] = evaluate(test.target, pred, prob)
        g, h, e = audit(test, predictions, seed + 100000, cfg['fairness'])
        g = pd.DataFrame(g).assign(seed=seed)
        h = pd.DataFrame(h).assign(seed=seed)
        e = pd.DataFrame(e).assign(seed=seed)
        allgroups.append(g)
        allgaps.append(h)
        alleffects.append(e)
        for variant in VARIANTS:
            folder = out / 'runs' / f'{seed}_{variant}'
            folder.mkdir(parents=True, exist_ok=True)
            gg = g[g.variant == variant]
            hh = h[h.variant == variant]
            ee = e[e.variant == variant]
            gg.to_csv(folder / 'per_group_metrics.csv', index=False)
            hh.to_csv(folder / 'fairness_gaps.csv', index=False)
            ee.to_csv(folder / 'mitigation_effects.csv', index=False)
            test[['target', 'age_group', 'sex', 'intersection']].assign(
                probability=probabilities[variant], prediction=predictions[variant]
            ).to_csv(folder / 'predictions.csv', index_label='row_id')
            train.index.to_series().to_csv(folder / 'training_row_ids.csv', index=False)
            (folder / 'confusion_matrix.json').write_text(
                json.dumps({'labels': [0, 1], 'matrix': matrices[variant]}), encoding='utf-8'
            )
            if variant in weight_tables:
                weight_tables[variant].to_csv(folder / 'weights.csv', index=False)
            performance = {
                **perf[variant],
                **{f'{key}_cost': perf['baseline'][key] - value for key, value in perf[variant].items()},
            }
            allperformance.append(dict(seed=seed, variant=variant, **performance))
            manifest.append(
                tracking.log(
                    eid,
                    seed,
                    variant,
                    models[variant],
                    X,
                    Xt,
                    len(train),
                    len(test),
                    performance,
                    gg,
                    hh,
                    ee,
                    folder,
                    cfg,
                    fingerprint,
                    diagnostics[variant],
                    smoke,
                )
            )
        print(
            f'Completed seed {seed}: four models, {n_resamples} paired bootstrap replicates',
            flush=True,
        )
    manifest_df = pd.DataFrame(manifest)
    manifest_df['registry_version'] = manifest_df['registry_version'].astype('Int64')
    frames = {
        'per_group_metrics': pd.concat(allgroups, ignore_index=True),
        'fairness_gaps': pd.concat(allgaps, ignore_index=True),
        'mitigation_effects': pd.concat(alleffects, ignore_index=True),
        'performance_metrics': pd.DataFrame(allperformance),
        'partition_counts': pd.concat(allcounts, ignore_index=True),
        'run_manifest': manifest_df,
    }
    for name, frame in frames.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    if not smoke:
        from .report import generate

        generate(df, frames, cfg)
    return frames
