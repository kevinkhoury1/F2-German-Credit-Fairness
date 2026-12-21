import numpy as np
from .fairness import group_metrics, metric_frame, METRICS
from .data import GROUPS


def interval(values, confidence=0.95, minimum_valid_fraction=0.95):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    enough = len(valid) >= np.ceil(len(values) * minimum_valid_fraction) and len(valid) > 0
    lo, hi = np.quantile(valid, [(1 - confidence) / 2, 1 - (1 - confidence) / 2]) if enough else (np.nan, np.nan)
    return dict(
        lower=lo,
        upper=hi,
        width=hi - lo,
        valid_replicates=len(valid),
        status='ok' if enough else 'insufficient_valid_replicates',
    )


def distributions(y, p, indices):
    """The same row-index matrix is reused for all model predictions."""
    yy = np.asarray(y)[indices]
    pp = np.asarray(p)[indices]
    positive = (yy == 1).sum(axis=1)
    negative = (yy == 0).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {
            'selection_rate': pp.mean(axis=1),
            'tpr': ((yy == 1) & (pp == 1)).sum(axis=1) / positive,
            'fpr': ((yy == 0) & (pp == 1)).sum(axis=1) / negative,
        }


def audit(test, predictions, seed, settings):
    rng = np.random.default_rng(seed)
    b = settings['bootstrap_resamples']
    ci = lambda x: interval(x, settings['confidence_level'], settings['minimum_valid_fraction'])
    rows = []
    gaps = []
    effects = []
    y_all = test.target.to_numpy()
    for attr, groups in GROUPS.items():
        point = {}
        dist = {}
        frames = {}
        if len(test):
            try:
                sf = test[attr].to_numpy()
                for variant, p in predictions.items():
                    frames[variant] = metric_frame(y_all, p, sf).by_group
            except ImportError:
                frames = {}
        for group in groups:
            mask = (test[attr] == group).to_numpy()
            y = y_all[mask]
            n = len(y)
            indices = rng.integers(0, n, size=(b, n)) if n else np.empty((b, 0), dtype=int)
            for variant, p in predictions.items():
                values = group_metrics(y, p[mask])
                if variant in frames and group in frames[variant].index:
                    mf_row = frames[variant].loc[group]
                    for m in METRICS:
                        values[m] = float(mf_row[m])
                point[variant, group] = values
                d = distributions(y, p[mask], indices) if n else {m: np.full(b, np.nan) for m in METRICS}
                dist[variant, group] = d
                for metric in METRICS:
                    rows.append(
                        dict(
                            variant=variant,
                            attribute=attr,
                            group=group,
                            metric=metric,
                            value=values[metric],
                            denominator=values[{'selection_rate': 'n', 'tpr': 'positive', 'fpr': 'negative'}[metric]],
                            **{k: v for k, v in values.items() if k not in METRICS},
                            **ci(d[metric]),
                        )
                    )
        if attr == 'intersection':
            continue
        a, c = groups
        for metric in METRICS:
            base = dist['baseline', a][metric] - dist['baseline', c][metric]
            basepoint = point['baseline', a][metric] - point['baseline', c][metric]
            for variant in predictions:
                gap = point[variant, a][metric] - point[variant, c][metric]
                boot = dist[variant, a][metric] - dist[variant, c][metric]
                gaps.append(
                    dict(
                        variant=variant,
                        attribute=attr,
                        metric=metric,
                        signed_gap=gap,
                        absolute_gap=abs(gap),
                        **ci(boot),
                    )
                )
                if variant != 'baseline':
                    effects.append(
                        dict(
                            variant=variant,
                            attribute=attr,
                            metric=metric,
                            reduction=abs(basepoint) - abs(gap),
                            **ci(abs(base) - abs(boot)),
                        )
                    )
    return rows, gaps, effects
