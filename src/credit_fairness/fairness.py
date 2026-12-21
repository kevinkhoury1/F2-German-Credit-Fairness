import numpy as np

METRICS = ['selection_rate', 'tpr', 'fpr']


def group_metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    n = len(y)
    positive = tp + fn
    negative = fp + tn
    return dict(
        n=n,
        positive=positive,
        negative=negative,
        predicted_positive=tp + fp,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        selection_rate=(tp + fp) / n if n else np.nan,
        tpr=tp / positive if positive else np.nan,
        fpr=fp / negative if negative else np.nan,
    )


def metric_frame(y, p, sensitive_features):
    """Build a Fairlearn MetricFrame for per-group selection rate, TPR, FPR, and counts."""
    from fairlearn.metrics import (
        MetricFrame,
        count,
        false_positive_rate,
        selection_rate,
        true_positive_rate,
    )

    def _safe_tpr(yt, yp):
        yt_arr = np.asarray(yt)
        return float(true_positive_rate(yt_arr, yp)) if (yt_arr == 1).any() else np.nan

    def _safe_fpr(yt, yp):
        yt_arr = np.asarray(yt)
        return float(false_positive_rate(yt_arr, yp)) if (yt_arr == 0).any() else np.nan

    def _safe_sr(yt, yp):
        return float(selection_rate(yt, yp)) if len(yt) else np.nan

    def _pos_count(yt, yp):
        return int((np.asarray(yt) == 1).sum())

    def _neg_count(yt, yp):
        return int((np.asarray(yt) == 0).sum())

    return MetricFrame(
        metrics={
            'selection_rate': _safe_sr,
            'tpr': _safe_tpr,
            'fpr': _safe_fpr,
            'count': count,
            'positive': _pos_count,
            'negative': _neg_count,
        },
        y_true=np.asarray(y),
        y_pred=np.asarray(p),
        sensitive_features=sensitive_features,
    )
