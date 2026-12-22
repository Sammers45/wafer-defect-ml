"""Classification metrics and bootstrap intervals, all derived from confusion matrices."""

import numpy as np

from wafer import config as C

K = len(C.CLASSES)
RARE_IDS = [C.CLASSES.index(c) for c in C.RARE_CLASSES]


def confusion(y_true, y_pred):
    pairs = np.asarray(y_true, int) * K + np.asarray(y_pred, int)
    return np.bincount(pairs, minlength=K * K).reshape(K, K)


def summarize(cm):
    """Metrics from confusion matrices shaped (..., K, K), rows true, columns predicted.

    A class with no true wafers gets NaN recall and is left out of the means; that only
    happens in bootstrap resamples or on small subsets.
    """
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / support
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(support > 0, 2 * tp / (support + predicted), np.nan)
    return {
        "macro_f1": np.nanmean(f1, -1),
        "accuracy": tp.sum(-1) / cm.sum((-2, -1)),
        "rare_recall": np.nanmean(recall[..., RARE_IDS], -1),
        "recall": recall,
        "precision": precision,
        "f1": f1,
    }


def flat_metrics(cm, prefix):
    """Scalars for MLflow, e.g. val_macro_f1 and val_recall_Edge-Ring."""
    s = summarize(cm)
    out = {f"{prefix}_{k}": float(s[k]) for k in ("macro_f1", "accuracy", "rare_recall")}
    for i, c in enumerate(C.CLASSES):
        for k in ("recall", "precision"):
            if np.isfinite(s[k][i]):
                out[f"{prefix}_{k}_{c}"] = float(s[k][i])
    return out


def bootstrap_by_lot(y_true, preds, lots, n_boot=1000, seed=C.SEED):
    """Resample whole lots with replacement; the same resamples are used for every model.

    `preds` maps model name to predicted ids. Returns {name: summary of (n_boot, ...) arrays}.
    """
    lot_id = np.unique(np.asarray(lots), return_inverse=True)[1]
    n = lot_id.max() + 1
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    out = {}
    for name, y_pred in preds.items():
        cell = np.asarray(y_true, int) * K + np.asarray(y_pred, int)
        per_lot = np.bincount(lot_id * K * K + cell, minlength=n * K * K).reshape(n, K * K)
        out[name] = summarize((draws @ per_lot).reshape(n_boot, K, K))
    return out


def ci95(samples):
    return np.nanpercentile(samples, [2.5, 97.5], axis=0)
