"""Metrics that matter for an imbalanced purchase-intent problem."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, scores, beta: float = 1.0, min_precision: float | None = None) -> float:
    """Pick a decision threshold on out-of-fold scores (never on the test set).

    Maximises F-beta; if ``min_precision`` is set, picks the highest-recall
    threshold that still meets it (typical when every intervention costs money).
    """
    prec, rec, thr = precision_recall_curve(y_true, scores)
    prec, rec = prec[:-1], rec[:-1]
    if min_precision is not None:
        ok = prec >= min_precision
        if ok.any():
            return float(thr[ok][np.argmax(rec[ok])])
    b2 = beta**2
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(prec + rec > 0, (1 + b2) * prec * rec / (b2 * prec + rec), 0.0)
    return float(thr[int(np.argmax(f))])


def summarize(y_true, scores, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "positive_rate": float(pred.mean()),
        "prevalence": float(y_true.mean()),
    }


def bootstrap_ap(y_true, scores, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% bootstrap CI for average precision."""
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], scores[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
