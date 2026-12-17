"""Discrimination metrics used in credit risk: AUC, Gini and KS."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def ks_stat(y: np.ndarray, score: np.ndarray) -> float:
    """Kolmogorov-Smirnov: max distance between the bad and good score CDFs."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def summary(y, p) -> dict[str, float]:
    y = np.asarray(y)
    p = np.asarray(p)
    auc = float(roc_auc_score(y, p))
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y, p)}


def bootstrap_ci(y, p, n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap intervals for AUC, Gini and KS."""
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        rows.append(summary(y[idx], p[idx]))
    out = {}
    for k in ("auc", "gini", "ks"):
        v = np.array([r[k] for r in rows])
        out[k] = (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2)))
    return out


def paired_auc_diff(y, p_a, p_b, n_boot: int = 500, seed: int = 0) -> dict[str, float]:
    """AUC(b) - AUC(a) with a paired bootstrap interval on the same resamples."""
    y = np.asarray(y)
    p_a = np.asarray(p_a)
    p_b = np.asarray(p_b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        d.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    d = np.array(d)
    return {"diff": float(roc_auc_score(y, p_b) - roc_auc_score(y, p_a)),
            "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975))}
