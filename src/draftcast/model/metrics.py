"""Evaluation metrics for probabilistic win predictions (outcome y ∈ {0, 1}, prediction p = P(team A wins)).

Discrimination  — ROC AUC, PR AUC (average precision)
Classification  — accuracy, balanced accuracy, precision, recall, F1 (team A wins), macro F1, MCC, confusion
                  matrix — all at the 0.5 decision threshold
Probabilistic   — log-loss, Brier score (MSE of probabilities), RMSE, MAE
Explained var.  — R² (Efron) = 1 − Brier / Var(y): the coefficient of determination of the probabilities;
                  McFadden pseudo-R² = 1 − LL(model) / LL(base rate)
Calibration     — expected calibration error (10 bins), calibration slope & intercept (logistic recalibration;
                  slope 1 / intercept 0 = perfectly calibrated)

``report`` adds 95% bootstrap confidence intervals (resampling games) for the headline metrics, because held-out
sets of a few hundred games leave several points of uncertainty.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

EPS = 1e-4
CI_METRICS = ("auc", "accuracy", "f1", "logloss", "brier", "r2")


def _point(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p.astype(float), EPS, 1 - EPS)
    y = y.astype(int)
    pred = (p > 0.5).astype(int)
    both = len(set(y)) > 1
    var = float(y.var())
    brier = float(((p - y) ** 2).mean())
    base = float(np.clip(y.mean(), EPS, 1 - EPS))
    ll = float(log_loss(y, p, labels=[0, 1]))
    ll_null = float(-(y * np.log(base) + (1 - y) * np.log(1 - base)).mean())
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    return {
        "n": int(len(y)),
        "auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if both else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if both else None,
        "logloss": ll,
        "brier": brier,
        "rmse": float(np.sqrt(brier)),
        "mae": float(np.abs(p - y).mean()),
        "r2": 1.0 - brier / var if var > 0 else None,
        "mcfadden_r2": 1.0 - ll / ll_null if ll_null > 0 else None,
        "ece": expected_calibration_error(y, p),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "base_rate": float(y.mean()),
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            err += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(err)


def calibration_fit(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    """Slope and intercept of logit(P(y)) = a + b·logit(p)."""
    if len(set(y.astype(int))) < 2:
        return None, None
    z = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1 - EPS)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y.astype(int))
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def report(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0, digits: int = 4) -> dict:
    """All point metrics + calibration fit + 95% bootstrap CIs of the headline metrics."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    out = _point(y, p)
    out["calibration_slope"], out["calibration_intercept"] = calibration_fit(y, p)
    if n_boot and len(y) >= 30:
        rng = np.random.default_rng(seed)
        samples = {k: [] for k in CI_METRICS}
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i].astype(int))) < 2:
                continue
            m = _point(y[i], p[i])
            for k in CI_METRICS:
                if m[k] is not None:
                    samples[k].append(m[k])
        out["ci95"] = {k: [round(float(np.percentile(v, 2.5)), digits), round(float(np.percentile(v, 97.5)), digits)]
                       for k, v in samples.items() if v}
    return _round(out, digits)


def _round(d, digits):
    if isinstance(d, dict):
        return {k: _round(v, digits) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, digits)
    return d
