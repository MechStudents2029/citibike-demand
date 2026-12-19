"""Forecast metrics and capacity-normalized dock-imbalance risk flags."""

from __future__ import annotations

import numpy as np
import pandas as pd

RISK_THRESHOLD = 0.20


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def mae(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.abs(y - p)))


def rmse(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: sum|y - p| / sum|y| (NaN if sum|y| == 0)."""
    y, p = _arr(y_true), _arr(y_pred)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / denom) if denom > 0 else float("nan")


def imbalance_ratio(net_flow, capacity):
    """net_flow / capacity. Zero or missing capacity gives NaN (undefined)."""
    nf = pd.Series(_arr(net_flow))
    cap = pd.Series(_arr(capacity)).where(lambda c: c > 0)
    out = nf / cap
    if np.isscalar(net_flow) and np.isscalar(capacity):
        return float(out.iloc[0])
    return out.to_numpy()


def drain_risk(ratio, threshold: float = RISK_THRESHOLD) -> np.ndarray:
    """True where the station loses >= threshold of its capacity in the hour."""
    r = _arr(ratio)
    return (r <= -threshold) & ~np.isnan(r)


def fill_risk(ratio, threshold: float = RISK_THRESHOLD) -> np.ndarray:
    """True where the station gains >= threshold of its capacity in the hour."""
    r = _arr(ratio)
    return (r >= threshold) & ~np.isnan(r)


def classification_scores(y_true, y_pred) -> dict:
    """Precision, recall, F1, base rate and confusion counts for a boolean flag."""
    t = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "base_rate": float(np.mean(t)) if len(t) else float("nan"),
        "positives": int(np.sum(t)),
        "predicted_positives": int(np.sum(p)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(t)),
    }
