"""Day 3 probabilistic risk classification, calibration, top-K dispatch and conformal intervals.

* :class:`HGBRiskClassifier`: two `HistGradientBoostingClassifier` models predicting
  hourly station `drain_risk` and `fill_risk` probabilities (at the 0.20 imbalance
  threshold by default), with all-missing feature handling matching
  :class:`citibike.models.HGBDemandModel`.
* :class:`PlattCalibrator` and :class:`IsotonicCalibrator`: post-hoc probability
  calibrators fitted strictly on a chronological validation split.
* :func:`tune_probability_threshold`: validation-only probability cut-off maximising F1.
* Probabilistic & dispatch metrics: :func:`average_precision`, :func:`roc_auc`,
  :func:`brier_score`, :func:`expected_calibration_error`, and
  :func:`hourly_topk_metrics`.
* :class:`SplitConformalInterval` & :func:`evaluate_intervals`: finite-sample
  distribution-free prediction intervals with global or capacity-scaled
  nonconformity scores.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from citibike.metrics import RISK_THRESHOLD, classification_scores, drain_risk, fill_risk


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=float))


class _ConstantBinaryClassifier:
    """Fallback when a training target contains only one class."""

    def __init__(self, prob: float):
        self.prob = float(np.clip(prob, 0.0, 1.0))

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        p1 = np.full(n, self.prob, dtype=float)
        return np.column_stack([1.0 - p1, p1])


class HGBRiskClassifier:
    """Histogram gradient boosting classifiers for hourly drain and fill risk.

    Handles all-missing feature columns (e.g. lat/lon when station metadata is
    omitted) by filling them with 0.0 at fit and predict time, matching
    :class:`citibike.models.HGBDemandModel`. Partially missing columns keep their
    NaNs, which the booster handles natively.
    """

    name = "hgb_risk"

    def __init__(
        self,
        threshold: float = RISK_THRESHOLD,
        learning_rate: float = 0.06,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 40,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ):
        self.threshold = float(threshold)
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def _new_classifier(self):
        return HistGradientBoostingClassifier(
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
            random_state=self.random_state,
        )

    def _fill_all_missing(self, Xf: pd.DataFrame) -> pd.DataFrame:
        cols = getattr(self, "all_missing_cols_", [])
        return Xf.assign(**{c: 0.0 for c in cols}) if cols else Xf

    def _fit_one(self, Xf: pd.DataFrame, y: np.ndarray):
        y_int = np.asarray(y, dtype=bool).astype(int)
        if len(y_int) == 0:
            raise ValueError("cannot fit on empty data")
        uniq = np.unique(y_int)
        if len(uniq) < 2:
            return _ConstantBinaryClassifier(float(uniq[0]))
        return self._new_classifier().fit(Xf, y_int)

    def fit(self, X, y_drain, y_fill) -> "HGBRiskClassifier":
        """Fit separate drain-risk and fill-risk classifiers on binary labels."""
        Xf = _as_frame(X)
        self.feature_names_ = list(Xf.columns)
        self.all_missing_cols_ = [c for c in Xf.columns if Xf[c].isna().all()]
        Xf = self._fill_all_missing(Xf)
        self.drain_model_ = self._fit_one(Xf, y_drain)
        self.fill_model_ = self._fit_one(Xf, y_fill)
        return self

    def fit_from_imbalance(self, X, imbalance_ratio) -> "HGBRiskClassifier":
        """Convenience wrapper deriving binary risk labels at `self.threshold`."""
        ratio = np.asarray(imbalance_ratio, dtype=float)
        return self.fit(X, drain_risk(ratio, self.threshold), fill_risk(ratio, self.threshold))

    def _check_fitted(self) -> None:
        if not hasattr(self, "drain_model_"):
            raise RuntimeError("fit must be called before predict_proba")

    def predict_proba(self, X) -> pd.DataFrame:
        """Return a DataFrame with `drain_prob` and `fill_prob` in [0, 1]."""
        self._check_fitted()
        Xf = self._fill_all_missing(_as_frame(X)[self.feature_names_])
        p_drain = np.clip(self.drain_model_.predict_proba(Xf)[:, 1], 0.0, 1.0)
        p_fill = np.clip(self.fill_model_.predict_proba(Xf)[:, 1], 0.0, 1.0)
        return pd.DataFrame({"drain_prob": p_drain, "fill_prob": p_fill}, index=Xf.index)


class PlattCalibrator:
    """Post-hoc Platt scaling: logistic regression on the clipped logit of raw probabilities."""

    def __init__(self, eps: float = 1e-6, C: float = 1.0):
        self.eps = float(eps)
        self.C = float(C)

    def _logit(self, probs) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probs, y_true) -> "PlattCalibrator":
        p = np.asarray(probs, dtype=float)
        y = np.asarray(y_true, dtype=bool).astype(int)
        valid = np.isfinite(p)
        p, y = p[valid], y[valid]
        self.constant_prob_: float | None = None
        if len(y) == 0:
            self.constant_prob_ = 0.0
            return self
        if len(np.unique(y)) < 2:
            self.constant_prob_ = float(y[0])
            return self
        kwargs = {"solver": "lbfgs"}
        if self.C != 1.0:
            kwargs["C"] = self.C
        self.model_ = LogisticRegression(**kwargs).fit(self._logit(p), y)
        return self

    def predict_proba(self, probs) -> np.ndarray:
        if not hasattr(self, "constant_prob_"):
            raise RuntimeError("fit must be called before predict_proba")
        p = np.asarray(probs, dtype=float)
        if self.constant_prob_ is not None:
            return np.full(len(p), self.constant_prob_, dtype=float)
        return np.clip(self.model_.predict_proba(self._logit(p))[:, 1], 0.0, 1.0)


class IsotonicCalibrator:
    """Post-hoc isotonic regression calibration clipped to [0, 1]."""

    def fit(self, probs, y_true) -> "IsotonicCalibrator":
        p = np.asarray(probs, dtype=float)
        y = np.asarray(y_true, dtype=bool).astype(float)
        valid = np.isfinite(p)
        p, y = p[valid], y[valid]
        self.constant_prob_: float | None = None
        if len(y) == 0:
            self.constant_prob_ = 0.0
            return self
        if len(np.unique(y)) < 2 or len(np.unique(p)) < 2:
            self.constant_prob_ = float(np.mean(y))
            return self
        self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def predict_proba(self, probs) -> np.ndarray:
        if not hasattr(self, "constant_prob_"):
            raise RuntimeError("fit must be called before predict_proba")
        p = np.asarray(probs, dtype=float)
        if self.constant_prob_ is not None:
            return np.full(len(p), self.constant_prob_, dtype=float)
        p_clean = np.clip(np.where(np.isfinite(p), p, 0.0), 0.0, 1.0)
        return np.clip(np.asarray(self.model_.predict(p_clean), dtype=float), 0.0, 1.0)


def tune_probability_threshold(
    y_true,
    probs,
    grid: np.ndarray | None = None,
) -> dict:
    """Choose a probability cut-off maximising F1 on validation data.

    Ties break towards 0.50, then lower threshold. Call on validation only.
    """
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=float)
    if grid is None:
        grid = np.round(np.arange(0.01, 0.991, 0.01), 4)
    grid = np.asarray(grid, dtype=float)
    best_key = None
    best_thr = 0.50
    best_s = None
    for thr in grid:
        s = classification_scores(y, p >= thr)
        key = (s["f1"], -abs(float(thr) - 0.50), -float(thr))
        if best_key is None or key > best_key:
            best_key = key
            best_thr = float(thr)
            best_s = s
    at_050 = classification_scores(y, p >= 0.50)
    return {
        "threshold": best_thr,
        "f1_at_050": float(at_050["f1"]),
        "f1_tuned": float(best_s["f1"]),
        "precision_tuned": float(best_s["precision"]),
        "recall_tuned": float(best_s["recall"]),
        "positives": int(np.sum(y)),
        "n": int(len(y)),
    }


def average_precision(y_true, scores) -> float:
    """Area under the precision-recall curve (AP). NaN if empty or no positives."""
    y = np.asarray(y_true, dtype=bool).astype(int)
    s = np.asarray(scores, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if len(y) == 0 or y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, s))


def roc_auc(y_true, scores) -> float:
    """Area under the ROC curve. NaN if empty or only one class is present."""
    y = np.asarray(y_true, dtype=bool).astype(int)
    s = np.asarray(scores, dtype=float)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def brier_score(y_true, probs) -> float:
    """Mean squared error between predicted probabilities and binary labels."""
    y = np.asarray(y_true, dtype=bool).astype(float)
    p = np.asarray(probs, dtype=float)
    valid = np.isfinite(p)
    y, p = y[valid], p[valid]
    if len(y) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true, probs, n_bins: int = 10) -> dict:
    """Uniform-bin Expected Calibration Error (ECE) and per-bin reliability stats."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y = np.asarray(y_true, dtype=bool).astype(float)
    p = np.asarray(probs, dtype=float)
    valid = np.isfinite(p)
    y, p = y[valid], np.clip(p[valid], 0.0, 1.0)
    n = len(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            gap = abs(acc - conf)
            ece += (cnt / n) * gap
        else:
            conf, acc, gap = float("nan"), float("nan"), float("nan")
        bins.append({
            "bin_lower": lo,
            "bin_upper": hi,
            "count": cnt,
            "mean_pred": conf,
            "empirical_rate": acc,
            "abs_gap": gap,
        })
    return {
        "ece": float(ece) if n > 0 else float("nan"),
        "n": int(n),
        "n_bins": int(n_bins),
        "bins": bins,
    }


def hourly_topk_metrics(
    hours,
    y_true,
    scores,
    ks: Iterable[int] = (5, 10, 20),
) -> dict:
    """Operational hourly rebalancing dispatch ranking metrics.

    For each unique hour, stations are ranked by descending predicted risk score
    (NaN scores placed last). Across hours:
    * `precision_at_k`: mean fraction of top-K stations that are true risk events
      (averaged over all hours).
    * `precision_at_k_active`: same precision averaged only over active hours
      (hours with >= 1 true risk event).
    * `recall_at_k`: mean fraction of true risk events captured in the top-K
      (averaged over active hours).
    * `hit_rate_at_k`: fraction of active hours where the top-K contains at
      least one true risk event.
    """
    ks_tuple = tuple(int(k) for k in ks)
    for k in ks_tuple:
        if k < 1:
            raise ValueError("all k in ks must be >= 1")
    h = np.asarray(hours)
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if not (len(h) == len(y) == len(s)):
        raise ValueError("hours, y_true, and scores must have equal length")

    if len(h) == 0:
        return {
            "n_hours": 0,
            "n_active_hours": 0,
            "active_hour_rate": float("nan"),
            "by_k": {
                str(k): {
                    "precision_at_k": float("nan"),
                    "precision_at_k_active": float("nan"),
                    "recall_at_k": float("nan"),
                    "hit_rate_at_k": float("nan"),
                }
                for k in ks_tuple
            },
        }

    # Group row indices by hour deterministically
    df = pd.DataFrame({"hour": h, "y": y, "s": s})
    n_hours = 0
    n_active = 0
    prec_all = {k: [] for k in ks_tuple}
    prec_act = {k: [] for k in ks_tuple}
    rec_act = {k: [] for k in ks_tuple}
    hit_act = {k: [] for k in ks_tuple}

    for _, grp in df.groupby("hour", sort=True):
        n_hours += 1
        sc = grp["s"].to_numpy(dtype=float)
        yt = grp["y"].to_numpy(dtype=bool)
        # Put NaNs last by mapping them to -inf
        sc_sort = np.where(np.isfinite(sc), sc, -np.inf)
        order = np.argsort(-sc_sort, kind="mergesort")
        y_sorted = yt[order]
        total_pos = int(y_sorted.sum())
        n_st = len(y_sorted)
        if total_pos > 0:
            n_active += 1
        for k in ks_tuple:
            kk = min(k, n_st)
            hits = int(y_sorted[:kk].sum())
            p_k = hits / kk
            prec_all[k].append(p_k)
            if total_pos > 0:
                prec_act[k].append(p_k)
                rec_act[k].append(hits / total_pos)
                hit_act[k].append(1.0 if hits > 0 else 0.0)

    by_k = {}
    for k in ks_tuple:
        by_k[str(k)] = {
            "precision_at_k": float(np.mean(prec_all[k])) if n_hours else float("nan"),
            "precision_at_k_active": float(np.mean(prec_act[k])) if n_active else float("nan"),
            "recall_at_k": float(np.mean(rec_act[k])) if n_active else float("nan"),
            "hit_rate_at_k": float(np.mean(hit_act[k])) if n_active else float("nan"),
        }

    return {
        "n_hours": int(n_hours),
        "n_active_hours": int(n_active),
        "active_hour_rate": float(n_active / n_hours) if n_hours else float("nan"),
        "by_k": by_k,
    }


class SplitConformalInterval:
    """Distribution-free split-conformal prediction intervals.

    Supports two nonconformity scores on a held-out calibration split:
    * `scale="global"`:   `s_i = |y_i - yhat_i|` (constant interval half-width)
    * `scale="capacity"`: `s_i = |y_i - yhat_i| / capacity_i` (interval width
      scales linearly with station dock capacity)

    Uses the exact finite-sample conformal quantile: the `ceil((n + 1) * (1 - alpha))`-th
    order statistic of the `n` calibration scores (capped at the maximum score
    when `ceil((n + 1) * (1 - alpha)) > n`).
    """

    def __init__(self, alpha: float = 0.10, scale: str = "global", min_capacity: float = 1.0):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1")
        if scale not in ("global", "capacity"):
            raise ValueError("scale must be 'global' or 'capacity'")
        if min_capacity <= 0:
            raise ValueError("min_capacity must be positive")
        self.alpha = float(alpha)
        self.scale = scale
        self.min_capacity = float(min_capacity)

    def _safe_capacity(self, capacity, fallback: float) -> np.ndarray:
        c = np.asarray(capacity, dtype=float)
        bad = ~np.isfinite(c) | (c < self.min_capacity)
        return np.where(bad, fallback, c)

    def fit(self, y_true, y_pred, capacity=None) -> "SplitConformalInterval":
        y = np.asarray(y_true, dtype=float)
        yhat = np.asarray(y_pred, dtype=float)
        if len(y) != len(yhat):
            raise ValueError("y_true and y_pred must have equal length")
        resid = np.abs(y - yhat)
        if self.scale == "capacity":
            if capacity is None:
                raise ValueError("capacity is required when scale='capacity'")
            c_raw = np.asarray(capacity, dtype=float)
            if len(c_raw) != len(y):
                raise ValueError("capacity must have the same length as y_true")
            good_c = c_raw[np.isfinite(c_raw) & (c_raw >= self.min_capacity)]
            self.fallback_capacity_ = float(np.median(good_c)) if len(good_c) > 0 else self.min_capacity
            c_safe = self._safe_capacity(c_raw, self.fallback_capacity_)
            scores = resid / c_safe
        else:
            self.fallback_capacity_ = 1.0
            scores = resid

        scores = scores[np.isfinite(scores)]
        n = len(scores)
        if n == 0:
            raise ValueError("no finite calibration scores available")
        order_idx = min(math.ceil((n + 1) * (1.0 - self.alpha)) - 1, n - 1)
        self.n_cal_ = int(n)
        self.quantile_level_ = float(min(math.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0))
        self.q_ = float(np.sort(scores)[order_idx])
        return self

    def predict(
        self,
        y_pred,
        capacity=None,
        clip_lower: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(lower, upper)` arrays for the given point predictions."""
        if not hasattr(self, "q_"):
            raise RuntimeError("fit must be called before predict")
        yhat = np.asarray(y_pred, dtype=float)
        if self.scale == "capacity":
            if capacity is None:
                raise ValueError("capacity is required when scale='capacity'")
            c_safe = self._safe_capacity(capacity, self.fallback_capacity_)
            if len(c_safe) != len(yhat):
                raise ValueError("capacity must have the same length as y_pred")
            half = self.q_ * c_safe
        else:
            half = np.full(len(yhat), self.q_, dtype=float)
        lower = yhat - half
        if clip_lower is not None:
            lower = np.maximum(lower, float(clip_lower))
        upper = yhat + half
        return lower, upper


def evaluate_intervals(y_true, lower, upper, alpha: float | None = None) -> dict:
    """Empirical coverage and width summary for prediction intervals."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    valid = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    y, lo, hi = y[valid], lo[valid], hi[valid]
    n = len(y)
    if n == 0:
        out = {"coverage": float("nan"), "mean_width": float("nan"), "median_width": float("nan"), "n": 0}
    else:
        covered = (y >= lo) & (y <= hi)
        widths = hi - lo
        out = {
            "coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(widths)),
            "median_width": float(np.median(widths)),
            "n": int(n),
        }
    if alpha is not None:
        nominal = 1.0 - float(alpha)
        out["nominal_coverage"] = nominal
        out["coverage_gap"] = float(out["coverage"] - nominal) if n > 0 else float("nan")
    return out
