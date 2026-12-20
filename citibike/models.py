"""Day 2 demand models and validation-only risk-threshold tuning.

* :class:`RidgeDemandModel`: median imputation + standardisation + Ridge, one
  regressor for departures and one for arrivals.
* :class:`HGBDemandModel`: `HistGradientBoostingRegressor` for departures and
  arrivals; with `direct_net_flow=True` a third booster is fitted directly on
  `net_flow` so derived (`arrivals - departures`) and direct net-flow
  predictions can be compared.
* :func:`tune_risk_thresholds`: chooses the predicted-imbalance cut-offs that
  maximise drain / fill F1 on a chronological validation slice.

Departure and arrival predictions are clipped at 0 (counts cannot be
negative). Net flow is never clipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from citibike.metrics import RISK_THRESHOLD, classification_scores, drain_risk, fill_risk

PRED_COLS = ("departures", "arrivals", "net_flow")


def _as_frame(X) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=float))


class _BaseDemandModel:
    direct_net_flow = False

    def _new_regressor(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, X, y_departures, y_arrivals, y_net_flow=None) -> "_BaseDemandModel":
        Xf = _as_frame(X)
        self.feature_names_ = list(Xf.columns)
        if isinstance(self, HGBDemandModel):
            self.all_missing_cols_ = [c for c in Xf.columns if Xf[c].isna().all()]
            Xf = self._fill_all_missing(Xf)
        self.dep_model_ = self._new_regressor().fit(Xf, np.asarray(y_departures, dtype=float))
        self.arr_model_ = self._new_regressor().fit(Xf, np.asarray(y_arrivals, dtype=float))
        if self.direct_net_flow:
            if y_net_flow is None:
                y_net_flow = np.asarray(y_arrivals, dtype=float) - np.asarray(y_departures, dtype=float)
            self.net_model_ = self._new_regressor().fit(Xf, np.asarray(y_net_flow, dtype=float))
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "dep_model_"):
            raise RuntimeError("fit must be called before predict")

    def _fill_all_missing(self, Xf: pd.DataFrame) -> pd.DataFrame:
        cols = getattr(self, "all_missing_cols_", [])
        return Xf.assign(**{c: 0.0 for c in cols}) if cols else Xf

    def predict(self, X) -> pd.DataFrame:
        """Return a DataFrame with `departures`, `arrivals`, `net_flow` predictions."""
        self._check_fitted()
        Xf = self._fill_all_missing(_as_frame(X)[self.feature_names_])
        dep = np.clip(self.dep_model_.predict(Xf), 0.0, None)
        arr = np.clip(self.arr_model_.predict(Xf), 0.0, None)
        net = self.net_model_.predict(Xf) if self.direct_net_flow else arr - dep
        return pd.DataFrame({"departures": dep, "arrivals": arr, "net_flow": net}, index=Xf.index)

    def predict_target(self, X, target: str) -> np.ndarray:
        return self.predict(X)[target].to_numpy()


class RidgeDemandModel(_BaseDemandModel):
    """Median imputation + standard scaling + Ridge for departures and arrivals."""

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _new_regressor(self):
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=self.alpha)),
        ])


class HGBDemandModel(_BaseDemandModel):
    """Histogram gradient boosting for departures and arrivals (NaN-aware).

    A feature column that is entirely missing in the training data (for example
    lat/lon when no station metadata is supplied) carries no information. Some
    scikit-learn versions fail to bin such a column, so it is filled with 0 at
    fit and predict time; partially missing columns keep their NaNs, which the
    booster handles natively.
    """

    name = "hgb"

    def __init__(
        self,
        direct_net_flow: bool = False,
        learning_rate: float = 0.08,
        max_iter: int = 300,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 40,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ):
        self.direct_net_flow = bool(direct_net_flow)
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state

    def _new_regressor(self):
        return HistGradientBoostingRegressor(
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization,
            early_stopping=False,
            random_state=self.random_state,
        )


def tune_risk_thresholds(
    val_true_ratio,
    val_pred_ratio,
    target_threshold: float = RISK_THRESHOLD,
    grid: np.ndarray | None = None,
) -> dict:
    """Pick predicted-ratio cut-offs maximising drain and fill F1 on validation.

    The *true* risk label always uses `target_threshold` (0.20 by default):
    drain when the true ratio <= -target_threshold, fill when >= +target_threshold.
    A predicted flag is `pred_ratio <= -drain_threshold` (drain) or
    `pred_ratio >= fill_threshold` (fill). Candidate cut-offs are scanned on
    `grid` (0.005 .. 0.40 in steps of 0.005 by default). Ties go to the
    candidate closest to `target_threshold`. Call this on validation data only.
    """
    true_r = np.asarray(val_true_ratio, dtype=float)
    pred_r = np.asarray(val_pred_ratio, dtype=float)
    if grid is None:
        grid = np.round(np.arange(0.005, 0.4001, 0.005), 4)
    grid = np.asarray(grid, dtype=float)
    true_drain = drain_risk(true_r, target_threshold)
    true_fill = fill_risk(true_r, target_threshold)

    def best(true_flag, flag_fn):
        scores = []
        for c in grid:
            s = classification_scores(true_flag, flag_fn(pred_r, c))
            scores.append((s["f1"], -abs(c - target_threshold), c, s))
        f1, _, c, s = max(scores, key=lambda x: (x[0], x[1], -x[2]))
        return float(c), s

    drain_thr, drain_s = best(true_drain, drain_risk)
    fill_thr, fill_s = best(true_fill, fill_risk)
    raw_drain = classification_scores(true_drain, drain_risk(pred_r, target_threshold))
    raw_fill = classification_scores(true_fill, fill_risk(pred_r, target_threshold))
    return {
        "target_threshold": float(target_threshold),
        "drain_threshold": drain_thr,
        "fill_threshold": fill_thr,
        "validation": {
            "n": int(len(true_r)),
            "drain_positives": int(true_drain.sum()),
            "fill_positives": int(true_fill.sum()),
            "drain_f1_raw": float(raw_drain["f1"]),
            "fill_f1_raw": float(raw_fill["f1"]),
            "drain_f1_tuned": float(drain_s["f1"]),
            "fill_f1_tuned": float(fill_s["f1"]),
        },
    }

