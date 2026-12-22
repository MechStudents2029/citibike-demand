"""Export measured Day 1-3 forecasts to compact JSON for the interactive map demo.

The export refits the Day 3 models with the Day 3 protocol (fit on Oct 1 - Nov 9,
calibrate on Nov 10-16, predict Nov 17-30), then cuts short windows out of the
held-out predictions. `reproduction_report` compares the refit with the committed
`results/day3_risk_uncertainty.json`, so the map cannot drift from the published
numbers unnoticed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from citibike import features as F
from citibike import metrics as M
from citibike.data import chronological_split
from citibike.models import HGBDemandModel
from citibike.risk import (
    HGBRiskClassifier,
    PlattCalibrator,
    SplitConformalInterval,
    average_precision,
    brier_score,
    evaluate_intervals,
    hourly_topk_metrics,
)

SCHEMA_VERSION = 1
INNER_TRAIN_END = "2026-11-09 23:00:00"
CALIBRATION_START = "2026-11-10 00:00:00"
ALPHA = 0.10
MAX_K = 50
PROB_DIGITS = 5
VALUE_DIGITS = 2
RISKS = {"drain": "drain_risk", "fill": "fill_risk"}
SERIES_KEYS = (
    "net", "net_pred", "net_lo", "net_hi",
    "dep", "dep_pred", "dep_lo", "dep_hi",
    "p_drain", "p_fill",
)
# Rough service area; used to reject bad coordinates, not to place anything.
NYC_BOUNDS = {"lat": (40.55, 40.92), "lon": (-74.06, -73.70)}


def forecast_test(
    panel: pd.DataFrame,
    stations: pd.DataFrame,
    horizon: int = 1,
    model_kwargs: dict | None = None,
    inner_end: str = INNER_TRAIN_END,
    cal_start: str = CALIBRATION_START,
) -> tuple[pd.DataFrame, dict]:
    """Refit the Day 3 models and return held-out predictions plus conformal quantiles.

    Rows keep the panel order (station, then hour). Added columns are `net_pred`,
    `net_lo`, `net_hi`, `dep_pred`, `dep_lo`, `dep_hi`, `p_drain`, `p_fill`.
    """
    kw = model_kwargs or {}
    train, test = chronological_split(panel)
    inner = train[train["hour"] <= pd.Timestamp(inner_end)]
    cal = train[train["hour"] >= pd.Timestamp(cal_start)]
    pipe = F.FeaturePipeline(horizon, stations).fit(inner)
    x_in, x_cal, x_te = (pipe.transform(d, history=panel) for d in (inner, cal, test))

    reg = HGBDemandModel(direct_net_flow=True, **kw).fit(
        x_in, inner["departures"], inner["arrivals"], inner["net_flow"]
    )
    cal_pred, te_pred = reg.predict(x_cal), reg.predict(x_te)
    out = test.reset_index(drop=True).copy()
    conformal = {}
    for short, target, clip in (("net", "net_flow", None), ("dep", "departures", 0.0)):
        sc = SplitConformalInterval(alpha=ALPHA, scale="capacity").fit(
            cal[target], cal_pred[target], capacity=cal["capacity"]
        )
        lo, hi = sc.predict(te_pred[target], capacity=test["capacity"], clip_lower=clip)
        out[f"{short}_pred"] = te_pred[target].to_numpy()
        out[f"{short}_lo"], out[f"{short}_hi"] = np.asarray(lo), np.asarray(hi)
        conformal[short] = {"q": sc.q_, "n_cal": sc.n_cal_, "clip_lower": clip}

    clf = HGBRiskClassifier(threshold=M.RISK_THRESHOLD, **kw).fit_from_imbalance(
        x_in, M.imbalance_ratio(inner["net_flow"], inner["capacity"])
    )
    cal_ratio = M.imbalance_ratio(cal["net_flow"], cal["capacity"])
    cal_prob, te_prob = clf.predict_proba(x_cal), clf.predict_proba(x_te)
    for risk, label in (("drain", M.drain_risk(cal_ratio)), ("fill", M.fill_risk(cal_ratio))):
        platt = PlattCalibrator().fit(cal_prob[f"{risk}_prob"], label)
        out[f"p_{risk}"] = platt.predict_proba(te_prob[f"{risk}_prob"])
    return out, conformal


def risk_labels(pred: pd.DataFrame) -> dict[str, np.ndarray]:
    ratio = M.imbalance_ratio(pred["net_flow"], pred["capacity"])
    return {"drain": np.asarray(M.drain_risk(ratio)), "fill": np.asarray(M.fill_risk(ratio))}


def topk_curve(pred: pd.DataFrame, max_k: int = MAX_K) -> dict:
    """Mean hourly Precision@K / Recall@K / hit rate for K = 1..max_k, for both risks."""
    labels = risk_labels(pred)
    ks = tuple(range(1, max_k + 1))
    out = {}
    for risk, y in labels.items():
        res = hourly_topk_metrics(pred["hour"].to_numpy(), y, pred[f"p_{risk}"].to_numpy(), ks=ks)
        by_k = [res["by_k"][str(k)] for k in ks]
        out[risk] = {
            "n_hours": res["n_hours"],
            "n_active_hours": res["n_active_hours"],
            "precision": [_num(b["precision_at_k"], 4) for b in by_k],
            "precision_active": [_num(b["precision_at_k_active"], 4) for b in by_k],
            "recall": [_num(b["recall_at_k"], 4) for b in by_k],
            "hit_rate": [_num(b["hit_rate_at_k"], 4) for b in by_k],
        }
    return out


def reproduction_report(pred: pd.DataFrame, day3: dict, horizon: int = 1) -> list[dict]:
    """Refit metrics next to the committed Day 3 metrics for the same model."""
    labels = risk_labels(pred)
    curve = topk_curve(pred)
    rows = []

    def add(name, refit, published):
        rows.append({"metric": name, "refit": float(refit), "published": float(published)})

    conf = day3["conformal_intervals"][f"hgb_{horizon}h_direct"]
    for short, target in (("net", "net_flow"), ("dep", "departures")):
        pub = conf[target]["90pct"]["capacity"]["overall"]
        ev = evaluate_intervals(pred[target], pred[f"{short}_lo"], pred[f"{short}_hi"], alpha=ALPHA)
        add(f"{target}.coverage", ev["coverage"], pub["coverage"])
        add(f"{target}.mean_width", ev["mean_width"], pub["mean_width"])
    clf = day3["risk_classification"][f"hgb_{horizon}h_clf_platt"]
    for risk, key in RISKS.items():
        pub, p, y = clf[key], pred[f"p_{risk}"].to_numpy(), labels[risk]
        add(f"{key}.pr_auc", average_precision(y, p), pub["pr_auc"])
        add(f"{key}.brier", brier_score(y, p), pub["brier"])
        for k in ("5", "10", "20"):
            add(f"{key}.precision_at_{k}", curve[risk]["precision"][int(k) - 1], pub["topk"]["by_k"][k]["precision_at_k"])
            add(f"{key}.recall_at_{k}", curve[risk]["recall"][int(k) - 1], pub["topk"]["by_k"][k]["recall_at_k"])
    return rows


def assert_reproduces(rows: list[dict], tol: float = 0.002) -> None:
    bad = [r for r in rows if abs(r["refit"] - r["published"]) > tol * max(1.0, abs(r["published"]))]
    if bad:
        raise ValueError(f"refit does not reproduce the published Day 3 metrics: {bad}")


def build_window(pred: pd.DataFrame, weather: pd.DataFrame, station_ids: list[str], start: str, hours: int, **meta) -> dict:
    """Cut one contiguous window into station-major arrays (stations x hours)."""
    idx = pd.date_range(pd.Timestamp(start), periods=hours, freq="h")
    part = pred[pred["hour"].isin(idx)]
    cols = {
        "net": ("net_flow", 0), "dep": ("departures", 0),
        "p_drain": ("p_drain", PROB_DIGITS), "p_fill": ("p_fill", PROB_DIGITS),
        **{k: (k, VALUE_DIGITS) for k in ("net_pred", "net_lo", "net_hi", "dep_pred", "dep_lo", "dep_hi")},
    }
    series = {}
    for key in SERIES_KEYS:
        col, nd = cols[key]
        grid = part.pivot(index="station_id", columns="hour", values=col).reindex(index=station_ids, columns=idx)
        if grid.isna().any().any():
            raise ValueError(f"window {start} has missing values in {col}")
        series[key] = [[_num(v, nd) for v in row] for row in grid.to_numpy(dtype=float)]
    wx = weather.drop_duplicates("hour").set_index("hour").reindex(idx)
    return {
        **meta,
        "start": str(idx[0]), "end": str(idx[-1]), "n_hours": hours,
        "hours": [t.strftime("%Y-%m-%dT%H:00") for t in idx],
        "weather": {k: [_num(v, 1) for v in wx[k]] for k in ("temp_c", "precip_mm", "wind_kmh")},
        "topk": topk_curve(part),
        "series": series,
    }


def summary_metrics(day2: dict, day3: dict) -> dict:
    """The subset of committed Day 1-3 results shown in the model card, copied unchanged."""
    points = [
        {"id": f"baseline_{k}", "day": 1, **_point(v)} for k, v in day2["baselines"].items()
    ] + [{"id": k, "day": 2, **_point(v)} for k, v in day2["models"].items()]
    risk = []
    for name, m in day3["risk_classification"].items():
        row = {"id": name}
        for short, key in RISKS.items():
            x = m[key]
            row[short] = {
                **{k: x[k] for k in ("pr_auc", "roc_auc", "brier", "ece", "f1_tuned")},
                "p10": x["topk"]["by_k"]["10"]["precision_at_k"],
                "r10": x["topk"]["by_k"]["10"]["recall_at_k"],
            }
        risk.append(row)
    clf = day3["risk_classification"]
    reliability = {
        short: {v: clf[f"hgb_1h_clf_{v}"][key]["ece_bins"] for v in ("raw", "platt", "isotonic")}
        for short, key in RISKS.items()
    }
    conformal = {
        target: {
            scale: {
                "q": c["q"], "n_cal": c["n_cal"], "overall": c["overall"], "slices": c["slices"],
            }
            for scale, c in day3["conformal_intervals"]["hgb_1h_direct"][target]["90pct"].items()
        }
        for target in ("net_flow", "departures")
    }
    return {
        "split": day3["split"], "base_rates": day3["test_base_rates"],
        "point_models": points, "risk_models": risk,
        "reliability_1h": reliability, "conformal_90_1h": conformal,
    }


def _point(m: dict) -> dict:
    return {"dep_mae": m["departures"]["mae"], "arr_mae": m["arrivals"]["mae"], "net_mae": m["net_flow"]["mae"]}


def _num(v, nd: int):
    v = float(v)
    if not math.isfinite(v):
        return None
    return int(round(v)) if nd == 0 else round(v, nd) + 0.0


def validate_window(win: dict, n_stations: int) -> None:
    """Raise ValueError when a window breaks a schema or numeric invariant."""
    n = win["n_hours"]
    if len(win["hours"]) != n or any(len(v) != n for v in win["weather"].values()):
        raise ValueError("hour axis length mismatch")
    arr = {}
    for key in SERIES_KEYS:
        a = np.asarray(win["series"][key], dtype=float)
        if a.shape != (n_stations, n):
            raise ValueError(f"{key} has shape {a.shape}, expected {(n_stations, n)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{key} has non-finite values")
        arr[key] = a
    for t in ("net", "dep"):
        if not ((arr[f"{t}_lo"] <= arr[f"{t}_pred"]) & (arr[f"{t}_pred"] <= arr[f"{t}_hi"])).all():
            raise ValueError(f"{t} interval does not contain its prediction")
    for k in ("dep", "dep_pred", "dep_lo"):
        if (arr[k] < 0).any():
            raise ValueError(f"{k} is negative")
    for k in ("p_drain", "p_fill"):
        if ((arr[k] < 0) | (arr[k] > 1)).any():
            raise ValueError(f"{k} is outside [0, 1]")


def validate_stations(stations: list[dict]) -> None:
    if not stations:
        raise ValueError("no stations")
    if len({s["id"] for s in stations}) != len(stations):
        raise ValueError("duplicate station ids")
    for s in stations:
        for axis, (lo, hi) in NYC_BOUNDS.items():
            if not lo <= s[axis] <= hi:
                raise ValueError(f"{s['id']} {axis}={s[axis]} is outside NYC")
        if s["capacity"] <= 0:
            raise ValueError(f"{s['id']} has no capacity")
