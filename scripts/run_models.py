#!/usr/bin/env python
"""Evaluate the Day 2 models on the held-out test weeks (same split as Day 1).

Usage:
    python scripts/run_models.py [--summary]

Reads  data/processed/hourly_panel.csv.gz, data/processed/stations.json
Writes results/day2_models.json

Protocol
--------
* Split: chronological, train 2026-10-01..2026-11-16, test 2026-11-17..2026-11-30
  (identical to Day 1).
* Validation for threshold tuning: fit on 2026-10-01..2026-11-09, validate on
  2026-11-10..2026-11-16 (the last 7 days of train). Test is never used.
* Final models: encodings and regressors refitted on the full train split.
* Risk thresholds tuned on validation are then applied unchanged to test.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from citibike import baselines as B  # noqa: E402
from citibike import features as F  # noqa: E402
from citibike import metrics as M  # noqa: E402
from citibike.data import chronological_split, load_panel  # noqa: E402
from citibike.models import HGBDemandModel, RidgeDemandModel, tune_risk_thresholds  # noqa: E402

VAL_START = "2026-11-10 00:00:00"
INNER_TRAIN_END = "2026-11-09 23:00:00"
RAIN_MM = 1.0
PEAK_HOURS = (7, 8, 9, 17, 18, 19)
PERM_REPEATS = 3
PERM_SEED = 42

MODEL_SPECS = {
    "ridge_24h": {"kind": "ridge", "horizon": 24, "direct_net_flow": False},
    "hgb_24h": {"kind": "hgb", "horizon": 24, "direct_net_flow": False},
    "hgb_24h_direct": {"kind": "hgb", "horizon": 24, "direct_net_flow": True},
    "hgb_1h": {"kind": "hgb", "horizon": 1, "direct_net_flow": False},
    "hgb_1h_direct": {"kind": "hgb", "horizon": 1, "direct_net_flow": True},
}


def r(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


def make_model(spec: dict):
    if spec["kind"] == "ridge":
        return RidgeDemandModel()
    return HGBDemandModel(direct_net_flow=spec["direct_net_flow"])


def fit_predict(spec, train, target_frame, panel, stations):
    pipe = F.FeaturePipeline(spec["horizon"], stations).fit(train)
    X_tr = pipe.transform(train, history=panel)
    model = make_model(spec).fit(X_tr, train["departures"], train["arrivals"], train["net_flow"])
    X_tg = pipe.transform(target_frame, history=panel)
    return pipe, model, X_tg, model.predict(X_tg)


def risk_scores(true_ratio, pred_ratio, drain_thr, fill_thr) -> dict:
    out = {}
    for name, true_fn, pred_flag in (
        ("drain_risk", M.drain_risk, M.drain_risk(pred_ratio, drain_thr)),
        ("fill_risk", M.fill_risk, M.fill_risk(pred_ratio, fill_thr)),
    ):
        s = M.classification_scores(true_fn(true_ratio, M.RISK_THRESHOLD), pred_flag)
        out[name] = {k: (r(v) if isinstance(v, float) else v) for k, v in s.items()}
    return out


def evaluate(test: pd.DataFrame, pred: pd.DataFrame, tuned: dict | None = None) -> dict:
    out = {}
    for t in ("departures", "arrivals"):
        out[t] = {"mae": r(M.mae(test[t], pred[t])), "rmse": r(M.rmse(test[t], pred[t])), "wape": r(M.wape(test[t], pred[t]))}
    out["net_flow"] = {"mae": r(M.mae(test["net_flow"], pred["net_flow"])), "rmse": r(M.rmse(test["net_flow"], pred["net_flow"]))}
    true_ratio = M.imbalance_ratio(test["net_flow"], test["capacity"])
    pred_ratio = M.imbalance_ratio(pred["net_flow"], test["capacity"])
    out["imbalance_ratio"] = {"mae": r(M.mae(true_ratio, pred_ratio), 5), "rmse": r(M.rmse(true_ratio, pred_ratio), 5)}
    out["risk_raw"] = risk_scores(true_ratio, pred_ratio, M.RISK_THRESHOLD, M.RISK_THRESHOLD)
    if tuned is not None:
        out["risk_tuned"] = risk_scores(true_ratio, pred_ratio, tuned["drain_threshold"], tuned["fill_threshold"])
    return out


def slice_metrics(test: pd.DataFrame, pred: pd.DataFrame, mask: np.ndarray) -> dict:
    t = test[mask]
    p = pred.loc[t.index]
    true_ratio = M.imbalance_ratio(t["net_flow"], t["capacity"])
    pred_ratio = M.imbalance_ratio(p["net_flow"], t["capacity"])
    return {
        "rows": int(len(t)),
        "mean_departures": r(t["departures"].mean(), 3),
        "dep_mae": r(M.mae(t["departures"], p["departures"])),
        "arr_mae": r(M.mae(t["arrivals"], p["arrivals"])),
        "net_mae": r(M.mae(t["net_flow"], p["net_flow"])),
        "drain_f1_raw": r(M.classification_scores(M.drain_risk(true_ratio), M.drain_risk(pred_ratio))["f1"]),
        "fill_f1_raw": r(M.classification_scores(M.fill_risk(true_ratio), M.fill_risk(pred_ratio))["f1"]),
    }


def slices(test: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    day = test["hour"].dt.normalize()
    dow = test["hour"].dt.day_of_week
    hod = test["hour"].dt.hour
    peak = (dow < 5) & hod.isin(PEAK_HOURS)
    return {
        "week": {
            "normal_week_nov17_22": ((day >= "2026-11-17") & (day <= "2026-11-22")).to_numpy(),
            "thanksgiving_week_nov23_29": ((day >= "2026-11-23") & (day <= "2026-11-29")).to_numpy(),
            "nov30_after_thanksgiving_week": (day == "2026-11-30").to_numpy(),
        },
        "weather": {
            "dry_precip_eq_0": (test["precip_mm"] == 0).to_numpy(),
            "rainy_precip_ge_1": (test["precip_mm"] >= RAIN_MM).to_numpy(),
            "light_precip_between": ((test["precip_mm"] > 0) & (test["precip_mm"] < RAIN_MM)).to_numpy(),
        },
        "commute": {
            "weekday_commute_peak": peak.to_numpy(),
            "off_peak": (~peak).to_numpy(),
        },
    }


class _TargetPredictor(RegressorMixin, BaseEstimator):
    """Adapter so permutation_importance can score one output of a demand model."""

    def __init__(self, model, target: str):
        self.model = model
        self.target = target

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return self.model.predict(X)[self.target].to_numpy()


def permutation_importance(model, X: pd.DataFrame, y: np.ndarray, target: str, top: int = 10) -> list[dict]:
    from sklearn.inspection import permutation_importance as sk_perm

    res = sk_perm(_TargetPredictor(model, target), X, y, scoring="neg_mean_absolute_error",
                  n_repeats=PERM_REPEATS, random_state=PERM_SEED, n_jobs=1)
    order = np.argsort(-res.importances_mean)[:top]
    return [
        {"feature": X.columns[i], "mae_increase_mean": r(res.importances_mean[i]), "mae_increase_std": r(res.importances_std[i])}
        for i in order
    ]


def summarize(results: dict) -> str:
    lines = [f"{'model':<28}{'dep MAE':>9}{'arr MAE':>9}{'net MAE':>9}{'drain F1':>10}{'fill F1':>9}{'drain F1*':>11}{'fill F1*':>10}"]
    rows = [(f"baseline:{k}", v) for k, v in results["baselines"].items()] + list(results["models"].items())
    for name, m in rows:
        raw = m["risk_raw"] if "risk_raw" in m else m["risk"]["0.20"]
        tuned = m.get("risk_tuned")
        lines.append(
            f"{name:<28}{m['departures']['mae']:>9.3f}{m['arrivals']['mae']:>9.3f}{m['net_flow']['mae']:>9.3f}"
            f"{raw['drain_risk']['f1']:>10.3f}{raw['fill_risk']['f1']:>9.3f}"
            f"{(tuned['drain_risk']['f1'] if tuned else float('nan')):>11.3f}{(tuned['fill_risk']['f1'] if tuned else float('nan')):>10.3f}"
        )
    lines.append("(* = risk thresholds tuned on the Nov 10-16 validation slice)")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", action="store_true", help="print a compact comparison table instead of the full JSON")
    args = ap.parse_args(argv)

    t_start = time.time()
    proc = ROOT / "data" / "processed"
    panel = load_panel(proc / "hourly_panel.csv.gz")
    stations = pd.read_json(proc / "stations.json", dtype={"station_id": str})
    train, test = chronological_split(panel)
    h = train["hour"]
    inner = train[h <= pd.Timestamp(INNER_TRAIN_END)]
    val = train[h >= pd.Timestamp(VAL_START)]

    results: dict = {
        "split": {
            "train": {"start": str(train["hour"].min()), "end": str(train["hour"].max()), "rows": int(len(train))},
            "test": {"start": str(test["hour"].min()), "end": str(test["hour"].max()), "rows": int(len(test))},
            "validation_protocol": {
                "inner_train": {"start": str(inner["hour"].min()), "end": str(inner["hour"].max()), "rows": int(len(inner))},
                "validation": {"start": str(val["hour"].min()), "end": str(val["hour"].max()), "rows": int(len(val))},
                "purpose": "risk-threshold tuning only; encodings and models for validation are fitted on inner_train",
            },
        },
        "risk_threshold": M.RISK_THRESHOLD,
        "features": {
            "horizon_24": F.feature_names(24),
            "horizon_1": F.feature_names(1),
            "holidays": F.HOLIDAYS,
            "weather_note": "weather at the target hour is used as a known input (stand-in for a weather forecast)",
        },
    }

    # Day 1 baselines on the same test rows
    results["baselines"] = {}
    base_preds = {}
    for b in B.all_baselines():
        if isinstance(b, B._LagBaseline):
            b.fit(train, history=panel)
        else:
            b.fit(train)
        base_preds[b.name] = b.predict(test)
        results["baselines"][b.name] = evaluate(test, base_preds[b.name])

    results["models"] = {}
    results["threshold_tuning"] = {}
    fitted = {}
    test_preds = {}
    for name, spec in MODEL_SPECS.items():
        # 1) validation pass: fit on inner train, predict validation, tune thresholds
        _, vmodel, _, vpred = fit_predict(spec, inner, val, panel, stations)
        tuned = tune_risk_thresholds(
            M.imbalance_ratio(val["net_flow"], val["capacity"]),
            M.imbalance_ratio(vpred["net_flow"], val["capacity"]),
        )
        # 2) final pass: refit on full train, predict test
        pipe, model, X_test, pred = fit_predict(spec, train, test, panel, stations)
        fitted[name] = (model, X_test)
        test_preds[name] = pred
        m = evaluate(test, pred, tuned)
        m["spec"] = {"horizon_hours": spec["horizon"], "net_flow": "direct" if spec["direct_net_flow"] else "derived (arrivals - departures)",
                     "n_features": len(pipe.feature_names_)}
        m["tuned_thresholds"] = {"drain": tuned["drain_threshold"], "fill": tuned["fill_threshold"]}
        results["models"][name] = m
        results["threshold_tuning"][name] = tuned
        print(f"done {name} ({time.time() - t_start:.0f}s)", file=sys.stderr)

    # best models by test net-flow MAE (direct and derived variants compete separately)
    def best_of(names, table, key=lambda m: m["net_flow"]["mae"]):
        return min(names, key=lambda n: key(table[n]))

    best_base = best_of(list(results["baselines"]), results["baselines"])
    best_24 = best_of(["ridge_24h", "hgb_24h", "hgb_24h_direct"], results["models"])
    best_1 = best_of(["hgb_1h", "hgb_1h_direct"], results["models"])
    results["best"] = {
        "criterion": "lowest test net_flow MAE",
        "baseline": best_base,
        "day_ahead_24h": best_24,
        "hour_ahead_1h": best_1,
        "best_departures_mae": min(results["models"], key=lambda n: results["models"][n]["departures"]["mae"]),
    }

    # slice breakdowns
    preds_for_slices = {best_base: base_preds[best_base], best_24: test_preds[best_24], best_1: test_preds[best_1]}
    sl = slices(test)
    results["slices"] = {"models": list(preds_for_slices), "definitions": {
        "week": "normal week Nov 17-22, Thanksgiving week Nov 23-29, Nov 30 reported separately",
        "weather": "dry: precip_mm == 0; rainy: precip_mm >= 1.0; light: 0 < precip_mm < 1.0",
        "commute": "weekday commute peak: Mon-Fri and hour starting 07-09 or 17-19; off-peak: everything else",
        "risk": "drain/fill F1 at the raw 0.20 predicted-ratio threshold",
    }}
    for group, parts in sl.items():
        results["slices"][group] = {
            sname: {mname: slice_metrics(test, p, mask) for mname, p in preds_for_slices.items()}
            for sname, mask in parts.items()
        }

    # permutation importance on the test set for the best 24h and 1h models
    results["permutation_importance"] = {
        "definition": f"increase in test MAE when one feature is permuted; n_repeats={PERM_REPEATS}, random_state={PERM_SEED}",
    }
    for name in dict.fromkeys([best_24, best_1]):
        model, X_test = fitted[name]
        results["permutation_importance"][name] = {
            "departures": permutation_importance(model, X_test, test["departures"].to_numpy(dtype=float), "departures"),
            "net_flow": permutation_importance(model, X_test, test["net_flow"].to_numpy(dtype=float), "net_flow"),
        }
        print(f"importance {name} ({time.time() - t_start:.0f}s)", file=sys.stderr)

    results["runtime_seconds"] = r(time.time() - t_start, 1)
    out = ROOT / "results" / "day2_models.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    if args.summary:
        print(summarize(results))
    else:
        print(json.dumps({k: results[k] for k in ("best", "models", "slices")}, indent=1))
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()

