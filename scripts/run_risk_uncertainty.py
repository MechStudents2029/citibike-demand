#!/usr/bin/env python
"""Day 3: probabilistic risk classification, calibration, top-K dispatch and split-conformal intervals.

Usage:
    python scripts/run_risk_uncertainty.py

Reads  data/processed/hourly_panel.csv.gz, data/processed/stations.json
Writes results/day3_risk_uncertainty.json

Protocol (strictly leak-free, same chronological boundaries as Days 1-2)
------------------------------------------------------------------------
* Inner train:  2026-10-01 .. 2026-11-09  (fit feature pipelines, regressors & risk classifiers)
* Calibration:  2026-11-10 .. 2026-11-16  (fit Platt/isotonic calibrators, tune thresholds,
                                           compute split-conformal quantiles)
* Held-out test: 2026-11-17 .. 2026-11-30 (evaluate everything untouched)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from citibike import baselines as B  # noqa: E402
from citibike import features as F  # noqa: E402
from citibike import metrics as M  # noqa: E402
from citibike.data import chronological_split, load_panel  # noqa: E402
from citibike.models import HGBDemandModel, tune_risk_thresholds  # noqa: E402
from citibike.risk import (  # noqa: E402
    HGBRiskClassifier,
    IsotonicCalibrator,
    PlattCalibrator,
    SplitConformalInterval,
    average_precision,
    brier_score,
    evaluate_intervals,
    expected_calibration_error,
    hourly_topk_metrics,
    roc_auc,
    tune_probability_threshold,
)

INNER_TRAIN_END = "2026-11-09 23:00:00"
VAL_START = "2026-11-10 00:00:00"
RAIN_MM = 1.0
PEAK_HOURS = (7, 8, 9, 17, 18, 19)
TOPK_KS = (5, 10, 20)
CONFORMAL_ALPHAS = (0.20, 0.10)  # 80% and 90% nominal coverage


def r(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, nd)


def round_dict(d: dict, nd: int = 4) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = round_dict(v, nd)
        elif isinstance(v, list):
            out[k] = [round_dict(x, nd) if isinstance(x, dict) else (r(x, nd) if isinstance(x, float) else x) for x in v]
        elif isinstance(v, float):
            out[k] = r(v, nd)
        else:
            out[k] = v
    return out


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


def eval_score_target(
    hours: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    pred_flag: np.ndarray,
    threshold_used: float,
    is_probability: bool,
    val_f1: float | None = None,
) -> dict:
    cls = M.classification_scores(y_true, pred_flag)
    topk = hourly_topk_metrics(hours, y_true, scores, ks=TOPK_KS)
    out = {
        "pr_auc": r(average_precision(y_true, scores)),
        "roc_auc": r(roc_auc(y_true, scores)),
        "brier": r(brier_score(y_true, scores), 5) if is_probability else None,
        "ece": None,
        "tuned_threshold": r(threshold_used, 4),
        "val_f1_tuned": r(val_f1, 4) if val_f1 is not None else None,
        "f1_tuned": r(cls["f1"]),
        "precision_tuned": r(cls["precision"]),
        "recall_tuned": r(cls["recall"]),
        "base_rate": r(cls["base_rate"], 5),
        "positives": cls["positives"],
        "predicted_positives": cls["predicted_positives"],
        "topk": round_dict(topk, 4),
    }
    if is_probability:
        ece_res = expected_calibration_error(y_true, scores, n_bins=10)
        out["ece"] = r(ece_res["ece"], 5)
        out["ece_bins"] = round_dict({"bins": ece_res["bins"]}, 5)["bins"]
    return out


def eval_regression_risk(
    val_hours, val_ratio, val_pred_ratio,
    test_hours, test_ratio, test_pred_ratio,
) -> dict:
    tuned = tune_risk_thresholds(val_ratio, val_pred_ratio)
    y_drain = M.drain_risk(test_ratio)
    y_fill = M.fill_risk(test_ratio)
    return {
        "drain_risk": eval_score_target(
            test_hours, y_drain, -test_pred_ratio,
            M.drain_risk(test_pred_ratio, tuned["drain_threshold"]),
            tuned["drain_threshold"],
            is_probability=False,
            val_f1=tuned["validation"]["drain_f1_tuned"],
        ),
        "fill_risk": eval_score_target(
            test_hours, y_fill, test_pred_ratio,
            M.fill_risk(test_pred_ratio, tuned["fill_threshold"]),
            tuned["fill_threshold"],
            is_probability=False,
            val_f1=tuned["validation"]["fill_f1_tuned"],
        ),
    }


def eval_classifier_variants(
    val_ratio, val_probs: pd.DataFrame,
    test_hours, test_ratio, test_probs: pd.DataFrame,
) -> dict[str, dict]:
    y_val = {"drain_risk": M.drain_risk(val_ratio), "fill_risk": M.fill_risk(val_ratio)}
    y_test = {"drain_risk": M.drain_risk(test_ratio), "fill_risk": M.fill_risk(test_ratio)}
    col_map = {"drain_risk": "drain_prob", "fill_risk": "fill_prob"}

    variants = {"raw": {}, "platt": {}, "isotonic": {}}
    for risk_name, col in col_map.items():
        vp_raw = val_probs[col].to_numpy(dtype=float)
        tp_raw = test_probs[col].to_numpy(dtype=float)

        platt = PlattCalibrator().fit(vp_raw, y_val[risk_name])
        iso = IsotonicCalibrator().fit(vp_raw, y_val[risk_name])

        vp_map = {
            "raw": vp_raw,
            "platt": platt.predict_proba(vp_raw),
            "isotonic": iso.predict_proba(vp_raw),
        }
        tp_map = {
            "raw": tp_raw,
            "platt": platt.predict_proba(tp_raw),
            "isotonic": iso.predict_proba(tp_raw),
        }
        for vname in ("raw", "platt", "isotonic"):
            tuned = tune_probability_threshold(y_val[risk_name], vp_map[vname])
            thr = tuned["threshold"]
            variants[vname][risk_name] = eval_score_target(
                test_hours,
                y_test[risk_name],
                tp_map[vname],
                tp_map[vname] >= thr,
                thr,
                is_probability=True,
                val_f1=tuned["f1_tuned"],
            )
    return variants


def eval_conformal_for_model(
    val: pd.DataFrame,
    val_pred: pd.DataFrame,
    test: pd.DataFrame,
    test_pred: pd.DataFrame,
    test_slices: dict[str, dict[str, np.ndarray]],
) -> dict:
    out = {}
    val_cap = val["capacity"].to_numpy(dtype=float)
    test_cap = test["capacity"].to_numpy(dtype=float)

    for target, clip_lower in (("net_flow", None), ("departures", 0.0)):
        y_val = val[target].to_numpy(dtype=float)
        yhat_val = val_pred[target].to_numpy(dtype=float)
        y_test = test[target].to_numpy(dtype=float)
        yhat_test = test_pred[target].to_numpy(dtype=float)
        out[target] = {}
        for alpha in CONFORMAL_ALPHAS:
            cov_key = f"{int(round((1.0 - alpha) * 100))}pct"
            out[target][cov_key] = {}
            for scale in ("global", "capacity"):
                sc = SplitConformalInterval(alpha=alpha, scale=scale).fit(
                    y_val, yhat_val, capacity=val_cap if scale == "capacity" else None
                )
                lo, hi = sc.predict(
                    yhat_test,
                    capacity=test_cap if scale == "capacity" else None,
                    clip_lower=clip_lower,
                )
                overall = evaluate_intervals(y_test, lo, hi, alpha=alpha)
                sl_res = {}
                for group, parts in test_slices.items():
                    sl_res[group] = {}
                    for sname, mask in parts.items():
                        sl_res[group][sname] = round_dict(
                            evaluate_intervals(y_test[mask], lo[mask], hi[mask], alpha=alpha), 4
                        )
                out[target][cov_key][scale] = {
                    "alpha": alpha,
                    "q": r(sc.q_, 5),
                    "n_cal": sc.n_cal_,
                    "overall": round_dict(overall, 4),
                    "slices": sl_res,
                }
    return out


def main() -> None:
    t0 = time.time()
    proc = ROOT / "data" / "processed"
    panel = load_panel(proc / "hourly_panel.csv.gz")
    stations = pd.read_json(proc / "stations.json", dtype={"station_id": str})
    train, test = chronological_split(panel)
    inner = train[train["hour"] <= pd.Timestamp(INNER_TRAIN_END)]
    val = train[train["hour"] >= pd.Timestamp(VAL_START)]

    val_hours = val["hour"].to_numpy()
    test_hours = test["hour"].to_numpy()
    inner_ratio = M.imbalance_ratio(inner["net_flow"], inner["capacity"])
    val_ratio = M.imbalance_ratio(val["net_flow"], val["capacity"])
    test_ratio = M.imbalance_ratio(test["net_flow"], test["capacity"])

    results: dict = {
        "split": {
            "inner_train": {"start": str(inner["hour"].min()), "end": str(inner["hour"].max()), "rows": int(len(inner))},
            "calibration_val": {"start": str(val["hour"].min()), "end": str(val["hour"].max()), "rows": int(len(val))},
            "test": {"start": str(test["hour"].min()), "end": str(test["hour"].max()), "rows": int(len(test))},
            "leakage_policy": "all feature encoders, base regressors and risk classifiers fitted strictly on inner_train; calibrators, probability thresholds and conformal quantiles fitted strictly on calibration_val; evaluated once on held-out test",
        },
        "risk_threshold": M.RISK_THRESHOLD,
        "test_base_rates": {
            "drain_risk": r(float(np.mean(M.drain_risk(test_ratio))), 5),
            "fill_risk": r(float(np.mean(M.fill_risk(test_ratio))), 5),
            "drain_positives": int(M.drain_risk(test_ratio).sum()),
            "fill_positives": int(M.fill_risk(test_ratio).sum()),
        },
        "risk_classification": {},
        "conformal_intervals": {},
    }

    # 1) Day 1 baseline: station x hour-of-week mean fitted on inner_train
    how = B.StationHourOfWeekMeanBaseline().fit(inner)
    how_val_pred = how.predict(val)
    how_test_pred = how.predict(test)
    results["risk_classification"]["baseline_how_mean"] = eval_regression_risk(
        val_hours, val_ratio, M.imbalance_ratio(how_val_pred["net_flow"], val["capacity"]),
        test_hours, test_ratio, M.imbalance_ratio(how_test_pred["net_flow"], test["capacity"]),
    )
    print(f"done baseline_how_mean ({time.time() - t0:.1f}s)", file=sys.stderr)

    # 2) Horizons 24h and 1h: feature pipeline, direct HGB regressor, HGB risk classifier
    test_slices = slices(test)
    for horizon in (24, 1):
        tag = f"{horizon}h"
        pipe = F.FeaturePipeline(horizon, stations).fit(inner)
        X_in = pipe.transform(inner, history=panel)
        X_va = pipe.transform(val, history=panel)
        X_te = pipe.transform(test, history=panel)

        # Day 2 HGB direct net-flow regressor (for regression-derived risk scores & conformal intervals)
        reg = HGBDemandModel(direct_net_flow=True).fit(
            X_in, inner["departures"], inner["arrivals"], inner["net_flow"]
        )
        reg_val_pred = reg.predict(X_va)
        reg_test_pred = reg.predict(X_te)

        results["risk_classification"][f"hgb_{tag}_reg_direct"] = eval_regression_risk(
            val_hours, val_ratio, M.imbalance_ratio(reg_val_pred["net_flow"], val["capacity"]),
            test_hours, test_ratio, M.imbalance_ratio(reg_test_pred["net_flow"], test["capacity"]),
        )
        results["conformal_intervals"][f"hgb_{tag}_direct"] = eval_conformal_for_model(
            val, reg_val_pred, test, reg_test_pred, test_slices
        )
        print(f"done hgb_{tag}_direct regressor + conformal ({time.time() - t0:.1f}s)", file=sys.stderr)

        # Day 3 HGB direct risk classifier (raw, Platt, isotonic)
        clf = HGBRiskClassifier(threshold=M.RISK_THRESHOLD).fit_from_imbalance(X_in, inner_ratio)
        clf_val_probs = clf.predict_proba(X_va)
        clf_test_probs = clf.predict_proba(X_te)
        variants = eval_classifier_variants(val_ratio, clf_val_probs, test_hours, test_ratio, clf_test_probs)
        for vname, metrics_dict in variants.items():
            results["risk_classification"][f"hgb_{tag}_clf_{vname}"] = metrics_dict
        print(f"done hgb_{tag}_clf ({time.time() - t0:.1f}s)", file=sys.stderr)

    results["runtime_seconds"] = r(time.time() - t0, 1)
    out = ROOT / "results" / "day3_risk_uncertainty.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out} in {results['runtime_seconds']}s", file=sys.stderr)


if __name__ == "__main__":
    main()
