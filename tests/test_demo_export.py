"""Day 4: demo export on synthetic data, plus invariants of the committed bundles."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citibike import demo_export as D
from citibike.metrics import RISK_THRESHOLD
from citibike.risk import hourly_topk_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo" / "public" / "data"


# ---------- synthetic data: the export code itself ----------

@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(7)
    hours = pd.date_range("2026-10-20", "2026-11-19 23:00", freq="h")
    stations = pd.DataFrame({
        "station_id": ["b", "a", "c"], "rank": [1, 2, 3], "name": ["B", "A", "C"],
        "lat": [40.72, 40.74, 40.76], "lon": [-73.99, -73.98, -73.97], "capacity": [20, 40, 30],
    })
    rows = []
    for sid, cap in zip(stations["station_id"], stations["capacity"]):
        base = 6 + 5 * np.sin(2 * np.pi * (hours.hour - 8) / 24)
        rows.append(pd.DataFrame({
            "station_id": sid, "hour": hours, "departures": rng.poisson(base), "arrivals": rng.poisson(base[::-1]),
            "temp_c": 10.0, "precip_mm": 0.0, "wind_kmh": 8.0, "capacity": cap,
        }))
    panel = pd.concat(rows, ignore_index=True)
    panel["net_flow"] = panel["arrivals"] - panel["departures"]
    panel["ebike_departures"] = 0
    pred, conformal = D.forecast_test(panel, stations, model_kwargs={"max_iter": 8, "min_samples_leaf": 10})
    return panel, pred, conformal


def test_forecast_covers_only_the_test_split(synthetic):
    panel, pred, conformal = synthetic
    assert pred["hour"].min() == pd.Timestamp("2026-11-17")
    assert len(pred) == 3 * 72
    assert set(conformal) == {"net", "dep"}
    assert all(c["q"] > 0 and c["n_cal"] == 3 * 7 * 24 for c in conformal.values())
    # observed values are passed through untouched
    truth = panel[panel["hour"] >= "2026-11-17"].reset_index(drop=True)
    assert (pred["net_flow"].to_numpy() == truth["net_flow"].to_numpy()).all()


def test_build_window_is_valid_and_keeps_station_order(synthetic):
    panel, pred, _ = synthetic
    win = D.build_window(pred, panel, ["c", "a", "b"], "2026-11-18", 48, id="w")
    D.validate_window(win, 3)
    assert win["hours"][0] == "2026-11-18T00:00" and win["hours"][-1] == "2026-11-19T23:00"
    want = pred[(pred["station_id"] == "c") & (pred["hour"] >= "2026-11-18")]["departures"].tolist()
    assert win["series"]["dep"][0] == want
    json.dumps(win, allow_nan=False)


def test_build_window_rejects_hours_without_forecasts(synthetic):
    panel, pred, _ = synthetic
    with pytest.raises(ValueError, match="missing values"):
        D.build_window(pred, panel, ["a", "b", "c"], "2026-11-19", 48)


@pytest.mark.parametrize("key,value,message", [
    ("p_drain", 1.2, "outside"),
    ("net_lo", 1e6, "interval"),
    ("dep", -1, "negative"),
    ("p_fill", float("nan"), "non-finite"),
])
def test_validate_window_catches_bad_values(synthetic, key, value, message):
    panel, pred, _ = synthetic
    win = copy.deepcopy(D.build_window(pred, panel, ["a", "b", "c"], "2026-11-17", 24))
    win["series"][key][0][0] = value
    with pytest.raises(ValueError, match=message):
        D.validate_window(win, 3)


def test_validate_stations_rejects_points_outside_nyc():
    ok = {"id": "1", "lat": 40.75, "lon": -73.98, "capacity": 20}
    D.validate_stations([ok])
    for bad in ({**ok, "lat": 0.0}, {**ok, "lon": 73.98}, {**ok, "capacity": 0}):
        with pytest.raises(ValueError):
            D.validate_stations([bad])
    with pytest.raises(ValueError):
        D.validate_stations([ok, ok])


def test_assert_reproduces_flags_drift():
    D.assert_reproduces([{"metric": "m", "refit": 0.5001, "published": 0.5}])
    with pytest.raises(ValueError, match="does not reproduce"):
        D.assert_reproduces([{"metric": "m", "refit": 0.52, "published": 0.5}])


# ---------- committed bundles: what the site serves ----------

@pytest.fixture(scope="module")
def bundle():
    return json.loads((DATA / "nyc_forecast.json").read_text())


@pytest.fixture(scope="module")
def windows(bundle):
    out = {}
    for w in bundle["windows"]:
        out[w["id"]] = json.loads((DATA / w["file"]).read_text())["window"]
    return out


def test_bundle_schema_and_station_coverage(bundle):
    assert bundle["schema_version"] == D.SCHEMA_VERSION
    assert bundle["model"]["risk_threshold"] == RISK_THRESHOLD
    assert len(bundle["stations"]) == 150
    D.validate_stations(bundle["stations"])
    assert all(s["name"] and s["borough"] and s["neighborhood"] for s in bundle["stations"])


def test_bundle_stations_match_results(bundle):
    top = json.loads((ROOT / "results" / "top150_stations.json").read_text())
    top = top if isinstance(top, list) else top["stations"]
    want = {str(s["station_id"]): s for s in top}
    assert {s["id"] for s in bundle["stations"]} == set(want)
    for s in bundle["stations"]:
        ref = want[s["id"]]
        assert s["name"] == ref["name"] and s["capacity"] == ref["capacity"]
        assert math.isclose(s["lat"], ref["lat"], abs_tol=1e-6) and math.isclose(s["lon"], ref["lon"], abs_tol=1e-6)


def test_windows_pass_validation_and_sit_in_the_test_period(windows):
    assert set(windows) == {"regular", "thanksgiving"}
    for win in windows.values():
        D.validate_window(win, 150)
        assert win["n_hours"] == 72
        assert "2026-11-17" <= win["start"][:10] and win["end"][:10] <= "2026-11-30"


def test_net_band_is_capacity_scaled(bundle, windows):
    q = bundle["model"]["conformal"]["net"]["q"]
    cap = np.array([s["capacity"] for s in bundle["stations"]])[:, None]
    for win in windows.values():
        width = np.array(win["series"]["net_hi"]) - np.array(win["series"]["net_lo"])
        assert np.allclose(width, 2 * q * cap, atol=0.011)


def test_rounded_scores_rank_like_the_unrounded_export(bundle, windows):
    cap = np.array([s["capacity"] for s in bundle["stations"]])[:, None]
    for win in windows.values():
        ratio = np.array(win["series"]["net"]) / cap
        hours = np.tile(np.arange(win["n_hours"]), len(cap))
        for risk, y in (("drain", ratio <= -RISK_THRESHOLD), ("fill", ratio >= RISK_THRESHOLD)):
            p = np.array(win["series"][f"p_{risk}"])
            res = hourly_topk_metrics(hours, y.ravel(), p.ravel(), ks=(5, 10, 20, 50))
            for k in (5, 10, 20, 50):
                assert res["by_k"][str(k)]["precision_at_k"] == pytest.approx(win["topk"][risk]["precision"][k - 1], abs=1e-4)


def test_summary_is_copied_from_results(bundle):
    day2 = json.loads((ROOT / "results" / "day2_models.json").read_text())
    day3 = json.loads((ROOT / "results" / "day3_risk_uncertainty.json").read_text())
    assert bundle["summary"] == D.summary_metrics(day2, day3)
    for risk, key in D.RISKS.items():
        by_k = day3["risk_classification"]["hgb_1h_clf_platt"][key]["topk"]["by_k"]
        curve = bundle["topk_test"][risk]
        assert len(curve["precision"]) == D.MAX_K
        assert curve["recall"] == sorted(curve["recall"])
        for k in (5, 10, 20):
            assert curve["precision"][k - 1] == pytest.approx(by_k[str(k)]["precision_at_k"], abs=2e-4)
            assert curve["recall"][k - 1] == pytest.approx(by_k[str(k)]["recall_at_k"], abs=2e-4)
