"""Public API exports and the saved-results summary."""

import json
from pathlib import Path

import citibike
from citibike.summary import format_day2_summary

ROOT = Path(__file__).resolve().parents[1]


def test_public_api_exports():
    for name in citibike.__all__:
        assert hasattr(citibike, name), name
    assert citibike.__version__ == "0.2.0"
    assert citibike.FeaturePipeline(1).horizon == 1


def test_day2_summary_matches_saved_results():
    res = json.loads((ROOT / "results" / "day2_models.json").read_text())
    text = format_day2_summary(res)
    assert "hgb_1h_direct" in text and "baseline: station_hour_of_week_mean" in text
    line = next(l for l in text.splitlines() if l.startswith("hgb_1h "))
    assert f"{res['models']['hgb_1h']['net_flow']['mae']:.3f}" in line
    assert "best by test net-flow MAE" in text
