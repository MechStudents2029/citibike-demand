"""Compact text summaries of saved result files."""

from __future__ import annotations


def _f(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def format_day2_summary(results: dict) -> str:
    """Comparison table of Day 1 baselines and Day 2 models from day2_models.json."""
    head = (
        f"{'model':<36}{'dep MAE':>9}{'arr MAE':>9}{'net MAE':>9}"
        f"{'drain F1':>10}{'fill F1':>9}{'drain F1*':>11}{'fill F1*':>10}"
    )
    lines = [head, "-" * len(head)]
    rows = [(f"baseline: {k}", v) for k, v in results["baselines"].items()]
    rows += [(k, v) for k, v in results["models"].items()]
    for name, m in rows:
        raw = m["risk_raw"] if "risk_raw" in m else m["risk"]["0.20"]
        tuned = m.get("risk_tuned")
        lines.append(
            f"{name:<36}{_f(m['departures']['mae']):>9}{_f(m['arrivals']['mae']):>9}{_f(m['net_flow']['mae']):>9}"
            f"{_f(raw['drain_risk']['f1']):>10}{_f(raw['fill_risk']['f1']):>9}"
            f"{_f(tuned['drain_risk']['f1'] if tuned else None):>11}{_f(tuned['fill_risk']['f1'] if tuned else None):>10}"
        )
    lines.append("(* = risk thresholds tuned on the Nov 10-16 validation slice; baselines use the raw 0.20 cut)")
    best = results.get("best")
    if best:
        lines.append(
            f"best by test net-flow MAE: baseline={best['baseline']}, "
            f"24h={best['day_ahead_24h']}, 1h={best['hour_ahead_1h']}"
        )
    return "\n".join(lines)
