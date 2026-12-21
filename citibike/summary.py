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


def format_day3_summary(results: dict) -> str:
    """Comparison tables of Day 3 risk classification, Top-K dispatch, and conformal intervals."""
    lines = ["=== Day 3: Risk Classification & Top-K Dispatch (held-out test) ==="]
    for risk_key, label in (("drain_risk", "Drain risk"), ("fill_risk", "Fill risk")):
        lines.append(f"\n[{label}]")
        head = (
            f"{'model':<24}{'PR-AUC':>8}{'ROC-AUC':>9}{'Brier':>9}{'ECE':>9}"
            f"{'F1*':>8}{'P@10':>8}{'R@10':>8}{'Hit@10':>8}"
        )
        lines.append(head)
        lines.append("-" * len(head))
        for name, m in results["risk_classification"].items():
            x = m[risk_key]
            k10 = x["topk"]["by_k"]["10"]
            lines.append(
                f"{name:<24}{_f(x['pr_auc'], 4):>8}{_f(x['roc_auc'], 4):>9}"
                f"{_f(x['brier'], 5):>9}{_f(x['ece'], 5):>9}{_f(x['f1_tuned'], 4):>8}"
                f"{_f(k10['precision_at_k'], 4):>8}{_f(k10['recall_at_k'], 4):>8}{_f(k10['hit_rate_at_k'], 4):>8}"
            )

    lines.append("\n=== Day 3: Split-Conformal Prediction Intervals (held-out test) ===")
    chead = f"{'model / target':<28}{'nom':>5}{'scale':>10}{'cov':>8}{'width':>8}{'norm wk':>9}{'TG wk':>9}{'peak':>8}"
    lines.append(chead)
    lines.append("-" * len(chead))
    for mname, targets in results["conformal_intervals"].items():
        for tname, covs in targets.items():
            for ckey, scales in covs.items():
                for sname, sdata in scales.items():
                    ov = sdata["overall"]
                    nw = sdata["slices"]["week"]["normal_week_nov17_22"]
                    tw = sdata["slices"]["week"]["thanksgiving_week_nov23_29"]
                    pk = sdata["slices"]["commute"]["weekday_commute_peak"]
                    lines.append(
                        f"{f'{mname} {tname}':<28}{ckey:>5}{sname:>10}"
                        f"{_f(ov['coverage'], 4):>8}{_f(ov['mean_width'], 2):>8}"
                        f"{_f(nw['coverage'], 4):>9}{_f(tw['coverage'], 4):>9}{_f(pk['coverage'], 4):>8}"
                    )
    return "\n".join(lines)
