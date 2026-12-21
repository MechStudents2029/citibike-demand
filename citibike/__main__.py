"""Print saved results: `python -m citibike [--day3] [--results PATH]`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from citibike.summary import format_day2_summary, format_day3_summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m citibike", description="Print a summary of saved Day 2 or Day 3 results.")
    ap.add_argument("--day3", action="store_true", help="print Day 3 risk, Top-K and conformal summary")
    ap.add_argument("--results", default=None, help="path to results JSON (defaults to day2_models.json or day3_risk_uncertainty.json)")
    args = ap.parse_args(argv)
    default_path = "results/day3_risk_uncertainty.json" if args.day3 else "results/day2_models.json"
    path = Path(args.results or default_path)
    if not path.exists():
        script = "scripts/run_risk_uncertainty.py" if args.day3 else "scripts/run_models.py"
        raise SystemExit(f"{path} not found; run {script} first (needs data/processed/)")
    data = json.loads(path.read_text())
    print(format_day3_summary(data) if args.day3 else format_day2_summary(data))


if __name__ == "__main__":
    main()
