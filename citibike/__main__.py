"""Print saved results: `python -m citibike [--results results/day2_models.json]`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from citibike.summary import format_day2_summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m citibike", description="Print a summary of saved Day 2 results.")
    ap.add_argument("--results", default="results/day2_models.json", help="path to day2_models.json")
    args = ap.parse_args(argv)
    path = Path(args.results)
    if not path.exists():
        raise SystemExit(f"{path} not found; run scripts/run_models.py first (needs data/processed/)")
    print(format_day2_summary(json.loads(path.read_text())))


if __name__ == "__main__":
    main()
