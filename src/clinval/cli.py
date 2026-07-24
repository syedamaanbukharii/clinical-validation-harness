"""Command line entry point.

clinval demo                    run the four planted-defect scenarios
clinval validate --cohort X.csv --predictions P.csv --name "NEWS2 v3"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import report
from .config import Gates, settings
from .harness import validate
from .simulate import load_cohort_csv


def _validate(args: argparse.Namespace) -> int:
    features = [c.strip() for c in args.features.split(",")]
    subgroups = tuple(c.strip() for c in args.subgroups.split(",") if c.strip())
    cohort = load_cohort_csv(args.cohort, features, subgroups)
    predictions = pd.read_csv(args.predictions)["prediction"].to_numpy()

    result = validate(
        cohort,
        predictions,
        Gates(alerts_per_100_encounters=args.alert_budget),
        seed=settings.random_seed,
    )
    md_path, _ = report.write(result, args.name, settings.reports_dir)
    print(f"{result.verdict}  ->  {md_path}")
    for blocker in result.blockers:
        print(f"  BLOCKER: {blocker}")
    return 0 if result.verdict != "NO-GO" else 2


def _demo(_: argparse.Namespace) -> int:
    demo_path = Path(__file__).resolve().parents[2] / "examples" / "demo.py"
    sys.argv = [str(demo_path)]
    exec(compile(demo_path.read_text(), str(demo_path), "exec"), {"__name__": "__main__"})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clinval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="validate a model against a cohort extract")
    v.add_argument("--cohort", required=True, help="CSV path (read from PHI_DATA_DIR)")
    v.add_argument("--predictions", required=True, help="CSV with a `prediction` column")
    v.add_argument("--features", required=True, help="comma-separated model input columns")
    v.add_argument("--subgroups", default="age,sex", help="comma-separated equity strata")
    v.add_argument("--alert-budget", type=float, default=10.0, help="alerts per 100 encounters")
    v.add_argument("--name", default="model")
    v.set_defaults(func=_validate)

    d = sub.add_parser("demo", help="run the planted-defect scenarios")
    d.set_defaults(func=_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
