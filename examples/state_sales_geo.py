#!/usr/bin/env python3
"""Run Parallax on a billing-location sales CSV (aggregates zip → state × day).

Prerequisites (from repo root):
 pip install -e .
    pip install -e .[bsts]   # optional, for full CausalImpact backend

Example:
    python examples/state_sales_geo.py \\
        "/path/to/Monthly Sales by billing location 2025.csv" \\
        -t California -t Oregon \\
        --start 2025-06-01 --end 2025-06-30 \\
        -o sales_report.html
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import parallax


def load_balanced_state_day_panel(csv_path: Path) -> pd.DataFrame:
    """Sum Sales to State×Day; keep only states with full shared calendar."""
    df = pd.read_csv(csv_path)
    need = {"State", "Day", "Sales"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns {missing}; found {list(df.columns)}")

    panel = df.groupby(["State", "Day"], as_index=False)["Sales"].sum()
    panel["Day"] = pd.to_datetime(panel["Day"])
    n_per_state = panel.groupby("State")["Day"].transform("nunique")
    full = n_per_state == n_per_state.max()
    balanced = panel.loc[full].copy()
    return balanced


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Triangulated SCM + BSTS + DiD on state-level daily sales.",
    )
    parser.add_argument(
        "csv",
        type=Path,
        help="Path to CSV with State, Day, Sales (and optional zip columns)",
    )
    parser.add_argument(
        "-t",
        "--treatment",
        action="append",
        dest="treatments",
        required=True,
        help="Treated state name (repeat flag for multiple states)",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="First treated day inclusive (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="Last treated day inclusive (YYYY-MM-DD)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("parallax_sales_report.html"),
        help="HTML report path",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional JSON results path",
    )
    parser.add_argument(
        "--spend",
        type=float,
        default=None,
        help="Test-period spend for IA-ROAS",
    )
    parser.add_argument(
        "--ltv",
        type=float,
        dest="ltv_multiplier",
        default=None,
        help="LTV multiplier for IA LTV:CAC",
    )
    args = parser.parse_args()

    balanced = load_balanced_state_day_panel(args.csv)
    states = sorted(balanced["State"].unique())
    d0, d1 = balanced["Day"].min(), balanced["Day"].max()
    print(
        f"Balanced panel: {len(states)} states × {balanced['Day'].nunique()} days "
        f"({d0.date()} … {d1.date()}), {len(balanced)} rows",
    )

    for t in args.treatments:
        if t not in balanced["State"].values:
            raise SystemExit(
                f"Treated state {t!r} not in balanced panel. "
                f"Example names: {states[:5]} …",
            )

    data = parallax.GeoData(
        df=balanced,
        location_col="State",
        time_col="Day",
        y_col="Sales",
    )
    config = parallax.ExperimentConfig(
        treatment_locations=args.treatments,
        treatment_start_time=args.start,
        treatment_end_time=args.end,
        primary_kpi="Sales",
        spend=args.spend,
        ltv_multiplier=args.ltv_multiplier,
    )

    results = parallax.LifeXExperiment(data, config).run()
    print(results.summary())
    results.export(str(args.output), format="html")
    if args.json is not None:
        results.export(str(args.json), format="json")
    print(f"\nReport written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
