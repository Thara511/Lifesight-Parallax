"""Parallel trends diagnostic report.

For Difference-in-Differences to be unbiased, the treated group and
control group must share the same trend in the absence of treatment.
We test this by running a PLACEBO DiD on pre-period data only:

  1. Take the pre-treatment window (everything before treatment_start).
  2. Split that window in half: "pseudo-pre" and "pseudo-post".
  3. Fit  y ~ treat * pseudo_post  on that pre-only panel.
  4. If the treat:pseudo_post coefficient has p < 0.05, the two groups
     were already diverging before treatment — parallel trends FAILS.

We do this twice:
  - Aggregate: treated = all test markets, control = all other markets.
  - Per-control: treated = all test markets, control = just one market
    at a time (so we can score each potential control individually).
"""
from __future__ import annotations

import base64
import io
import warnings
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


# ── Style ────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#334155",
    "xtick.color": "#64748b",
    "ytick.color": "#64748b",
    "font.family": "sans-serif",
    "font.size": 10,
})


def _placebo_p_value(panel: pd.DataFrame) -> Optional[float]:
    """Fit y ~ treat*pseudo_post on a pre-only panel, return p-value."""
    if panel.empty or panel["treat"].nunique() < 2 or panel["pseudo_post"].nunique() < 2:
        return None
    try:
        m = smf.ols("y ~ treat * pseudo_post", data=panel).fit(
            cov_type="cluster", cov_kwds={"groups": panel["location"]}
        )
        return float(m.pvalues.get("treat:pseudo_post", float("nan")))
    except Exception:
        try:
            m = smf.ols("y ~ treat * pseudo_post", data=panel).fit()
            return float(m.pvalues.get("treat:pseudo_post", float("nan")))
        except Exception:
            return None


def _plot_trends(
    treated_series: pd.Series,
    control_series: pd.Series,
    split_date: pd.Timestamp,
    title: str,
    p_value: Optional[float],
) -> str:
    """Line chart of treated vs control average over pre-period, with a
    vertical line at the pseudo-treatment split. Returns base64 PNG data URI."""
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=110)

    ax.plot(treated_series.index, treated_series.values,
            color="#38bdf8", lw=2.2, label="Treated (avg)")
    ax.plot(control_series.index, control_series.values,
            color="#f59e0b", lw=2.2, label="Control (avg)")

    ax.axvline(split_date, color="#94a3b8", ls="--", lw=1.2, alpha=0.7,
               label="Pseudo-treatment split")

    ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=12)
    ax.set_xlabel("Pre-period date")
    ax.set_ylabel("Sales (avg per day)")
    ax.legend(loc="upper left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25)

    if p_value is not None:
        passed = p_value >= 0.05
        colour = "#10b981" if passed else "#ef4444"
        label = f"Placebo p = {p_value:.4f}  ·  {'PASSED' if passed else 'FAILED'}"
        ax.text(0.99, 0.04, label,
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, fontweight="bold", color="white",
                bbox=dict(facecolor=colour, edgecolor="none",
                          boxstyle="round,pad=0.45", alpha=0.95))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def compute_parallel_trends_report(
    balanced_panel: pd.DataFrame,
    treatments: list[str],
    treatment_start: str,
    alpha: float = 0.05,
) -> dict:
    """Build the full parallel-trends diagnostic payload.

    Args:
        balanced_panel: long df with cols ['State','Day','Sales'].
        treatments: list of treated market names.
        treatment_start: e.g. '2025-06-01' — defines the pre-period cutoff.
        alpha: significance threshold for PASS/FAIL (default 0.05).

    Returns:
        dict with aggregate metrics, per-market matrix, and base64 plots.
    """
    df = balanced_panel.copy()
    df["Day"] = pd.to_datetime(df["Day"])
    start_ts = pd.to_datetime(treatment_start)

    # Pre-period only
    pre = df[df["Day"] < start_ts].copy()
    if pre.empty:
        return {
            "error": "No pre-period data before the treatment start date.",
            "aggregate_p": None,
            "verdict": "UNKNOWN",
            "per_market": [],
            "n_valid": 0,
            "n_failing": 0,
            "plots": {},
            "split_date": None,
        }

    # Split pre-period in half
    unique_days = sorted(pre["Day"].unique())
    mid_idx = len(unique_days) // 2
    split_date = pd.to_datetime(unique_days[mid_idx])
    pre["pseudo_post"] = (pre["Day"] >= split_date).astype(int)
    pre["location"] = pre["State"]
    pre["y"] = pre["Sales"].astype(float)

    all_markets = sorted(pre["State"].unique())
    treated_set = set(treatments)
    control_markets = [m for m in all_markets if m not in treated_set]

    # ── Aggregate: treated vs (all controls pooled) ─────────────────
    agg = pre.copy()
    agg["treat"] = agg["State"].isin(treated_set).astype(int)
    aggregate_p = _placebo_p_value(agg[["y", "treat", "pseudo_post", "location"]])

    treated_avg = agg[agg["treat"] == 1].groupby("Day")["y"].mean()
    control_avg = agg[agg["treat"] == 0].groupby("Day")["y"].mean()

    aggregate_plot = _plot_trends(
        treated_avg, control_avg, split_date,
        "Aggregate · Treated vs All Controls",
        aggregate_p,
    )

    # ── Per-control-market matrix ───────────────────────────────────
    per_market: list[dict] = []
    for ctrl in control_markets:
        mini = pre[pre["State"].isin(list(treated_set) + [ctrl])].copy()
        mini["treat"] = mini["State"].isin(treated_set).astype(int)
        p = _placebo_p_value(mini[["y", "treat", "pseudo_post", "location"]])
        status = "PASSED" if (p is not None and p >= alpha) else "FAILED" if p is not None else "UNKNOWN"
        per_market.append({
            "market": ctrl,
            "p_value": p,
            "status": status,
        })

    # Sort descending by p-value (best = highest p)
    per_market_sorted = sorted(
        per_market,
        key=lambda r: (r["p_value"] is None, -(r["p_value"] or -1))
    )

    n_valid = sum(1 for r in per_market if r["status"] == "PASSED")
    n_failing = sum(1 for r in per_market if r["status"] == "FAILED")

    # ── Best & worst control market plots ───────────────────────────
    valid_rows = [r for r in per_market_sorted if r["p_value"] is not None]
    best_plot = None
    best_market = None
    worst_plot = None
    worst_market = None

    if valid_rows:
        best = valid_rows[0]
        worst = valid_rows[-1]
        best_market = best["market"]
        worst_market = worst["market"]

        treated_daily = (
            pre[pre["State"].isin(treated_set)].groupby("Day")["y"].mean()
        )
        best_series = pre[pre["State"] == best_market].groupby("Day")["y"].mean()
        worst_series = pre[pre["State"] == worst_market].groupby("Day")["y"].mean()

        best_plot = _plot_trends(
            treated_daily, best_series, split_date,
            f"Best Control · {best_market}",
            best["p_value"],
        )
        worst_plot = _plot_trends(
            treated_daily, worst_series, split_date,
            f"Worst Control · {worst_market}",
            worst["p_value"],
        )

    # Overall verdict: aggregate p-value drives it (like the reference report)
    if aggregate_p is None:
        verdict = "UNKNOWN"
    elif aggregate_p >= alpha:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "aggregate_p": aggregate_p,
        "verdict": verdict,
        "alpha": alpha,
        "per_market": per_market_sorted,
        "n_valid": n_valid,
        "n_failing": n_failing,
        "n_total_controls": len(control_markets),
        "treated_markets": list(treatments),
        "split_date": str(split_date.date()),
        "pre_start": str(pd.to_datetime(unique_days[0]).date()),
        "pre_end": str(pd.to_datetime(unique_days[-1]).date()),
        "plots": {
            "aggregate": aggregate_plot,
            "best_control": best_plot,
            "best_market": best_market,
            "worst_control": worst_plot,
            "worst_market": worst_market,
        },
    }
