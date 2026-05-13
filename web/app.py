"""Flask UI to upload a geo sales CSV and run LifeX triangulation."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

import lifex
from parallel_trends import compute_parallel_trends_report
from ranking import evaluate_method_quality, compute_filtered_ensemble

BASE_DIR = Path(__file__).resolve().parent

# Stateless mode: uploaded CSVs live in /tmp for the lifetime of a single job
# and are deleted when the job finishes. Job state + results live entirely in
# the in-memory JOBS dict — nothing persists across restarts.
import tempfile
from collections import OrderedDict

UPLOAD_DIR = Path(tempfile.gettempdir()) / "parallax-uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXT = {".csv"}
MAX_CONTENT_LENGTH = 120 * 1024 * 1024  # 120 MB

# Cap retained jobs (LRU) so memory doesn't grow without bound. Bumping this
# only matters if you have lots of concurrent users sharing one dyno.
JOBS_MAX = 50

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-parallax-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory job registry. OrderedDict gives LRU semantics on move_to_end.
# Entry shape: {state, percent, message, name, started_at, updated_at,
#               meta (when state=='done'), pt_report, pt_cells}.
JOBS: "OrderedDict[str, dict]" = OrderedDict()
JOBS_LOCK = threading.Lock()


def _set_status(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        if job_id not in JOBS:
            JOBS[job_id] = {}
            # LRU eviction.
            while len(JOBS) > JOBS_MAX:
                JOBS.popitem(last=False)
        JOBS[job_id].update(fields)
        JOBS[job_id]["updated_at"] = time.time()
        JOBS.move_to_end(job_id)  # mark as recently used


def _get_status(job_id: str) -> dict:
    with JOBS_LOCK:
        if job_id not in JOBS:
            return {}
        JOBS.move_to_end(job_id)
        # Only the status fields — not the full meta blob.
        s = JOBS[job_id]
        return {k: s[k] for k in ("state", "percent", "message", "name", "started_at", "updated_at") if k in s}


def _get_job(job_id: str) -> dict:
    with JOBS_LOCK:
        return JOBS.get(job_id, {})


def load_balanced_state_day_panel(
    df: pd.DataFrame,
    geo_col: str = "State",
    date_col: str = "Day",
    y_col: str = "Sales",
) -> pd.DataFrame:
    """Aggregate to ``geo × date`` and zero-fill missing cells so every geo
    covers the full shared calendar.

    Filling missing dates with 0 keeps sparse-coverage geos in the panel
    instead of dropping them.
    """
    need = {geo_col, date_col, y_col}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {sorted(missing)}. "
            f"Got: {sorted(df.columns)}"
        )
    panel = df.groupby([geo_col, date_col], as_index=False)[y_col].sum()
    panel[date_col] = pd.to_datetime(panel[date_col])
    if panel.empty:
        raise ValueError("CSV had no rows after aggregation.")

    geos = panel[geo_col].dropna().unique()
    dates = pd.to_datetime(pd.unique(panel[date_col]))
    grid = pd.MultiIndex.from_product([geos, dates], names=[geo_col, date_col]).to_frame(index=False)
    balanced = grid.merge(panel, on=[geo_col, date_col], how="left")
    balanced[y_col] = balanced[y_col].fillna(0.0)
    return balanced


# ─── EDA / data-health diagnostics ────────────────────────────────────

def compute_eda(
    df_raw: pd.DataFrame,
    balanced: pd.DataFrame,
    geo_col: str,
    date_col: str,
    kpi_col: str,
    treatments: list[str],
    treatment_start: str,
    z_threshold: float = 3.0,
) -> dict:
    """Build a data-health report so the user can see if test/control markets
    are well-behaved enough for triangulation to be trusted.

    Returns a dict with: ``panel``, ``per_market`` (sorted table rows),
    ``test_vs_control`` (aggregate distributional comparison over the
    pre-period), and ``flags`` (a list of {level, msg}).

    All summary stats are computed over the **pre-treatment window only** so
    that the injected lift can't pollute the donor-pool baseline.
    """
    treatments_set = {str(t) for t in treatments}
    start_ts = pd.to_datetime(treatment_start)

    bal = balanced.copy()
    bal[date_col] = pd.to_datetime(bal[date_col])

    pre = bal[bal[date_col] < start_ts]
    post = bal[bal[date_col] >= start_ts]

    n_days_total = int(bal[date_col].nunique())
    n_days_pre = int(pre[date_col].nunique())
    n_days_post = int(post[date_col].nunique())

    # Per-market table — pre-period stats so donor health is judged fairly.
    rows = []
    raw = df_raw.copy()
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw_pre_counts = (
        raw[raw[date_col] < start_ts]
        .groupby(geo_col)[date_col]
        .nunique()
        .to_dict()
    )

    for geo, g in pre.groupby(geo_col):
        y = g[kpi_col].astype(float).to_numpy()
        n_obs = int(len(y))
        n_obs_raw = int(raw_pre_counts.get(geo, 0))
        n_missing = max(n_days_pre - n_obs_raw, 0)
        mean = float(np.nanmean(y)) if n_obs else 0.0
        std = float(np.nanstd(y, ddof=1)) if n_obs > 1 else 0.0
        cv = float(std / mean) if mean > 0 else None
        ymin = float(np.nanmin(y)) if n_obs else 0.0
        ymax = float(np.nanmax(y)) if n_obs else 0.0
        n_zero_neg = int(np.sum(y <= 0))
        if std > 0:
            z = (y - mean) / std
            n_outliers = int(np.sum(np.abs(z) > z_threshold))
        else:
            n_outliers = 0
        rows.append({
            "market": str(geo),
            "role": "test" if str(geo) in treatments_set else "control",
            "n_obs_pre": n_obs,
            "n_missing_pre": n_missing,
            "mean": mean,
            "std": std,
            "cv": cv,
            "min": ymin,
            "max": ymax,
            "n_outliers": n_outliers,
            "n_zero_neg": n_zero_neg,
        })

    # Sort: test markets first (alpha), then controls by mean desc.
    rows.sort(key=lambda r: (0 if r["role"] == "test" else 1, -r["mean"]))

    test_rows = [r for r in rows if r["role"] == "test"]
    ctrl_rows = [r for r in rows if r["role"] == "control"]

    def _agg(group_rows):
        if not group_rows:
            return None
        means = np.array([r["mean"] for r in group_rows], dtype=float)
        stds = np.array([r["std"] for r in group_rows], dtype=float)
        cvs = np.array([r["cv"] for r in group_rows if r["cv"] is not None], dtype=float)
        return {
            "n_markets": len(group_rows),
            "mean_of_means": float(np.mean(means)) if len(means) else 0.0,
            "median_of_means": float(np.median(means)) if len(means) else 0.0,
            "mean_cv": float(np.mean(cvs)) if len(cvs) else None,
            "total_outliers": int(sum(r["n_outliers"] for r in group_rows)),
            "total_missing": int(sum(r["n_missing_pre"] for r in group_rows)),
        }

    test_agg = _agg(test_rows)
    ctrl_agg = _agg(ctrl_rows)

    # Test-composite vs control-composite trajectory correlation (pre-period).
    # High correlation ⇒ control pool can plausibly track the test pool.
    corr_test_vs_ctrl = None
    if test_rows and ctrl_rows:
        wide_pre = pre.pivot_table(
            index=date_col, columns=geo_col, values=kpi_col, aggfunc="sum"
        ).sort_index()
        test_cols = [c for c in wide_pre.columns if str(c) in treatments_set]
        ctrl_cols = [c for c in wide_pre.columns if str(c) not in treatments_set]
        if test_cols and ctrl_cols and len(wide_pre) > 3:
            t_series = wide_pre[test_cols].sum(axis=1).to_numpy()
            c_series = wide_pre[ctrl_cols].sum(axis=1).to_numpy()
            if np.std(t_series) > 0 and np.std(c_series) > 0:
                corr_test_vs_ctrl = float(np.corrcoef(t_series, c_series)[0, 1])

    # ── Health flags ──────────────────────────────────────────────────
    flags: list[dict] = []

    # Donor pool size
    n_donors = len(ctrl_rows)
    if n_donors >= 15:
        flags.append({"level": "ok", "msg": f"Donor pool: {n_donors} control markets (strong)."})
    elif n_donors >= 8:
        flags.append({"level": "ok", "msg": f"Donor pool: {n_donors} control markets (adequate)."})
    elif n_donors >= 4:
        flags.append({"level": "warn", "msg": f"Donor pool: {n_donors} control markets (thin — SCM may overfit)."})
    else:
        flags.append({"level": "error", "msg": f"Donor pool: only {n_donors} controls. SCM/BSTS unreliable; consider more markets."})

    # Pre/post split adequacy
    if n_days_pre < 14:
        flags.append({"level": "error", "msg": f"Pre-period only {n_days_pre} days — too short for stable SCM weights."})
    elif n_days_pre < 30:
        flags.append({"level": "warn", "msg": f"Pre-period {n_days_pre} days — borderline (recommend ≥30)."})
    else:
        flags.append({"level": "ok", "msg": f"Pre-period: {n_days_pre} days."})

    if n_days_post < 7:
        flags.append({"level": "warn", "msg": f"Post-period only {n_days_post} days — short windows widen CIs."})

    # Missing data
    total_missing = sum(r["n_missing_pre"] for r in rows)
    total_expected = len(rows) * n_days_pre
    pct_missing = (100.0 * total_missing / total_expected) if total_expected else 0.0
    if pct_missing == 0:
        flags.append({"level": "ok", "msg": "Panel fully balanced — no missing market-days."})
    elif pct_missing < 2:
        flags.append({"level": "warn", "msg": f"{pct_missing:.1f}% market-days missing (filled with 0)."})
    else:
        flags.append({"level": "error", "msg": f"{pct_missing:.1f}% market-days missing — gaps were zero-filled; may bias estimates."})

    # Outliers
    total_outliers_test = sum(r["n_outliers"] for r in test_rows)
    total_outliers_ctrl = sum(r["n_outliers"] for r in ctrl_rows)
    if total_outliers_test > 0:
        flags.append({"level": "warn", "msg": f"Test markets have {total_outliers_test} pre-period outliers (|z|>{z_threshold}). Inspect before trusting lift."})
    if total_outliers_ctrl > max(5, 0.02 * len(ctrl_rows) * n_days_pre):
        flags.append({"level": "warn", "msg": f"Control pool has {total_outliers_ctrl} outliers — donor weights may be unstable."})

    # Test vs control scale match
    if test_agg and ctrl_agg and ctrl_agg["mean_of_means"] > 0:
        ratio = test_agg["mean_of_means"] / ctrl_agg["mean_of_means"]
        if 0.5 <= ratio <= 2.0:
            flags.append({"level": "ok", "msg": f"Test mean is {ratio:.2f}× control mean (well-matched scale)."})
        elif 0.2 <= ratio <= 5.0:
            flags.append({"level": "warn", "msg": f"Test mean is {ratio:.2f}× control mean — scale mismatch, consider log-transform or per-capita."})
        else:
            flags.append({"level": "error", "msg": f"Test mean is {ratio:.2f}× control mean — extreme scale mismatch. SCM weights may degenerate."})

    # Trajectory correlation
    if corr_test_vs_ctrl is not None:
        if corr_test_vs_ctrl >= 0.8:
            flags.append({"level": "ok", "msg": f"Test ↔ control pre-period correlation: {corr_test_vs_ctrl:.2f} (donors track test well)."})
        elif corr_test_vs_ctrl >= 0.5:
            flags.append({"level": "warn", "msg": f"Test ↔ control pre-period correlation: {corr_test_vs_ctrl:.2f} (mediocre fit — check parallel trends)."})
        else:
            flags.append({"level": "error", "msg": f"Test ↔ control pre-period correlation: {corr_test_vs_ctrl:.2f} (donors don't track test — SCM unreliable)."})

    # CV similarity (volatility match)
    if test_agg and ctrl_agg and test_agg["mean_cv"] and ctrl_agg["mean_cv"]:
        cv_ratio = test_agg["mean_cv"] / ctrl_agg["mean_cv"]
        if 0.5 <= cv_ratio <= 2.0:
            pass  # quiet OK — already get a corr flag
        else:
            flags.append({"level": "warn", "msg": f"Test/control volatility ratio: {cv_ratio:.2f} — different noise profiles."})

    return {
        "panel": {
            "n_markets": len(rows),
            "n_test": len(test_rows),
            "n_control": len(ctrl_rows),
            "n_days_total": n_days_total,
            "n_days_pre": n_days_pre,
            "n_days_post": n_days_post,
            "pct_missing_pre": round(pct_missing, 2),
            "z_threshold": z_threshold,
        },
        "per_market": rows,
        "test_vs_control": {
            "test": test_agg,
            "control": ctrl_agg,
            "pre_correlation": corr_test_vs_ctrl,
        },
        "flags": flags,
    }


# ─── Column auto-detection ────────────────────────────────────────────
GEO_PATTERNS   = re.compile(r"^(state|region|country|location|geo|market|zip|postal|city|dma|territory|store|loc|area)", re.I)
DATE_PATTERNS  = re.compile(r"(date|day|time|timestamp|week|month|period|dt|ts)", re.I)
KPI_PATTERNS   = re.compile(r"^(sales|revenue|orders|conversion|y|outcome|kpi|gmv|target|amount|value|qty|quantity|units|impressions|clicks|signups|installs)", re.I)
SPEND_PATTERNS = re.compile(r"^(spend|cost|budget|invest|adspend|ad_spend|media_spend)", re.I)


def _try_parse_dates(series: pd.Series) -> bool:
    """Return True if at least 90% of a 100-row sample parses as datetime."""
    import warnings
    try:
        s = series.dropna().head(100)
        if len(s) == 0:
            return False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(s, errors="coerce")
        return parsed.notna().mean() >= 0.9
    except Exception:
        return False


def detect_columns(df: pd.DataFrame) -> dict:
    """Heuristic detection of geo / date / primary-KPI / secondary-KPI columns.

    Returns
    -------
    dict with keys:
      ``columns``        – ``[{name, dtype, n_unique, is_numeric, is_datelike}]``
      ``suggested``      – ``{geo, date, kpi, secondary_kpis: [...]}``
    """
    cols = list(df.columns)
    col_meta = []
    for c in cols:
        s = df[c]
        col_meta.append({
            "name": c,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "is_numeric": bool(pd.api.types.is_numeric_dtype(s)),
            "is_datelike": bool(pd.api.types.is_datetime64_any_dtype(s) or _try_parse_dates(s)),
        })

    name_to_meta = {m["name"]: m for m in col_meta}

    # Geo: name match first, else first non-numeric non-date column with
    # 2..5000 unique values.
    geo = next((c for c in cols if GEO_PATTERNS.search(c)), None)
    if not geo:
        for m in col_meta:
            if not m["is_numeric"] and not m["is_datelike"] and 2 <= m["n_unique"] <= 5000:
                geo = m["name"]
                break

    # Date: name match first (excluding picked geo), else first datelike column.
    date = next((c for c in cols if c != geo and DATE_PATTERNS.search(c)), None)
    if not date:
        for m in col_meta:
            if m["name"] != geo and m["is_datelike"]:
                date = m["name"]
                break

    # Numeric pool (exclude geo/date).
    numeric_cols = [m["name"] for m in col_meta if m["is_numeric"] and m["name"] not in (geo, date)]

    # Spend column: name match (must be numeric).
    spend = next((c for c in numeric_cols if SPEND_PATTERNS.search(c)), None)

    # Primary KPI: name match first (excluding spend), else first numeric ≠ spend.
    kpi = next((c for c in numeric_cols if c != spend and KPI_PATTERNS.search(c)), None)
    if not kpi:
        kpi = next((c for c in numeric_cols if c != spend), None)

    secondary = [c for c in numeric_cols if c not in (kpi, spend)]

    return {
        "columns": col_meta,
        "suggested": {
            "geo": geo,
            "date": date,
            "kpi": kpi,
            "spend": spend,
            "secondary_kpis": secondary,
        },
    }


def parse_treatments(raw: str) -> list[str]:
    parts = re.split(r"[,;\n]+", raw.strip())
    return [p.strip() for p in parts if p.strip()]


def compute_incremental_spend(
    balanced_df: pd.DataFrame,
    spend_col: str,
    geo_col: str,
    date_col: str,
    treatments: list[str],
    treatment_start,
    treatment_end=None,
) -> Optional[dict]:
    """GeoLift-style incremental test-market spend.

        Counterfactual Test Spend = (Total Pre-Period Test Spend / Pre-Period Days)
                                  × Treatment Days
        Incremental Spend         = |Actual Test Spend − Counterfactual Test Spend|

    Returns ``None`` if the spend column or required windows are unusable;
    otherwise a dict with the breakdown so the UI can show its work.
    """
    if not spend_col or spend_col not in balanced_df.columns:
        return None
    if not pd.api.types.is_numeric_dtype(balanced_df[spend_col]):
        return None

    df = balanced_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    start = pd.to_datetime(treatment_start)
    end = pd.to_datetime(treatment_end) if treatment_end else df[date_col].max()

    test = df[df[geo_col].isin(treatments)]
    if test.empty:
        return None

    pre  = test[test[date_col] <  start]
    post = test[(test[date_col] >= start) & (test[date_col] <= end)]
    pre_days  = int(pre[date_col].nunique())
    post_days = int(post[date_col].nunique())
    if pre_days == 0 or post_days == 0:
        return None

    pre_total_spend  = float(pre[spend_col].sum())
    post_actual_spend = float(post[spend_col].sum())
    cf_post_spend    = (pre_total_spend / pre_days) * post_days
    incremental      = abs(post_actual_spend - cf_post_spend)

    return {
        "spend_col":          spend_col,
        "pre_period_days":    pre_days,
        "treatment_days":     post_days,
        "pre_total_spend":    pre_total_spend,
        "actual_test_spend":  post_actual_spend,
        "counterfactual_test_spend": float(cf_post_spend),
        "incremental_spend":  float(incremental),
    }


def _series_to_json(s) -> dict:
    """Convert a pd.Series with a datetime/numeric index to plotly-friendly lists."""
    if s is None:
        return {"x": [], "y": []}
    try:
        idx = s.index
        if hasattr(idx, "to_pydatetime"):
            x = [d.isoformat() for d in idx.to_pydatetime()]
        else:
            x = [str(v) for v in idx.tolist()]
        y = [None if pd.isna(v) else float(v) for v in s.values]
        return {"x": x, "y": y}
    except Exception:
        return {"x": [], "y": []}


def build_chart_payload(results, treatment_start: str) -> dict:
    """Extract interactive-chart-ready data from a TriangulatedResult."""
    aggs = list(results.primary_aggregate_estimates)
    forest = [
        {
            "method": e.method,
            "rel": float(e.relative_effect) if e.relative_effect is not None else None,
            "lo": float(e.relative_ci_lower) if e.relative_ci_lower is not None else None,
            "hi": float(e.relative_ci_upper) if e.relative_ci_upper is not None else None,
            "p_value": float(e.p_value) if e.p_value is not None else None,
        }
        for e in aggs
    ]

    def _find(method: str):
        for e in results.primary_estimates:
            if e.method == method and (e.observed is not None or e.pointwise_effect is not None):
                return e
        for e in results.primary_aggregate_estimates:
            if e.method == method:
                return e
        return None

    scm = _find("SCM")
    bsts = _find("BSTS")
    did = _find("DiD")

    scm_chart = None
    if scm and scm.observed is not None and scm.predicted is not None:
        scm_chart = {
            "observed": _series_to_json(scm.observed),
            "predicted": _series_to_json(scm.predicted),
            "treatment_start": treatment_start,
            "treatment": scm.treatment_location if isinstance(scm.treatment_location, str)
                         else ", ".join(scm.treatment_location),
        }

    bsts_chart = None
    if bsts and bsts.pointwise_effect is not None:
        bsts_chart = {
            "pointwise": _series_to_json(bsts.pointwise_effect),
            "cumulative": _series_to_json(bsts.cumulative_effect) if bsts.cumulative_effect is not None else None,
            "treatment_start": treatment_start,
        }

    did_chart = None
    if did and did.extras:
        ext = did.extras
        did_chart = {
            "treat_pre": float(ext.get("treat_pre_mean") or 0.0),
            "treat_post": float(ext.get("treat_post_mean") or 0.0),
            "ctrl_pre": float(ext.get("ctrl_pre_mean") or 0.0),
            "ctrl_post": float(ext.get("ctrl_post_mean") or 0.0),
            "att": float(did.average_effect) if did.average_effect is not None else None,
        }

    return {
        "forest": forest,
        "scm": scm_chart,
        "bsts": bsts_chart,
        "did": did_chart,
    }


def run_multicell_on_csv(
    csv_path: Path,
    cells: list[list[str]],
    start: str,
    end: str,
    spend: float | None,
    ltv: float | None,
    alpha: float = 0.05,
    scm_augment: str = "none",
    scm_conformal_ns: int = 1000,
    scm_conformal_grid: int = 30,
    scm_conformal_ci_ns: int = 500,
    scm_fixed_effects: bool = True,
    scm_inference: str = "conformal",
    scm_stat_test: str = "Negative",
    geo_col: str = "State",
    date_col: str = "Day",
    kpi_col: str = "Sales",
    secondary_kpis: list[str] | None = None,
    spend_col: str | None = None,
    mape_threshold: float = 1.0,
    cell_names: list[str] | None = None,
    job_id: str | None = None,
) -> dict:
    """Mirror of ``GeoLiftMultiCell``: for each cell, drop OTHER cells'
    treated markets from the panel, then run a per-cell GeoLift. Pairwise
    winners are derived from CI overlap on the relative-lift scale.
    """
    def _step(pct: int, msg: str) -> None:
        if job_id:
            _set_status(job_id, percent=pct, message=msg)

    _step(5, "Reading CSV…")
    df = pd.read_csv(csv_path)
    balanced = load_balanced_state_day_panel(df, geo_col=geo_col, date_col=date_col, y_col=kpi_col)
    states = sorted([str(g) for g in balanced[geo_col].unique()])
    flat = [t for cell in cells for t in cell]
    for t in flat:
        if t not in balanced[geo_col].values:
            raise ValueError(f"Treated geo {t!r} not in the balanced panel under {geo_col!r}.")

    # Pre-compute spend panel once (used per-cell below if a spend column is mapped).
    spend_panel = None
    if spend_col and spend_col in df.columns:
        sp = df.groupby([geo_col, date_col], as_index=False)[spend_col].sum()
        sp[date_col] = pd.to_datetime(sp[date_col])
        spend_panel = balanced[[geo_col, date_col]].merge(sp, on=[geo_col, date_col], how="left")
        spend_panel[spend_col] = spend_panel[spend_col].fillna(0.0)

    cell_results: list[dict] = []
    k = len(cells)
    for i, cell_treats in enumerate(cells):
        pct_base = 10 + int(80 * i / k)
        _step(pct_base, f"Running cell {i+1}/{k}: {', '.join(cell_treats)}…")
        # Drop OTHER cells' markets (mirrors data %>% filter(!(location %in% unlist(locations[-c(cell)]))))
        other = [t for j, c in enumerate(cells) if j != i for t in c]
        sub = balanced[~balanced[geo_col].isin(other)].copy()

        # Per-cell incremental spend (overrides the manual `spend` for this cell's IA-ROAS).
        cell_spend = spend
        cell_inc_spend = None
        if spend_panel is not None:
            cell_inc_spend = compute_incremental_spend(
                spend_panel, spend_col, geo_col, date_col, cell_treats, start, end,
            )
            if cell_inc_spend:
                cell_spend = cell_inc_spend["incremental_spend"]

        data = lifex.GeoData(df=sub, location_col=geo_col, time_col=date_col, y_col=kpi_col)
        config = lifex.ExperimentConfig(
            treatment_locations=cell_treats,
            treatment_start_time=start,
            treatment_end_time=end,
            primary_kpi=kpi_col,
            secondary_kpis=secondary_kpis or [],
            spend=cell_spend, ltv_multiplier=ltv,
            alpha=alpha,
            scm_augment=scm_augment,  # type: ignore[arg-type]
            scm_fixed_effects=scm_fixed_effects,
            scm_inference=scm_inference,  # type: ignore[arg-type]
            scm_stat_test=scm_stat_test,  # type: ignore[arg-type]
            scm_conformal_ns=scm_conformal_ns,
            scm_conformal_grid=scm_conformal_grid,
            scm_conformal_ci_ns=scm_conformal_ci_ns,
        )
        results = lifex.LifeXExperiment(data, config).run()

        aggregate_ids = {id(e) for e in results.primary_aggregate_estimates}

        def _row(est) -> dict:
            row = est.to_row()
            row["pre_period_rmse"] = est.pre_period_rmse
            return row

        agg = [_row(e) for e in results.primary_aggregate_estimates]
        per_market = [_row(e) for e in results.primary_estimates if id(e) not in aggregate_ids]
        ens = results.to_dict().get("ensemble", {})

        # Per-cell parallel-trends diagnostic (uses cell's donor pool — same
        # `sub` panel that fed the estimators). Yields PT verdict for DiD
        # eligibility gate. parallel_trends.py expects State/Day/Sales col names.
        cell_pt_summary = None
        cell_pt_full = None
        try:
            pt_input = sub.rename(columns={
                geo_col: "State", date_col: "Day", kpi_col: "Sales",
            })
            pt_full = compute_parallel_trends_report(
                balanced_panel=pt_input,
                treatments=cell_treats,
                treatment_start=start,
                alpha=alpha,
            )
            cell_pt_summary = {
                "verdict": pt_full.get("verdict"),
                "aggregate_p": pt_full.get("aggregate_p"),
                "n_valid": pt_full.get("n_valid"),
                "n_failing": pt_full.get("n_failing"),
                "n_total_controls": pt_full.get("n_total_controls"),
                "split_date": pt_full.get("split_date"),
            }
            cell_pt_full = pt_full
        except Exception as e:
            import warnings
            warnings.warn(f"Cell {i+1} parallel trends failed: {e}")

        # Per-cell quality ranking — DiD now gated on per-cell PT verdict.
        try:
            cell_quality = evaluate_method_quality(agg, pt_summary=cell_pt_summary, mape_threshold=mape_threshold)
            cell_filtered = compute_filtered_ensemble(agg, cell_quality)
        except Exception:
            cell_quality, cell_filtered = {}, {}

        # Full per-cell PT report stays in memory — appended to cell_results
        # for the bg worker to stash in JOBS (no disk persistence in stateless
        # mode). The compact summary (cell_pt_summary) goes on the cell dict
        # directly so the result page banner can read it.
        cell_results.append({
            "cell_idx": i + 1,
            "name": (cell_names[i] if cell_names and i < len(cell_names) and cell_names[i] else f"Cell {i + 1}"),
            "treatments": cell_treats,
            "n_dropped_donors": len(other),
            "aggregate_estimates": agg,
            "per_market_estimates": per_market,
            "ensemble": ens,
            "method_quality": cell_quality,
            "ensemble_filtered": cell_filtered,
            "parallel_trends_summary": cell_pt_summary,
            "incremental_spend": cell_inc_spend,
            "charts": build_chart_payload(results, str(start)),
            "ia_roas": ens.get("ia_roas"),
            "ia_ltv_cac": ens.get("ia_ltv_cac"),
            "concordance": ens.get("concordance"),
            # Full per-cell PT report kept in memory under a "_pt_full" key —
            # the bg worker promotes this to JOBS so /parallel-trends/cell/<i>
            # can serve it without touching disk.
            "_pt_full": cell_pt_full,
        })

    # ── Pairwise winner_declaration: same logic as GeoLiftMultiCell ──
    # Compare each pair on the SCM aggregate's relative CI; if cell A's
    # lower bound > cell B's upper bound, A wins.
    pairwise: list[dict] = []
    from itertools import combinations
    for i, j in combinations(range(k), 2):
        a, b = cell_results[i], cell_results[j]
        a_scm = next((e for e in a["aggregate_estimates"] if e["method"] == "SCM"), None)
        b_scm = next((e for e in b["aggregate_estimates"] if e["method"] == "SCM"), None)
        winner = None
        if a_scm and b_scm:
            a_lo = a_scm.get("relative_ci_lower")
            a_hi = a_scm.get("relative_ci_upper")
            b_lo = b_scm.get("relative_ci_lower")
            b_hi = b_scm.get("relative_ci_upper")
            if None not in (a_lo, a_hi, b_lo, b_hi):
                if a_lo > b_hi:
                    winner = a.get("name") or ", ".join(a["treatments"])
                elif b_lo > a_hi:
                    winner = b.get("name") or ", ".join(b["treatments"])
        pairwise.append({
            "cell_a": a.get("name") or ", ".join(a["treatments"]),
            "cell_b": b.get("name") or ", ".join(b["treatments"]),
            "a_rel": a_scm.get("relative_effect") if a_scm else None,
            "b_rel": b_scm.get("relative_effect") if b_scm else None,
            "a_ci": [a_scm.get("relative_ci_lower"), a_scm.get("relative_ci_upper")] if a_scm else None,
            "b_ci": [b_scm.get("relative_ci_lower"), b_scm.get("relative_ci_upper")] if b_scm else None,
            "winner": winner,
        })

    meta = {
        "mode": "multicell",
        "panel": {
            "n_states": len(states),
            "n_days": int(balanced[date_col].nunique()),
            "n_rows": len(balanced),
            "date_min": str(pd.to_datetime(balanced[date_col]).min().date()),
            "date_max": str(pd.to_datetime(balanced[date_col]).max().date()),
            "geo_col": geo_col,
            "date_col": date_col,
            "kpi_col": kpi_col,
            "secondary_kpis": secondary_kpis or [],
        },
        "knobs": {
            "alpha": alpha,
            "scm_augment": scm_augment,
            "scm_fixed_effects": scm_fixed_effects,
            "scm_inference": scm_inference,
            "scm_stat_test": scm_stat_test,
            "scm_conformal_ns": scm_conformal_ns,
            "scm_conformal_grid": scm_conformal_grid,
            "scm_conformal_ci_ns": scm_conformal_ci_ns,
            "ci_level_pct": int(round((1 - alpha) * 100)),
            "random_seed": 123,
        },
        "cells": cell_results,
        "pairwise": pairwise,
        "config_summary": {
            "treatment_start_time": start, "treatment_end_time": end,
            "primary_kpi": kpi_col, "spend": spend, "ltv_multiplier": ltv,
            "n_cells": k,
        },
    }

    _step(100, "Done.")
    return meta


def run_lifex_on_csv(
    csv_path: Path,
    treatments: list[str],
    start: str,
    end: str,
    spend: float | None,
    ltv: float | None,
    alpha: float = 0.05,
    scm_augment: str = "none",
    scm_fixed_effects: bool = True,
    scm_inference: str = "conformal",
    scm_stat_test: str = "Negative",
    scm_conformal_ns: int = 1000,
    scm_conformal_grid: int = 30,
    scm_conformal_ci_ns: int = 500,
    geo_col: str = "State",
    date_col: str = "Day",
    kpi_col: str = "Sales",
    secondary_kpis: list[str] | None = None,
    spend_col: str | None = None,
    mape_threshold: float = 1.0,
    job_id: str | None = None,
) -> dict:
    """Run the full triangulation. Returns ``meta`` dict in-memory; nothing
    is written to disk. The per-cell parallel-trends report (when produced)
    is included under ``meta['parallel_trends_full']`` so the caller can
    stash it in JOBS for the PT route to read.
    """
    def _step(pct: int, msg: str) -> None:
        if job_id:
            _set_status(job_id, percent=pct, message=msg)

    _step(5, "Reading CSV…")
    df = pd.read_csv(csv_path)
    _step(10, f"Balancing panel ({geo_col} × {date_col})…")
    balanced = load_balanced_state_day_panel(df, geo_col=geo_col, date_col=date_col, y_col=kpi_col)
    states = sorted([str(g) for g in balanced[geo_col].unique()])
    for t in treatments:
        if t not in balanced[geo_col].values:
            raise ValueError(
                f"Treated geo {t!r} not in the balanced panel under {geo_col!r}. "
                f"Use exact names as in the file (e.g. {states[:3]} …)."
            )

    # Spend column → compute incremental test-market spend (GeoLift formula)
    # and use it as the IA-ROAS denominator instead of the manual `spend` input.
    incremental_spend_info = None
    if spend_col and spend_col in df.columns:
        spend_panel = df.groupby([geo_col, date_col], as_index=False)[spend_col].sum()
        spend_panel[date_col] = pd.to_datetime(spend_panel[date_col])
        spend_balanced = balanced[[geo_col, date_col]].merge(
            spend_panel, on=[geo_col, date_col], how="left"
        )
        spend_balanced[spend_col] = spend_balanced[spend_col].fillna(0.0)
        incremental_spend_info = compute_incremental_spend(
            spend_balanced, spend_col, geo_col, date_col, treatments, start, end,
        )
        if incremental_spend_info:
            spend = incremental_spend_info["incremental_spend"]

    data = lifex.GeoData(
        df=balanced,
        location_col=geo_col,
        time_col=date_col,
        y_col=kpi_col,
    )
    config = lifex.ExperimentConfig(
        treatment_locations=treatments,
        treatment_start_time=start,
        treatment_end_time=end,
        primary_kpi=kpi_col,
        secondary_kpis=secondary_kpis or [],
        spend=spend,
        ltv_multiplier=ltv,
        alpha=alpha,
        scm_augment=scm_augment,  # type: ignore[arg-type]
        scm_fixed_effects=scm_fixed_effects,
        scm_inference=scm_inference,  # type: ignore[arg-type]
        scm_stat_test=scm_stat_test,  # type: ignore[arg-type]
        scm_conformal_ns=scm_conformal_ns,
        scm_conformal_grid=scm_conformal_grid,
        scm_conformal_ci_ns=scm_conformal_ci_ns,
    )
    _step(20, "Fitting SCM (synthetic control)…")
    # Per-estimator progress hooks. SCM is the longest (especially with
    # ridge/elastic-net augmentation), BSTS is medium, DiD is fast.
    PHASE_PCT = {
        ("scm",  "start"): (20, "Fitting SCM (synthetic control)…"),
        ("scm",  "done"):  (50, "SCM done. Fitting BSTS…"),
        ("bsts", "start"): (50, "Fitting BSTS (Bayesian structural time series)…"),
        ("bsts", "done"):  (62, "BSTS done. Fitting DiD…"),
        ("did",  "start"): (62, "Fitting DiD (difference-in-differences)…"),
        ("did",  "done"):  (68, "DiD done. Building outputs…"),
    }
    def _on_phase(phase: str, status: str) -> None:
        item = PHASE_PCT.get((phase, status))
        if item:
            _step(item[0], item[1])

    results = lifex.LifeXExperiment(data, config).run(on_phase=_on_phase)
    _step(70, "Building outputs…")

    sec_df = results.secondary_table()
    prof_df = results.profitability_table()
    secondary_rows = sec_df.to_dict(orient="records") if not sec_df.empty else []
    profitability_rows = prof_df.to_dict(orient="records") if not prof_df.empty else []

    # Split estimates: one aggregate row per method (what the ensemble is
    # computed from) vs per-market detail rows.
    aggregate_ids = {id(e) for e in results.primary_aggregate_estimates}

    def _row(est) -> dict:
        row = est.to_row()
        row["pre_period_rmse"] = est.pre_period_rmse
        row["pre_period_correlation"] = est.pre_period_correlation
        return row

    aggregate_estimates = [_row(e) for e in results.primary_aggregate_estimates]
    per_market_estimates = [
        _row(e) for e in results.primary_estimates if id(e) not in aggregate_ids
    ]

    # ── Build downloadable artifacts via lifex.reporting.export ─────
    # Stash bytes on meta so /download/* routes can serve them later.
    # Falls back gracefully if export raises (broken backend / missing dep).
    html_bytes: Optional[bytes] = None
    csv_bytes: Optional[bytes] = None
    try:
        import tempfile as _tf
        with _tf.NamedTemporaryFile(suffix=".html", delete=False) as _h:
            results.export(_h.name, "html")
            _h.seek(0)
            html_bytes = Path(_h.name).read_bytes()
            Path(_h.name).unlink(missing_ok=True)
    except Exception as e:
        import warnings
        warnings.warn(f"HTML export failed: {e}")
    try:
        import tempfile as _tf
        with _tf.NamedTemporaryFile(suffix=".csv", delete=False) as _c:
            results.export(_c.name, "csv")
            csv_bytes = Path(_c.name).read_bytes()
            Path(_c.name).unlink(missing_ok=True)
    except Exception as e:
        import warnings
        warnings.warn(f"CSV export failed: {e}")

    # Data-health EDA — failures don't block the run; surface as flags.
    try:
        eda = compute_eda(
            df_raw=df, balanced=balanced,
            geo_col=geo_col, date_col=date_col, kpi_col=kpi_col,
            treatments=treatments, treatment_start=start,
        )
    except Exception as exc:  # noqa: BLE001 — EDA is diagnostic, never fatal.
        eda = {"error": f"{type(exc).__name__}: {exc}"}

    meta = {
        "panel": {
            "n_states": len(states),
            "n_days": int(balanced[date_col].nunique()),
            "n_rows": len(balanced),
            "date_min": str(pd.to_datetime(balanced[date_col]).min().date()),
            "date_max": str(pd.to_datetime(balanced[date_col]).max().date()),
            "geo_col": geo_col,
            "date_col": date_col,
            "kpi_col": kpi_col,
            "secondary_kpis": secondary_kpis or [],
        },
        "_html_bytes": html_bytes,
        "_csv_bytes": csv_bytes,
        "knobs": {
            "alpha": alpha,
            "scm_augment": scm_augment,
            "scm_fixed_effects": scm_fixed_effects,
            "scm_inference": scm_inference,
            "scm_stat_test": scm_stat_test,
            "scm_conformal_ns": scm_conformal_ns,
            "scm_conformal_grid": scm_conformal_grid,
            "scm_conformal_ci_ns": scm_conformal_ci_ns,
            "random_seed": config.random_seed,
            "ci_level_pct": int(round((1 - alpha) * 100)),
        },
        "summary_text": results.summary(),
        "payload": results.to_dict(),
        "aggregate_estimates": aggregate_estimates,
        "per_market_estimates": per_market_estimates,
        "secondary_estimates": secondary_rows,
        "profitability": profitability_rows,
        "incremental_spend": incremental_spend_info,  # GeoLift-style spend breakdown
        "charts": build_chart_payload(results, str(start)),
        "eda": eda,
    }

    _step(85, "Computing parallel-trends diagnostic…")
    pt_report_full = None
    try:
        # parallel_trends.py expects columns named State/Day/Sales — alias them.
        pt_input = balanced.rename(columns={
            geo_col: "State", date_col: "Day", kpi_col: "Sales",
        })
        pt_report_full = compute_parallel_trends_report(
            balanced_panel=pt_input,
            treatments=treatments,
            treatment_start=start,
            alpha=alpha,
        )
        meta["parallel_trends_summary"] = {
            "verdict": pt_report_full.get("verdict"),
            "aggregate_p": pt_report_full.get("aggregate_p"),
            "n_valid": pt_report_full.get("n_valid"),
            "n_failing": pt_report_full.get("n_failing"),
            "n_total_controls": pt_report_full.get("n_total_controls"),
        }
    except Exception as e:
        import warnings
        warnings.warn(f"Parallel trends diagnostic failed: {e}")

    # ── Method-quality ranking + filtered ensemble ──────────────────
    try:
        quality = evaluate_method_quality(
            aggregate_estimates,
            meta.get("parallel_trends_summary"),
            mape_threshold=mape_threshold,
        )
        filtered = compute_filtered_ensemble(aggregate_estimates, quality)
        meta["method_quality"] = quality
        meta["ensemble_filtered"] = filtered
    except Exception as e:
        import warnings
        warnings.warn(f"Method-quality ranking failed: {e}")

    # Stash the full PT report on meta so the bg worker can hand it to JOBS
    # for the /parallel-trends route to read. Not persisted to disk.
    if pt_report_full is not None:
        meta["_pt_report_full"] = pt_report_full

    _step(100, "Done.")
    return meta


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/detect-locations")
def detect_locations():
    """Read the uploaded CSV inline and return column metadata + suggested
    mapping + balanced-panel summary. Stateless — nothing is saved to disk."""
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file"}), 400
    if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify({"error": "not a CSV"}), 400
    src = f.stream
    fname = f.filename
    try:
        df = pd.read_csv(src)
        info = detect_columns(df)
        sug = info["suggested"]
        # Allow caller to override the auto-detected column choices.
        geo_col   = (request.form.get("geo_col")   or sug.get("geo")   or "State")
        date_col  = (request.form.get("date_col")  or sug.get("date")  or "Day")
        kpi_col   = (request.form.get("kpi_col")   or sug.get("kpi")   or "Sales")
        spend_col = (request.form.get("spend_col") or sug.get("spend") or "")

        # Locations under the chosen geo column. We don't pre-compute the
        # full balance here when only column-detection is needed (caller may
        # be just exploring) — we just return distinct geo values.
        all_geos = sorted([str(g) for g in df[geo_col].dropna().unique().tolist()]) if geo_col in df.columns else []

        # Try to balance under the chosen columns to surface dropped-info
        # & panel stats. If the chosen columns are bad, return columns + suggestions
        # without erroring so the UI can let the user fix the mapping.
        panel_stats = None
        dropped_info: list[dict] = []
        try:
            balanced = load_balanced_state_day_panel(df, geo_col=geo_col, date_col=date_col, y_col=kpi_col)
            kept = sorted([str(g) for g in balanced[geo_col].unique().tolist()])
            kept_lower = {s.lower() for s in kept}
            dropped = [s for s in all_geos if s.lower() not in kept_lower]
            day_counts = (
                df.assign(_d=pd.to_datetime(df[date_col], errors="coerce"))
                  .groupby(geo_col)["_d"].nunique().to_dict()
            )
            max_days = max(day_counts.values()) if day_counts else 0
            dropped_info = [
                {"state": s, "days": int(day_counts.get(s, 0)), "needed": int(max_days)}
                for s in dropped
            ]
            panel_stats = {
                "n_states": len(kept),
                "n_days": int(balanced[date_col].nunique()),
                "date_min": str(balanced[date_col].min().date()),
                "date_max": str(balanced[date_col].max().date()),
                "locations": kept,
            }
        except Exception as bal_err:
            # Bad column choice (e.g. date_col can't be parsed). Return
            # columns + suggestions so UI can prompt user to remap.
            panel_stats = {"error": str(bal_err)}

        return jsonify({
            "filename": fname,
            "columns": info["columns"],
            "suggested": sug,
            "selected": {"geo": geo_col, "date": date_col, "kpi": kpi_col, "spend": spend_col},
            "locations": (panel_stats or {}).get("locations", all_geos),
            "n_states": (panel_stats or {}).get("n_states", len(all_geos)),
            "n_days": (panel_stats or {}).get("n_days"),
            "date_min": (panel_stats or {}).get("date_min"),
            "date_max": (panel_stats or {}).get("date_max"),
            "dropped": dropped_info,
            "panel_error": (panel_stats or {}).get("error"),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.post("/run")
def run_analysis():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Please choose a CSV file.", "error")
        return redirect(url_for("index"))
    if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
        flash("Only .csv files are supported.", "error")
        return redirect(url_for("index"))

    mode = request.form.get("mode", "single").strip()
    cells: list[list[str]] = []
    cell_names: list[str] = []
    if mode == "multicell":
        try:
            raw_cells = json.loads(request.form.get("cells_json", "[]"))
            cells = [[str(s).strip() for s in c if str(s).strip()] for c in raw_cells]
            cells = [c for c in cells if c]
        except Exception:
            cells = []
        try:
            raw_names = json.loads(request.form.get("cell_names_json", "[]"))
            if isinstance(raw_names, list):
                cell_names = [str(n).strip() for n in raw_names]
        except Exception:
            cell_names = []
        if len(cells) < 2:
            flash("Multi-cell mode needs at least 2 non-empty cells.", "error")
            return redirect(url_for("index"))
        # Pad/truncate names to align with cells; fall back to "Cell N".
        cell_names = [
            (cell_names[i] if i < len(cell_names) and cell_names[i] else f"Cell {i + 1}")
            for i in range(len(cells))
        ]
        # Flatten for downstream validation; the run is dispatched per-cell.
        treatments = [t for c in cells for t in c]
    else:
        treatments = parse_treatments(request.form.get("treatments", ""))
        if not treatments:
            flash("Enter at least one treated state (exact name as in the CSV).", "error")
            return redirect(url_for("index"))

    start = request.form.get("start", "").strip()
    end = request.form.get("end", "").strip()
    if not start or not end:
        flash("Treatment start and end dates are required.", "error")
        return redirect(url_for("index"))

    spend_raw = request.form.get("spend", "").strip()
    ltv_raw = request.form.get("ltv", "").strip()
    spend = float(spend_raw) if spend_raw else None
    ltv = float(ltv_raw) if ltv_raw else None
    analysis_name = request.form.get("name", "").strip() or None

    # SCM Configuration parameters
    alpha_raw = request.form.get("alpha", "").strip()
    try:
        alpha = float(alpha_raw) if alpha_raw else 0.05
    except ValueError:
        alpha = 0.05
    if not (0.0 < alpha < 1.0):
        alpha = 0.05

    # Map scm_model form value to config fields
    scm_model = request.form.get("scm_model", "none").strip()
    if scm_model not in {"none", "ridge", "elastic_net"}:
        scm_model = "none"
    # Translate form dropdown to internal config representation:
    # "none" → scm_augment="none" (no augmentation)
    # "ridge" → scm_augment="ridge" (ridge augmentation)
    # "elastic_net" → scm_augment="elastic_net" (elastic-net augmentation)
    scm_augment = scm_model

    # Fixed effects toggle (checkbox sends "true" when checked, absent when unchecked)
    scm_fixed_effects = request.form.get("scm_fixed_effects") == "true"

    # Inference method
    scm_inference = request.form.get("scm_inference", "conformal").strip()
    if scm_inference not in {"conformal", "placebo"}:
        scm_inference = "conformal"

    # Test direction/stat_test
    scm_stat_test = request.form.get("scm_stat_test", "Negative").strip()
    if scm_stat_test not in {"Positive", "Negative", "Total"}:
        scm_stat_test = "Negative"

    # Conformal-inference cost knobs (higher → tighter p-values / CIs, slower).
    def _intf(name: str, default: int, lo: int, hi: int) -> int:
        raw = request.form.get(name, "").strip()
        if not raw:
            return default
        try:
            v = int(float(raw))
        except ValueError:
            return default
        return max(lo, min(hi, v))

    scm_conformal_ns    = _intf("scm_conformal_ns",    1000, 50, 20000)
    scm_conformal_grid  = _intf("scm_conformal_grid",    30,  5,   200)
    scm_conformal_ci_ns = _intf("scm_conformal_ci_ns",  500, 50, 20000)

    # Pre-period MASE cutoff — eligibility gate for SCM/BSTS.
    # MASE = MAE / naive-last-value MAE; <1 beats naive, default 1.0.
    # (Form field still named mape_threshold for backward compat.)
    mape_raw = request.form.get("mape_threshold", "").strip()
    try:
        mape_threshold = float(mape_raw) if mape_raw else 1.0
    except ValueError:
        mape_threshold = 1.0
    if not (0.0 < mape_threshold <= 100.0):
        mape_threshold = 1.0

    # ── Column mapping (auto-detected, user-overridable) ─────────────
    geo_col   = (request.form.get("geo_col")   or "State").strip()  or "State"
    date_col  = (request.form.get("date_col")  or "Day").strip()    or "Day"
    kpi_col   = (request.form.get("kpi_col")   or "Sales").strip()  or "Sales"
    spend_col = (request.form.get("spend_col") or "").strip() or None
    # Secondary KPIs come as a JSON array (multi-select) or comma list.
    secondary_kpis: list[str] = []
    raw_sec = request.form.get("secondary_kpis", "").strip()
    if raw_sec:
        try:
            parsed = json.loads(raw_sec)
            if isinstance(parsed, list):
                secondary_kpis = [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            secondary_kpis = [s.strip() for s in raw_sec.split(",") if s.strip()]
    secondary_kpis = [c for c in secondary_kpis if c not in {geo_col, date_col, kpi_col, spend_col or ""}]

    job_id = str(uuid.uuid4())
    # Temp file for the duration of the job only; deleted after run finishes.
    safe = secure_filename(f.filename) or "upload.csv"
    upload_path = UPLOAD_DIR / f"{job_id}_{safe}"
    f.save(upload_path)

    _set_status(
        job_id,
        state="running", percent=0, message="Queued…",
        name=analysis_name, started_at=time.time(),
    )

    def _bg():
        try:
            if mode == "multicell":
                meta = run_multicell_on_csv(
                    upload_path, cells, start, end, spend, ltv,
                    alpha=alpha,
                    scm_augment=scm_augment,
                    scm_fixed_effects=scm_fixed_effects,
                    scm_inference=scm_inference,
                    scm_stat_test=scm_stat_test,
                    scm_conformal_ns=scm_conformal_ns,
                    scm_conformal_grid=scm_conformal_grid,
                    scm_conformal_ci_ns=scm_conformal_ci_ns,
                    geo_col=geo_col,
                    date_col=date_col,
                    kpi_col=kpi_col,
                    secondary_kpis=secondary_kpis,
                    spend_col=spend_col,
                    mape_threshold=mape_threshold,
                    cell_names=cell_names,
                    job_id=job_id,
                )
                # Promote per-cell PT reports from meta into JOBS for the
                # /parallel-trends/cell/<i> route to read. Strip from meta so
                # the result-page template doesn't carry the heavy blob.
                pt_cells = {}
                for c in meta.get("cells", []):
                    pt_full = c.pop("_pt_full", None)
                    if pt_full is not None:
                        pt_cells[c["cell_idx"]] = pt_full
                with JOBS_LOCK:
                    JOBS[job_id]["meta"] = meta
                    JOBS[job_id]["pt_cells"] = pt_cells
            else:
                meta = run_lifex_on_csv(
                    upload_path, treatments, start, end, spend, ltv,
                    alpha=alpha,
                    scm_augment=scm_augment,
                    scm_fixed_effects=scm_fixed_effects,
                    scm_inference=scm_inference,
                    scm_stat_test=scm_stat_test,
                    scm_conformal_ns=scm_conformal_ns,
                    scm_conformal_grid=scm_conformal_grid,
                    scm_conformal_ci_ns=scm_conformal_ci_ns,
                    geo_col=geo_col,
                    date_col=date_col,
                    kpi_col=kpi_col,
                    secondary_kpis=secondary_kpis,
                    spend_col=spend_col,
                    mape_threshold=mape_threshold,
                    job_id=job_id,
                )
                pt_full = meta.pop("_pt_report_full", None)
                with JOBS_LOCK:
                    JOBS[job_id]["meta"] = meta
                    if pt_full is not None:
                        JOBS[job_id]["pt_report"] = pt_full
            _set_status(job_id, state="done", percent=100, message="Done.")
        except Exception as e:
            _set_status(job_id, state="failed", percent=100, message=str(e))
        finally:
            # Stateless mode — the uploaded CSV is no longer needed once the
            # run completes (success or fail). Delete to free /tmp.
            try:
                upload_path.unlink(missing_ok=True)
            except Exception:
                pass

    threading.Thread(target=_bg, name=f"parallax-{job_id[:8]}", daemon=True).start()
    return redirect(url_for("progress", job_id=job_id))


@app.route("/progress/<job_id>")
def progress(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    return render_template("progress.html", job_id=job_id)


@app.route("/status/<job_id>")
def job_status(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        return jsonify({"state": "invalid"}), 400
    s = _get_status(job_id)
    if not s:
        return jsonify({"state": "unknown", "percent": 0,
                        "message": "Job not found (server may have restarted)."})
    return jsonify(s)


@app.route("/results/<job_id>")
def results(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    job = _get_job(job_id)
    meta = job.get("meta")
    if not meta:
        flash("Result no longer available (server restarted or memory evicted).", "error")
        return redirect(url_for("index"))
    if meta.get("mode") == "multicell":
        return render_template("result_multicell.html", job_id=job_id, meta=meta)
    return render_template("result.html", job_id=job_id, meta=meta)


@app.route("/results/<job_id>/parallel-trends")
def parallel_trends(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    job = _get_job(job_id)
    pt = job.get("pt_report")
    meta = job.get("meta")
    if not pt or not meta:
        flash("Parallel-trends report not available (job expired).", "error")
        return redirect(url_for("results", job_id=job_id))
    return render_template("parallel_trends.html", job_id=job_id, pt=pt, meta=meta)


@app.route("/results/<job_id>/parallel-trends/cell/<int:cell_idx>")
def parallel_trends_cell(job_id: str, cell_idx: int):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    job = _get_job(job_id)
    pt = (job.get("pt_cells") or {}).get(cell_idx)
    meta = job.get("meta")
    if not pt or not meta:
        flash(f"Parallel-trends report not available for cell {cell_idx} (job expired).", "error")
        return redirect(url_for("results", job_id=job_id))
    return render_template("parallel_trends.html", job_id=job_id, pt=pt, meta=meta, cell_idx=cell_idx)


# ───────────────────────────────────────────────────────────────────────
# Result downloads — serve the export artifacts stashed on meta at job-end.
#
# ``run_lifex_on_csv`` calls ``TriangulatedResult.export(...)`` for html and
# csv and parks the bytes on ``meta["_html_bytes"]`` / ``meta["_csv_bytes"]``.
# JSON is built on demand from the (jsonable) meta blob with the byte keys
# stripped. All three routes 404-redirect with a flash if the job is gone or
# the export failed.
# ───────────────────────────────────────────────────────────────────────


def _strip_meta_for_json(meta: dict) -> dict:
    """Drop non-jsonable byte caches before serialising meta for download."""
    return {k: v for k, v in meta.items() if not k.startswith("_")}


@app.route("/download/html/<job_id>")
def download_report(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    meta = (_get_job(job_id) or {}).get("meta") or {}
    blob = meta.get("_html_bytes")
    if not blob:
        flash("HTML report not available (job expired or export failed).", "error")
        return redirect(url_for("results", job_id=job_id))
    return send_file(
        BytesIO(blob),
        mimetype="text/html",
        as_attachment=True,
        download_name=f"lifex_report_{job_id[:8]}.html",
    )


@app.route("/download/json/<job_id>")
def download_json(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    job = _get_job(job_id)
    meta = job.get("meta")
    if not meta:
        flash("Result no longer available (job expired).", "error")
        return redirect(url_for("results", job_id=job_id))
    payload = {"meta": _strip_meta_for_json(meta)}
    if job.get("pt_report") is not None:
        payload["parallel_trends"] = job["pt_report"]
    if job.get("pt_cells"):
        payload["parallel_trends_cells"] = job["pt_cells"]
    blob = json.dumps(payload, default=str, indent=2).encode("utf-8")
    return send_file(
        BytesIO(blob),
        mimetype="application/json",
        as_attachment=True,
        download_name=f"lifex_result_{job_id[:8]}.json",
    )


@app.route("/download/csv/<job_id>")
def download_csv(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    meta = (_get_job(job_id) or {}).get("meta") or {}
    blob = meta.get("_csv_bytes")
    if not blob:
        flash("CSV export not available (job expired or export failed).", "error")
        return redirect(url_for("results", job_id=job_id))
    return send_file(
        BytesIO(blob),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"lifex_result_{job_id[:8]}.csv",
    )


# ───────────────────────────────────────────────────────────────────────
# Market Design — pre-experiment workflow.
#
# Wraps four pure-library entry points behind a single page:
#   * ``MarketSelector``      → rank candidate (treatment, control) splits
#   * ``PowerAnalysis``       → frequentist + SCM power curves for the pick
#   * ``PrePeriodValidator``  → correlation, parallel trends, stationarity
#   * ``SCMDiagnostics``      → fit ranking, heteroskedasticity, design
#                                 adequacy ("ok / warn / fail") for the pick
#
# All four come from ``lifex.*``. The result is rendered inline (no jobs
# queue — these all complete in seconds for typical state-day panels).
# ───────────────────────────────────────────────────────────────────────


def _row_to_jsonable(d):
    """numpy / pandas scalars → Python primitives so jsonify is happy."""
    out = {}
    for k, v in d.items():
        if hasattr(v, "item"):
            try:
                out[k] = v.item()
                continue
            except Exception:
                pass
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            out[k] = None
        else:
            out[k] = v
    return out


@app.route("/design")
def design_page():
    return render_template("design.html")


@app.post("/design/run")
def design_run():
    """Single endpoint that runs market selection + (for the top
    candidate) power analysis, pre-period validation, and SCM
    diagnostics. Returns JSON consumed by ``design.html``."""
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file"}), 400
    if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify({"error": "not a CSV"}), 400

    try:
        df = pd.read_csv(f.stream)
        info = detect_columns(df)
        sug = info["suggested"]
        geo_col   = (request.form.get("geo_col")   or sug.get("geo")   or "State")
        date_col  = (request.form.get("date_col")  or sug.get("date")  or "Day")
        kpi_col   = (request.form.get("kpi_col")   or sug.get("kpi")   or "Sales")

        balanced = load_balanced_state_day_panel(df, geo_col=geo_col, date_col=date_col, y_col=kpi_col)

        # Design knobs (with sensible defaults).
        try:
            treatment_periods = int(request.form.get("treatment_periods", "28"))
        except ValueError:
            treatment_periods = 28
        try:
            n_test_markets_raw = (request.form.get("n_test_markets") or "1,2,3").strip()
            n_test_markets = [int(x.strip()) for x in n_test_markets_raw.split(",") if x.strip()]
            if not n_test_markets:
                n_test_markets = [1, 2, 3]
        except ValueError:
            n_test_markets = [1, 2, 3]
        try:
            target_effect = float(request.form.get("target_effect", "0.10"))
        except ValueError:
            target_effect = 0.10
        try:
            cpic = float(request.form.get("cpic", "0") or 0)
        except ValueError:
            cpic = 0.0
        try:
            alpha = float(request.form.get("alpha", "0.10"))
        except ValueError:
            alpha = 0.10
        try:
            max_combos = int(request.form.get("max_combinations", "30"))
        except ValueError:
            max_combos = 30
        try:
            lookback_window = int(request.form.get("lookback_window", "1"))
        except ValueError:
            lookback_window = 1

        # ── Build GeoData ────────────────────────────────────────
        gd = lifex.GeoData(
            df=balanced,
            location_col=geo_col,
            time_col=date_col,
            y_col=kpi_col,
        )

        # ── 1. Market selection (rank candidate splits) ──────────
        selector = lifex.MarketSelector(
            data=gd,
            treatment_periods=treatment_periods,
            n_test_markets=n_test_markets,
            target_effect_size=target_effect,
            cpic=cpic,
            alpha=alpha,
            max_combinations_per_k=max_combos,
            lookback_window=lookback_window,
        )
        sel_result = selector.run()
        ranked = []
        for c in sel_result.ranked_candidates:
            ranked.append({
                "rank": c.rank,
                "treatment": c.treatment_locations,
                "n_treatment": len(c.treatment_locations),
                "n_control": len(c.control_locations),
                "mde": None if not (c.mde == c.mde) or c.mde == float("inf") else float(c.mde),
                "power_at_target": float(c.power_at_target) if c.power_at_target == c.power_at_target else None,
                "pre_period_mape": float(c.pre_period_mape) if c.pre_period_mape == c.pre_period_mape else None,
                "pre_period_correlation": float(c.pre_period_correlation) if c.pre_period_correlation == c.pre_period_correlation else None,
                "investment_needed": (None if c.investment_needed == float("inf")
                                      else float(c.investment_needed)),
                "abs_lift_in_zero": (None if not (c.abs_lift_in_zero == c.abs_lift_in_zero)
                                     else float(c.abs_lift_in_zero)),
            })

        if not sel_result.best_candidate:
            return jsonify({
                "selection": {"ranked": [], "metadata": sel_result.metadata},
                "error": "Market selection returned no candidates — check the panel and parameters.",
            })

        best = sel_result.best_candidate
        best_treatment = list(best.treatment_locations)

        # ── 2. Power analysis on the winning candidate ───────────
        power = lifex.PowerAnalysis(
            data=gd,
            treatment_locations=best_treatment,
            treatment_periods=treatment_periods,
            alpha=alpha,
        )
        try:
            power_summary = power.summary()
            power_rows = [_row_to_jsonable(r._asdict() if hasattr(r, "_asdict") else dict(r))
                          for _, r in power_summary.iterrows()]
        except Exception as e:
            power_rows = []
            power_err = str(e)
        else:
            power_err = None

        # ── 3. PrePeriodValidator ────────────────────────────────
        # Validator wants a treatment_start_time on the ExperimentConfig.
        # Use the start of the proposed test window.
        all_times = sorted(balanced[date_col].unique())
        if len(all_times) < treatment_periods + 5:
            return jsonify({"error": "Not enough time periods for design (need pre + post)."}), 400
        treatment_start = all_times[-treatment_periods]
        validator_cfg = lifex.ExperimentConfig(
            treatment_locations=best_treatment,
            treatment_start_time=treatment_start,
            treatment_end_time=all_times[-1],
            primary_kpi=kpi_col,
        )
        try:
            v = lifex.PrePeriodValidator().run(gd, validator_cfg)
            validator = {
                "correlation": float(v["correlation"]) if v["correlation"] == v["correlation"] else None,
                "parallel_trends_p": float(v["parallel_trends_p"]) if v["parallel_trends_p"] == v["parallel_trends_p"] else None,
                "stationarity_treated": {
                    k: (float(val) if val == val else None)
                    for k, val in v["stationarity_treated"].items()
                },
            }
        except Exception as e:
            validator = {"error": str(e)}

        # ── 4. SCM diagnostics on the winning candidate ──────────
        try:
            scm = lifex.SCMEstimator(alpha=alpha).fit(gd, validator_cfg)
            scm.estimate()
            diag = lifex.SCMDiagnostics(scm)
            rank_df = diag.rank_fits()
            hetero_df = diag.heteroskedasticity_report()
            adequacy = diag.test_period_adequacy().to_dict()
            scm_diagnostics = {
                "rank_fits": [_row_to_jsonable(r) for r in rank_df.to_dict(orient="records")],
                "heteroskedasticity": [_row_to_jsonable(r) for r in hetero_df.to_dict(orient="records")],
                "adequacy": _row_to_jsonable(adequacy),
            }
        except Exception as e:
            scm_diagnostics = {"error": str(e)}

        return jsonify({
            "panel": {
                "n_locations": int(balanced[geo_col].nunique()),
                "n_days": int(balanced[date_col].nunique()),
                "date_min": str(pd.to_datetime(all_times[0]).date()),
                "date_max": str(pd.to_datetime(all_times[-1]).date()),
                "geo_col": geo_col, "date_col": date_col, "kpi_col": kpi_col,
            },
            "knobs": {
                "treatment_periods": treatment_periods,
                "n_test_markets": n_test_markets,
                "target_effect": target_effect,
                "alpha": alpha,
                "lookback_window": lookback_window,
                "max_combinations": max_combos,
                "treatment_start": str(pd.to_datetime(treatment_start).date()),
            },
            "selection": {
                "ranked": ranked,
                "best": {
                    "treatment": best_treatment,
                    "control_n": len(best.control_locations),
                },
                "metadata": sel_result.metadata,
            },
            "power": {"rows": power_rows, "error": power_err},
            "validator": validator,
            "scm_diagnostics": scm_diagnostics,
        })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)
