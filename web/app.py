"""Flask UI to upload a geo sales CSV and run LifeX triangulation."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

import lifex
from parallel_trends import compute_parallel_trends_report
from ranking import evaluate_method_quality, compute_filtered_ensemble

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LIFEX_DATA_DIR", Path.home() / ".lifex")).expanduser()
UPLOAD_DIR = DATA_DIR / "uploads"
RESULTS_DIR = DATA_DIR / "results"
HISTORY_FILE = DATA_DIR / "history.json"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXT = {".csv"}
MAX_CONTENT_LENGTH = 120 * 1024 * 1024  # 120 MB

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-lifex-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# In-memory job status registry. Lost on restart, but jobs that finished
# successfully are recoverable from history.json + RESULTS_DIR/<job_id>/meta.json.
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _set_status(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        JOBS.setdefault(job_id, {}).update(fields)
        JOBS[job_id]["updated_at"] = time.time()


def _get_status(job_id: str) -> dict:
    with JOBS_LOCK:
        return dict(JOBS.get(job_id, {}))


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


def load_history() -> list[dict]:
    if HISTORY_FILE.is_file():
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_history(record: dict) -> None:
    history = load_history()
    history.insert(0, record)  # newest first
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, default=str)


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
    out_dir: Path,
    alpha: float = 0.05,
    scm_augment: str = "none",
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

    out_dir.mkdir(parents=True, exist_ok=True)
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

        # Per-cell PT report stored separately (heavy: base64 plots).
        if cell_pt_full is not None:
            try:
                pt_path = out_dir / f"parallel_trends_cell_{i+1}.json"
                with open(pt_path, "w", encoding="utf-8") as f:
                    json.dump(cell_pt_full, f, default=str)
            except Exception:
                pass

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
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    _step(100, "Done.")
    return meta


def run_lifex_on_csv(
    csv_path: Path,
    treatments: list[str],
    start: str,
    end: str,
    spend: float | None,
    ltv: float | None,
    out_dir: Path,
    alpha: float = 0.05,
    scm_augment: str = "none",
    scm_fixed_effects: bool = True,
    scm_inference: str = "conformal",
    scm_stat_test: str = "Negative",
    geo_col: str = "State",
    date_col: str = "Day",
    kpi_col: str = "Sales",
    secondary_kpis: list[str] | None = None,
    spend_col: str | None = None,
    mape_threshold: float = 1.0,
    job_id: str | None = None,
) -> dict:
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
    out_dir.mkdir(parents=True, exist_ok=True)
    results.export(str(out_dir / "report.html"), format="html")
    results.export(str(out_dir / "results.json"), format="json")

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
        "knobs": {
            "alpha": alpha,
            "scm_augment": scm_augment,
            "scm_fixed_effects": scm_fixed_effects,
            "scm_inference": scm_inference,
            "scm_stat_test": scm_stat_test,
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
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    _step(85, "Computing parallel-trends diagnostic…")
    # ── Parallel trends diagnostic (heavy, save separately) ─────────
    try:
        # parallel_trends.py expects columns named State/Day/Sales — alias them.
        pt_input = balanced.rename(columns={
            geo_col: "State",
            date_col: "Day",
            kpi_col: "Sales",
        })
        pt_report = compute_parallel_trends_report(
            balanced_panel=pt_input,
            treatments=treatments,
            treatment_start=start,
            alpha=alpha,
        )
        with open(out_dir / "parallel_trends.json", "w", encoding="utf-8") as f:
            json.dump(pt_report, f, default=str)
        # Keep a compact summary in meta for the main results page banner
        meta["parallel_trends_summary"] = {
            "verdict": pt_report.get("verdict"),
            "aggregate_p": pt_report.get("aggregate_p"),
            "n_valid": pt_report.get("n_valid"),
            "n_failing": pt_report.get("n_failing"),
            "n_total_controls": pt_report.get("n_total_controls"),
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

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    _step(100, "Done.")
    return meta


@app.route("/")
def index():
    return render_template("index.html")


def _resolve_reuse_upload(reuse_job_id: str) -> Path | None:
    if not reuse_job_id or not re.match(r"^[a-f0-9-]{36}$", reuse_job_id):
        return None
    matches = sorted(UPLOAD_DIR.glob(f"{reuse_job_id}_*"))
    return matches[0] if matches else None


@app.post("/detect-locations")
def detect_locations():
    """Read CSV (newly uploaded OR a previously-stashed one referenced by
    ``reuse_job_id``) and return distinct balanced-panel locations."""
    f = request.files.get("file")
    reuse_job_id = request.form.get("reuse_job_id", "").strip()
    src = None
    fname = None
    if f and f.filename:
        if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
            return jsonify({"error": "not a CSV"}), 400
        src = f.stream
        fname = f.filename
    elif reuse_job_id:
        path = _resolve_reuse_upload(reuse_job_id)
        if not path:
            return jsonify({"error": "previous upload not found"}), 404
        src = open(path, "rb")
        fname = path.name
    else:
        return jsonify({"error": "no file"}), 400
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
    reuse_job_id = request.form.get("reuse_job_id", "").strip()
    reused_path: Path | None = None
    if (not f or not f.filename) and reuse_job_id:
        reused_path = _resolve_reuse_upload(reuse_job_id)
        if not reused_path:
            flash("Previous upload no longer available — please re-upload your CSV.", "error")
            return redirect(url_for("index"))
    elif not f or not f.filename:
        flash("Please choose a CSV file.", "error")
        return redirect(url_for("index"))
    else:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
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
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if reused_path is not None:
        # Copy stashed CSV under the new job_id so each run owns its file.
        safe = reused_path.name.split("_", 1)[-1] if "_" in reused_path.name else reused_path.name
        upload_path = UPLOAD_DIR / f"{job_id}_{safe}"
        try:
            import shutil
            shutil.copyfile(reused_path, upload_path)
        except Exception:
            upload_path = reused_path  # fall back to direct read
    else:
        safe = secure_filename(f.filename) or "upload.csv"
        upload_path = UPLOAD_DIR / f"{job_id}_{safe}"
        f.save(upload_path)
    out_dir = RESULTS_DIR / job_id

    _set_status(
        job_id,
        state="running", percent=0, message="Queued…",
        name=analysis_name, started_at=time.time(),
    )

    def _bg():
        try:
            if mode == "multicell":
                meta = run_multicell_on_csv(
                    upload_path, cells, start, end, spend, ltv, out_dir,
                    alpha=alpha,
                    scm_augment=scm_augment,
                    scm_fixed_effects=scm_fixed_effects,
                    scm_inference=scm_inference,
                    scm_stat_test=scm_stat_test,
                    geo_col=geo_col,
                    date_col=date_col,
                    kpi_col=kpi_col,
                    secondary_kpis=secondary_kpis,
                    spend_col=spend_col,
                    mape_threshold=mape_threshold,
                    cell_names=cell_names,
                    job_id=job_id,
                )
                # History: average lift = mean of per-cell SCM relative_effect
                cell_lifts = [
                    next((e["relative_effect"] for e in c["aggregate_estimates"] if e["method"] == "SCM"), None)
                    for c in meta["cells"]
                ]
                cell_lifts = [x for x in cell_lifts if x is not None]
                avg_lift = sum(cell_lifts) / len(cell_lifts) if cell_lifts else None
                history_record = {
                    "job_id": job_id, "name": analysis_name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "filename": safe,
                    "treatments": treatments,  # flattened
                    "cells": cells,
                    "start": start, "end": end,
                    "spend": spend, "ltv": ltv,
                    "alpha": alpha,
                    "scm_augment": scm_augment,
                    "scm_fixed_effects": scm_fixed_effects,
                    "scm_inference": scm_inference,
                    "scm_stat_test": scm_stat_test,
                    "mode": "multicell",
                    "panel": meta.get("panel", {}),
                    "average_lift": avg_lift, "median_lift": None,
                    "ia_roas": None, "ia_ltv_cac": None,
                }
            else:
                meta = run_lifex_on_csv(
                    upload_path, treatments, start, end, spend, ltv, out_dir,
                    alpha=alpha,
                    scm_augment=scm_augment,
                    scm_fixed_effects=scm_fixed_effects,
                    scm_inference=scm_inference,
                    scm_stat_test=scm_stat_test,
                    geo_col=geo_col,
                    date_col=date_col,
                    kpi_col=kpi_col,
                    secondary_kpis=secondary_kpis,
                    spend_col=spend_col,
                    mape_threshold=mape_threshold,
                    job_id=job_id,
                )
                ens = meta.get("payload", {}).get("ensemble", {})
                # Prefer filtered ensemble (excludes methods that fail their
                # quality gate). Falls back to raw ensemble if ranking didn't run.
                ens_f = meta.get("ensemble_filtered") or {}
                avg_l = ens_f.get("average_lift") if ens_f.get("average_lift") is not None else ens.get("average_lift")
                med_l = ens_f.get("median_lift")  if ens_f.get("median_lift")  is not None else ens.get("median_lift")
                history_record = {
                    "job_id": job_id, "name": analysis_name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "filename": safe,
                    "treatments": treatments,
                    "start": start, "end": end,
                    "spend": spend, "ltv": ltv,
                    "alpha": alpha,
                    "scm_augment": scm_augment,
                    "scm_fixed_effects": scm_fixed_effects,
                    "scm_inference": scm_inference,
                    "scm_stat_test": scm_stat_test,
                    "mode": "single",
                    "panel": meta.get("panel", {}),
                    "average_lift": avg_l,
                    "median_lift": med_l,
                    "methods_included": ens_f.get("methods_included") or [],
                    "methods_excluded": ens_f.get("methods_excluded") or [],
                    "ia_roas": ens.get("ia_roas"),
                    "ia_ltv_cac": ens.get("ia_ltv_cac"),
                }
            save_history(history_record)
            _set_status(job_id, state="done", percent=100, message="Done.")
        except Exception as e:
            _set_status(job_id, state="failed", percent=100, message=str(e))

    threading.Thread(target=_bg, name=f"lifex-{job_id[:8]}", daemon=True).start()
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
        # Process restarted or stale URL — recover from disk if results exist.
        if (RESULTS_DIR / job_id / "meta.json").is_file():
            return jsonify({"state": "done", "percent": 100, "message": "Done."})
        return jsonify({"state": "unknown", "percent": 0, "message": "No status (server may have restarted)."})
    return jsonify(s)


@app.route("/results/<job_id>")
def results(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    meta_path = RESULTS_DIR / job_id / "meta.json"
    if not meta_path.is_file():
        flash("Result not found (expired or invalid link).", "error")
        return redirect(url_for("index"))
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("mode") == "multicell":
        return render_template("result_multicell.html", job_id=job_id, meta=meta)
    return render_template("result.html", job_id=job_id, meta=meta)


@app.route("/results/<job_id>/download")
def download_report(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    path = RESULTS_DIR / job_id / "report.html"
    if not path.is_file():
        flash("Report not found.", "error")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name=f"lifex_report_{job_id[:8]}.html")


@app.route("/results/<job_id>/parallel-trends")
def parallel_trends(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    pt_path = RESULTS_DIR / job_id / "parallel_trends.json"
    meta_path = RESULTS_DIR / job_id / "meta.json"
    if not pt_path.is_file() or not meta_path.is_file():
        flash("Parallel trends report not available for this run.", "error")
        return redirect(url_for("results", job_id=job_id))
    with open(pt_path, encoding="utf-8") as f:
        pt = json.load(f)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return render_template("parallel_trends.html", job_id=job_id, pt=pt, meta=meta)


@app.route("/results/<job_id>/parallel-trends/cell/<int:cell_idx>")
def parallel_trends_cell(job_id: str, cell_idx: int):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    pt_path = RESULTS_DIR / job_id / f"parallel_trends_cell_{cell_idx}.json"
    meta_path = RESULTS_DIR / job_id / "meta.json"
    if not pt_path.is_file() or not meta_path.is_file():
        flash(f"Parallel trends report not available for cell {cell_idx}.", "error")
        return redirect(url_for("results", job_id=job_id))
    with open(pt_path, encoding="utf-8") as f:
        pt = json.load(f)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return render_template("parallel_trends.html", job_id=job_id, pt=pt, meta=meta, cell_idx=cell_idx)


@app.route("/history")
def history():
    records = load_history()
    return render_template("history.html", records=records)


@app.route("/history/<job_id>/delete", methods=["POST"])
def delete_history(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        return jsonify({"ok": False, "error": "Invalid job id."}), 400
    records = load_history()
    before = len(records)
    records = [r for r in records if r.get("job_id") != job_id]
    if len(records) == before:
        return jsonify({"ok": False, "error": "Record not found."}), 404
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, default=str)
    return jsonify({"ok": True, "remaining": len(records)})


@app.route("/results/<job_id>/download.json")
def download_json(job_id: str):
    if not re.match(r"^[a-f0-9-]{36}$", job_id):
        flash("Invalid job id.", "error")
        return redirect(url_for("index"))
    path = RESULTS_DIR / job_id / "results.json"
    if not path.is_file():
        flash("JSON not found.", "error")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name=f"lifex_results_{job_id[:8]}.json")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)
