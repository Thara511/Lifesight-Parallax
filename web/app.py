"""Flask UI to upload a geo sales CSV and run LifeX triangulation."""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

import lifex
from parallel_trends import compute_parallel_trends_report

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
HISTORY_FILE = BASE_DIR / "history.json"
ALLOWED_EXT = {".csv"}
MAX_CONTENT_LENGTH = 120 * 1024 * 1024  # 120 MB

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-lifex-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def load_balanced_state_day_panel(df: pd.DataFrame) -> pd.DataFrame:
    need = {"State", "Day", "Sales"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV must include columns: State, Day, Sales. Missing: {sorted(missing)}"
        )
    panel = df.groupby(["State", "Day"], as_index=False)["Sales"].sum()
    panel["Day"] = pd.to_datetime(panel["Day"])
    n_per_state = panel.groupby("State")["Day"].transform("nunique")
    full = n_per_state == n_per_state.max()
    balanced = panel.loc[full].copy()
    if balanced.empty:
        raise ValueError("No states with a full shared calendar after aggregation.")
    return balanced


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


def run_lifex_on_csv(
    csv_path: Path,
    treatments: list[str],
    start: str,
    end: str,
    spend: float | None,
    ltv: float | None,
    out_dir: Path,
    alpha: float = 0.05,
    scm_method: str = "augsynth",
) -> dict:
    df = pd.read_csv(csv_path)
    balanced = load_balanced_state_day_panel(df)
    states = sorted(balanced["State"].unique())
    for t in treatments:
        if t not in balanced["State"].values:
            raise ValueError(
                f"Treated state {t!r} is not in the balanced panel. "
                f"Use exact names as in the file (e.g. {states[:3]} …)."
            )

    data = lifex.GeoData(
        df=balanced,
        location_col="State",
        time_col="Day",
        y_col="Sales",
    )
    config = lifex.ExperimentConfig(
        treatment_locations=treatments,
        treatment_start_time=start,
        treatment_end_time=end,
        primary_kpi="Sales",
        spend=spend,
        ltv_multiplier=ltv,
        alpha=alpha,
        scm_method=scm_method,  # type: ignore[arg-type]
    )
    results = lifex.LifeXExperiment(data, config).run()
    out_dir.mkdir(parents=True, exist_ok=True)
    results.export(str(out_dir / "report.html"), format="html")
    results.export(str(out_dir / "results.json"), format="json")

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
            "n_days": int(balanced["Day"].nunique()),
            "n_rows": len(balanced),
            "date_min": str(balanced["Day"].min().date()),
            "date_max": str(balanced["Day"].max().date()),
        },
        "knobs": {
            "alpha": alpha,
            "scm_method": scm_method,
            "random_seed": config.random_seed,
            "ci_level_pct": int(round((1 - alpha) * 100)),
        },
        "summary_text": results.summary(),
        "payload": results.to_dict(),
        "aggregate_estimates": aggregate_estimates,
        "per_market_estimates": per_market_estimates,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    # ── Parallel trends diagnostic (heavy, save separately) ─────────
    try:
        pt_report = compute_parallel_trends_report(
            balanced_panel=balanced,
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
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
    except Exception as e:
        import warnings
        warnings.warn(f"Parallel trends diagnostic failed: {e}")

    return meta


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/run")
def run_analysis():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Please choose a CSV file.", "error")
        return redirect(url_for("index"))

    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        flash("Only .csv files are supported.", "error")
        return redirect(url_for("index"))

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

    alpha_raw = request.form.get("alpha", "").strip()
    try:
        alpha = float(alpha_raw) if alpha_raw else 0.05
    except ValueError:
        alpha = 0.05
    if not (0.0 < alpha < 1.0):
        alpha = 0.05
    scm_method = request.form.get("scm_method", "augsynth").strip()
    if scm_method not in {"augsynth", "basic_synth"}:
        scm_method = "augsynth"

    job_id = str(uuid.uuid4())
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = secure_filename(f.filename) or "upload.csv"
    upload_path = UPLOAD_DIR / f"{job_id}_{safe}"
    f.save(upload_path)
    out_dir = RESULTS_DIR / job_id

    try:
        meta = run_lifex_on_csv(
            upload_path, treatments, start, end, spend, ltv, out_dir,
            alpha=alpha, scm_method=scm_method,
        )
    except Exception as e:
        flash(f"Analysis failed: {e}", "error")
        return redirect(url_for("index"))

    # Persist to history index
    ens = meta.get("payload", {}).get("ensemble", {})
    history_record = {
        "job_id": job_id,
        "name": analysis_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "filename": safe,
        "treatments": treatments,
        "start": start,
        "end": end,
        "spend": spend,
        "ltv": ltv,
        "alpha": alpha,
        "scm_method": scm_method,
        "panel": meta.get("panel", {}),
        "average_lift": ens.get("average_lift"),
        "median_lift": ens.get("median_lift"),
        "ia_roas": ens.get("ia_roas"),
        "ia_ltv_cac": ens.get("ia_ltv_cac"),
    }
    save_history(history_record)

    return redirect(url_for("results", job_id=job_id))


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


@app.route("/history")
def history():
    records = load_history()
    return render_template("history.html", records=records)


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
