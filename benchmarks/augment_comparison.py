"""Head-to-head: Ridge vs Elastic Net for SCM augmentation.

Uses the library's `load_synthetic_blackout` helper which injects a KNOWN
ground-truth relative lift into specified markets. For each method we
record how close the recovered relative_effect comes to the injected
true_lift across many seeds × lift magnitudes.

Metrics
  - bias  = mean(recovered - true)       # systematic over/under-shoot
  - MAE   = mean(|recovered - true|)     # accuracy
  - RMSE  = sqrt(mean((recovered-true)²))# accuracy, penalises outliers
  - coverage = % of runs where |error| < 2 pp (close enough)

Run:
    cd /Users/tharanairsatheesh/lifex
    MPLBACKEND=Agg python3 benchmarks/augment_comparison.py
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from parallax import ExperimentConfig, GeoData, ParallaxExperiment as LifeXExperiment
from parallax.datasets.sample_data import load_synthetic_blackout

# Silence library warnings — we'll surface real failures explicitly
warnings.filterwarnings("ignore")


# ────────────────────────────────────────────────────────────────────
# Knobs
# ────────────────────────────────────────────────────────────────────
N_SEEDS          = 20                           # different synthetic panels
TRUE_LIFTS       = [-0.15, -0.05, 0.05, 0.10, 0.20]  # ground-truth lifts to test
N_LOCATIONS      = 40
N_PERIODS        = 120
TREATMENT_PERIOD = 90                           # day index where lift starts
N_TREATED        = 3                            # first 3 markets are treated
CLOSE_ENOUGH_PP  = 0.02                         # 2 percentage points = "good"


@dataclass
class RunResult:
    method: str
    true_lift: float
    seed: int
    recovered: float | None
    error: float | None
    ok: bool


def run_once(df: pd.DataFrame, treated: list[str], augment: str) -> float | None:
    """Fit Parallax with only SCM enabled and return the SCM aggregate lift."""
    data = GeoData(df=df, location_col="location", time_col="time", y_col="Y")
    cfg = ExperimentConfig(
        treatment_locations=treated,
        treatment_start_time=TREATMENT_PERIOD,
        treatment_end_time=N_PERIODS - 1,
        primary_kpi="Y",
        run_scm=True,
        run_bsts=False,     # isolate SCM so noise from other methods doesn't confound
        run_did=False,
        scm_method="augsynth",
        scm_augment=augment,
        scm_ridge_alpha=1.0,
        scm_l1_ratio=0.5,
    )
    try:
        results = LifeXExperiment(data, cfg).run()
    except Exception:
        return None

    # Pick the aggregate SCM estimate (treatment_location is a list)
    for est in results.primary_estimates:
        if est.method == "SCM" and isinstance(est.treatment_location, list):
            return float(est.relative_effect)
    # Fallback: average per-market SCM lifts if no aggregate was produced
    scm_rels = [
        e.relative_effect for e in results.primary_estimates if e.method == "SCM"
    ]
    return float(np.mean(scm_rels)) if scm_rels else None


def summarise(label: str, results: list[RunResult]) -> dict:
    errs = np.array([r.error for r in results if r.error is not None])
    if len(errs) == 0:
        return {"method": label, "n": 0}
    return {
        "method":   label,
        "n":        len(errs),
        "bias_pp":  float(np.mean(errs) * 100),
        "mae_pp":   float(np.mean(np.abs(errs)) * 100),
        "rmse_pp":  float(math.sqrt(np.mean(errs ** 2)) * 100),
        "coverage": float(np.mean(np.abs(errs) < CLOSE_ENOUGH_PP) * 100),
    }


def main():
    treated = [f"city_{i:02d}" for i in range(N_TREATED)]
    all_runs: list[RunResult] = []

    total = N_SEEDS * len(TRUE_LIFTS) * 2
    done = 0
    print(f"Running {total} simulations "
          f"({N_SEEDS} seeds × {len(TRUE_LIFTS)} lifts × 2 methods)…\n")

    for seed in range(N_SEEDS):
        for true_lift in TRUE_LIFTS:
            df = load_synthetic_blackout(
                n_locations=N_LOCATIONS,
                n_periods=N_PERIODS,
                treatment_period=TREATMENT_PERIOD,
                treatment_locations=treated,
                true_lift=true_lift,
                seed=seed,
            )
            for augment in ("ridge", "elastic_net"):
                recovered = run_once(df, treated, augment)
                err = None if recovered is None else (recovered - true_lift)
                all_runs.append(RunResult(
                    method=augment,
                    true_lift=true_lift,
                    seed=seed,
                    recovered=recovered,
                    error=err,
                    ok=recovered is not None,
                ))
                done += 1
                print(f"  [{done:>3}/{total}] seed={seed:>2} "
                      f"true={true_lift:+.2%}  {augment:<12} "
                      f"→ {'%.2f%%' % (recovered*100) if recovered is not None else 'FAIL'}")

    # ── Overall summary ─────────────────────────────────────────────
    ridge_runs = [r for r in all_runs if r.method == "ridge"]
    en_runs    = [r for r in all_runs if r.method == "elastic_net"]

    summary = pd.DataFrame([
        summarise("ridge", ridge_runs),
        summarise("elastic_net", en_runs),
    ])
    print("\n" + "=" * 62)
    print("OVERALL  (lower |bias|, lower MAE/RMSE, higher coverage = better)")
    print("=" * 62)
    print(summary.to_string(index=False,
        formatters={"bias_pp": "{:+.3f}".format,
                    "mae_pp":  "{:.3f}".format,
                    "rmse_pp": "{:.3f}".format,
                    "coverage":"{:.1f}%".format}))

    # ── Per true-lift breakdown ─────────────────────────────────────
    print("\n" + "=" * 62)
    print("BY TRUE LIFT  (MAE pp, lower = better)")
    print("=" * 62)
    rows = []
    for tl in TRUE_LIFTS:
        r_mae = np.mean(np.abs([
            r.error for r in ridge_runs
            if r.true_lift == tl and r.error is not None
        ])) * 100
        e_mae = np.mean(np.abs([
            r.error for r in en_runs
            if r.true_lift == tl and r.error is not None
        ])) * 100
        rows.append({
            "true_lift":      f"{tl:+.0%}",
            "ridge_mae_pp":   round(float(r_mae), 3),
            "elastic_mae_pp": round(float(e_mae), 3),
            "winner":         "elastic_net" if e_mae < r_mae else "ridge",
            "delta_pp":       round(float(r_mae - e_mae), 3),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    # ── Verdict ─────────────────────────────────────────────────────
    r_mae_all = float(np.mean(np.abs([r.error for r in ridge_runs if r.error is not None])))
    e_mae_all = float(np.mean(np.abs([r.error for r in en_runs    if r.error is not None])))
    print("\n" + "=" * 62)
    if e_mae_all < r_mae_all:
        improvement = (r_mae_all - e_mae_all) / r_mae_all * 100
        print(f"VERDICT:  elastic_net is {improvement:.1f}% better at recovering lift "
              f"(MAE {e_mae_all*100:.3f}pp vs {r_mae_all*100:.3f}pp)")
    elif r_mae_all < e_mae_all:
        degradation = (e_mae_all - r_mae_all) / r_mae_all * 100
        print(f"VERDICT:  elastic_net is {degradation:.1f}% WORSE at recovering lift "
              f"(MAE {e_mae_all*100:.3f}pp vs {r_mae_all*100:.3f}pp)")
    else:
        print(f"VERDICT:  essentially tied (MAE {e_mae_all*100:.3f}pp vs {r_mae_all*100:.3f}pp)")
    print("=" * 62)


if __name__ == "__main__":
    main()
