"""Method-quality ranking for triangulated lift.

Each method (SCM, BSTS, DiD) has an assumption that, if violated, makes its
estimate unreliable. This module evaluates those gates and filters the
ensemble average so failed methods don't poison the headline lift.

Gates
-----
- **DiD**: requires the parallel-trends assumption. Gate = parallel-trends
  diagnostic verdict == "PASS".
- **SCM** / **BSTS**: counterfactual prediction model — gate is goodness of
  fit on the pre-treatment period, measured by **MASE** (Mean Absolute
  Scaled Error, Hyndman & Koehler 2006).

  ``MASE = mean(|y - ŷ|) / mean(|y_t - y_{t-1}|)`` — the MAE divided by the
  in-sample MAE of a naive last-value forecast.

    * ``MASE < 1`` → counterfactual beats a naive last-value forecast → trustworthy
    * ``MASE > 1`` → counterfactual is worse than just guessing yesterday → suspect

  Default threshold: 1.0. Robust to zero-valued observations (no division by
  ``y``), comparable across methods (no L2-imbalance analog needed for BSTS / DiD).

Backwards compatibility
-----------------------
If ``pre_period_mase`` is missing from the estimate dict (older runs), this
module falls back to ``pre_period_mape`` with a 0.10 threshold.

Anything failing its gate is marked ``eligible=False`` with a human-readable
``reason``, and excluded from ``ensemble_filtered.average_lift``.
"""
from __future__ import annotations

from typing import Optional


# Pre-period fit MASE threshold above which SCM / BSTS are considered
# unreliable and excluded from the ensemble. <1 beats naive last-value.
DEFAULT_MASE_THRESHOLD = 1.0
# Legacy fallback for older runs that only stored MAPE.
DEFAULT_MAPE_FALLBACK_THRESHOLD = 0.10


def _fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:.2f}%"


def _fmt_mase(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    if x == float("inf"):
        return "∞"
    return f"{x:.3f}"


def evaluate_method_quality(
    aggregate_estimates: list[dict],
    pt_summary: Optional[dict],
    mape_threshold: float = DEFAULT_MASE_THRESHOLD,
) -> dict:
    """Score each method's eligibility for the ensemble.

    Parameters
    ----------
    aggregate_estimates
        List of per-method aggregate dicts (from ``meta.aggregate_estimates``).
        Each should have ``method`` and ideally ``pre_period_mase``;
        ``pre_period_mape`` is used as a fallback for older runs.
    pt_summary
        ``meta.parallel_trends_summary`` dict (or ``None`` if diagnostic was
        skipped). Must contain ``verdict`` ("PASS"/"FAIL"/"UNKNOWN").
    mape_threshold
        Pre-period MASE cutoff for SCM/BSTS eligibility (default 1.0 — beats
        naive). Name kept as ``mape_threshold`` for backwards compatibility
        with callers; semantically it's a MASE threshold now.

    Returns
    -------
    dict
        ``{method: {eligible, reason, mase, mape, threshold, gate, ...}}``.
        Methods missing from ``aggregate_estimates`` are not included.
    """
    out: dict[str, dict] = {}
    pt_verdict = (pt_summary or {}).get("verdict")
    pt_p = (pt_summary or {}).get("aggregate_p")
    threshold = mape_threshold  # caller-supplied (UI passes the MASE cutoff here)

    for est in aggregate_estimates:
        method = est.get("method")
        if not method:
            continue

        mase = est.get("pre_period_mase")
        mape = est.get("pre_period_mape")
        rec: dict = {
            "method": method,
            "mase": mase,
            "mape": mape,
            "threshold": threshold,
            "relative_effect": est.get("relative_effect"),
        }

        if method == "DiD":
            # Gate is parallel-trends test, not pre-period fit.
            if pt_verdict == "PASS":
                rec.update(
                    eligible=True,
                    reason=f"Parallel-trends test passed (p={pt_p:.3f})." if pt_p is not None
                           else "Parallel-trends test passed.",
                    gate="parallel_trends",
                )
            elif pt_verdict == "FAIL":
                rec.update(
                    eligible=False,
                    reason=f"Parallel-trends violated (p={pt_p:.3f}, < α). "
                           "DiD estimate biased; excluded from ensemble." if pt_p is not None
                           else "Parallel-trends violated. DiD estimate biased; excluded.",
                    gate="parallel_trends",
                )
            else:
                rec.update(
                    eligible=True,
                    reason="Parallel-trends diagnostic unavailable; DiD kept by default.",
                    gate="parallel_trends",
                )
        else:
            # SCM / BSTS: pre-period fit gate. Prefer MASE; fall back to MAPE
            # for older runs that didn't compute MASE.
            if mase is not None:
                if mase <= threshold:
                    rec.update(
                        eligible=True,
                        reason=f"Pre-period MASE {_fmt_mase(mase)} ≤ threshold {_fmt_mase(threshold)} (model beats naive forecast).",
                        gate="pre_period_mase",
                    )
                else:
                    rec.update(
                        eligible=False,
                        reason=f"Pre-period MASE {_fmt_mase(mase)} > threshold {_fmt_mase(threshold)}. "
                               f"Counterfactual is worse than naive last-value; excluded from ensemble.",
                        gate="pre_period_mase",
                    )
            elif mape is not None:
                # Legacy run: gate on MAPE with a fixed 10% threshold.
                if mape <= DEFAULT_MAPE_FALLBACK_THRESHOLD:
                    rec.update(
                        eligible=True,
                        reason=f"Pre-period MAPE {_fmt_pct(mape)} ≤ {_fmt_pct(DEFAULT_MAPE_FALLBACK_THRESHOLD)} (legacy gate).",
                        gate="pre_period_mape",
                    )
                else:
                    rec.update(
                        eligible=False,
                        reason=f"Pre-period MAPE {_fmt_pct(mape)} > {_fmt_pct(DEFAULT_MAPE_FALLBACK_THRESHOLD)} (legacy gate). "
                               f"Counterfactual fit too poor; excluded from ensemble.",
                        gate="pre_period_mape",
                    )
            else:
                rec.update(
                    eligible=True,
                    reason="Pre-period fit metric unavailable; kept by default.",
                    gate="none",
                )

        out[method] = rec

    return out


def compute_filtered_ensemble(
    aggregate_estimates: list[dict],
    quality: dict,
) -> dict:
    """Recompute average / median lift over eligible methods only.

    Returns dict with keys ``average_lift``, ``median_lift``, ``n_eligible``,
    ``n_excluded``, ``methods_included``, ``methods_excluded``. All-None safe.
    """
    eligible_lifts: list[float] = []
    methods_in: list[str] = []
    methods_out: list[str] = []

    for est in aggregate_estimates:
        m = est.get("method")
        rel = est.get("relative_effect")
        q = quality.get(m, {})
        if q.get("eligible") and rel is not None:
            eligible_lifts.append(float(rel))
            methods_in.append(m)
        else:
            methods_out.append(m)

    if eligible_lifts:
        avg = sum(eligible_lifts) / len(eligible_lifts)
        sorted_l = sorted(eligible_lifts)
        n = len(sorted_l)
        med = sorted_l[n // 2] if n % 2 == 1 else 0.5 * (sorted_l[n // 2 - 1] + sorted_l[n // 2])
    else:
        avg = None
        med = None

    return {
        "average_lift": avg,
        "median_lift": med,
        "n_eligible": len(eligible_lifts),
        "n_excluded": len(methods_out),
        "methods_included": methods_in,
        "methods_excluded": methods_out,
    }
