"""TriangulatedResult: ensembled outputs from SCM + BSTS + DiD."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from parallax.core.config import ExperimentConfig
from parallax.core.types import LiftEstimate
from parallax.metrics.profitability import compute_ia_roas, compute_ia_ltv_cac


@dataclass
class TriangulatedResult:
    primary_estimates: list[LiftEstimate]
    secondary_estimates: dict[str, LiftEstimate] = field(default_factory=dict)
    config: Optional[ExperimentConfig] = None
    spend: Optional[float] = None
    ltv_multiplier: Optional[float] = None
    # MASE threshold below which a forecasting-based method (SCM, BSTS)
    # is considered to have passed the naive-last-value benchmark
    # (Hyndman & Koehler 2006). DiD doesn't fit a counterfactual the same
    # way — we gate DiD on the parallel-trends placebo p-value instead.
    mase_cutoff: float = 1.0
    pt_pvalue_cutoff: float = 0.10

    # ------------------------------------------------------------------
    def _method_passes(self, e: LiftEstimate) -> bool:
        """Quality gate: SCM/BSTS pass iff pre_period_mase < cutoff; DiD
        passes iff parallel-trends placebo p-value > cutoff (no detectable
        pre-period divergence between treated and control)."""
        if e.method == "DiD":
            pt_p = e.extras.get("parallel_trends_p")
            if pt_p is None or not np.isfinite(pt_p):
                # No PT diagnostic available → include rather than drop.
                return True
            return float(pt_p) > self.pt_pvalue_cutoff
        # SCM / BSTS / forecasting methods
        mase_val = e.pre_period_mase
        if mase_val is None or not np.isfinite(mase_val):
            return True
        return float(mase_val) < self.mase_cutoff

    # ------------------------------------------------------------------
    @property
    def primary_aggregate_estimates(self) -> list[LiftEstimate]:
        out = []
        for e in self.primary_estimates:
            if isinstance(e.treatment_location, list):
                out.append(e)
            elif e.treatment_location == "aggregate":
                out.append(e)
        # Fallback: if no aggregate-tagged estimate, take whatever exists per-method
        if not out:
            seen_methods = set()
            for e in self.primary_estimates:
                if e.method not in seen_methods:
                    out.append(e)
                    seen_methods.add(e.method)
        return out

    @property
    def average_lift(self) -> float:
        agg = self.primary_aggregate_estimates
        if not agg:
            return float("nan")
        return float(np.mean([e.relative_effect for e in agg]))

    @property
    def median_lift(self) -> float:
        agg = self.primary_aggregate_estimates
        if not agg:
            return float("nan")
        return float(np.median([e.relative_effect for e in agg]))

    # ------------------------------------------------------------------
    # Filtered ensemble — drops methods that fail their quality gate.
    # ------------------------------------------------------------------
    @property
    def filtered_aggregate_estimates(self) -> list[LiftEstimate]:
        """Aggregate-scope estimates that passed their quality gate."""
        return [e for e in self.primary_aggregate_estimates if self._method_passes(e)]

    @property
    def excluded_aggregate_estimates(self) -> list[LiftEstimate]:
        return [e for e in self.primary_aggregate_estimates if not self._method_passes(e)]

    @property
    def filtered_average_lift(self) -> float:
        flt = self.filtered_aggregate_estimates
        if not flt:
            return float("nan")
        return float(np.mean([e.relative_effect for e in flt]))

    @property
    def filtered_median_lift(self) -> float:
        flt = self.filtered_aggregate_estimates
        if not flt:
            return float("nan")
        return float(np.median([e.relative_effect for e in flt]))

    def method_quality(self) -> pd.DataFrame:
        """Per-method quality diagnostics + pass/fail verdict."""
        rows = []
        for e in self.primary_aggregate_estimates:
            row = {
                "method": e.method,
                "pre_period_mase": e.pre_period_mase,
                "pre_period_mape": e.pre_period_mape,
                "parallel_trends_p": e.extras.get("parallel_trends_p"),
                "relative_effect": e.relative_effect,
                "passes_gate": self._method_passes(e),
            }
            if e.method == "DiD":
                row["gate"] = f"parallel_trends_p > {self.pt_pvalue_cutoff}"
            else:
                row["gate"] = f"pre_period_mase < {self.mase_cutoff}"
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def ia_roas(self) -> Optional[float]:
        if self.spend is None or self.spend == 0:
            return None
        agg = self.primary_aggregate_estimates
        if not agg:
            return None
        median_abs = float(np.median([e.absolute_effect for e in agg]))
        return compute_ia_roas(median_abs, self.spend)

    @property
    def ia_ltv_cac(self) -> Optional[float]:
        if self.spend is None or self.ltv_multiplier is None:
            return None
        agg = self.primary_aggregate_estimates
        if not agg:
            return None
        median_abs = float(np.median([e.absolute_effect for e in agg]))
        return compute_ia_ltv_cac(median_abs, self.spend, self.ltv_multiplier)

    # ------------------------------------------------------------------
    def concordance(self) -> dict:
        agg = self.primary_aggregate_estimates
        if not agg:
            return {"sign_agreement": False, "ci_overlap": False, "n": 0}
        signs = [int(np.sign(e.relative_effect)) for e in agg]
        rels = [e.relative_effect for e in agg]
        ci_lows = [e.ci_lower for e in agg]
        ci_highs = [e.ci_upper for e in agg]
        all_significant = all(
            (e.p_value is not None and e.p_value < (1 - e.ci_level))
            or (e.posterior_prob is not None and e.posterior_prob > e.ci_level)
            for e in agg
        )
        return {
            "n_methods": len(agg),
            "sign_agreement": len(set(signs)) == 1,
            "effect_range": float(max(rels) - min(rels)),
            "effect_cv": float(np.std(rels) / abs(np.mean(rels))) if abs(np.mean(rels)) > 1e-9 else float("inf"),
            "all_significant": all_significant,
            "ci_overlap": max(ci_lows) <= min(ci_highs),
        }

    # ------------------------------------------------------------------
    def summary_table(self) -> pd.DataFrame:
        rows = [e.to_row() for e in self.primary_aggregate_estimates]
        df = pd.DataFrame(rows)
        if not df.empty:
            avg_row = {
                "method": "Average",
                "kpi": df["kpi"].iloc[0],
                "treatment": "ensemble",
                "absolute_effect": float(df["absolute_effect"].mean()),
                "relative_effect": float(df["relative_effect"].mean()),
            }
            med_row = {
                "method": "Median",
                "kpi": df["kpi"].iloc[0],
                "treatment": "ensemble",
                "absolute_effect": float(df["absolute_effect"].median()),
                "relative_effect": float(df["relative_effect"].median()),
            }
            df = pd.concat([df, pd.DataFrame([avg_row, med_row])], ignore_index=True)
        return df

    def secondary_table(self) -> pd.DataFrame:
        rows = []
        for kpi, est in self.secondary_estimates.items():
            row = est.to_row()
            row["kpi"] = kpi
            rows.append(row)
        return pd.DataFrame(rows)

    def profitability_table(self) -> pd.DataFrame:
        rows = []
        if self.ia_roas is not None:
            rows.append({"metric": "IA-ROAS", "value": self.ia_roas, "unit": "ΔRevenue / Spend"})
        if self.ia_ltv_cac is not None:
            rows.append({"metric": "IA LTV:CAC", "value": self.ia_ltv_cac, "unit": "× CAC"})
        if self.spend is not None:
            agg = self.primary_aggregate_estimates
            if agg:
                med_abs = float(np.median([e.absolute_effect for e in agg]))
                rows.append({"metric": "Median Δ Revenue", "value": med_abs, "unit": "currency units"})
                rows.append({"metric": "Spend", "value": float(self.spend), "unit": "currency units"})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def summary(self) -> str:
        lines = ["==== Parallax Triangulated Result ===="]
        st = self.summary_table()
        if not st.empty:
            lines.append("\nPrimary KPI estimates:\n" + st.to_string(index=False))
        mq = self.method_quality()
        if not mq.empty:
            lines.append("\nMethod quality gates:\n" + mq.to_string(index=False))
        sec = self.secondary_table()
        if not sec.empty:
            lines.append("\nSecondary KPIs (DiD only):\n" + sec.to_string(index=False))
        prof = self.profitability_table()
        if not prof.empty:
            lines.append("\nProfitability:\n" + prof.to_string(index=False))
        c = self.concordance()
        lines.append(f"\nConcordance: {c}")
        lines.append(f"Average lift (all methods):       {self.average_lift:.2%}")
        lines.append(f"Median  lift (all methods):       {self.median_lift:.2%}")
        flt_avg = self.filtered_average_lift
        flt_med = self.filtered_median_lift
        n_flt = len(self.filtered_aggregate_estimates)
        n_all = len(self.primary_aggregate_estimates)
        if np.isfinite(flt_avg):
            lines.append(f"Average lift (filtered, {n_flt}/{n_all}):    {flt_avg:.2%}")
            lines.append(f"Median  lift (filtered, {n_flt}/{n_all}):    {flt_med:.2%}")
        else:
            lines.append(f"Filtered ensemble empty ({n_flt}/{n_all} methods passed gate)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        def _ser(est: LiftEstimate) -> dict:
            d = est.to_row()
            d["method"] = est.method
            d["kpi"] = est.kpi
            d["pre_period_rmse"] = est.pre_period_rmse
            d["pre_period_correlation"] = est.pre_period_correlation
            d["extras"] = {k: (v.tolist() if hasattr(v, "tolist") else v)
                           for k, v in est.extras.items()
                           if isinstance(v, (int, float, str, list, dict, type(None)))
                           or hasattr(v, "tolist")}
            return d

        return {
            "primary_estimates": [_ser(e) for e in self.primary_estimates],
            "secondary_estimates": {k: _ser(v) for k, v in self.secondary_estimates.items()},
            "ensemble": {
                "average_lift": self.average_lift,
                "median_lift": self.median_lift,
                "filtered_average_lift": self.filtered_average_lift,
                "filtered_median_lift": self.filtered_median_lift,
                "filtered_methods": [
                    e.method for e in self.filtered_aggregate_estimates
                ],
                "excluded_methods": [
                    e.method for e in self.excluded_aggregate_estimates
                ],
                "mase_cutoff": self.mase_cutoff,
                "pt_pvalue_cutoff": self.pt_pvalue_cutoff,
                "ia_roas": self.ia_roas,
                "ia_ltv_cac": self.ia_ltv_cac,
                "concordance": self.concordance(),
            },
            "config": {
                "treatment_locations": list(self.config.treatment_locations) if self.config else [],
                "treatment_start_time": str(self.config.treatment_start_time) if self.config else None,
                "treatment_end_time": str(self.config.treatment_end_time) if self.config else None,
                "primary_kpi": self.config.primary_kpi if self.config else None,
                "secondary_kpis": list(self.config.secondary_kpis) if self.config else [],
                "spend": self.spend,
                "ltv_multiplier": self.ltv_multiplier,
            },
        }

    # ------------------------------------------------------------------
    def export(self, path: str, format: str = "html") -> str:
        from parallax.reporting.export import export_html, export_json, export_csv
        fmt = format.lower()
        if fmt == "html":
            return export_html(self, path)
        if fmt == "json":
            return export_json(self, path)
        if fmt == "csv":
            return export_csv(self, path)
        raise ValueError(f"Unsupported format: {format}")

    def plot(self, path: Optional[str] = None):
        from parallax.reporting.plots import plot_overview
        return plot_overview(self, path=path)
