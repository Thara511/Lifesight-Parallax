"""Difference-in-Differences estimator with clustered SE and block bootstrap."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from lifex.core.config import ExperimentConfig
from lifex.core.data import GeoData
from lifex.core.types import LiftEstimate
from lifex.estimators.base import BaseEstimator
from lifex.utils.statistics import block_bootstrap_ci
from lifex.utils.time_series import mape, mase


class DiDEstimator(BaseEstimator):
    """Two-way DiD with optional cluster-robust SE.

    Used as one leg of triangulation for the primary KPI and as the sole
    estimator for secondary KPIs.
    """

    method_name = "DiD"

    def __init__(
        self,
        cluster_se: bool = True,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ):
        super().__init__()
        self.cluster_se = cluster_se
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha
        self._panel: Optional[pd.DataFrame] = None
        self._data: Optional[GeoData] = None
        self._config: Optional[ExperimentConfig] = None

    # ------------------------------------------------------------------
    def _build_panel(
        self,
        data: GeoData,
        config: ExperimentConfig,
        kpi_col: Optional[str] = None,
    ) -> pd.DataFrame:
        kpi = kpi_col or config.primary_kpi
        controls = config.resolved_controls(data.locations)
        keep = list(set(config.treatment_locations) | set(controls))

        df = data.df[data.df[data.location_col].isin(keep)].copy()
        df = df.rename(columns={kpi: "_y"})

        df["treat"] = df[data.location_col].isin(config.treatment_locations).astype(int)

        # Time → post indicator
        ts = pd.to_datetime(config.treatment_start_time, errors="coerce") \
            if isinstance(config.treatment_start_time, str) else config.treatment_start_time
        if ts is None:
            raise ValueError("ExperimentConfig.treatment_start_time must be set")
        time_series = df[data.time_col]
        if pd.api.types.is_datetime64_any_dtype(time_series) or isinstance(ts, pd.Timestamp):
            time_series = pd.to_datetime(time_series)
            df["post"] = (time_series >= ts).astype(int)
        else:
            df["post"] = (df[data.time_col] >= config.treatment_start_time).astype(int)

        df["location"] = df[data.location_col]
        return df

    # ------------------------------------------------------------------
    def fit(self, data: GeoData, config: ExperimentConfig) -> "DiDEstimator":
        self._data = data
        self._config = config
        self._panel = self._build_panel(data, config)
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def _fit_did_regression(self, panel: pd.DataFrame):
        if self.cluster_se:
            return smf.ols("_y ~ treat * post", data=panel).fit(
                cov_type="cluster", cov_kwds={"groups": panel["location"]}
            )
        return smf.ols("_y ~ treat * post", data=panel).fit()

    # ------------------------------------------------------------------
    def _bootstrap_did(self, panel: pd.DataFrame, seed: int = 42) -> tuple[float, float]:
        per_cluster = {loc: g for loc, g in panel.groupby("location")}

        def stat(samples: list[pd.DataFrame]) -> float:
            cat = pd.concat(samples, ignore_index=True)
            try:
                m = smf.ols("_y ~ treat * post", data=cat).fit()
                return float(m.params.get("treat:post", 0.0))
            except Exception:
                return float("nan")

        lo, hi, _ = block_bootstrap_ci(
            per_cluster, stat,
            n_bootstrap=self.n_bootstrap,
            alpha=self.alpha,
            random_seed=seed,
        )
        return lo, hi

    # ------------------------------------------------------------------
    def _parallel_trends_p(self, panel: pd.DataFrame) -> float:
        """Placebo DiD on the pre-period: split it in halves and test for divergence."""
        pre = panel[panel["post"] == 0].copy()
        if pre.empty:
            return float("nan")
        median_t = pre["_y"].count() and pre["time"].median() if "time" in pre.columns else None
        # Use time column from data
        time_col = self._data.time_col if self._data is not None else "time"
        median_t = pre[time_col].median()
        pre["pseudo_post"] = (pre[time_col] >= median_t).astype(int)
        try:
            m = smf.ols("_y ~ treat * pseudo_post", data=pre).fit(
                cov_type="cluster", cov_kwds={"groups": pre["location"]}
            )
            return float(m.pvalues.get("treat:pseudo_post", float("nan")))
        except Exception:
            return float("nan")

    # ------------------------------------------------------------------
    def _build_estimate(
        self,
        panel: pd.DataFrame,
        kpi: str,
    ) -> LiftEstimate:
        model = self._fit_did_regression(panel)
        tau = float(model.params.get("treat:post", 0.0))
        se = float(model.bse.get("treat:post", float("nan")))
        p = float(model.pvalues.get("treat:post", float("nan")))

        # Pre-treatment average for treatment group → relative effect base
        treat_pre = panel[(panel.treat == 1) & (panel.post == 0)]["_y"]
        treat_post = panel[(panel.treat == 1) & (panel.post == 1)]["_y"]
        ctrl_pre = panel[(panel.treat == 0) & (panel.post == 0)]["_y"]
        ctrl_post = panel[(panel.treat == 0) & (panel.post == 1)]["_y"]

        baseline = treat_pre.mean() if len(treat_pre) else 1.0
        n_treat_units = panel[panel.treat == 1]["location"].nunique()
        n_post_periods = panel[panel.post == 1][self._data.time_col].nunique()
        absolute_total = tau * n_treat_units * n_post_periods

        # Analytical CI from clustered SE
        z = 1.959963984540054 if abs(self.alpha - 0.05) < 1e-9 else float(
            __import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - self.alpha / 2)
        )
        ci_lo = tau - z * se
        ci_hi = tau + z * se

        # Bootstrap CI
        try:
            seed = self._config.random_seed if self._config is not None else 123
            boot_lo, boot_hi = self._bootstrap_did(panel, seed=seed)
            ci_lo = min(ci_lo, boot_lo)
            ci_hi = max(ci_hi, boot_hi)
        except Exception:
            pass

        rel = tau / baseline if baseline else float("nan")
        rel_lo = ci_lo / baseline if baseline else float("nan")
        rel_hi = ci_hi / baseline if baseline else float("nan")

        # Pre-period MAPE: treated vs (treated_pre_mean + (control_t - control_pre_mean))
        preq = panel[panel.post == 0]
        if len(preq):
            wide = preq.pivot_table(
                index=self._data.time_col, columns="treat", values="_y", aggfunc="mean"
            )
            if 0 in wide.columns and 1 in wide.columns:
                treated_pre = wide[1].values
                ctrl_pre_series = wide[0].values
                pred = treated_pre.mean() + (ctrl_pre_series - ctrl_pre_series.mean())
                mape_val = mape(treated_pre, pred)
                mase_val = mase(treated_pre, pred)
            else:
                mape_val = None
                mase_val = None
        else:
            mape_val = None
            mase_val = None

        pt_p = self._parallel_trends_p(panel)

        observed_series = (
            panel[panel.treat == 1]
            .groupby(self._data.time_col)["_y"].mean()
        )
        # Counterfactual under DiD: treated_pre_mean + (control_t - control_pre_mean)
        ctrl_series = panel[panel.treat == 0].groupby(self._data.time_col)["_y"].mean()
        cf = treat_pre.mean() + (ctrl_series - ctrl_pre.mean())
        cf = cf.reindex(observed_series.index)
        pointwise = observed_series - cf
        cumulative = pointwise.cumsum()

        est = LiftEstimate(
            method=self.method_name,
            kpi=kpi,
            treatment_location=list(self._config.treatment_locations),
            absolute_effect=float(absolute_total),
            relative_effect=float(rel),
            average_effect=float(tau),
            ci_lower=float(ci_lo * n_treat_units * n_post_periods),
            ci_upper=float(ci_hi * n_treat_units * n_post_periods),
            ci_level=1 - self.alpha,
            relative_ci_lower=float(rel_lo),
            relative_ci_upper=float(rel_hi),
            p_value=p,
            pre_period_mape=mape_val,
            pre_period_mase=mase_val,
            observed=observed_series,
            predicted=cf,
            pointwise_effect=pointwise,
            cumulative_effect=cumulative,
            extras={
                "tau_per_period": tau,
                "treat_pre_mean": float(treat_pre.mean()),
                "treat_post_mean": float(treat_post.mean()) if len(treat_post) else float("nan"),
                "ctrl_pre_mean": float(ctrl_pre.mean()),
                "ctrl_post_mean": float(ctrl_post.mean()) if len(ctrl_post) else float("nan"),
                "parallel_trends_p": pt_p,
                "n_treat_units": int(n_treat_units),
                "n_post_periods": int(n_post_periods),
            },
        )
        return est

    # ------------------------------------------------------------------
    def estimate(self) -> list[LiftEstimate]:
        if not self._fitted or self._panel is None:
            raise RuntimeError("DiDEstimator: call .fit() first")
        est = self._build_estimate(self._panel, self._config.primary_kpi)
        self._estimates = [est]
        return self._estimates

    # ------------------------------------------------------------------
    def estimate_secondary_kpi(
        self,
        data: GeoData,
        config: ExperimentConfig,
        kpi_col: str,
    ) -> LiftEstimate:
        panel = self._build_panel(data, config, kpi_col=kpi_col)
        # ensure self._data/_config so helpers that reference them still work
        self._data = data
        self._config = config
        return self._build_estimate(panel, kpi_col)
