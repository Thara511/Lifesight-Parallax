"""Pre-period validation: correlation, parallel trends, stationarity."""
from __future__ import annotations

import numpy as np
import pandas as pd

from parallax.core.data import GeoData
from parallax.core.config import ExperimentConfig
from parallax.utils.time_series import safe_correlation


class PrePeriodValidator:
    def correlation_check(self, treated: pd.Series, control: pd.Series) -> float:
        return safe_correlation(treated.values, control.values)

    def parallel_trends_test(self, data: GeoData, config: ExperimentConfig) -> float:
        """Placebo DiD on a split of the pre-period — returns p-value (high = good)."""
        import statsmodels.formula.api as smf
        ts = config.treatment_start_time
        pre = data.df[data.df[data.time_col] < ts].copy()
        if pre.empty:
            return float("nan")
        pre = pre.rename(columns={config.primary_kpi: "_y"})
        pre["treat"] = pre[data.location_col].isin(config.treatment_locations).astype(int)
        median_t = pre[data.time_col].median()
        pre["pseudo_post"] = (pre[data.time_col] >= median_t).astype(int)
        try:
            m = smf.ols("_y ~ treat * pseudo_post", data=pre).fit()
            return float(m.pvalues.get("treat:pseudo_post", float("nan")))
        except Exception:
            return float("nan")

    def stationarity_check(self, series: pd.Series) -> dict:
        from statsmodels.tsa.stattools import adfuller, kpss
        s = series.dropna().values
        out = {}
        try:
            adf = adfuller(s, autolag="AIC")
            out["adf_pvalue"] = float(adf[1])
        except Exception:
            out["adf_pvalue"] = float("nan")
        try:
            with np.errstate(invalid="ignore"):
                k = kpss(s, regression="c", nlags="auto")
            out["kpss_pvalue"] = float(k[1])
        except Exception:
            out["kpss_pvalue"] = float("nan")
        return out

    def run(self, data: GeoData, config: ExperimentConfig) -> dict:
        wide = data.to_wide()
        treated = wide[config.treatment_locations].sum(axis=1)
        controls = [c for c in data.locations if c not in config.treatment_locations]
        control_series = wide[controls].mean(axis=1)
        return {
            "correlation": self.correlation_check(treated, control_series),
            "parallel_trends_p": self.parallel_trends_test(data, config),
            "stationarity_treated": self.stationarity_check(treated),
        }
