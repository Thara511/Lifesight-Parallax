"""Two-pronged power analysis (frequentist Normal-mean test, SCM placebo).

Bayesian power was previously offered as a third prong but reduces to the
frequentist Normal-mean test under a flat prior — the only thing that would
make it distinct is an informative prior on the effect size, which we don't
have a principled default for. We drop it rather than ship a misleading
duplicate of the frequentist curve.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from parallax.core.data import GeoData
from parallax.estimators.scm import SCMEstimator
from parallax.utils.time_series import safe_correlation


class PowerAnalysis:
    def __init__(
        self,
        data: GeoData,
        treatment_locations: list[str],
        treatment_periods: int = 28,
        effect_sizes: Optional[list[float]] = None,
        alpha: float = 0.05,
        n_simulations: int = 50,
        random_seed: int = 42,
    ):
        self.data = data
        self.treatment_locations = list(treatment_locations)
        self.treatment_periods = treatment_periods
        self.effect_sizes = list(effect_sizes) if effect_sizes else [0.0, 0.05, 0.10, 0.15]
        self.alpha = alpha
        self.n_simulations = n_simulations
        self.rng = np.random.default_rng(random_seed)

    # ------------------------------------------------------------------
    def _wide_split(self):
        wide = self.data.to_wide()
        times = list(wide.index)
        if len(times) < self.treatment_periods + 5:
            raise ValueError("Not enough periods for power analysis")
        post = times[-self.treatment_periods:]
        pre = times[: -self.treatment_periods]
        controls = [c for c in self.data.locations if c not in self.treatment_locations]
        return wide, pre, post, controls

    # ------------------------------------------------------------------
    def frequentist_power(self) -> pd.DataFrame:
        wide, pre, post, controls = self._wide_split()
        treated_pre = wide.loc[pre, self.treatment_locations].sum(axis=1).values
        sigma = treated_pre.std() / max(np.sqrt(len(post)), 1)
        baseline = treated_pre.mean()
        z_a = norm.ppf(1 - self.alpha / 2)
        rows = []
        for eff in self.effect_sizes:
            mu = eff * baseline
            z = mu / sigma if sigma > 0 else 0
            power = 1 - (norm.cdf(z_a - z) - norm.cdf(-z_a - z))
            rows.append({"effect_size": eff, "power": float(power)})
        df = pd.DataFrame(rows)
        df["mde"] = df["power"].apply(lambda p: float("nan"))  # placeholder column
        return df

    # ------------------------------------------------------------------
    def scm_power(self) -> pd.DataFrame:
        wide, pre, post, controls = self._wide_split()
        treated_pre = wide.loc[pre, self.treatment_locations].sum(axis=1).values
        donor_pre = wide.loc[pre, controls].values
        donor_post = wide.loc[post, controls].values
        treated_post = wide.loc[post, self.treatment_locations].sum(axis=1).values
        try:
            w = SCMEstimator._solve_scm_weights(treated_pre, donor_pre)
        except Exception:
            return pd.DataFrame()
        cf_post = donor_post @ w
        cf_pre = donor_pre @ w
        sigma = (treated_pre - cf_pre).std()
        baseline = treated_pre.mean()
        z_a = norm.ppf(1 - self.alpha / 2)
        rows = []
        for eff in self.effect_sizes:
            mu = eff * baseline
            z = mu / sigma if sigma > 0 else 0
            power = 1 - (norm.cdf(z_a - z) - norm.cdf(-z_a - z))
            rows.append({"effect_size": eff, "power": float(power), "method": "SCM"})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def summary(self) -> pd.DataFrame:
        f = self.frequentist_power().assign(method="frequentist")
        s = self.scm_power()
        return pd.concat([f, s], ignore_index=True)
