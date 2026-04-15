"""Augmented Synthetic Control with conformal inference (pure-Python port)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from lifex.core.config import ExperimentConfig
from lifex.core.data import GeoData
from lifex.core.types import LiftEstimate
from lifex.estimators.base import BaseEstimator
from lifex.utils.time_series import mape, rmse, safe_correlation


class SCMEstimator(BaseEstimator):
    """Augmented Synthetic Control Method.

    Implements:
      * SCM weight optimization (constrained QP via SLSQP).
      * Optional ridge augmentation (Ben-Michael, Feller & Rothstein 2021).
      * Conformal/permutation inference using donor placebos for p-values & CIs.
    """

    method_name = "SCM"

    def __init__(
        self,
        method: str = "augsynth",
        ridge_alpha: float = 1.0,
        fixed_effects: bool = True,
        alpha: float = 0.05,
    ):
        super().__init__()
        self.method = method
        self.ridge_alpha = ridge_alpha
        self.fixed_effects = fixed_effects
        self.alpha = alpha
        self._data: Optional[GeoData] = None
        self._config: Optional[ExperimentConfig] = None

    # ------------------------------------------------------------------
    @staticmethod
    def _solve_scm_weights(treated_pre: np.ndarray, donor_pre: np.ndarray) -> np.ndarray:
        n_donors = donor_pre.shape[1]
        w0 = np.full(n_donors, 1.0 / n_donors)

        def obj(w):
            r = treated_pre - donor_pre @ w
            return float(r @ r)

        def jac(w):
            return -2 * donor_pre.T @ (treated_pre - donor_pre @ w)

        cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        bounds = [(0.0, 1.0)] * n_donors
        res = minimize(obj, w0, jac=jac, bounds=bounds, constraints=cons, method="SLSQP",
                       options={"maxiter": 500, "ftol": 1e-10})
        w = np.clip(res.x, 0.0, None)
        s = w.sum()
        if s > 0:
            w = w / s
        return w

    # ------------------------------------------------------------------
    def _augment_ridge(
        self,
        treated_pre: np.ndarray,
        donor_pre: np.ndarray,
        weights: np.ndarray,
        donor_post: np.ndarray,
    ) -> np.ndarray:
        """Compute ridge-based correction term applied to post-period CF."""
        if self.method != "augsynth":
            return np.zeros(donor_post.shape[0])
        residual_pre = treated_pre - donor_pre @ weights
        ridge = Ridge(alpha=self.ridge_alpha, fit_intercept=self.fixed_effects)
        ridge.fit(donor_pre, residual_pre)
        return ridge.predict(donor_post)

    # ------------------------------------------------------------------
    def _scm_for_unit(
        self,
        wide: pd.DataFrame,
        treated_unit: str,
        donor_units: list[str],
        pre_idx: pd.Index,
        post_idx: pd.Index,
    ) -> dict:
        treated_pre = wide.loc[pre_idx, treated_unit].values.astype(float)
        treated_post = wide.loc[post_idx, treated_unit].values.astype(float)
        donor_pre = wide.loc[pre_idx, donor_units].values.astype(float)
        donor_post = wide.loc[post_idx, donor_units].values.astype(float)

        w = self._solve_scm_weights(treated_pre, donor_pre)
        cf_pre = donor_pre @ w
        cf_post = donor_post @ w
        if self.method == "augsynth":
            corr_post = self._augment_ridge(treated_pre, donor_pre, w, donor_post)
            cf_post = cf_post + corr_post

        return {
            "weights": w,
            "treated_pre": treated_pre,
            "treated_post": treated_post,
            "cf_pre": cf_pre,
            "cf_post": cf_post,
            "donor_units": donor_units,
        }

    # ------------------------------------------------------------------
    def _placebo_effects(
        self,
        wide: pd.DataFrame,
        donor_units: list[str],
        pre_idx: pd.Index,
        post_idx: pd.Index,
    ) -> list[float]:
        """Run placebo SCM treating each donor as if it were treated."""
        placebo_avg_effects: list[float] = []
        for placebo in donor_units:
            others = [u for u in donor_units if u != placebo]
            if len(others) < 2:
                continue
            try:
                fit = self._scm_for_unit(wide, placebo, others, pre_idx, post_idx)
                eff = float(np.mean(fit["treated_post"] - fit["cf_post"]))
                placebo_avg_effects.append(eff)
            except Exception:
                continue
        return placebo_avg_effects

    # ------------------------------------------------------------------
    def fit(self, data: GeoData, config: ExperimentConfig) -> "SCMEstimator":
        self._data = data
        self._config = config
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def estimate(self) -> list[LiftEstimate]:
        if not self._fitted:
            raise RuntimeError("SCMEstimator: call .fit() first")
        data, config = self._data, self._config
        wide = data.to_wide(config.primary_kpi)

        pre_idx, post_idx = data.pre_post_split(config.treatment_start_time)
        if len(pre_idx) < 5 or len(post_idx) < 1:
            raise ValueError("SCM requires >=5 pre-period and >=1 post-period observations")

        donors = config.resolved_controls(data.locations)
        donors = [d for d in donors if d in wide.columns]
        if len(donors) < 2:
            raise ValueError("SCM needs at least 2 donor (control) markets")

        estimates: list[LiftEstimate] = []
        per_market_fits = []
        for trt in config.treatment_locations:
            if trt not in wide.columns:
                continue
            fit = self._scm_for_unit(wide, trt, donors, pre_idx, post_idx)
            per_market_fits.append((trt, fit))
            est = self._fit_to_estimate(trt, fit, wide, donors, pre_idx, post_idx)
            estimates.append(est)

        # Aggregate (sum of treated series vs sum of CF)
        if len(per_market_fits) > 1:
            agg_treated_pre = np.sum([f["treated_pre"] for _, f in per_market_fits], axis=0)
            agg_treated_post = np.sum([f["treated_post"] for _, f in per_market_fits], axis=0)
            agg_cf_pre = np.sum([f["cf_pre"] for _, f in per_market_fits], axis=0)
            agg_cf_post = np.sum([f["cf_post"] for _, f in per_market_fits], axis=0)

            agg_fit = {
                "treated_pre": agg_treated_pre,
                "treated_post": agg_treated_post,
                "cf_pre": agg_cf_pre,
                "cf_post": agg_cf_post,
            }
            agg_est = self._fit_to_estimate(
                "aggregate", agg_fit, wide, donors, pre_idx, post_idx, is_aggregate=True
            )
            agg_est.treatment_location = list(config.treatment_locations)
            estimates.append(agg_est)

        self._estimates = estimates
        return estimates

    # ------------------------------------------------------------------
    def _fit_to_estimate(
        self,
        label: str,
        fit: dict,
        wide: pd.DataFrame,
        donors: list[str],
        pre_idx: pd.Index,
        post_idx: pd.Index,
        is_aggregate: bool = False,
    ) -> LiftEstimate:
        treated_pre = fit["treated_pre"]
        treated_post = fit["treated_post"]
        cf_pre = fit["cf_pre"]
        cf_post = fit["cf_post"]

        pointwise = treated_post - cf_post
        cumulative = np.cumsum(pointwise)
        absolute = float(np.sum(pointwise))
        avg_eff = float(np.mean(pointwise))
        baseline = float(np.mean(treated_pre)) if treated_pre.mean() else 1.0
        rel = float(avg_eff / baseline) if baseline else float("nan")

        # Conformal/placebo inference
        placebos = self._placebo_effects(wide, donors, pre_idx, post_idx)
        if placebos:
            placebos_arr = np.array(placebos)
            # two-sided p-value
            p_value = float((np.sum(np.abs(placebos_arr) >= abs(avg_eff)) + 1) /
                            (len(placebos_arr) + 1))
            ci_lo_avg = float(np.quantile(placebos_arr, self.alpha / 2))
            ci_hi_avg = float(np.quantile(placebos_arr, 1 - self.alpha / 2))
            # CI on absolute (approx: scale by length of post window)
            n_post = len(treated_post)
            ci_lower_abs = (avg_eff - (ci_hi_avg - placebos_arr.mean())) * n_post
            ci_upper_abs = (avg_eff - (ci_lo_avg - placebos_arr.mean())) * n_post
            rel_lo = (avg_eff - (ci_hi_avg - placebos_arr.mean())) / baseline if baseline else float("nan")
            rel_hi = (avg_eff - (ci_lo_avg - placebos_arr.mean())) / baseline if baseline else float("nan")
        else:
            p_value = float("nan")
            ci_lower_abs = absolute
            ci_upper_abs = absolute
            rel_lo = rel
            rel_hi = rel

        observed_full = pd.Series(
            np.concatenate([treated_pre, treated_post]),
            index=pre_idx.tolist() + post_idx.tolist(),
        )
        predicted_full = pd.Series(
            np.concatenate([cf_pre, cf_post]),
            index=pre_idx.tolist() + post_idx.tolist(),
        )
        pointwise_full = observed_full - predicted_full

        return LiftEstimate(
            method=self.method_name,
            kpi=self._config.primary_kpi,
            treatment_location=label,
            absolute_effect=absolute,
            relative_effect=rel,
            average_effect=avg_eff,
            ci_lower=float(ci_lower_abs),
            ci_upper=float(ci_upper_abs),
            ci_level=1 - self.alpha,
            relative_ci_lower=float(rel_lo),
            relative_ci_upper=float(rel_hi),
            p_value=p_value,
            pre_period_mape=mape(treated_pre, cf_pre),
            pre_period_rmse=rmse(treated_pre, cf_pre),
            pre_period_correlation=safe_correlation(treated_pre, cf_pre),
            observed=observed_full,
            predicted=predicted_full,
            pointwise_effect=pointwise_full,
            cumulative_effect=pointwise_full.loc[post_idx].cumsum(),
            extras={"weights": fit.get("weights", None), "is_aggregate": is_aggregate},
        )
