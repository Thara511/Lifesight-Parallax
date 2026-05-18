"""BSTS / CausalImpact estimator (wraps tfcausalimpact, with native fallback)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from parallax.core.config import ExperimentConfig
from parallax.core.data import GeoData
from parallax.core.types import LiftEstimate
from parallax.estimators.base import BaseEstimator
from parallax.utils.time_series import mape, mase, rmse, safe_correlation


class BSTSEstimator(BaseEstimator):
    """Bayesian Structural Time Series via CausalImpact.

    Defaults to ``tfcausalimpact`` when installed. If no BSTS backend is
    available, falls back to a Bayesian-flavoured ridge regression on the
    control panel — this provides a posterior-style mean + sd for the
    counterfactual, so the orchestrator never breaks. Install
    ``pip install parallax[bsts]`` for the proper BSTS posterior.
    """

    method_name = "BSTS"

    def __init__(
        self,
        backend: str = "tfcausalimpact",
        nseasons: int = 7,
        season_duration: int = 1,
        prior_level_sd: Optional[float] = None,
        alpha: float = 0.05,
        run_per_market: bool = True,
        run_group: bool = True,
    ):
        super().__init__()
        self.backend = backend
        self.nseasons = nseasons
        self.season_duration = season_duration
        self.prior_level_sd = prior_level_sd
        self.alpha = alpha
        self.run_per_market = run_per_market
        self.run_group = run_group
        self._data: Optional[GeoData] = None
        self._config: Optional[ExperimentConfig] = None

    # ------------------------------------------------------------------
    def fit(self, data: GeoData, config: ExperimentConfig) -> "BSTSEstimator":
        self._data = data
        self._config = config
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def _split_indices(self, wide: pd.DataFrame):
        idx = wide.index.tolist()
        ts = self._config.treatment_start_time
        if isinstance(ts, str) and pd.api.types.is_datetime64_any_dtype(wide.index):
            ts = pd.to_datetime(ts)
        pre_idx = [i for i in idx if i < ts]
        post_idx = [i for i in idx if i >= ts]
        if not pre_idx or not post_idx:
            raise ValueError("BSTS: empty pre or post window")
        return pre_idx, post_idx

    # ------------------------------------------------------------------
    def _run_backend(
        self,
        treated: pd.Series,
        controls: pd.DataFrame,
        pre_period: list,
        post_period: list,
    ) -> dict:
        """Try requested backend then fall back."""
        if self.backend == "tfcausalimpact":
            try:
                return self._tfcausalimpact(treated, controls, pre_period, post_period)
            except Exception as e:  # pragma: no cover
                import warnings
                warnings.warn(f"tfcausalimpact failed ({e}); falling back to ridge BSTS")
        return self._fallback_ridge(treated, controls, pre_period, post_period)

    # ------------------------------------------------------------------
    def _tfcausalimpact(self, treated, controls, pre, post) -> dict:  # pragma: no cover
        from causalimpact import CausalImpact  # type: ignore

        df = pd.concat([treated.rename("y"), controls], axis=1).dropna()
        # tfcausalimpact wants list of [start, end]
        ci = CausalImpact(df, [pre[0], pre[-1]], [post[0], post[-1]])
        inferences = ci.inferences
        summary = ci.summary_data
        post_predicted_mean = inferences["preds"].loc[post]
        post_observed = treated.loc[post]
        ci_lower_series = inferences["preds_lower"].loc[post]
        ci_upper_series = inferences["preds_upper"].loc[post]

        return {
            "predicted": pd.concat([inferences["preds"].loc[pre], post_predicted_mean]),
            "ci_lower": pd.concat([inferences["preds_lower"].loc[pre], ci_lower_series]),
            "ci_upper": pd.concat([inferences["preds_upper"].loc[pre], ci_upper_series]),
            "observed": treated,
            "abs_effect": float(summary.loc["average", "abs_effect"]) * len(post),
            "rel_effect": float(summary.loc["average", "rel_effect"]),
            "p_value": float(getattr(ci, "p_value", float("nan"))),
        }

    # ------------------------------------------------------------------
    def _fallback_ridge(self, treated, controls, pre, post) -> dict:
        """Bayesian ridge as a stand-in for BSTS posterior."""
        from sklearn.linear_model import BayesianRidge

        X_pre = controls.loc[pre].values
        y_pre = treated.loc[pre].values
        X_post = controls.loc[post].values
        y_post = treated.loc[post].values

        model = BayesianRidge()
        model.fit(X_pre, y_pre)
        pre_pred, pre_std = model.predict(X_pre, return_std=True)
        post_pred, post_std = model.predict(X_post, return_std=True)

        z = 1.959963984540054  # 95%
        ci_lower = np.concatenate([pre_pred - z * pre_std, post_pred - z * post_std])
        ci_upper = np.concatenate([pre_pred + z * pre_std, post_pred + z * post_std])

        full_index = list(pre) + list(post)
        predicted = pd.Series(np.concatenate([pre_pred, post_pred]), index=full_index)
        ci_lo = pd.Series(ci_lower, index=full_index)
        ci_hi = pd.Series(ci_upper, index=full_index)

        pointwise_post = y_post - post_pred
        abs_effect = float(np.sum(pointwise_post))
        rel_effect = float(np.mean(pointwise_post) / max(np.mean(y_pre), 1e-9))

        # Posterior probability the effect is positive — approximate via Normal
        # using bootstrap of pointwise_post.
        rng = np.random.default_rng(self._config.random_seed if self._config is not None else 123)
        boot = np.array([
            np.mean(rng.choice(pointwise_post, size=len(pointwise_post), replace=True))
            for _ in range(1000)
        ])
        p_pos = float((boot > 0).mean())
        # Two-sided p-value approximation
        p_value = float(2 * min(p_pos, 1 - p_pos))

        return {
            "predicted": predicted,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "observed": treated,
            "abs_effect": abs_effect,
            "rel_effect": rel_effect,
            "p_value": p_value,
            "posterior_prob": p_pos if rel_effect >= 0 else 1 - p_pos,
        }

    # ------------------------------------------------------------------
    def _build_estimate(
        self,
        market_label,
        treated: pd.Series,
        controls: pd.DataFrame,
        pre: list,
        post: list,
    ) -> LiftEstimate:
        result = self._run_backend(treated, controls, pre, post)
        predicted = result["predicted"]
        ci_lo = result["ci_lower"]
        ci_hi = result["ci_upper"]
        observed = result["observed"]

        pre_obs = observed.loc[pre].values
        pre_pred = predicted.loc[pre].values
        post_obs = observed.loc[post].values
        post_pred = predicted.loc[post].values

        absolute = float(np.sum(post_obs - post_pred))
        baseline = float(np.mean(pre_obs)) if pre_obs.size else 1.0
        avg_eff = float(np.mean(post_obs - post_pred))
        rel = float(result.get("rel_effect", avg_eff / baseline if baseline else float("nan")))

        # CI on the EFFECT, inverted from the CI on the COUNTERFACTUAL.
        # effect = observed - counterfactual, so the upper bound on the
        # counterfactual (ci_hi) produces the LOWER bound on the effect
        # (ci_abs_lo), and vice-versa. Same convention as augsynth's
        # `predict.augsynth(..., att=TRUE)` post-period CIs.
        ci_abs_lo = float(np.sum(post_obs - ci_hi.loc[post].values))
        ci_abs_hi = float(np.sum(post_obs - ci_lo.loc[post].values))
        # Defensive: if the backend returns a reversed convention by
        # accident (some libraries flip "lower"/"upper" for the effect
        # series rather than the prediction), make sure ci_abs_lo<=ci_abs_hi.
        if ci_abs_lo > ci_abs_hi:
            ci_abs_lo, ci_abs_hi = ci_abs_hi, ci_abs_lo
        rel_lo = float(np.mean(post_obs - ci_hi.loc[post].values) / baseline) if baseline else float("nan")
        rel_hi = float(np.mean(post_obs - ci_lo.loc[post].values) / baseline) if baseline else float("nan")
        if rel_lo > rel_hi:
            rel_lo, rel_hi = rel_hi, rel_lo

        pointwise = observed - predicted
        cumulative = pointwise.loc[post].cumsum()

        return LiftEstimate(
            method=self.method_name,
            kpi=self._config.primary_kpi,
            treatment_location=market_label,
            absolute_effect=absolute,
            relative_effect=rel,
            average_effect=avg_eff,
            ci_lower=ci_abs_lo,
            ci_upper=ci_abs_hi,
            ci_level=1 - self.alpha,
            relative_ci_lower=rel_lo,
            relative_ci_upper=rel_hi,
            p_value=result.get("p_value"),
            posterior_prob=result.get("posterior_prob"),
            pre_period_mape=mape(pre_obs, pre_pred),
            pre_period_mase=mase(pre_obs, pre_pred),
            pre_period_rmse=rmse(pre_obs, pre_pred),
            pre_period_correlation=safe_correlation(pre_obs, pre_pred),
            observed=observed,
            predicted=predicted,
            pointwise_effect=pointwise,
            cumulative_effect=cumulative,
            extras={"backend": self.backend},
        )

    # ------------------------------------------------------------------
    def estimate(self) -> list[LiftEstimate]:
        if not self._fitted:
            raise RuntimeError("BSTSEstimator: call .fit() first")
        data, config = self._data, self._config
        wide = data.to_wide(config.primary_kpi)
        pre, post = self._split_indices(wide)
        donors = config.resolved_controls(data.locations)
        donors = [d for d in donors if d in wide.columns]
        if len(donors) < 1:
            raise ValueError("BSTS needs at least 1 control market")

        out: list[LiftEstimate] = []
        if self.run_per_market:
            for trt in config.treatment_locations:
                if trt not in wide.columns:
                    continue
                est = self._build_estimate(trt, wide[trt], wide[donors], pre, post)
                out.append(est)

        if self.run_group and config.treatment_locations:
            agg_treated = wide[config.treatment_locations].sum(axis=1)
            est = self._build_estimate(
                list(config.treatment_locations),
                agg_treated, wide[donors], pre, post,
            )
            out.append(est)

        self._estimates = out
        return out
