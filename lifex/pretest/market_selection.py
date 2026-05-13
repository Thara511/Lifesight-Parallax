"""GeoLift-style market selection via SCM pseudo-experiments."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

from lifex.core.data import GeoData
from lifex.estimators.scm import SCMEstimator
from lifex.utils.time_series import mape, safe_correlation


@dataclass
class MarketCandidate:
    treatment_locations: list[str]
    control_locations: list[str]
    mde: float
    power_at_target: float
    pre_period_mape: float
    pre_period_correlation: float
    investment_needed: float
    # Mean absolute lift detected when the true effect is zero, averaged
    # over a multi-window lookback simulation. Lower = better. NaN when
    # ``lookback_window=1`` (the metric is uninformative on a single
    # window). See patches/geolift/PATCH_NOTES_LIFEX.md §3 for why this
    # is computed as ``mean(|detected_lift_i|)`` and not
    # ``|mean(detected_lift)|`` (the GeoLift bug we patch upstream).
    abs_lift_in_zero: float = float("nan")
    rank: int = 0


@dataclass
class MarketSelectionResult:
    ranked_candidates: list[MarketCandidate]
    power_curves: dict[str, pd.DataFrame] = field(default_factory=dict)
    best_candidate: Optional[MarketCandidate] = None
    metadata: dict = field(default_factory=dict)


class MarketSelector:
    """Search over (k, subset) of treatment markets and rank by MDE/quality."""

    def __init__(
        self,
        data: GeoData,
        treatment_periods: int = 28,
        n_test_markets: list[int] = (1, 2, 3),
        effect_sizes: Optional[list[float]] = None,
        target_effect_size: float = 0.10,
        cpic: float = 0.0,
        alpha: float = 0.10,
        max_combinations_per_k: int = 30,
        random_seed: int = 42,
        lookback_window: int = 1,
    ):
        self.data = data
        self.treatment_periods = treatment_periods
        self.n_test_markets = list(n_test_markets)
        self.effect_sizes = list(effect_sizes) if effect_sizes else [0.0, 0.05, 0.10, 0.15, 0.20]
        self.target_effect = target_effect_size
        self.cpic = cpic
        self.alpha = alpha
        self.max_combinations_per_k = max_combinations_per_k
        self.rng = np.random.default_rng(random_seed)
        # Number of trailing pseudo-experiment windows used to compute
        # ``abs_lift_in_zero`` for each candidate. ``lookback_window=1``
        # disables the multi-window simulation (default; cheap).
        self.lookback_window = max(1, int(lookback_window))

    # ------------------------------------------------------------------
    def _power_for_candidate(
        self,
        treatment: list[str],
        control: list[str],
        wide: pd.DataFrame,
        pre_idx: list,
        post_idx: list,
    ) -> tuple[pd.DataFrame, float, float, float]:
        """Estimate power vs effect size by injecting effects into post-period."""
        scm = SCMEstimator(method="basic_synth", alpha=self.alpha)
        # Compute pre-period MAPE and correlation using actual SCM fit
        treated_pre = wide.loc[pre_idx, treatment].sum(axis=1).values
        donor_pre = wide.loc[pre_idx, control].values
        donor_post = wide.loc[post_idx, control].values
        treated_post = wide.loc[post_idx, treatment].sum(axis=1).values

        try:
            w = SCMEstimator._solve_scm_weights(treated_pre, donor_pre)
        except Exception:
            return pd.DataFrame(), float("nan"), float("nan"), float("nan")
        cf_pre = donor_pre @ w
        cf_post = donor_post @ w
        pre_mape = mape(treated_pre, cf_pre)
        pre_corr = safe_correlation(treated_pre, cf_pre)

        # Estimate residual std → MDE via z-score
        resid = treated_pre - cf_pre
        sigma = resid.std() if resid.std() > 0 else 1e-6
        baseline = treated_pre.mean() if treated_pre.mean() > 0 else 1.0
        rows = []
        for eff in self.effect_sizes:
            injected_post = treated_post * (1 + eff)
            obs_effect = injected_post - cf_post
            mean_eff = obs_effect.mean()
            z = mean_eff / (sigma / np.sqrt(len(post_idx)))
            # two-sided 1-beta
            from scipy.stats import norm
            z_alpha = norm.ppf(1 - self.alpha / 2)
            power = 1 - (norm.cdf(z_alpha - z) - norm.cdf(-z_alpha - z))
            rows.append({"effect_size": eff, "power": float(power)})
        curve = pd.DataFrame(rows)
        # MDE = smallest eff with power >= 0.8
        mde_row = curve[curve["power"] >= 0.8]
        mde = float(mde_row.iloc[0]["effect_size"]) if not mde_row.empty else float("inf")
        # Power at target
        target_row = curve.iloc[(curve["effect_size"] - self.target_effect).abs().argsort()[:1]]
        power_at_target = float(target_row["power"].iloc[0])
        return curve, mde, power_at_target, pre_mape

    # ------------------------------------------------------------------
    def _abs_lift_in_zero(
        self,
        treatment: list[str],
        control: list[str],
        wide: pd.DataFrame,
        all_times: list,
    ) -> float:
        """Mean absolute lift detected over ``lookback_window`` rolling
        pseudo-experiment windows when the true effect is exactly zero.

        Implements the patched aggregation from
        ``patches/geolift/PATCH_NOTES_LIFEX.md`` §3:

        * **Wrong**:  ``|mean_w(detected_lift_w)|`` — positive and negative
          per-window errors cancel, so a candidate that swings ±15% across
          windows looks great.
        * **Right**: ``mean_w(|detected_lift_w|)`` — every window
          contributes its absolute error.

        The injected effect is 0 (no manipulation), so ``detected_lift_w``
        IS the absolute error of the SCM fit on window w.
        """
        if self.lookback_window <= 1:
            return float("nan")

        T = len(all_times)
        Tp = self.treatment_periods
        per_window_abs: list[float] = []
        for offset in range(self.lookback_window):
            end = T - offset
            start_post = end - Tp
            if start_post < 5:
                break  # not enough pre-period left
            post_idx_w = all_times[start_post:end]
            pre_idx_w = all_times[:start_post]
            try:
                treated_pre = wide.loc[pre_idx_w, treatment].sum(axis=1).values
                donor_pre = wide.loc[pre_idx_w, control].values
                donor_post = wide.loc[post_idx_w, control].values
                treated_post = wide.loc[post_idx_w, treatment].sum(axis=1).values
                w = SCMEstimator._solve_scm_weights(treated_pre, donor_pre)
                cf_post = donor_post @ w
                # effect_size = 0 ⇒ injected_post == treated_post.
                detected = float(np.mean(treated_post - cf_post))
                per_window_abs.append(abs(detected))
            except Exception:
                continue

        if not per_window_abs:
            return float("nan")
        return float(np.mean(per_window_abs))

    # ------------------------------------------------------------------
    def run(self) -> MarketSelectionResult:
        wide = self.data.to_wide()
        all_locs = self.data.locations
        all_times = list(wide.index)
        if len(all_times) < self.treatment_periods + 5:
            raise ValueError("Not enough time periods for market selection")
        post_idx = all_times[-self.treatment_periods:]
        pre_idx = all_times[: -self.treatment_periods]

        candidates: list[MarketCandidate] = []
        power_curves: dict[str, pd.DataFrame] = {}

        for k in self.n_test_markets:
            combos = list(combinations(all_locs, k))
            if len(combos) > self.max_combinations_per_k:
                idxs = self.rng.choice(len(combos), size=self.max_combinations_per_k, replace=False)
                combos = [combos[i] for i in idxs]
            for trt in combos:
                trt = list(trt)
                ctrl = [l for l in all_locs if l not in trt]
                if len(ctrl) < 2:
                    continue
                curve, mde, power_at_target, pre_mape = self._power_for_candidate(
                    trt, ctrl, wide, pre_idx, post_idx,
                )
                if curve.empty:
                    continue
                pre_corr = safe_correlation(
                    wide.loc[pre_idx, trt].sum(axis=1).values,
                    wide.loc[pre_idx, ctrl].mean(axis=1).values,
                )
                avg_post = wide.loc[post_idx, trt].sum(axis=1).mean()
                investment = self.cpic * avg_post * mde if np.isfinite(mde) else float("inf")
                abs_lift_zero = self._abs_lift_in_zero(trt, ctrl, wide, all_times)
                cand = MarketCandidate(
                    treatment_locations=trt,
                    control_locations=ctrl,
                    mde=mde,
                    power_at_target=power_at_target,
                    pre_period_mape=pre_mape,
                    pre_period_correlation=pre_corr,
                    investment_needed=investment,
                    abs_lift_in_zero=abs_lift_zero,
                )
                candidates.append(cand)
                power_curves["+".join(trt)] = curve

        # Ranking: primarily by MDE, then by abs_lift_in_zero (when computed
        # — it dominates pre-period MAPE because it folds in multiple
        # windows), then by pre-period MAPE, then by parsimony.
        def _rank_key(c: MarketCandidate) -> tuple:
            ali = c.abs_lift_in_zero if np.isfinite(c.abs_lift_in_zero) else float("inf")
            return (c.mde, ali, c.pre_period_mape, len(c.treatment_locations))

        candidates.sort(key=_rank_key)
        for i, c in enumerate(candidates):
            c.rank = i + 1

        return MarketSelectionResult(
            ranked_candidates=candidates,
            power_curves=power_curves,
            best_candidate=candidates[0] if candidates else None,
            metadata={
                "n_candidates": len(candidates),
                "n_test_markets": self.n_test_markets,
                "treatment_periods": self.treatment_periods,
                "lookback_window": self.lookback_window,
            },
        )
