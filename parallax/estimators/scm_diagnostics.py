"""SCM Diagnostics: fit ranking, heteroskedasticity analysis, and test-period adequacy.

Three public entry points on ``SCMDiagnostics``:

  ``rank_fits()``
      Score and rank every treatment market by pre-period fit quality.
      Combines MAPE, correlation, and scaled-L2 imbalance into a 0–100
      composite, and reports donor-weight concentration metrics.

  ``heteroskedasticity_report()``
      Run four complementary tests on each market's pre-period residuals:
        * Goldfeld-Quandt (GQ)  — variance shift across the pre-period.
        * Breusch-Pagan / time  — linear time-trend in squared residuals.
        * ARCH(1)               — GARCH-like serial clustering in variance.
        * Spearman ρ(|e|, t)    — monotone trend in absolute residual size.
        * Rolling-std ratio     — peak / trough rolling-window std.
      Heteroskedastic pre-period residuals suggest the synthetic control is
      fitting differently in early vs. late pre-period, inflating or
      deflating inference.

  ``test_period_adequacy()``
      Assess whether the chosen test window is appropriate given the
      treatment unit and the fitted synthetic control. Returns a
      ``DesignAdequacy`` with ``"ok" / "warn" / "fail"`` flags and
      human-readable recommendations on:
        * Pre/post period length ratio.
        * Effective donor count (entropy of SCM weights).
        * Pre-period fit quality.
        * Signal-to-noise ratio of the estimated lift.
        * Late pre-period trend (parallel-trends stress test).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from parallax.estimators.scm import SCMEstimator
    from parallax.core.types import LiftEstimate


# ──────────────────────────────────────────────────────────────────────────────
# Result containers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class HeteroResult:
    """Heteroskedasticity diagnostics for one market's pre-period SCM residuals.

    All p-values are two-sided except where noted.
    """
    market: str

    # Goldfeld-Quandt: F-stat comparing variance in the second half of the
    # pre-period to the first half (H0: equal variance; large F → fan-out).
    gq_stat: float = float("nan")
    gq_pvalue: float = float("nan")

    # Breusch-Pagan (time-only): OLS of e²_t on a linear time trend.
    # Test stat = n · R² ~ χ²(1) under H0: no time-trend in variance.
    bp_stat: float = float("nan")
    bp_pvalue: float = float("nan")

    # ARCH(1): OLS of e²_t on e²_{t-1}.
    # F-test for the slope coefficient; significant → variance clusters.
    arch_stat: float = float("nan")
    arch_pvalue: float = float("nan")

    # Spearman rank correlation between |e_t| and time index.
    # Non-parametric monotone-trend in spread.
    spearman_rho: float = float("nan")
    spearman_pvalue: float = float("nan")

    # Rolling std ratio: max(rolling_std) / min(rolling_std + ε).
    # > 3 is notable; > 5 is a strong flag. Window = max(T0 // 4, 3).
    rolling_std_ratio: float = float("nan")

    @property
    def any_significant(self) -> bool:
        """True if any parametric test is significant at α = 0.10."""
        pvals = [self.gq_pvalue, self.bp_pvalue, self.arch_pvalue, self.spearman_pvalue]
        return any(np.isfinite(p) and p < 0.10 for p in pvals)

    def to_row(self) -> dict:
        return {
            "market": self.market,
            "gq_stat": _fmt(self.gq_stat),
            "gq_pvalue": _fmt(self.gq_pvalue),
            "bp_stat": _fmt(self.bp_stat),
            "bp_pvalue": _fmt(self.bp_pvalue),
            "arch_stat": _fmt(self.arch_stat),
            "arch_pvalue": _fmt(self.arch_pvalue),
            "spearman_rho": _fmt(self.spearman_rho),
            "spearman_pvalue": _fmt(self.spearman_pvalue),
            "rolling_std_ratio": _fmt(self.rolling_std_ratio),
            "any_significant": self.any_significant,
        }


@dataclass
class DesignAdequacy:
    """Test-period adequacy assessment for an SCM geo experiment.

    Flags use a three-level scale:
      * ``"ok"``   — within recommended bounds.
      * ``"warn"`` — borderline; results should be interpreted cautiously.
      * ``"fail"`` — outside acceptable range; experiment may be unreliable.
    """

    # Structural metrics
    t0: int = 0                       # pre-period length (time periods)
    t_post: int = 0                   # post-period (test window) length
    n_donors: int = 0                 # raw donor-pool size
    n_eff_donors: float = float("nan")  # Shannon-entropy effective donor count

    # Fit / quality metrics (averages across treatment markets)
    avg_mape: float = float("nan")
    avg_corr: float = float("nan")
    avg_scaled_l2: float = float("nan")
    max_scaled_l2: float = float("nan")

    # Effect size relative to pre-period noise
    snr: float = float("nan")

    # Late pre-period linear trend in (observed − counterfactual), p-value.
    # A significant trend suggests the synthetic control was already diverging
    # before the treatment window began.
    late_pre_trend_pvalue: float = float("nan")
    late_pre_trend_window: int = 0  # how many periods the trend was tested over

    # Flags and narrative
    flags: dict[str, str] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """Overall verdict: ``"adequate"``, ``"borderline"``, or ``"inadequate"``."""
        if "fail" in self.flags.values():
            return "inadequate"
        if "warn" in self.flags.values():
            return "borderline"
        return "adequate"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "t0": self.t0,
            "t_post": self.t_post,
            "t0_t_post_ratio": round(self.t0 / self.t_post, 2) if self.t_post else float("nan"),
            "n_donors": self.n_donors,
            "n_eff_donors": _fmt(self.n_eff_donors),
            "avg_mape": _fmt(self.avg_mape),
            "avg_corr": _fmt(self.avg_corr),
            "avg_scaled_l2": _fmt(self.avg_scaled_l2),
            "max_scaled_l2": _fmt(self.max_scaled_l2),
            "snr": _fmt(self.snr),
            "late_pre_trend_pvalue": _fmt(self.late_pre_trend_pvalue),
            "late_pre_trend_window": self.late_pre_trend_window,
            "flags": self.flags,
            "recommendations": self.recommendations,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Main diagnostics class
# ──────────────────────────────────────────────────────────────────────────────

class SCMDiagnostics:
    """Post-hoc diagnostics for a fitted ``SCMEstimator``.

    Parameters
    ----------
    estimator
        A ``SCMEstimator`` on which ``.fit()`` **and** ``.estimate()`` have
        already been called.

    Examples
    --------
    >>> diag = SCMDiagnostics(scm_estimator)
    >>> diag.rank_fits()                     # DataFrame ranked by fit quality
    >>> diag.heteroskedasticity_report()     # DataFrame of hetero tests
    >>> adq = diag.test_period_adequacy()    # DesignAdequacy object
    >>> print(adq.verdict, adq.recommendations)
    """

    def __init__(self, estimator: "SCMEstimator") -> None:
        if not estimator._fitted or not estimator._estimates:
            raise RuntimeError(
                "SCMDiagnostics requires a fitted + estimated SCMEstimator. "
                "Call .fit() then .estimate() first."
            )
        self._est = estimator
        self._data = estimator._data
        self._config = estimator._config
        self._estimates: list["LiftEstimate"] = estimator._estimates

        pre_idx, post_idx = self._data.pre_post_split(self._config.treatment_start_time)
        self._pre_idx = pre_idx
        self._post_idx = post_idx

    # ── Public API ────────────────────────────────────────────────────────────

    def rank_fits(self) -> pd.DataFrame:
        """Rank treatment markets by pre-period synthetic control fit quality.

        Returns
        -------
        pd.DataFrame
            One row per non-aggregate treatment market. Columns:

            ``market``, ``mape``, ``rmse``, ``correlation``,
            ``scaled_l2``, ``n_eff_donors`` (Shannon effective count),
            ``max_weight`` (largest absolute donor weight),
            ``top_donor`` (name of highest-weight donor),
            ``weight_entropy``, ``fit_score`` (0–100 composite),
            ``rank``.

        Notes
        -----
        **Fit score** (0–100) is a weighted average of three normalised
        components:

        * MAPE score  = 1 / (1 + MAPE)                         × 35 %
        * Correlation = max(ρ_pre, 0)                           × 35 %
        * L2 score    = max(1 − scaled_L2_imbalance, 0)         × 30 %

        A score near 100 means the synthetic control very closely tracks the
        treatment unit in the pre-period; near 0 means poor pre-period fit.
        """
        donors = self._config.resolved_controls(self._data.locations)
        rows = []

        for est in self._market_estimates():
            w = _best_weights(est)
            n_eff, entropy, max_w, top_donor = _weight_metrics(w, donors)

            mape = est.pre_period_mape if est.pre_period_mape is not None else float("nan")
            rmse_v = est.pre_period_rmse if est.pre_period_rmse is not None else float("nan")
            corr = est.pre_period_correlation if est.pre_period_correlation is not None else float("nan")
            sl2 = _safe_extra(est, "scaled_l2_imbalance")
            l2_raw = _safe_extra(est, "l2_imbalance")

            rows.append({
                "market": est.treatment_location,
                "mape": mape,
                "rmse": rmse_v,
                "correlation": corr,
                "scaled_l2": sl2,
                "l2_imbalance": l2_raw,
                "n_eff_donors": n_eff,
                "weight_entropy": entropy,
                "max_weight": max_w,
                "top_donor": top_donor,
            })

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        df["fit_score"] = self._composite_fit_score(df)
        df = df.sort_values("fit_score", ascending=False).reset_index(drop=True)
        df["rank"] = np.arange(1, len(df) + 1)
        return df

    def heteroskedasticity_report(self) -> pd.DataFrame:
        """Run four heteroskedasticity tests on each market's pre-period SCM residuals.

        Returns
        -------
        pd.DataFrame
            One row per non-aggregate treatment market. See ``HeteroResult``
            for column descriptions.

        Interpretation
        --------------
        All tests share H0: homoskedastic (constant variance) residuals.

        * **Goldfeld-Quandt** — detects a variance shift between the first and
          second half of the pre-period (fan-in / fan-out patterns). A large
          GQ F-stat (p < 0.10) suggests the SCM fit quality degrades as the
          treatment date approaches, which would inflate post-period CIs.

        * **Breusch-Pagan (time)** — tests whether squared residuals have a
          linear time-trend. More powerful than GQ for gradual drift.

        * **ARCH(1)** — tests for serial correlation in squared residuals
          (volatility clustering). Common in weekly or daily geo data with
          seasonal patterns. If present, the conformal p-value (which assumes
          iid residuals) may be anti-conservative.

        * **Spearman ρ** — non-parametric companion to BP; robust to outliers
          in squared residuals.

        The ``rolling_std_ratio`` is a descriptive statistic (not a formal
        test): a value > 3 indicates at least one window is 3× noisier than
        the quietest window, suggesting episodic variance.
        """
        rows = []
        for est in self._market_estimates():
            resids = self._pre_residuals(est)
            result = self._hetero_tests(str(est.treatment_location), resids)
            rows.append(result.to_row())
        return pd.DataFrame(rows)

    def test_period_adequacy(self) -> DesignAdequacy:
        """Assess whether the experiment design is appropriate for causal inference.

        Checks six dimensions and assigns ``"ok" / "warn" / "fail"`` flags:

        1. **Pre/post ratio** — sufficient historical data to fit the SC?
           Rule of thumb: T₀ ≥ 3 × T_post (warn at 2×, fail at 1×).

        2. **Effective donors** — is the synthetic control based on a diverse
           donor pool or dangerously concentrated on one unit?
           Warn if n_eff < 2.0; fail if n_eff < 1.3.

        3. **Pre-period fit** — does the SC actually track the treatment unit?
           Warn if avg MAPE > 15 % or avg ρ < 0.90; fail if > 25 % or < 0.80.

        4. **Scaled L2 imbalance** — augsynth's headline fit diagnostic.
           Warn if max scaled-L2 > 0.8; fail if > 1.2 (worse than uniform).

        5. **Signal-to-noise ratio** — is the estimated lift detectable given
           pre-period noise? SNR = |avg ATT| / pre-period RMSE.
           Warn if SNR < 1.0; fail if SNR < 0.3.

        6. **Late pre-period trend** — linear OLS on residuals (obs − CF) in
           the last ``min(T_post, T₀ // 3)`` pre-period observations.
           A significant trend (p < 0.10) flags a potential violation of
           the parallel-trends assumption immediately before treatment.

        Returns
        -------
        DesignAdequacy
            Dataclass with flags, numeric metrics, narrative recommendations,
            and an overall ``verdict``.
        """
        adq = DesignAdequacy(
            t0=len(self._pre_idx),
            t_post=len(self._post_idx),
        )

        donors = self._config.resolved_controls(self._data.locations)
        adq.n_donors = len(donors)

        market_ests = self._market_estimates()
        if not market_ests:
            adq.flags["data"] = "fail"
            adq.recommendations.append("No per-market estimates found.")
            return adq

        # ── 1. Pre / post ratio ───────────────────────────────────────────────
        ratio = adq.t0 / adq.t_post if adq.t_post else 0.0
        if ratio < 1.0:
            adq.flags["pre_post_ratio"] = "fail"
            adq.recommendations.append(
                f"Pre-period ({adq.t0} periods) is shorter than the test window "
                f"({adq.t_post} periods). SCM weights are unreliable with so little "
                f"historical data; consider shortening the test window or extending "
                f"the pre-period lookback."
            )
        elif ratio < 2.0:
            adq.flags["pre_post_ratio"] = "warn"
            adq.recommendations.append(
                f"Pre/post ratio is {ratio:.1f}× (T₀={adq.t0}, T_post={adq.t_post}). "
                f"A ratio ≥ 3× is recommended for stable SCM weight estimation. "
                f"Conformal CIs may be wider than expected."
            )
        else:
            adq.flags["pre_post_ratio"] = "ok"

        # ── 2. Effective donors ───────────────────────────────────────────────
        all_n_eff: list[float] = []
        for est in market_ests:
            w = _best_weights(est)
            n_eff, *_ = _weight_metrics(w, donors)
            if np.isfinite(n_eff):
                all_n_eff.append(n_eff)

        adq.n_eff_donors = float(np.mean(all_n_eff)) if all_n_eff else float("nan")

        if np.isfinite(adq.n_eff_donors):
            if adq.n_eff_donors < 1.3:
                adq.flags["effective_donors"] = "fail"
                adq.recommendations.append(
                    f"Effective donor count is {adq.n_eff_donors:.2f} — the synthetic "
                    f"control is essentially a single-unit comparison. Results are "
                    f"sensitive to idiosyncratic shocks in that donor. Add more "
                    f"geographically similar control markets."
                )
            elif adq.n_eff_donors < 2.0:
                adq.flags["effective_donors"] = "warn"
                adq.recommendations.append(
                    f"Effective donor count is {adq.n_eff_donors:.2f} (out of "
                    f"{adq.n_donors} raw donors). The SC is highly concentrated; "
                    f"consider a larger or more diverse control pool."
                )
            else:
                adq.flags["effective_donors"] = "ok"

        # ── 3. Pre-period fit (MAPE + correlation) ────────────────────────────
        mapes = [e.pre_period_mape for e in market_ests if e.pre_period_mape is not None]
        corrs = [e.pre_period_correlation for e in market_ests
                 if e.pre_period_correlation is not None]
        adq.avg_mape = float(np.mean(mapes)) if mapes else float("nan")
        adq.avg_corr = float(np.mean(corrs)) if corrs else float("nan")

        fit_flag = "ok"
        if np.isfinite(adq.avg_mape):
            if adq.avg_mape > 0.25:
                fit_flag = "fail"
            elif adq.avg_mape > 0.15:
                fit_flag = max(fit_flag, "warn", key=lambda x: {"ok": 0, "warn": 1, "fail": 2}[x])
        if np.isfinite(adq.avg_corr):
            if adq.avg_corr < 0.80:
                fit_flag = "fail"
            elif adq.avg_corr < 0.90:
                fit_flag = max(fit_flag, "warn", key=lambda x: {"ok": 0, "warn": 1, "fail": 2}[x])
        adq.flags["pre_period_fit"] = fit_flag
        if fit_flag == "fail":
            adq.recommendations.append(
                f"Poor pre-period fit: avg MAPE = {adq.avg_mape:.1%}, "
                f"avg ρ = {adq.avg_corr:.3f}. The synthetic control does not "
                f"closely track the treatment unit in the pre-period — lift "
                f"estimates will be unreliable. Consider expanding the donor pool, "
                f"switching augmentation method (ridge ↔ elastic_net), or "
                f"revising the pre-period start date to exclude structural breaks."
            )
        elif fit_flag == "warn":
            adq.recommendations.append(
                f"Moderate pre-period fit: avg MAPE = {adq.avg_mape:.1%}, "
                f"avg ρ = {adq.avg_corr:.3f}. Treat effect estimates and CIs "
                f"with appropriate caution."
            )

        # ── 4. Scaled L2 imbalance ────────────────────────────────────────────
        sl2_vals = [_safe_extra(e, "scaled_l2_imbalance") for e in market_ests]
        sl2_vals = [v for v in sl2_vals if np.isfinite(v)]
        adq.avg_scaled_l2 = float(np.mean(sl2_vals)) if sl2_vals else float("nan")
        adq.max_scaled_l2 = float(np.max(sl2_vals)) if sl2_vals else float("nan")

        if np.isfinite(adq.max_scaled_l2):
            if adq.max_scaled_l2 > 1.2:
                adq.flags["scaled_l2_imbalance"] = "fail"
                adq.recommendations.append(
                    f"Worst-market scaled L2 imbalance = {adq.max_scaled_l2:.3f} > 1.2: "
                    f"augmented SCM performs worse than the uniform-weight benchmark. "
                    f"This market likely lacks structural donors. Consider removing it "
                    f"from the treatment set or adding targeted donors."
                )
            elif adq.max_scaled_l2 > 0.8:
                adq.flags["scaled_l2_imbalance"] = "warn"
                adq.recommendations.append(
                    f"Scaled L2 imbalance = {adq.max_scaled_l2:.3f} for the worst market. "
                    f"Values > 0.8 suggest the donor pool may not span the treatment unit. "
                    f"Ridge augmentation reduces but does not eliminate this imbalance."
                )
            else:
                adq.flags["scaled_l2_imbalance"] = "ok"

        # ── 5. Signal-to-noise ratio ──────────────────────────────────────────
        snrs: list[float] = []
        for est in market_ests:
            rmse_v = est.pre_period_rmse
            avg_eff = abs(est.average_effect)
            if rmse_v and rmse_v > 0:
                snrs.append(avg_eff / rmse_v)
        adq.snr = float(np.mean(snrs)) if snrs else float("nan")

        if np.isfinite(adq.snr):
            if adq.snr < 0.3:
                adq.flags["snr"] = "fail"
                adq.recommendations.append(
                    f"SNR = {adq.snr:.2f}: the estimated lift is less than 0.3× the "
                    f"pre-period RMSE. The effect is likely indistinguishable from "
                    f"noise. Either the treatment had no material impact, the test "
                    f"window is too short to accumulate lift, or the treatment "
                    f"intensity was insufficient."
                )
            elif adq.snr < 1.0:
                adq.flags["snr"] = "warn"
                adq.recommendations.append(
                    f"SNR = {adq.snr:.2f} (< 1). The estimated lift is smaller than "
                    f"the typical pre-period fit error. A longer test window or a "
                    f"higher-intensity treatment would improve detectability."
                )
            else:
                adq.flags["snr"] = "ok"

        # ── 6. Late pre-period trend (parallel-trends stress test) ────────────
        window = max(min(adq.t_post, adq.t0 // 3), 3)
        adq.late_pre_trend_window = window
        trend_pvals: list[float] = []

        for est in market_ests:
            resids = self._pre_residuals(est)
            if len(resids) >= window + 2:
                tail = resids[-window:]
                t = np.arange(len(tail), dtype=float)
                try:
                    slope, _, _, p_val, _ = stats.linregress(t, tail)
                    trend_pvals.append(float(p_val))
                except Exception:
                    pass

        adq.late_pre_trend_pvalue = float(np.min(trend_pvals)) if trend_pvals else float("nan")

        if np.isfinite(adq.late_pre_trend_pvalue):
            if adq.late_pre_trend_pvalue < 0.05:
                adq.flags["late_pre_trend"] = "fail"
                adq.recommendations.append(
                    f"Significant linear trend in (observed − counterfactual) "
                    f"during the last {window} pre-period observations "
                    f"(p = {adq.late_pre_trend_pvalue:.3f}). The synthetic control "
                    f"was already diverging from the treatment unit before the "
                    f"experiment began — this violates the parallel-trends assumption "
                    f"and likely biases the lift estimate. Consider: (a) moving the "
                    f"treatment start date forward to exclude the divergent period, "
                    f"(b) using a longer pre-period so the trend is absorbed into "
                    f"the weight fit, or (c) investigating whether the treatment "
                    f"market was anticipating the campaign."
                )
            elif adq.late_pre_trend_pvalue < 0.10:
                adq.flags["late_pre_trend"] = "warn"
                adq.recommendations.append(
                    f"Marginal late pre-period trend detected (p = {adq.late_pre_trend_pvalue:.3f}) "
                    f"over the last {window} periods. Monitor placebo tests for "
                    f"consistency."
                )
            else:
                adq.flags["late_pre_trend"] = "ok"

        if not adq.recommendations:
            adq.recommendations.append(
                "All design checks passed. The experiment design appears appropriate "
                "for the augmented synthetic control method."
            )

        return adq

    # ── Private helpers ───────────────────────────────────────────────────────

    def _market_estimates(self) -> list["LiftEstimate"]:
        return [e for e in self._estimates if not e.extras.get("is_aggregate", False)]

    def _pre_residuals(self, est: "LiftEstimate") -> np.ndarray:
        """Pre-period (observed − counterfactual) residuals for one estimate."""
        if est.observed is None or est.predicted is None:
            return np.array([])
        pre_set = set(self._pre_idx.tolist())
        mask = est.observed.index.map(lambda x: x in pre_set)
        return (est.observed[mask] - est.predicted[mask]).values.astype(float)

    # ── Composite fit score ───────────────────────────────────────────────────

    @staticmethod
    def _composite_fit_score(df: pd.DataFrame) -> pd.Series:
        """0–100 composite fit score (higher = better pre-period SC fit).

        Weights:
          35 % — MAPE score   = 1 / (1 + MAPE)
          35 % — Correlation  = max(ρ, 0)
          30 % — L2 score     = max(1 − scaled_L2, 0)
        """
        mape_s = df["mape"].apply(
            lambda x: 1.0 / (1.0 + float(x)) if np.isfinite(x) else 0.0
        )
        corr_s = df["correlation"].apply(
            lambda x: max(float(x), 0.0) if np.isfinite(x) else 0.0
        )
        sl2_s = df["scaled_l2"].apply(
            lambda x: max(1.0 - float(x), 0.0) if np.isfinite(x) else 0.0
        )
        composite = 0.35 * mape_s + 0.35 * corr_s + 0.30 * sl2_s
        return (composite * 100).round(1)

    # ── Individual heteroskedasticity tests ───────────────────────────────────

    @staticmethod
    def _hetero_tests(market: str, resids: np.ndarray) -> HeteroResult:
        r = HeteroResult(market=market)
        if len(resids) < 6:
            return r

        # ── Goldfeld-Quandt ─────────────────────────────────────────────────
        try:
            n = len(resids)
            mid = n // 2
            r1, r2 = resids[:mid], resids[mid:]
            if len(r1) >= 3 and len(r2) >= 3:
                ss1 = float(np.sum((r1 - r1.mean()) ** 2))
                ss2 = float(np.sum((r2 - r2.mean()) ** 2))
                df1, df2 = len(r1) - 1, len(r2) - 1
                if ss1 > 0 and df1 > 0 and df2 > 0:
                    f_stat = (ss2 / df2) / (ss1 / df1)
                    r.gq_stat = f_stat
                    # Two-sided p-value
                    p = stats.f.sf(f_stat, df2, df1)
                    r.gq_pvalue = float(2 * min(p, 1 - p))
        except Exception:
            pass

        # ── Breusch-Pagan (time regressor) ──────────────────────────────────
        try:
            n = len(resids)
            e2 = resids ** 2
            t = np.arange(n, dtype=float)
            t_c = t - t.mean()
            slope = float(np.dot(t_c, e2) / np.dot(t_c, t_c))
            e2_hat = e2.mean() + slope * t_c
            ss_res = float(np.sum((e2 - e2_hat) ** 2))
            ss_tot = float(np.sum((e2 - e2.mean()) ** 2))
            r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            bp_stat = n * max(r_sq, 0.0)
            r.bp_stat = bp_stat
            r.bp_pvalue = float(stats.chi2.sf(bp_stat, df=1))
        except Exception:
            pass

        # ── ARCH(1) ──────────────────────────────────────────────────────────
        try:
            e2 = resids ** 2
            y = e2[1:]
            x = e2[:-1]
            x_c = x - x.mean()
            slope = float(np.dot(x_c, y - y.mean()) / np.dot(x_c, x_c)) if x_c.std() > 0 else 0.0
            y_hat = y.mean() + slope * x_c
            ss_res = float(np.sum((y - y_hat) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            # F-stat = (R²/1) / ((1-R²)/(n-2))
            n2 = len(y)
            denom = (1.0 - r_sq) / (n2 - 2) if n2 > 2 else 1.0
            f_stat = (r_sq / 1.0) / denom if denom > 0 else 0.0
            r.arch_stat = f_stat
            r.arch_pvalue = float(stats.f.sf(f_stat, 1, max(n2 - 2, 1)))
        except Exception:
            pass

        # ── Spearman ρ(|residual|, time) ─────────────────────────────────────
        try:
            t = np.arange(len(resids), dtype=float)
            rho, pval = stats.spearmanr(t, np.abs(resids))
            r.spearman_rho = float(rho)
            r.spearman_pvalue = float(pval)
        except Exception:
            pass

        # ── Rolling std ratio ────────────────────────────────────────────────
        try:
            window = max(len(resids) // 4, 3)
            rolling_stds = np.array([
                float(np.std(resids[i: i + window], ddof=0))
                for i in range(len(resids) - window + 1)
            ])
            min_s = rolling_stds.min()
            max_s = rolling_stds.max()
            r.rolling_std_ratio = float(max_s / (min_s + 1e-12))
        except Exception:
            pass

        return r


# ──────────────────────────────────────────────────────────────────────────────
# Module-level helpers
# ──────────────────────────────────────────────────────────────────────────────

def _fmt(x: float, decimals: int = 4) -> float:
    """Round a float for display; leave nan/inf unchanged."""
    if not np.isfinite(x):
        return x
    return round(float(x), decimals)


def _safe_extra(est: "LiftEstimate", key: str) -> float:
    val = est.extras.get(key, None)
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _best_weights(est: "LiftEstimate") -> Optional[np.ndarray]:
    """Return the most informative weight vector for donor-pool metrics.

    Prefer ``syn_weights`` (always on the simplex) over ``weights`` (which
    can go off-simplex with ridge augmentation), because entropy / n_eff
    are only well-defined for probability vectors.
    """
    for key in ("syn_weights", "weights"):
        w = est.extras.get(key)
        if w is not None:
            arr = np.asarray(w, dtype=float)
            if arr.ndim == 1 and len(arr) > 0:
                return arr
    return None


def _weight_metrics(
    w: Optional[np.ndarray],
    donors: list[str],
) -> tuple[float, float, float, Optional[str]]:
    """Return (n_eff_donors, entropy, max_abs_weight, top_donor_name)."""
    if w is None or len(w) == 0:
        return float("nan"), float("nan"), float("nan"), None

    w_pos = np.clip(w, 1e-12, None)
    w_pos = w_pos / w_pos.sum()
    entropy = -float(np.sum(w_pos * np.log(w_pos)))
    n_eff = float(np.exp(entropy))
    max_w = float(np.max(np.abs(w)))
    top_idx = int(np.argmax(np.abs(w)))
    top_donor = donors[top_idx] if top_idx < len(donors) else None
    return n_eff, entropy, max_w, top_donor
