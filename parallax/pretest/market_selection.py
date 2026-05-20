"""Market selection via time-series cross-validated R² (seasonal-weighted).

Ranking metric: out-of-sample R² (not in-sample MAPE).

Why R² beats MAPE for ranking:
  CI width on lift ∝ σ_residual / √T_post.
  σ_residual² = (1 - R²) × σ_treated².
  Higher R² → tighter CI → lower MDE → more powerful experiment.
  MAPE has no direct connection to CI width.

Why CV (not in-sample):
  SCM QP minimises pre-period reconstruction error on the same data it is
  evaluated on.  In-sample MAPE/R² rewards overfit candidates.  Rolling-origin
  CV fits on an earlier window and evaluates on a held-out window it never saw.

MASE gate: if the SCM counterfactual is worse than a random-walk naive
forecast on the holdout (MASE > 1), the candidate is flagged — SCM found no
useful signal in that control pool.

Bias flag: systematic offset > 2 % of treated mean survives into the
post-period and inflates measured lift.  Flagged, not rejected.

Parallel-trends gate: DiD test (model-free, independent of SCM) run on the
full pre-period.  Low p-value → pre-trends already diverging → flagged.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

from parallax.core.data import GeoData
from parallax.estimators.scm import SCMEstimator
from parallax.utils.time_series import mase, safe_correlation


@dataclass
class MarketCandidate:
    treatment_locations: list[str]
    control_locations: list[str]

    # ── Primary CV metrics (out-of-sample) ──────────────────────────────
    r2_combined: float      # seasonal_weight*seasonal_R² + (1-w)*total_R²
    r2_total: float         # out-of-sample total R²
    r2_seasonal: float      # out-of-sample seasonal R² (NaN if holdout too short)
    mase: float             # out-of-sample MASE vs random-walk naive
    bias: float             # mean(treated-cf)/mean(treated) on holdout

    # ── Flags (soft gates — penalise rank, don't reject) ────────────────
    mase_flag: bool         # MASE > threshold
    bias_flag: bool         # |bias| > threshold
    parallel_trends_p: float
    parallel_trends_flag: bool

    # ── Power ────────────────────────────────────────────────────────────
    mde: float
    power_at_target: float
    investment_needed: float

    # ── Market share ─────────────────────────────────────────────────────
    market_share: float = float("nan")   # treatment sales / total panel sales

    # ── Robustness ───────────────────────────────────────────────────────
    abs_lift_in_zero: float = float("nan")
    rank: int = 0

    # ── Sweep / ranking annotations (set by MarketSelector) ──────────────
    duration: int = 0                  # treatment_periods this was scored at
    target: float = float("nan")       # target effect size scored at
    cost: float = float("nan")         # market_share * duration (investment proxy)
    mde_cleared: float = float("nan")  # tightest selected MDE bar it clears
    is_trustworthy: bool = False       # MASE/BIAS-clean AND r2_combined >= min_r2
    is_adequate: bool = False          # clears an MDE bar AND power >= min_power

    # ── Legacy (backward compat with web app) ────────────────────────────
    pre_period_mape: float = float("nan")
    pre_period_correlation: float = float("nan")

    @property
    def flags_str(self) -> str:
        """`MASE+BIAS+PT` style summary, or `clean` if none fired."""
        s = "+".join(
            n for n, b in (("MASE", self.mase_flag),
                           ("BIAS", self.bias_flag),
                           ("PT", self.parallel_trends_flag)) if b
        )
        return s or "clean"

    @property
    def rank_tuple(self) -> tuple:
        """Lexicographic ranking key (all-ascending, smaller = better):

        trustworthy -> adequate -> cheapest (cost) -> highest R2
        -> lowest MDE -> no PT flag -> fewest markets.
        """
        cost = self.cost if np.isfinite(self.cost) else float("inf")
        r2s = -self.r2_combined if np.isfinite(self.r2_combined) else float("inf")
        mde = self.mde if (np.isfinite(self.mde) and self.mde > 0) else float("inf")
        return (
            0 if self.is_trustworthy else 1,
            0 if self.is_adequate else 1,
            cost,
            r2s,
            mde,
            1 if self.parallel_trends_flag else 0,
            len(self.treatment_locations),
        )


@dataclass
class MarketSelectionResult:
    ranked_candidates: list[MarketCandidate]
    # Best clean candidate per market-count (key = n_markets int)
    by_n_markets: dict[int, MarketCandidate] = field(default_factory=dict)
    power_curves: dict[str, pd.DataFrame] = field(default_factory=dict)
    best_candidate: Optional[MarketCandidate] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class MarketSweepResult:
    """Combined, lexicographically-ranked candidates across a duration x
    target sweep. This is what callers render / pick from.
    """
    ranked: list[MarketCandidate]
    metadata: dict = field(default_factory=dict)

    @property
    def considered(self) -> list[MarketCandidate]:
        """Candidates that are both trustworthy and adequately powered."""
        return [c for c in self.ranked if c.is_trustworthy and c.is_adequate]

    def to_dataframe(self) -> pd.DataFrame:
        """Display table: Rank index + the columns the notebook renders."""
        rows = []
        for c in self.ranked:
            mde_ok = np.isfinite(c.mde) and c.mde > 0
            rows.append({
                "Dur(wk)": c.duration,
                "Target": f"{c.target:.0%}" if np.isfinite(c.target) else "—",
                "Markets": ", ".join(c.treatment_locations),
                "k": len(c.treatment_locations),
                "MDE": f"{c.mde*100:.0f}%" if mde_ok else "—",
                "MDE≤": (f"{c.mde_cleared*100:.0f}%"
                         if np.isfinite(c.mde_cleared) else "—"),
                "Power": f"{c.power_at_target*100:.0f}%",
                "R2": (round(c.r2_combined, 3)
                       if np.isfinite(c.r2_combined) else float("nan")),
                "Share": f"{c.market_share*100:.1f}%",
                "Flags": c.flags_str,
                "OK?": "✅" if (c.is_trustworthy and c.is_adequate) else "⚠",
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df.index = range(1, len(df) + 1)
            df.index.name = "Rank"
        return df

    def dropdown_options(self) -> list[tuple]:
        """[(label, (geo, ...)), ...] deduped by market set, in rank order."""
        seen: set = set()
        opts: list[tuple] = []
        for c in self.ranked:
            key = tuple(c.treatment_locations)
            if key in seen:
                continue
            seen.add(key)
            warn = "⚠ " if (c.mase_flag or c.bias_flag
                            or c.parallel_trends_flag) else ""
            r2 = c.r2_combined if np.isfinite(c.r2_combined) else float("nan")
            mde = f"{c.mde*100:.0f}%" if (np.isfinite(c.mde) and c.mde > 0) else "—"
            lbl = (f"{warn}{c.duration}wk @ {c.target:.0%}  "
                   f"k={len(c.treatment_locations)}: {', '.join(key)}  "
                   f"[MDE={mde} Pow={c.power_at_target*100:.0f}% R2={r2:.2f}]")
            opts.append((lbl, key))
        return opts


class MarketSelector:
    """Sweep (k, subset) of treatment markets and rank by CV R² (seasonal-weighted).

    Ranking order:
      1. Flag count (fewer flags = better)
      2. r2_combined descending
      3. abs_lift_in_zero ascending
      4. mde ascending
      5. parsimony (fewer treatment markets)
    """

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
        # CV params
        n_cv_folds: int = 3,
        seasonal_period: int = 7,
        seasonal_weight: float = 0.5,
        # Gate thresholds
        mase_gate_threshold: float = 1.0,
        bias_flag_threshold: float = 0.02,
        parallel_trends_p_threshold: float = 0.10,
        # Market share constraint
        max_market_share: float = 0.50,
        # Ranking policy (trustworthiness + adequacy gates)
        min_r2: float = 0.50,
        min_power: float = 0.80,
        mde_bars: tuple = (0.10,),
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
        self.lookback_window = max(1, int(lookback_window))
        self.n_cv_folds = max(1, int(n_cv_folds))
        self.seasonal_period = max(2, int(seasonal_period))
        self.seasonal_weight = float(np.clip(seasonal_weight, 0.0, 1.0))
        self.mase_gate_threshold = mase_gate_threshold
        self.bias_flag_threshold = bias_flag_threshold
        self.parallel_trends_p_threshold = parallel_trends_p_threshold
        self.max_market_share = float(np.clip(max_market_share, 0.01, 0.99))
        self.min_r2 = float(min_r2)
        self.min_power = float(min_power)
        self.mde_bars = tuple(sorted(mde_bars)) if mde_bars else (0.10,)

    # ------------------------------------------------------------------
    def _make_cv_folds(self, all_times: list) -> list[tuple]:
        """Non-overlapping rolling-origin folds.

        Each holdout = treatment_periods long.  Training expands leftward.
        Newest fold first (i=0 → most recent holdout).
        Stops when remaining training window < treatment_periods + 5.
        """
        T = len(all_times)
        Tp = self.treatment_periods
        min_train = Tp + 5
        folds = []
        for i in range(self.n_cv_folds):
            holdout_end = T - i * Tp
            holdout_start = holdout_end - Tp
            if holdout_start < min_train:
                break
            folds.append((all_times[:holdout_start], all_times[holdout_start:holdout_end]))
        return folds

    # ------------------------------------------------------------------
    def _seasonal_r2(self, treated_h: np.ndarray, cf_h: np.ndarray) -> float:
        """R² on STL seasonal component of the holdout window.

        Returns NaN when holdout < 2 seasonal cycles or STL fails.
        """
        if len(treated_h) < 2 * self.seasonal_period:
            return float("nan")
        try:
            from statsmodels.tsa.seasonal import STL
            s_trt = STL(treated_h, period=self.seasonal_period, robust=True).fit().seasonal
            s_cf  = STL(cf_h,      period=self.seasonal_period, robust=True).fit().seasonal
            var_s = np.var(s_trt, ddof=1)
            if var_s < 1e-12:
                return float("nan")
            return float(1.0 - np.var(s_trt - s_cf, ddof=1) / var_s)
        except Exception:
            return float("nan")

    # ------------------------------------------------------------------
    def _score_candidate_cv(
        self,
        treatment: list[str],
        control: list[str],
        wide: pd.DataFrame,
        all_times: list,
    ) -> dict | None:
        """Rolling-origin CV: R² (total + seasonal), MASE, bias.

        Returns None if no fold produced a valid SCM fit.
        """
        folds = self._make_cv_folds(all_times)
        if not folds:
            return None

        fold_r2_total: list[float] = []
        fold_r2_seasonal: list[float] = []
        fold_mase: list[float] = []
        fold_bias: list[float] = []
        legacy_mape: float = float("nan")
        legacy_corr: float = float("nan")
        first_fold_done = False

        for train_idx, holdout_idx in folds:
            treated_train = wide.loc[train_idx, treatment].sum(axis=1).values.astype(float)
            donor_train   = wide.loc[train_idx, control].values.astype(float)
            treated_h     = wide.loc[holdout_idx, treatment].sum(axis=1).values.astype(float)
            donor_h       = wide.loc[holdout_idx, control].values.astype(float)

            try:
                w = SCMEstimator._solve_scm_weights(treated_train, donor_train)
            except Exception:
                continue

            cf_h = donor_h @ w

            # R² total on holdout
            var_trt = np.var(treated_h, ddof=1)
            var_res = np.var(treated_h - cf_h, ddof=1)
            r2_total = float(1.0 - var_res / var_trt) if var_trt > 1e-12 else float("nan")
            fold_r2_total.append(r2_total)

            # R² seasonal on holdout
            fold_r2_seasonal.append(self._seasonal_r2(treated_h, cf_h))

            # MASE on holdout (uses existing util — random-walk naive)
            fold_mase.append(mase(treated_h, cf_h))

            # Bias: mean systematic offset as fraction of treated mean
            mean_trt = float(np.mean(treated_h))
            if abs(mean_trt) > 1e-12:
                fold_bias.append(float(np.mean(treated_h - cf_h)) / mean_trt)

            # Legacy fields from most-recent fold's training window
            if not first_fold_done:
                cf_train = donor_train @ w
                from parallax.utils.time_series import mape as _mape
                legacy_mape = _mape(treated_train, cf_train)
                legacy_corr = safe_correlation(treated_train, cf_train)
                first_fold_done = True

        if not fold_r2_total:
            return None

        # nanmean warns "Mean of empty slice" when a fold list is all-NaN
        # (e.g. holdout too short for STL → r2_seasonal is NaN every fold).
        # That's expected here — the downstream code already handles NaN.
        def _nanmean_safe(xs):
            if not xs or all(not np.isfinite(x) for x in xs):
                return float("nan")
            with np.errstate(all="ignore"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    return float(np.nanmean(xs))

        r2_total_mean    = _nanmean_safe(fold_r2_total)
        r2_seasonal_mean = _nanmean_safe(fold_r2_seasonal)
        mase_mean        = _nanmean_safe(fold_mase)
        bias_mean        = _nanmean_safe(fold_bias)

        # If all holdouts too short for STL → fall back to total R² only
        if np.isnan(r2_seasonal_mean):
            r2_combined = r2_total_mean
        else:
            w_s = self.seasonal_weight
            r2_combined = w_s * r2_seasonal_mean + (1.0 - w_s) * r2_total_mean

        return {
            "r2_combined":  r2_combined,
            "r2_total":     r2_total_mean,
            "r2_seasonal":  r2_seasonal_mean,
            "mase":         mase_mean,
            "bias":         bias_mean,
            "mase_flag":    mase_mean > self.mase_gate_threshold if np.isfinite(mase_mean) else False,
            "bias_flag":    abs(bias_mean) > self.bias_flag_threshold if np.isfinite(bias_mean) else False,
            "legacy_mape":  legacy_mape,
            "legacy_corr":  legacy_corr,
        }

    # ------------------------------------------------------------------
    def _parallel_trends_test(self, treatment: list[str], wide: pd.DataFrame) -> float:
        """DiD parallel-trends on full pre-period. Returns p-value (high = good).

        Independent of SCM — breaks the circular-validation problem.
        Splits pre-period at its median and tests treat×pseudo_post interaction.
        """
        try:
            import statsmodels.formula.api as smf
            time_col = wide.index.name or "_time"
            df = wide.reset_index()
            df.columns = [time_col] + list(wide.columns)
            df = df.melt(id_vars=time_col, var_name="_geo", value_name="_y")
            df["treat"] = df["_geo"].isin(treatment).astype(int)
            median_t = df[time_col].median()
            df["pseudo_post"] = (df[time_col] >= median_t).astype(int)
            m = smf.ols("_y ~ treat * pseudo_post", data=df).fit()
            return float(m.pvalues.get("treat:pseudo_post", float("nan")))
        except Exception:
            return float("nan")

    # ------------------------------------------------------------------
    def _power_for_candidate(
        self,
        treatment: list[str],
        control: list[str],
        wide: pd.DataFrame,
        pre_idx: list,
        post_idx: list,
    ) -> tuple[pd.DataFrame, float, float]:
        """Power curve via effect injection on held-out window."""
        treated_pre  = wide.loc[pre_idx, treatment].sum(axis=1).values.astype(float)
        donor_pre    = wide.loc[pre_idx, control].values.astype(float)
        donor_post   = wide.loc[post_idx, control].values.astype(float)
        treated_post = wide.loc[post_idx, treatment].sum(axis=1).values.astype(float)

        try:
            w = SCMEstimator._solve_scm_weights(treated_pre, donor_pre)
        except Exception:
            return pd.DataFrame(), float("inf"), 0.0

        cf_pre  = donor_pre  @ w
        cf_post = donor_post @ w
        sigma   = float((treated_pre - cf_pre).std()) or 1e-6

        from scipy.stats import norm
        z_alpha = norm.ppf(1 - self.alpha / 2)
        rows = []
        for eff in self.effect_sizes:
            mean_eff = float(np.mean(treated_post * (1 + eff) - cf_post))
            z        = mean_eff / (sigma / np.sqrt(len(post_idx)))
            power    = 1 - (norm.cdf(z_alpha - z) - norm.cdf(-z_alpha - z))
            rows.append({"effect_size": eff, "power": float(power)})

        curve = pd.DataFrame(rows)
        mde_row = curve[curve["power"] >= 0.8]
        mde     = float(mde_row.iloc[0]["effect_size"]) if not mde_row.empty else float("inf")
        target_row = curve.iloc[(curve["effect_size"] - self.target_effect).abs().argsort()[:1]]
        power_at_target = float(target_row["power"].iloc[0])
        return curve, mde, power_at_target

    # ------------------------------------------------------------------
    def _abs_lift_in_zero(
        self,
        treatment: list[str],
        control: list[str],
        wide: pd.DataFrame,
        all_times: list,
    ) -> float:
        """Mean |detected lift| across lookback windows when true effect = 0.

        Implements the patched aggregation from patches/geolift/PATCH_NOTES_LIFEX.md §3:
        mean_w(|detected_lift_w|) not |mean_w(detected_lift_w)|.
        """
        if self.lookback_window <= 1:
            return float("nan")
        T  = len(all_times)
        Tp = self.treatment_periods
        per_window: list[float] = []
        for offset in range(self.lookback_window):
            end        = T - offset
            start_post = end - Tp
            if start_post < 5:
                break
            try:
                trt_pre  = wide.loc[all_times[:start_post], treatment].sum(axis=1).values
                d_pre    = wide.loc[all_times[:start_post], control].values
                d_post   = wide.loc[all_times[start_post:end], control].values
                trt_post = wide.loc[all_times[start_post:end], treatment].sum(axis=1).values
                w_       = SCMEstimator._solve_scm_weights(trt_pre, d_pre)
                per_window.append(abs(float(np.mean(trt_post - d_post @ w_))))
            except Exception:
                continue
        return float(np.mean(per_window)) if per_window else float("nan")

    # ------------------------------------------------------------------
    def run(self) -> MarketSelectionResult:
        wide      = self.data.to_wide()
        all_locs  = self.data.locations
        all_times = list(wide.index)

        # Absolute minimum: 1 fold — train window + 1 holdout window.
        min_needed = 2 * self.treatment_periods + 5
        if len(all_times) < min_needed:
            raise ValueError(
                f"Need >= {min_needed} time periods (2×treatment_periods+5) for market "
                f"selection with treatment_periods={self.treatment_periods}. Got {len(all_times)}."
            )
        # Warn if fewer folds than requested are possible (not an error).
        max_folds = (len(all_times) - 5) // self.treatment_periods - 1
        if max_folds < self.n_cv_folds:
            import warnings
            warnings.warn(
                f"Only {max_folds} CV fold(s) possible with {len(all_times)} periods "
                f"and treatment_periods={self.treatment_periods} (requested {self.n_cv_folds}).",
                stacklevel=2,
            )

        # Power estimation uses last holdout fold (same split as CV fold 0)
        post_idx = all_times[-self.treatment_periods:]
        pre_idx  = all_times[:-self.treatment_periods]

        candidates:   list[MarketCandidate]      = []
        power_curves: dict[str, pd.DataFrame]   = {}

        for k in self.n_test_markets:
            combos = list(combinations(all_locs, k))
            if len(combos) > self.max_combinations_per_k:
                idxs   = self.rng.choice(len(combos), size=self.max_combinations_per_k, replace=False)
                combos = [combos[i] for i in idxs]

            for trt in combos:
                trt  = list(trt)
                ctrl = [l for l in all_locs if l not in trt]
                if len(ctrl) < 2:
                    continue

                # Market share — treatment sales as fraction of total panel sales
                total_sales  = float(wide.sum(axis=1).mean())
                treat_sales  = float(wide[trt].sum(axis=1).mean())
                market_share = treat_sales / total_sales if total_sales > 0 else float("nan")

                # Hard filter: skip if treatment dominates the panel
                if np.isfinite(market_share) and market_share > self.max_market_share:
                    continue

                cv = self._score_candidate_cv(trt, ctrl, wide, all_times)
                if cv is None:
                    continue

                pt_p = self._parallel_trends_test(trt, wide)

                curve, mde, power_at_target = self._power_for_candidate(
                    trt, ctrl, wide, pre_idx, post_idx
                )
                if curve.empty:
                    continue

                abs_lift_zero = self._abs_lift_in_zero(trt, ctrl, wide, all_times)

                avg_post   = wide.loc[post_idx, trt].sum(axis=1).mean()
                investment = self.cpic * avg_post * mde if np.isfinite(mde) else float("inf")

                pt_flag = (
                    pt_p < self.parallel_trends_p_threshold
                    if np.isfinite(pt_p) else False
                )

                mde_ok = np.isfinite(mde) and mde > 0
                _cleared = [b for b in self.mde_bars if mde_ok and mde <= b]
                mde_cleared = min(_cleared) if _cleared else float("nan")
                r2c = cv["r2_combined"]
                is_trustworthy = (
                    not cv["mase_flag"] and not cv["bias_flag"]
                    and np.isfinite(r2c) and r2c >= self.min_r2
                )
                is_adequate = (
                    bool(_cleared) and power_at_target >= self.min_power
                )
                cost = (market_share * self.treatment_periods
                        if np.isfinite(market_share) else float("nan"))

                candidates.append(MarketCandidate(
                    treatment_locations=trt,
                    control_locations=ctrl,
                    r2_combined=cv["r2_combined"],
                    r2_total=cv["r2_total"],
                    r2_seasonal=cv["r2_seasonal"],
                    mase=cv["mase"],
                    bias=cv["bias"],
                    mase_flag=cv["mase_flag"],
                    bias_flag=cv["bias_flag"],
                    parallel_trends_p=pt_p,
                    parallel_trends_flag=pt_flag,
                    mde=mde,
                    power_at_target=power_at_target,
                    investment_needed=investment,
                    market_share=market_share,
                    abs_lift_in_zero=abs_lift_zero,
                    duration=self.treatment_periods,
                    target=self.target_effect,
                    cost=cost,
                    mde_cleared=mde_cleared,
                    is_trustworthy=is_trustworthy,
                    is_adequate=is_adequate,
                    pre_period_mape=cv["legacy_mape"],
                    pre_period_correlation=cv["legacy_corr"],
                ))
                power_curves["+".join(trt)] = curve

        # Ranking — lexicographic policy (see MarketCandidate.rank_tuple):
        # trustworthy (MASE/BIAS-clean AND R2 >= min_r2) first, then
        # adequately powered (clears an MDE bar AND power >= min_power),
        # then cheapest (market_share x duration — the investment a test
        # needs), then highest R2, lowest MDE, no PT flag, fewest markets.
        # Python's sort is stable, so ties keep generation order.
        candidates.sort(key=lambda c: c.rank_tuple)
        for i, c in enumerate(candidates):
            c.rank = i + 1

        # Best candidate per market-count (smallest k first, then by rank)
        by_n_markets: dict[int, MarketCandidate] = {}
        for c in candidates:
            k = len(c.treatment_locations)
            if k not in by_n_markets:
                by_n_markets[k] = c  # already sorted → first seen = best for that k

        return MarketSelectionResult(
            ranked_candidates=candidates,
            by_n_markets=by_n_markets,
            power_curves=power_curves,
            best_candidate=candidates[0] if candidates else None,
            metadata={
                "n_candidates":       len(candidates),
                "n_test_markets":     self.n_test_markets,
                "treatment_periods":  self.treatment_periods,
                "n_cv_folds":         self.n_cv_folds,
                "seasonal_period":    self.seasonal_period,
                "seasonal_weight":    self.seasonal_weight,
                "lookback_window":    self.lookback_window,
                "max_market_share":   self.max_market_share,
            },
        )

    # ------------------------------------------------------------------
    @classmethod
    def sweep(
        cls,
        data: GeoData,
        *,
        durations: list,
        targets: list,
        k_range: list,
        alpha: float = 0.10,
        max_market_share: float = 0.50,
        min_r2: float = 0.50,
        min_power: float = 0.80,
        mde_bars: tuple = (0.10,),
        seasonal_period: int = 7,
        seasonal_weight: float = 0.5,
        n_cv_folds: int = 3,
        max_combinations_per_k: int = 30,
        lookback_window: int = 3,
        top_per_combo: int = 25,
        progress=None,
    ) -> MarketSweepResult:
        """Run selection across every (duration, target) combo and return
        one combined, lexicographically-ranked :class:`MarketSweepResult`.

        ``progress(i, n, duration, target, n_candidates)`` — if given — is
        called after each combo so callers can show live feedback
        (``n_candidates`` is ``-1`` if that combo raised).
        """
        combos = [(int(d), float(t)) for d in durations for t in targets]
        n = len(combos)
        pool: list = []
        for i, (dur, tgt) in enumerate(combos, 1):
            try:
                res = cls(
                    data=data,
                    treatment_periods=dur,
                    n_test_markets=list(k_range),
                    target_effect_size=tgt,
                    alpha=alpha,
                    n_cv_folds=n_cv_folds,
                    seasonal_period=seasonal_period,
                    seasonal_weight=seasonal_weight,
                    max_combinations_per_k=max_combinations_per_k,
                    lookback_window=lookback_window,
                    max_market_share=max_market_share,
                    min_r2=min_r2,
                    min_power=min_power,
                    mde_bars=mde_bars,
                ).run()
            except Exception:
                if progress is not None:
                    progress(i, n, dur, tgt, -1)
                continue
            pool.extend(res.ranked_candidates[:top_per_combo])
            if progress is not None:
                progress(i, n, dur, tgt, len(res.ranked_candidates))

        pool.sort(key=lambda c: c.rank_tuple)
        for idx, c in enumerate(pool, 1):
            c.rank = idx
        return MarketSweepResult(
            ranked=pool,
            metadata={
                "n_combos": n,
                "durations": list(durations),
                "targets": list(targets),
                "k_range": list(k_range),
                "min_r2": min_r2,
                "min_power": min_power,
                "mde_bars": list(mde_bars),
                "alpha": alpha,
                "max_market_share": max_market_share,
                "n_candidates": len(pool),
            },
        )


def market_selection(
    data: GeoData,
    *,
    durations: list,
    targets: list,
    k_range: list,
    alpha: float = 0.10,
    max_market_share: float = 0.50,
    min_r2: float = 0.50,
    min_power: float = 0.80,
    mde_bars: tuple = (0.10,),
    seasonal_period: int = 7,
    seasonal_weight: float = 0.5,
    n_cv_folds: int = 3,
    max_combinations_per_k: int = 30,
    lookback_window: int = 3,
    top_per_combo: int = 25,
    progress=None,
) -> MarketSweepResult:
    """Canonical market-selection entry point.

    One call sweeps every (duration, target, k), gates each candidate on
    trustworthiness (MASE/BIAS-clean AND R² ≥ ``min_r2``) and adequacy
    (clears an MDE bar AND power ≥ ``min_power``), and returns the
    combined, lexicographically-ranked :class:`MarketSweepResult` with
    cheapest viable design (Share × Duration) at the top.

    Thin wrapper over :meth:`MarketSelector.sweep` — preferred over
    instantiating ``MarketSelector`` directly when you just want the
    ranked table.
    """
    return MarketSelector.sweep(
        data=data,
        durations=durations,
        targets=targets,
        k_range=k_range,
        alpha=alpha,
        max_market_share=max_market_share,
        min_r2=min_r2,
        min_power=min_power,
        mde_bars=mde_bars,
        seasonal_period=seasonal_period,
        seasonal_weight=seasonal_weight,
        n_cv_folds=n_cv_folds,
        max_combinations_per_k=max_combinations_per_k,
        lookback_window=lookback_window,
        top_per_combo=top_per_combo,
        progress=progress,
    )
