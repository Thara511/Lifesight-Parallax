"""Augmented Synthetic Control — faithful port of the augsynth R package.

Two paths, both mirroring `augsynth::single_augsynth` with `fixedeff=TRUE`:

* ``augment="ridge"``  → ``progfunc="ridge"``:
    1. Column-demean pre-period outcomes by the donor-pool mean at each
       time period.
    2. Simplex SCM on the demeaned series → ``syn_w``.
    3. Closed-form ridge-augmentation weights
       ``ridge_w = (X₁ − X_c·syn_w)ᵀ · (X_cᵀX_c + λI)⁻¹ · X_cᵀ``.
    4. Combined weights = ``syn_w + ridge_w`` (off the simplex).
    5. Predict counterfactual as ``mu_t + donor_c · w``.

* ``augment="elastic_net"`` → ``progfunc="en"`` (GeoLift default ``model="EN"``):
    1. ``demean_data``: subtract each unit's own **pre-period mean** from
       both pre (X) and post (y) windows.
    2. ``fit_prog_reg``: per post period, fit a LASSO / ElasticNet on
       (demeaned X of control units → demeaned y of control units at that
       post period) with **CV-tuned λ**; predict for all units → ``y0hat``
       of shape ``(n_units, T_post)``.
    3. Simplex SCM on demeaned pre-period → ``syn_w`` (not augmented).
    4. Assemble full ``mhat``: pre = unit-means, post = unit-means + y0hat.
    5. ``predict.augsynth``'s formula ``y0 = m1 + residᵀ · syn_w`` where
       ``m1 = colMeans(mhat[treated])`` and
       ``resid = comb[controls] − mhat[controls]``.

Inference is kept as donor-placebo permutation (Parallax's existing approach),
which is a reasonable conformal stand-in.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNet, ElasticNetCV, LassoCV

from parallax.core.config import ExperimentConfig
from parallax.core.data import GeoData
from parallax.core.types import LiftEstimate
from parallax.estimators.base import BaseEstimator
from parallax.utils.time_series import mape, mase, rmse, safe_correlation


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
        ridge_alpha: Optional[float] = None,
        fixed_effects: bool = True,
        alpha: float = 0.05,
        augment: str = "ridge",
        l1_ratio: float = 1.0,
        lambda_min_ratio: float = 1e-8,
        n_lambda: int = 20,
        min_1se: bool = True,
        holdout_length: int = 1,
        en_cv_folds: int = 10,
    ):
        super().__init__()
        self.method = method
        # ``None`` triggers augsynth-style CV; a float pins a fixed ridge lambda.
        self.ridge_alpha = ridge_alpha
        self.fixed_effects = fixed_effects
        self.alpha = alpha
        self.augment = augment  # "none" | "ridge" | "elastic_net"
        self.l1_ratio = l1_ratio
        self.lambda_min_ratio = lambda_min_ratio
        self.n_lambda = n_lambda
        self.min_1se = min_1se
        self.holdout_length = holdout_length
        self.en_cv_folds = en_cv_folds
        self._data: Optional[GeoData] = None
        self._config: Optional[ExperimentConfig] = None

    # ------------------------------------------------------------------
    @staticmethod
    def _solve_scm_weights(treated_pre: np.ndarray, donor_pre: np.ndarray) -> np.ndarray:
        """Simplex SCM weights via QP, matching ``Synth::synth`` formulation.

        Solves
            min  ½ wᵀ (X₀ᵀX₀) w − X₁ᵀX₀ w
            s.t. Σw = 1, w ≥ 0

        where X₀ = donor_pre (T0 × n_donors) and X₁ = treated_pre (T0,).
        Default V matrix = identity (augsynth's default for ``progfunc="none"``
        with ``fixed_effects=TRUE``).

        Uses ``quadprog`` (Goldfarb-Idnani dual active-set, same family as
        R's ``Synth::synth`` via ``ipop``). SLSQP collapses on large-scale
        sales data (gradient saturates ``ftol`` immediately, returns uniform
        weights), so we use a true QP solver.
        """
        import quadprog
        n_donors = donor_pre.shape[1]
        # Rescale inputs so the QP is well-conditioned. Simplex SCM weights
        # are invariant to a uniform scaling of the data (same min, same w),
        # so this is exact, not approximate.
        scale = float(max(np.abs(donor_pre).max(), np.abs(treated_pre).max(), 1e-12))
        Xc = donor_pre / scale
        x1 = treated_pre / scale

        # G = X0' X0 (PSD); jitter for strict positive-definiteness.
        G = Xc.T @ Xc
        G = (G + G.T) / 2.0
        jitter = max(1e-8 * np.trace(G) / max(n_donors, 1), 1e-10)
        G = G + jitter * np.eye(n_donors)
        a = Xc.T @ x1  # quadprog: max aᵀw − ½ wᵀ G w
        # Constraints: Σw = 1 (eq), w ≥ 0 (ineq).
        C = np.hstack([np.ones((n_donors, 1)), np.eye(n_donors)])
        b = np.zeros(n_donors + 1)
        b[0] = 1.0
        try:
            w = quadprog.solve_qp(G, a, C, b, meq=1)[0]
        except ValueError:
            G2 = G + (jitter * 1e3) * np.eye(n_donors)
            try:
                w = quadprog.solve_qp(G2, a, C, b, meq=1)[0]
            except ValueError:
                # Last-ditch: SLSQP on scaled data.
                from scipy.optimize import minimize as _slsqp
                w0 = np.full(n_donors, 1.0 / n_donors)
                cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
                bounds = [(0.0, 1.0)] * n_donors
                w = _slsqp(
                    lambda w: float(((x1 - Xc @ w) ** 2).sum()),
                    w0,
                    jac=lambda w: -2 * Xc.T @ (x1 - Xc @ w),
                    bounds=bounds, constraints=cons, method="SLSQP",
                    options={"maxiter": 2000, "ftol": 1e-12},
                ).x
        w = np.clip(w, 0.0, None)
        s = w.sum()
        if s > 0:
            w = w / s
        return w

    # ------------------------------------------------------------------
    @staticmethod
    def _demean_time(donor_pre: np.ndarray, donor_post: np.ndarray):
        """Return per-time-period control means for pre and post windows.

        Mirrors augsynth's  ``X_cent <- apply(X, 2, function(x) x - mean(x[trt==0]))``
        — for each time period (column of the units × time layout) we
        subtract the cross-sectional mean of donor units at that period.
        """
        mu_pre = donor_pre.mean(axis=1)    # shape (T0,)
        mu_post = donor_post.mean(axis=1)  # shape (T_post,)
        return mu_pre, mu_post

    # ------------------------------------------------------------------
    def _augsynth_ridge_weights(
        self,
        treated_pre_c: np.ndarray,
        donor_pre_c: np.ndarray,
        syn_w: np.ndarray,
        lam: Optional[float] = None,
    ) -> np.ndarray:
        """Closed-form ridge-augmentation weights from fit_ridgeaug_inner.

        ``ridge_w = (X₁ − X_c·syn_w)ᵀ · (X_cᵀX_c + λI)⁻¹ · X_cᵀ``

        If ``lam`` is None, ``self.ridge_alpha`` is used.

        Note: in the R code X_c has shape (n_donors, T0) (units × time),
        X_1 is (1, T0). Our ``donor_pre_c`` is (T0, n_donors), so we
        transpose appropriately.
        """
        T0, n_donors = donor_pre_c.shape
        X_c = donor_pre_c.T               # (n_donors, T0)
        X_1 = treated_pre_c[None, :]      # (1, T0)

        residual = (X_1.T - X_c.T @ syn_w[:, None])  # (T0, 1)
        if lam is None:
            lam = self.ridge_alpha
        lam = float(lam) if lam is not None else 1.0
        XtX = X_c.T @ X_c                             # (T0, T0)
        # Solve (XtX + λI) Z = X_c.T  →  then ridge_w = residualᵀ · Z
        try:
            inv_term = np.linalg.solve(XtX + lam * np.eye(T0), X_c.T)  # (T0, n_donors)
        except np.linalg.LinAlgError:
            inv_term = np.linalg.lstsq(XtX + lam * np.eye(T0), X_c.T, rcond=None)[0]
        ridge_w = (residual.T @ inv_term).ravel()     # (n_donors,)
        return ridge_w

    # ------------------------------------------------------------------
    # ── CV-tuned ridge lambda (port of augsynth::cv_ridge) ────────────
    # ------------------------------------------------------------------
    @staticmethod
    def _get_lambda_max(donor_pre_c: np.ndarray) -> float:
        """``lambda_max = svd(X_c).d[0] ** 2`` — augsynth/ridge.R::get_lambda_max.

        ``donor_pre_c`` is (T0, n_donors); R uses (n_donors, T0). The largest
        singular value is identical for a matrix and its transpose, so we can
        SVD either orientation.
        """
        if donor_pre_c.size == 0:
            return 1.0
        s = np.linalg.svd(donor_pre_c, compute_uv=False)
        return float(s[0] ** 2) if s.size else 1.0

    @staticmethod
    def _create_lambda_list(lambda_max: float, lambda_min_ratio: float, n_lambda: int) -> np.ndarray:
        """Geometric grid — augsynth/ridge.R::create_lambda_list.

        ``scaler = lambda_min_ratio ^ (1 / n_lambda)``;
        ``lambdas[i] = lambda_max * scaler ^ i`` for ``i = 0..n_lambda``.
        """
        scaler = lambda_min_ratio ** (1.0 / max(n_lambda, 1))
        return lambda_max * (scaler ** np.arange(n_lambda + 1))

    @staticmethod
    def _choose_lambda(
        lambdas: np.ndarray,
        errors: np.ndarray,
        errors_se: np.ndarray,
        min_1se: bool,
    ) -> float:
        """augsynth/ridge.R::choose_lambda — 1-SE rule when ``min_1se=True``."""
        min_idx = int(np.argmin(errors))
        min_err = float(errors[min_idx])
        min_se = float(errors_se[min_idx])
        if not min_1se:
            return float(lambdas[min_idx])
        within = lambdas[errors <= min_err + min_se]
        if within.size == 0:
            return float(lambdas[min_idx])
        return float(np.max(within))

    def _cv_ridge_lambda(
        self,
        treated_pre_c: np.ndarray,
        donor_pre_c: np.ndarray,
    ) -> float:
        """Rolling-origin holdout CV across the pre-period.

        Mirrors ``augsynth::cv_ridge`` + ``cv_internal``: for each candidate
        time-point (or block of length ``holdout_length``), drop that block
        from the pre-period, re-fit SCM + ridge augmentation on the
        remaining periods, predict the dropped block, and accumulate the
        squared residual. The 1-SE rule (default) selects the largest lambda
        whose mean CV error is within one standard error of the minimum.

        Inputs are already centered (column-demeaned by donor mean).
        """
        T0, n_donors = donor_pre_c.shape
        H = max(1, int(self.holdout_length))
        if T0 - H < 2:
            # Not enough pre-periods to do CV — fall back to a sensible default.
            return 1.0

        lambda_max = self._get_lambda_max(donor_pre_c)
        if lambda_max <= 0 or not np.isfinite(lambda_max):
            return 1.0
        lambdas = self._create_lambda_list(lambda_max, self.lambda_min_ratio, self.n_lambda)

        # Holdout starts: 0 .. T0 - H - 1 (rolling origin).
        period_starts = np.arange(0, T0 - H)
        n_holdouts = period_starts.size
        if n_holdouts == 0:
            return float(lambda_max * self.lambda_min_ratio)

        err_matrix = np.zeros((n_holdouts, lambdas.size), dtype=float)

        for hi, t_start in enumerate(period_starts):
            t_end = t_start + H  # exclusive
            keep = np.ones(T0, dtype=bool)
            keep[t_start:t_end] = False
            T_keep = donor_pre_c[keep]                # (T0-H, n_donors)
            T_drop = donor_pre_c[~keep]               # (H, n_donors)
            y_keep = treated_pre_c[keep]              # (T0-H,)
            y_drop = treated_pre_c[~keep]             # (H,)

            # Re-fit simplex SCM on the kept periods.
            syn_w = self._solve_scm_weights(y_keep, T_keep)

            # Pre-compute (X_c X_c^T + λI)^{-1} pieces. We work in R's
            # (n_donors, T0) convention internally, matching ridge.R.
            X_c = T_keep.T                            # (n_donors, T0-H)
            X_drop = T_drop.T                         # (n_donors, H)
            x1_keep = y_keep[None, :]                 # (1, T0-H)
            residual = x1_keep.T - X_c.T @ syn_w[:, None]   # (T0-H, 1)
            XtX = X_c.T @ X_c                                # (T0-H, T0-H)
            I = np.eye(XtX.shape[0])

            for li, lam in enumerate(lambdas):
                try:
                    inv_term = np.linalg.solve(XtX + lam * I, X_c.T)
                except np.linalg.LinAlgError:
                    inv_term = np.linalg.lstsq(XtX + lam * I, X_c.T, rcond=None)[0]
                ridge_w = (residual.T @ inv_term).ravel()    # (n_donors,)
                w = syn_w + ridge_w
                pred = T_drop @ w                            # (H,)
                err = float(np.sum((y_drop - pred) ** 2))
                err_matrix[hi, li] = err

        mean_err = err_matrix.mean(axis=0)
        # Standard error of the mean across holdouts.
        se_err = err_matrix.std(axis=0, ddof=1) / np.sqrt(max(n_holdouts, 1)) if n_holdouts > 1 else np.zeros_like(mean_err)
        return self._choose_lambda(lambdas, mean_err, se_err, self.min_1se)

    # ------------------------------------------------------------------
    def _fit_prog_reg_en(
        self,
        X_pre_d: np.ndarray,
        y_post_d: np.ndarray,
        trt_mask: np.ndarray,
    ) -> np.ndarray:
        """Port of ``augsynth::fit_prog_reg`` with ``type="sep"``.

        Fits a separate LASSO / ElasticNet per post-period time point,
        training on control units only, and returns predictions for **all**
        units (treated + controls).

        Parameters
        ----------
        X_pre_d
            Demeaned pre-period outcomes, shape ``(n_units, T0)`` — these
            are the features for the outcome model (lagged outcomes).
        y_post_d
            Demeaned post-period outcomes, shape ``(n_units, T_post)`` —
            per-period regression targets.
        trt_mask
            Boolean array, ``True`` for treated units.

        Returns
        -------
        y0hat
            Predicted post-period outcomes for every unit (on demeaned
            scale), shape ``(n_units, T_post)``.

        Notes
        -----
        * glmnet's ``alpha`` ↔ sklearn's ``l1_ratio`` (the L1-vs-L2 mix).
          GeoLift calls ``augsynth::augsynth`` without passing ``alpha``,
          so ``fit_prog_reg`` uses its default ``alpha=1`` → pure LASSO.
          To match: set ``scm_l1_ratio=1.0`` (routes through ``LassoCV``).
        * λ is always CV-tuned via ``lambda.min`` (equivalent to sklearn's
          ``LassoCV`` / ``ElasticNetCV`` with default behaviour).
        * We drop the ``poly_order`` polynomial-basis expansion used by
          augsynth (default ``poly_order=1`` is a no-op anyway).
        """
        X_ctrl = X_pre_d[~trt_mask]          # (n_ctrl, T0)
        y_ctrl_post = y_post_d[~trt_mask]    # (n_ctrl, T_post)
        n_ctrl = X_ctrl.shape[0]
        T_post = y_post_d.shape[1]
        l1 = float(np.clip(self.l1_ratio, 1e-3, 1.0))
        # Match glmnet ``cv.glmnet`` default (nfolds=10), but cap at n_ctrl.
        cv_folds = min(int(self.en_cv_folds), max(2, n_ctrl))

        y0hat = np.zeros_like(y_post_d, dtype=float)
        for t in range(T_post):
            y_t = y_ctrl_post[:, t]
            if np.allclose(y_t, y_t[0]):
                # Degenerate target — predict constant.
                y0hat[:, t] = y_t[0]
                continue
            if l1 >= 0.999:
                model = LassoCV(
                    cv=cv_folds, max_iter=10000, random_state=0,
                    fit_intercept=True,
                )
            else:
                model = ElasticNetCV(
                    l1_ratio=l1, cv=cv_folds, max_iter=10000,
                    random_state=0, fit_intercept=True,
                )
            try:
                model.fit(X_ctrl, y_t)
                y0hat[:, t] = model.predict(X_pre_d)
            except Exception:
                # CV can fail on tiny donor pools — fall back to mean.
                y0hat[:, t] = float(np.mean(y_t))
        return y0hat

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

        if self.method == "augsynth" and self.augment == "elastic_net":
            return self._scm_for_unit_en(
                treated_pre, treated_post, donor_pre, donor_post, donor_units
            )
        return self._scm_for_unit_ridge(
            treated_pre, treated_post, donor_pre, donor_post, donor_units
        )

    # ------------------------------------------------------------------
    def _scm_for_unit_ridge(
        self,
        treated_pre: np.ndarray,
        treated_post: np.ndarray,
        donor_pre: np.ndarray,
        donor_post: np.ndarray,
        donor_units: list[str],
    ) -> dict:
        """augsynth ``progfunc="ridge"`` path: time-period demean + closed-form ridge."""
        if self.fixed_effects:
            mu_pre, mu_post = self._demean_time(donor_pre, donor_post)
        else:
            mu_pre = np.zeros(donor_pre.shape[0])
            mu_post = np.zeros(donor_post.shape[0])
        treated_pre_c = treated_pre - mu_pre
        donor_pre_c = donor_pre - mu_pre[:, None]
        donor_post_c = donor_post - mu_post[:, None]

        syn_w = self._solve_scm_weights(treated_pre_c, donor_pre_c)
        if self.method == "augsynth" and self.augment == "ridge":
            # augsynth::cv_ridge if user did not pin a lambda, else fixed lambda.
            lam = (
                self._cv_ridge_lambda(treated_pre_c, donor_pre_c)
                if self.ridge_alpha is None
                else float(self.ridge_alpha)
            )
            aug_w = self._augsynth_ridge_weights(treated_pre_c, donor_pre_c, syn_w, lam=lam)
        else:
            # ``method="basic_synth"`` or ``augment="none"`` → simplex SCM only.
            aug_w = np.zeros_like(syn_w)
        weights = syn_w + aug_w

        cf_pre = mu_pre + donor_pre_c @ weights
        cf_post = mu_post + donor_post_c @ weights

        l2_imbalance = float(np.sqrt(np.sum((cf_pre - treated_pre) ** 2)))
        uni_w = np.full(donor_pre.shape[1], 1.0 / donor_pre.shape[1])
        uni_cf_pre = mu_pre + donor_pre_c @ uni_w
        unif_l2 = float(np.sqrt(np.sum((uni_cf_pre - treated_pre) ** 2)))
        scaled_l2 = l2_imbalance / unif_l2 if unif_l2 > 0 else float("nan")

        return {
            "weights": weights,
            "syn_weights": syn_w,
            "aug_weights": aug_w,
            "treated_pre": treated_pre,
            "treated_post": treated_post,
            "cf_pre": cf_pre,
            "cf_post": cf_post,
            "donor_units": donor_units,
            "l2_imbalance": l2_imbalance,
            "scaled_l2_imbalance": scaled_l2,
            "bias_est": None,
            "naive_improvement_pct": (1.0 - scaled_l2) * 100.0 if np.isfinite(scaled_l2) else None,
        }

    # ------------------------------------------------------------------
    def _scm_for_unit_en(
        self,
        treated_pre: np.ndarray,
        treated_post: np.ndarray,
        donor_pre: np.ndarray,
        donor_post: np.ndarray,
        donor_units: list[str],
    ) -> dict:
        """augsynth ``progfunc="en"`` path (GeoLift ``model="EN"``).

        Mirrors the R call chain
        ``fit_augsynth_internal → demean_data → fit_augsyn_formatted →
        fit_prog_reg + fit_synth_formatted → predict.augsynth``.
        """
        T0 = donor_pre.shape[0]
        T_post = donor_post.shape[0]
        n_donors = donor_pre.shape[1]
        n_units = 1 + n_donors

        # Stack as (n_units, T) matrices, treated at row 0.
        X_pre = np.vstack([treated_pre[None, :], donor_pre.T])       # (n_units, T0)
        y_post = np.vstack([treated_post[None, :], donor_post.T])    # (n_units, T_post)
        trt_mask = np.zeros(n_units, dtype=bool)
        trt_mask[0] = True

        # ── demean_data: subtract each unit's pre-period mean ───────
        if self.fixed_effects:
            unit_means = X_pre.mean(axis=1, keepdims=True)           # (n_units, 1)
        else:
            unit_means = np.zeros((n_units, 1))
        X_pre_d = X_pre - unit_means
        y_post_d = y_post - unit_means

        # ── fit_prog_reg (elastic net / LASSO outcome model) ────────
        y0hat_d = self._fit_prog_reg_en(X_pre_d, y_post_d, trt_mask)   # (n_units, T_post)

        # ── fit_synth_formatted: simplex SCM on demeaned pre ────────
        treated_pre_d = X_pre_d[0]
        donor_pre_d = X_pre_d[1:].T                                    # (T0, n_donors)
        syn_w = self._solve_scm_weights(treated_pre_d, donor_pre_d)

        # ── assemble full mhat and apply predict.augsynth formula ───
        # mhat = demean_mhat + cbind(0_n×T0, y0hat)
        # demean_mhat[i, :] = unit_means[i] (constant across time)
        mhat_pre = np.broadcast_to(unit_means, (n_units, T0)).copy()
        mhat_post = np.broadcast_to(unit_means, (n_units, T_post)).copy() + y0hat_d

        # y0 = m1 + residᵀ · syn_w ; m1 = mhat[treated] (single treated unit here)
        m1_pre = mhat_pre[0]                                           # (T0,)
        m1_post = mhat_post[0]                                         # (T_post,)
        resid_pre = X_pre[1:] - mhat_pre[1:]                           # (n_donors, T0)
        resid_post = y_post[1:] - mhat_post[1:]                        # (n_donors, T_post)
        cf_pre = m1_pre + resid_pre.T @ syn_w
        cf_post = m1_post + resid_post.T @ syn_w

        # ── diagnostics ─────────────────────────────────────────────
        # scaled_l2_imbalance uses the *simplex* SCM residual on demeaned
        # pre (same as augsynth's fit_synth_formatted output).
        l2_imbalance = float(np.sqrt(np.sum(
            (donor_pre_d @ syn_w - treated_pre_d) ** 2
        )))
        uni_w = np.full(n_donors, 1.0 / n_donors)
        unif_l2 = float(np.sqrt(np.sum(
            (donor_pre_d @ uni_w - treated_pre_d) ** 2
        )))
        scaled_l2 = l2_imbalance / unif_l2 if unif_l2 > 0 else float("nan")
        naive_improvement = (1.0 - scaled_l2) * 100.0 if np.isfinite(scaled_l2) else None

        # "Average Estimated Bias" (augsynth summary): mean over post
        # periods of (m1 − mhat[ctrl]ᵀ · syn_w).
        bias_post = m1_post - mhat_post[1:].T @ syn_w                  # (T_post,)
        bias_est = float(np.mean(bias_post))

        return {
            "weights": syn_w,            # simplex (progfunc="en" keeps SCM weights on simplex)
            "syn_weights": syn_w,
            "aug_weights": np.zeros_like(syn_w),
            "mhat_pre": mhat_pre,
            "mhat_post": mhat_post,
            "y0hat_post": y0hat_d,
            "treated_pre": treated_pre,
            "treated_post": treated_post,
            "cf_pre": cf_pre,
            "cf_post": cf_post,
            "donor_units": donor_units,
            "l2_imbalance": l2_imbalance,
            "scaled_l2_imbalance": scaled_l2,
            "bias_est": bias_est,
            "naive_improvement_pct": naive_improvement,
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

    # ==================================================================
    # Conformal inference (port of augsynth::compute_permute_pval /
    # compute_permute_ci — Chernozhukov, Wüthrich & Zhu 2021).
    # ==================================================================
    def _refit_residuals_conformal(
        self, treated_full: np.ndarray, donor_full: np.ndarray
    ) -> np.ndarray:
        """Refit SCM treating the entire window as pre-period.

        Under H0: ATT=h0, the treated post outcomes (with h0 subtracted) are
        exchangeable with the pre-period. Augsynth refits the ASCM on this
        extended window; under the null refit the EN outcome model sees a
        dummy-constant target and collapses to a constant prediction, so
        for both ridge and EN augmentation paths the conformal refit
        reduces to simplex SCM (+ ridge augmentation if enabled).

        Returns treated-unit residuals over the full window.
        """
        if self.fixed_effects:
            mu_t = donor_full.mean(axis=1)
            treated_c = treated_full - mu_t
            donor_c = donor_full - mu_t[:, None]
        else:
            mu_t = np.zeros(len(treated_full))
            treated_c = treated_full
            donor_c = donor_full

        syn_w = self._solve_scm_weights(treated_c, donor_c)
        if self.method == "augsynth" and self.augment == "ridge":
            aug_w = self._augsynth_ridge_weights(treated_c, donor_c, syn_w)
            weights = syn_w + aug_w
        else:
            weights = syn_w
        cf_full = mu_t + donor_c @ weights
        return treated_full - cf_full

    @staticmethod
    def _make_stat_func(stat_test: str = "Total"):
        """Return the conformal-test stat function for the given ``stat_test``.

        Mapping:
          - ``"Total"``    → ``|sum(x)|``     (two-sided treatment-effect test)
          - ``"Negative"`` → ``-sum(x)``      (one-sided, HA: ATT < 0)
          - ``"Positive"`` → ``sum(x)``       (one-sided, HA: ATT > 0)

        Augsynth's ``compute_permute_pval`` then computes
        ``mean(stat_func(observed_residuals) <= stat_func(permuted_residuals))``.

        ``Negative`` / ``Positive`` match `GeoLift/R/pre_test_power.R::type_of_test`
        exactly (signed sums).

        **``Total`` deviates from GeoLift on purpose.** GeoLift / augsynth use
        ``sum(|x|)`` for two-sided tests — a *dispersion-and-level* statistic
        whose p-value treats noisy-but-zero-mean residuals as evidence against
        the null. The resulting CI (inverting that test over h0) can fail to
        contain the point estimate, which is mathematically incoherent for a
        confidence interval on the ATT.

        We use ``|sum(x)|`` (absolute value of the sum, the true treatment-
        effect statistic). The CI is then guaranteed to contain the point
        estimate. For exact GeoLift parity on the Total p-value, use Option B
        in the README workaround (run Negative + Positive at α/2 and paste).
        """
        st = (stat_test or "Total").strip().lower()
        if st == "negative":
            return lambda x: float(-np.sum(x))
        if st == "positive":
            return lambda x: float(np.sum(x))
        # "total" / fallback — |sum(x)|, not sum(|x|).
        return lambda x: float(abs(np.sum(x)))

    @staticmethod
    def _conformal_stat(x: np.ndarray, q: float = 1.0) -> float:
        """Augsynth's default ``stat_func`` when none is supplied:
        ``(Σ|x|^q / √n)^(1/q)``. Two-sided. Kept for callers that haven't
        migrated to GeoLift's stat_test-driven stat_func.
        """
        return float((np.sum(np.abs(x) ** q) / np.sqrt(len(x))) ** (1.0 / q))

    def _conformal_pvalue(
        self,
        treated_pre: np.ndarray,
        treated_post: np.ndarray,
        donor_pre: np.ndarray,
        donor_post: np.ndarray,
        h0: float = 0.0,
        ns: int = 1000,
        q: float = 1.0,
        seed: int = 0,
        stat_test: str = "Total",
    ) -> float:
        """Conformal p-value for H0: avg ATT = h0.

        Mirrors ``augsynth::compute_permute_pval`` with ``type="iid"`` and
        an explicit ``stat_func`` derived from GeoLift's ``stat_test`` knob
        (Total / Negative / Positive). Returns
        ``mean(stat_func(obs_post_resids) <= stat_func(perm_post_resids))``.
        """
        T0 = len(treated_pre)
        T_post = len(treated_post)
        treated_full = np.concatenate([treated_pre, treated_post - h0])
        donor_full = np.vstack([donor_pre, donor_post])

        resids = self._refit_residuals_conformal(treated_full, donor_full)
        stat_func = self._make_stat_func(stat_test)
        obs_stat = stat_func(resids[T0:])

        rng = np.random.default_rng(seed)
        test_stats = np.empty(ns, dtype=float)
        for i in range(ns):
            perm = rng.permutation(resids)
            test_stats[i] = stat_func(perm[T0:T0 + T_post])

        # GeoLift / augsynth: mean(stat_func(obs) <= test_stats)
        return float(np.mean(obs_stat <= test_stats))

    def _conformal_ci(
        self,
        treated_pre: np.ndarray,
        treated_post: np.ndarray,
        donor_pre: np.ndarray,
        donor_post: np.ndarray,
        avg_eff: float,
        alpha: float,
        grid_size: int = 30,
        ns: int = 500,
        q: float = 1.0,
        seed: int = 0,
        stat_test: str = "Total",
    ) -> tuple[float, float]:
        """Invert the conformal test over a grid of h0 values to form a CI
        for the average ATT. The stat_func used during inversion mirrors
        the one used for the p-value (GeoLift parity).

        For one-sided tests, the CI is naturally one-sided: the unbounded
        side hits the grid edge.
        """
        scale = max(abs(avg_eff), float(np.std(treated_post, ddof=0)), 1e-8)
        span = 3.0 * scale
        grid = np.linspace(avg_eff - span, avg_eff + span, grid_size)

        kept: list[float] = []
        for h0 in grid:
            p = self._conformal_pvalue(
                treated_pre, treated_post, donor_pre, donor_post,
                h0=float(h0), ns=ns, q=q, seed=seed, stat_test=stat_test,
            )
            if p >= alpha:
                kept.append(float(h0))
        if not kept:
            return (avg_eff, avg_eff)
        return (min(kept), max(kept))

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

        pre_idx, post_idx = data.pre_post_split(
            config.treatment_start_time, config.treatment_end_time
        )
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

        # ── Aggregate via a SINGLE POOLED SCM fit (matches GeoLift / augsynth) ──
        # Faithful port of ``augsynth::format_synth`` + ``demean_data`` +
        # ``predict.augsynth``: per-unit pre-period demean (rowMeans of X);
        # ``Z1 = colMeans(X[trt==1])`` pools treated by averaging; ``y0 =
        # m1 + t(resid) %*% w`` for the counterfactual. Results are reported
        # at the SUM-of-treated scale (× n_trt) so absolute_effect reads as
        # Incremental Y across all treated markets.
        if len(per_market_fits) > 1:
            treated_units = [t for t, _ in per_market_fits]
            agg_fit = self._pooled_augsynth_fit(
                wide, treated_units, donors, pre_idx, post_idx
            )
            agg_est = self._fit_to_estimate(
                "aggregate", agg_fit, wide, donors, pre_idx, post_idx, is_aggregate=True
            )
            agg_est.treatment_location = list(config.treatment_locations)
            estimates.append(agg_est)

        self._estimates = estimates
        return estimates

    # ------------------------------------------------------------------
    def _pooled_augsynth_fit(
        self,
        wide: pd.DataFrame,
        treated_units: list[str],
        donors: list[str],
        pre_idx: pd.Index,
        post_idx: pd.Index,
    ) -> dict:
        """Pooled SCM fit, faithful to augsynth (multiple-treated semantics).

        Steps mirror ``augsynth::fit_augsynth_internal`` for ``progfunc="none"``:

        1. ``demean_data``: subtract each unit's own pre-period mean
           (``means <- rowMeans(wide_data$X)``) from both pre and post — for
           **all** units, treated and control.
        2. ``format_synth``: ``Z1 = colMeans(X[trt==1])`` — average the
           demeaned treated outcomes per period to produce the pooled
           treated series. Donors are kept as-is (each control unit is its
           own column in ``Z0``).
        3. Simplex SCM weights: minimise ``||Z1 - Z0·w||²``, ``Σw=1``, ``w≥0``.
        4. ``predict.augsynth``: ``y0 = m1 + tᵀ(resid)·w``, where
           ``m1 = colMeans(mhat[trt==1])`` and ``mhat[i,t] = means[i]``
           (the unit's pre-period mean broadcast across time). For
           ``progfunc="none"`` ``mhat`` has no outcome-model contribution.
        5. Effects are returned at the SUM-of-treated scale (multiplied by
           ``n_trt``) so ``absolute_effect`` equals Incremental Y across
           all treated × all post periods (matches GeoLift output).
        """
        n_trt = len(treated_units)
        n_ctrl = len(donors)

        # Build (n_units, T) matrices in [treated..., controls...] order.
        X_pre_obs = np.vstack([
            wide.loc[pre_idx, treated_units].values.T.astype(float),     # (n_trt,  T0)
            wide.loc[pre_idx, donors].values.T.astype(float),            # (n_ctrl, T0)
        ])
        y_post_obs = np.vstack([
            wide.loc[post_idx, treated_units].values.T.astype(float),
            wide.loc[post_idx, donors].values.T.astype(float),
        ])

        # ── demean_data: per-unit pre-period mean (rowMeans of X) ─────
        if self.fixed_effects:
            unit_means = X_pre_obs.mean(axis=1, keepdims=True)           # (n_units, 1)
        else:
            unit_means = np.zeros((n_trt + n_ctrl, 1))
        X_pre_d = X_pre_obs - unit_means
        y_post_d = y_post_obs - unit_means

        # ── format_synth: Z1 = colMeans(trt rows), donors kept separately ──
        treated_pre_d = X_pre_d[:n_trt].mean(axis=0)                     # (T0,)
        donor_pre_d = X_pre_d[n_trt:].T                                  # (T0, n_ctrl)

        # ── Simplex SCM (and optional ridge augmentation) ─────────────
        syn_w = self._solve_scm_weights(treated_pre_d, donor_pre_d)
        if self.method == "augsynth" and self.augment == "ridge":
            lam = (
                self._cv_ridge_lambda(treated_pre_d, donor_pre_d)
                if self.ridge_alpha is None
                else float(self.ridge_alpha)
            )
            aug_w = self._augsynth_ridge_weights(
                treated_pre_d, donor_pre_d, syn_w, lam=lam
            )
        else:
            aug_w = np.zeros_like(syn_w)
        weights = syn_w + aug_w                                          # (n_ctrl,)

        # ── predict.augsynth: y0 = m1 + tᵀ(resid)·weights ─────────────
        # mhat for progfunc="none" is unit_means broadcast across time.
        # m1[t] = mean over treated units of mhat[i, t] = mean(unit_means[treated]).
        m1_scalar = float(unit_means[:n_trt].mean())
        # resid[i, t] = comb[i, t] - mhat[i, t] = X_demeaned[i, t]
        ctrl_resid_pre = X_pre_d[n_trt:]                                 # (n_ctrl, T0)
        ctrl_resid_post = y_post_d[n_trt:]                               # (n_ctrl, T_post)
        cf_pre_avg = m1_scalar + ctrl_resid_pre.T @ weights              # (T0,)
        cf_post_avg = m1_scalar + ctrl_resid_post.T @ weights            # (T_post,)

        # Observed (per-treated-unit average) on the original scale.
        treated_pre_avg = X_pre_obs[:n_trt].mean(axis=0)
        treated_post_avg = y_post_obs[:n_trt].mean(axis=0)

        # Scale up to SUM across treated units so absolute_effect = total Inc-Y.
        return {
            "treated_pre":  treated_pre_avg  * n_trt,
            "treated_post": treated_post_avg * n_trt,
            "cf_pre":       cf_pre_avg       * n_trt,
            "cf_post":      cf_post_avg      * n_trt,
            "weights": weights,
            "syn_weights": syn_w,
            "aug_weights": aug_w,
        }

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
        # GeoLift's "Percent Lift" formula (R post_test_analysis.R line 337):
        #   lift = (sum(colMeans(y_post)) - sum(pred_cf)) / |sum(pred_cf)|
        # Both numerator and denominator are on the per-treated-unit-mean
        # scale; equivalently `lift = incremental / |sum(cf_post)|` when
        # cf_post is summed across all treated units (Parallax convention).
        cf_post_sum = float(np.sum(cf_post))
        if cf_post_sum != 0:
            rel = absolute / abs(cf_post_sum)
        else:
            rel = float("nan")
        # Used by the conformal CI scaling block below.
        observed_post_sum = float(np.sum(treated_post))
        baseline = float(np.mean(treated_pre)) if treated_pre.mean() else 1.0

        # ── Inference ────────────────────────────────────────────────
        inference_mode = getattr(self._config, "scm_inference", "conformal")
        n_post = len(treated_post)
        seed = getattr(self._config, "random_seed", 0)
        inference_method = inference_mode

        if inference_mode == "conformal":
            donor_pre = wide.loc[pre_idx, donors].values.astype(float)
            donor_post = wide.loc[post_idx, donors].values.astype(float)

            ns = int(getattr(self._config, "scm_conformal_ns", 1000))
            grid_size = int(getattr(self._config, "scm_conformal_grid", 30))
            ci_ns = int(getattr(self._config, "scm_conformal_ci_ns", 500))

            # For the aggregate, treated_pre/post are SUMS across treated
            # markets (Parallax convention for absolute-scale reporting). The
            # donor pool is per-market, so a simplex-SCM refit can't match
            # the summed magnitude (∑w=1 forces donor-scale CF). Do the
            # conformal refit on the per-market MEAN scale and rescale the
            # resulting CI back up — this mirrors augsynth's use of
            # ``colMeans(treated)`` in ``single_augsynth``.
            n_trt = max(len(self._config.treatment_locations), 1) if is_aggregate else 1
            trt_pre_inf = treated_pre / n_trt
            trt_post_inf = treated_post / n_trt
            avg_eff_inf = avg_eff / n_trt
            baseline_inf = baseline / n_trt if n_trt else baseline

            stat_test = getattr(self._config, "scm_stat_test", "Total")
            try:
                p_value = self._conformal_pvalue(
                    trt_pre_inf, trt_post_inf, donor_pre, donor_post,
                    h0=0.0, ns=ns, q=1.0, seed=seed,
                    stat_test=stat_test,
                )
                ci_lo_per, ci_hi_per = self._conformal_ci(
                    trt_pre_inf, trt_post_inf, donor_pre, donor_post,
                    avg_eff=avg_eff_inf, alpha=self.alpha,
                    grid_size=grid_size, ns=ci_ns, q=1.0, seed=seed,
                    stat_test=stat_test,
                )
                # Rescale CI back to reporting scale (sum for aggregate).
                ci_lo_avg = ci_lo_per * n_trt
                ci_hi_avg = ci_hi_per * n_trt
                ci_lower_abs = ci_lo_avg * n_post
                ci_upper_abs = ci_hi_avg * n_post
                # CI on percent-lift scale: bound / |sum(cf_post)|, matching
                # GeoLift's lift formula above.
                _denom = abs(cf_post_sum) if cf_post_sum else 0.0
                rel_lo = ci_lower_abs / _denom if _denom else float("nan")
                rel_hi = ci_upper_abs / _denom if _denom else float("nan")
            except Exception:
                # Fall through to placebo if conformal refit fails.
                inference_method = "placebo_fallback"
                p_value = float("nan")
                ci_lower_abs = absolute
                ci_upper_abs = absolute
                rel_lo = rel
                rel_hi = rel

        if inference_mode != "conformal" or inference_method == "placebo_fallback":
            placebos = self._placebo_effects(wide, donors, pre_idx, post_idx)
            if placebos:
                placebos_arr = np.array(placebos)
                p_value = float((np.sum(np.abs(placebos_arr) >= abs(avg_eff)) + 1) /
                                (len(placebos_arr) + 1))
                ci_lo_avg = float(np.quantile(placebos_arr, self.alpha / 2))
                ci_hi_avg = float(np.quantile(placebos_arr, 1 - self.alpha / 2))
                ci_lower_abs = (avg_eff - (ci_hi_avg - placebos_arr.mean())) * n_post
                ci_upper_abs = (avg_eff - (ci_lo_avg - placebos_arr.mean())) * n_post
                _denom = abs(cf_post_sum) if cf_post_sum else 0.0
                rel_lo = ci_lower_abs / _denom if _denom else float("nan")
                rel_hi = ci_upper_abs / _denom if _denom else float("nan")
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
            pre_period_mase=mase(treated_pre, cf_pre),
            pre_period_rmse=rmse(treated_pre, cf_pre),
            pre_period_correlation=safe_correlation(treated_pre, cf_pre),
            observed=observed_full,
            predicted=predicted_full,
            pointwise_effect=pointwise_full,
            cumulative_effect=pointwise_full.loc[post_idx].cumsum(),
            extras={
                "weights": fit.get("weights", None),
                "syn_weights": fit.get("syn_weights", None),
                "aug_weights": fit.get("aug_weights", None),
                "l2_imbalance": fit.get("l2_imbalance", None),
                "scaled_l2_imbalance": fit.get("scaled_l2_imbalance", None),
                "bias_est": fit.get("bias_est", None),
                "naive_improvement_pct": fit.get("naive_improvement_pct", None),
                "inference_method": inference_method,
                "is_aggregate": is_aggregate,
            },
        )
