"""ParallaxExperiment: top-level orchestrator."""
from __future__ import annotations

from typing import Callable, Optional

from parallax.core.config import ExperimentConfig
from parallax.core.data import GeoData
from parallax.estimators.bsts import BSTSEstimator
from parallax.estimators.did import DiDEstimator
from parallax.estimators.scm import SCMEstimator
from parallax.orchestrator.triangulation import TriangulatedResult


class ParallaxExperiment:
    """Run all three estimators against a primary KPI; DiD against secondaries."""

    def __init__(self, data: GeoData, config: ExperimentConfig):
        self.data = data
        self.config = config
        self._scm: Optional[SCMEstimator] = None
        self._bsts: Optional[BSTSEstimator] = None
        self._did: Optional[DiDEstimator] = None
        self._results: Optional[TriangulatedResult] = None

    # ------------------------------------------------------------------
    def run(self, on_phase: Optional[Callable[[str, str], None]] = None) -> TriangulatedResult:
        """Run SCM, BSTS, DiD in sequence.

        Parameters
        ----------
        on_phase
            Optional callback ``(phase, status)`` invoked at each major
            phase boundary. ``phase`` is one of ``"scm"``, ``"bsts"``,
            ``"did"``, ``"secondary"``. ``status`` is ``"start"`` or
            ``"done"``. Use this to drive a UI progress bar.
        """
        def _phase(p: str, s: str) -> None:
            if on_phase:
                try:
                    on_phase(p, s)
                except Exception:
                    pass

        cfg = self.config
        estimates = []

        if cfg.run_scm:
            _phase("scm", "start")
            self._scm = SCMEstimator(
                method=cfg.scm_method,
                ridge_alpha=cfg.scm_ridge_alpha,
                fixed_effects=cfg.scm_fixed_effects,
                alpha=cfg.alpha,
                augment=cfg.scm_augment,
                l1_ratio=cfg.scm_l1_ratio,
                lambda_min_ratio=cfg.scm_ridge_lambda_min_ratio,
                n_lambda=cfg.scm_ridge_n_lambda,
                min_1se=cfg.scm_ridge_min_1se,
                holdout_length=cfg.scm_ridge_holdout_length,
                en_cv_folds=cfg.scm_en_cv_folds,
            ).fit(self.data, cfg)
            try:
                estimates.extend(self._scm.estimate())
            except Exception as e:
                import warnings
                warnings.warn(f"SCM failed: {e}")
            _phase("scm", "done")

        if cfg.run_bsts:
            _phase("bsts", "start")
            self._bsts = BSTSEstimator(
                backend=cfg.bsts_backend,
                nseasons=cfg.bsts_nseasons,
                season_duration=cfg.bsts_season_duration,
                prior_level_sd=cfg.bsts_prior_level_sd,
                alpha=cfg.alpha,
                run_per_market=cfg.bsts_run_per_market,
                run_group=cfg.bsts_run_group,
            ).fit(self.data, cfg)
            try:
                estimates.extend(self._bsts.estimate())
            except Exception as e:
                import warnings
                warnings.warn(f"BSTS failed: {e}")
            _phase("bsts", "done")

        if cfg.run_did:
            _phase("did", "start")
            self._did = DiDEstimator(
                cluster_se=cfg.did_cluster_se,
                n_bootstrap=cfg.n_bootstrap,
                alpha=cfg.alpha,
            ).fit(self.data, cfg)
            try:
                estimates.extend(self._did.estimate())
            except Exception as e:
                import warnings
                warnings.warn(f"DiD failed: {e}")
            _phase("did", "done")

        secondary = {}
        for kpi in cfg.secondary_kpis:
            try:
                d = DiDEstimator(
                    cluster_se=cfg.did_cluster_se,
                    n_bootstrap=cfg.n_bootstrap,
                    alpha=cfg.alpha,
                )
                secondary[kpi] = d.estimate_secondary_kpi(self.data, cfg, kpi)
            except Exception as e:
                import warnings
                warnings.warn(f"DiD secondary KPI '{kpi}' failed: {e}")

        self._results = TriangulatedResult(
            primary_estimates=estimates,
            secondary_estimates=secondary,
            config=cfg,
            spend=cfg.spend,
            ltv_multiplier=cfg.ltv_multiplier,
        )
        return self._results

    # ------------------------------------------------------------------
    def select_markets(self, **kwargs):
        from parallax.pretest.market_selection import MarketSelector
        return MarketSelector(data=self.data, **kwargs).run()

    def power_analysis(self, **kwargs):
        from parallax.pretest.power_analysis import PowerAnalysis
        return PowerAnalysis(
            data=self.data,
            treatment_locations=self.config.treatment_locations,
            **kwargs,
        )


# Keep backward-compatible alias
LifeXExperiment = ParallaxExperiment
