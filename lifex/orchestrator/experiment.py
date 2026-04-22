"""LifeXExperiment: top-level orchestrator."""
from __future__ import annotations

from typing import Optional

from lifex.core.config import ExperimentConfig
from lifex.core.data import GeoData
from lifex.estimators.bsts import BSTSEstimator
from lifex.estimators.did import DiDEstimator
from lifex.estimators.scm import SCMEstimator
from lifex.orchestrator.triangulation import TriangulatedResult


class LifeXExperiment:
    """Run all three estimators against a primary KPI; DiD against secondaries."""

    def __init__(self, data: GeoData, config: ExperimentConfig):
        self.data = data
        self.config = config
        self._scm: Optional[SCMEstimator] = None
        self._bsts: Optional[BSTSEstimator] = None
        self._did: Optional[DiDEstimator] = None
        self._results: Optional[TriangulatedResult] = None

    # ------------------------------------------------------------------
    def run(self) -> TriangulatedResult:
        cfg = self.config
        estimates = []

        if cfg.run_scm:
            self._scm = SCMEstimator(
                method=cfg.scm_method,
                ridge_alpha=cfg.scm_ridge_alpha,
                fixed_effects=cfg.scm_fixed_effects,
                alpha=cfg.alpha,
                augment=cfg.scm_augment,
                l1_ratio=cfg.scm_l1_ratio,
            ).fit(self.data, cfg)
            try:
                estimates.extend(self._scm.estimate())
            except Exception as e:
                import warnings
                warnings.warn(f"SCM failed: {e}")

        if cfg.run_bsts:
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

        if cfg.run_did:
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
        from lifex.pretest.market_selection import MarketSelector
        return MarketSelector(data=self.data, **kwargs).run()

    def power_analysis(self, **kwargs):
        from lifex.pretest.power_analysis import PowerAnalysis
        return PowerAnalysis(
            data=self.data,
            treatment_locations=self.config.treatment_locations,
            **kwargs,
        )
