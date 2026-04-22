"""ExperimentConfig: full configuration for a LifeX run."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Literal, Union


@dataclass
class ExperimentConfig:
    """All knobs that govern a triangulated lift experiment."""

    # --- Required ---
    treatment_locations: list[str] = field(default_factory=list)
    treatment_start_time: Union[int, str, None] = None
    treatment_end_time: Union[int, str, None] = None

    # --- KPI config ---
    primary_kpi: str = "Y"
    secondary_kpis: list[str] = field(default_factory=list)

    # --- Control config ---
    control_locations: Optional[list[str]] = None
    excluded_locations: list[str] = field(default_factory=list)

    # --- Estimator toggles ---
    run_scm: bool = True
    run_bsts: bool = True
    run_did: bool = True

    # --- SCM config ---
    scm_method: Literal["augsynth", "basic_synth"] = "augsynth"
    scm_ridge_alpha: float = 1.0
    scm_fixed_effects: bool = True
    # Augmentation penalty for augsynth: "ridge" (L2) or "elastic_net" (L1+L2)
    scm_augment: Literal["ridge", "elastic_net"] = "elastic_net"
    # L1 mix when scm_augment="elastic_net". Maps to glmnet's `alpha` and
    # sklearn's `l1_ratio`. GeoLift / augsynth's `fit_prog_reg` default is
    # alpha=1 → pure LASSO, so we default to 1.0 for GeoLift parity.
    scm_l1_ratio: float = 1.0
    # Inference method for SCM p-values and CIs:
    #   "conformal" → augsynth-style conformal permutation (Chernozhukov et al. 2021)
    #   "placebo"   → legacy donor-placebo permutation
    scm_inference: Literal["conformal", "placebo"] = "conformal"
    scm_conformal_ns: int = 1000    # permutation draws for p-value
    scm_conformal_grid: int = 30    # h0 grid points for CI
    scm_conformal_ci_ns: int = 500  # permutation draws per grid point (CI)

    # --- BSTS config ---
    bsts_backend: Literal["tfcausalimpact", "pycausalimpact", "causalpy"] = "tfcausalimpact"
    bsts_nseasons: int = 7
    bsts_season_duration: int = 1
    bsts_prior_level_sd: Optional[float] = None
    bsts_run_per_market: bool = True
    bsts_run_group: bool = True

    # --- DiD config ---
    did_cluster_se: bool = True

    # --- Inference ---
    alpha: float = 0.05
    credible_interval: float = 0.95
    n_bootstrap: int = 1000

    # --- Carryover ---
    carryover_days: int = 0
    conversion_lag_days: int = 0

    # --- Profitability ---
    spend: Optional[float] = None
    ltv_multiplier: Optional[float] = None

    # --- Misc ---
    random_seed: int = 123

    def resolved_controls(self, all_locations: list[str]) -> list[str]:
        """Return the control location list, resolving defaults and exclusions."""
        if self.control_locations is not None:
            base = list(self.control_locations)
        else:
            base = [
                loc for loc in all_locations
                if loc not in self.treatment_locations
            ]
        return [loc for loc in base if loc not in self.excluded_locations]
