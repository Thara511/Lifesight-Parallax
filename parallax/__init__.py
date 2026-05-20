"""Parallax: Triangulated Geo-Experiment Causal Inference.

A pure-Python library that orchestrates Synthetic Control (SCM),
Bayesian Structural Time Series (BSTS / CausalImpact), and
Difference-in-Differences (DiD) for a single geo-blackout experiment,
reporting ensembled lift, concordance diagnostics, and
incrementality-adjusted profitability metrics.
"""

from parallax.core.data import GeoData
from parallax.core.config import ExperimentConfig
from parallax.core.types import LiftEstimate
from parallax.estimators.scm import SCMEstimator
from parallax.estimators.bsts import BSTSEstimator
from parallax.estimators.did import DiDEstimator
from parallax.estimators.scm_diagnostics import (
    SCMDiagnostics,
    DesignAdequacy,
    HeteroResult,
)
from parallax.orchestrator.experiment import ParallaxExperiment, LifeXExperiment
from parallax.orchestrator.triangulation import TriangulatedResult
from parallax.pretest.market_selection import (
    MarketSelector,
    MarketSelectionResult,
    MarketSweepResult,
    MarketCandidate,
    market_selection,
)
from parallax.pretest.power_analysis import PowerAnalysis
from parallax.pretest.data_validation import PrePeriodValidator
from parallax.metrics.profitability import compute_ia_roas, compute_ia_ltv_cac
from parallax.datasets.sample_data import load_sample_geo_data

__version__ = "0.1.0"

__all__ = [
    "GeoData",
    "ExperimentConfig",
    "LiftEstimate",
    "ParallaxExperiment",
    "LifeXExperiment",  # backward-compatible alias
    "TriangulatedResult",
    "SCMEstimator",
    "BSTSEstimator",
    "DiDEstimator",
    "SCMDiagnostics",
    "DesignAdequacy",
    "HeteroResult",
    "MarketSelector",
    "MarketSelectionResult",
    "MarketSweepResult",
    "MarketCandidate",
    "market_selection",
    "PowerAnalysis",
    "PrePeriodValidator",
    "compute_ia_roas",
    "compute_ia_ltv_cac",
    "load_sample_geo_data",
    "__version__",
]
