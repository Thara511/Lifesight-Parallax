"""LifeX: Triangulated Geo-Experiment Causal Inference.

A pure-Python library that orchestrates Synthetic Control (SCM),
Bayesian Structural Time Series (BSTS / CausalImpact), and
Difference-in-Differences (DiD) for a single geo-blackout experiment,
reporting ensembled lift, concordance diagnostics, and
incrementality-adjusted profitability metrics.
"""

from lifex.core.data import GeoData
from lifex.core.config import ExperimentConfig
from lifex.core.types import LiftEstimate
from lifex.estimators.scm import SCMEstimator
from lifex.estimators.bsts import BSTSEstimator
from lifex.estimators.did import DiDEstimator
from lifex.estimators.scm_diagnostics import (
    SCMDiagnostics,
    DesignAdequacy,
    HeteroResult,
)
from lifex.orchestrator.experiment import LifeXExperiment
from lifex.orchestrator.triangulation import TriangulatedResult
from lifex.pretest.market_selection import MarketSelector, MarketSelectionResult, MarketCandidate
from lifex.pretest.power_analysis import PowerAnalysis
from lifex.pretest.data_validation import PrePeriodValidator
from lifex.metrics.profitability import compute_ia_roas, compute_ia_ltv_cac
from lifex.datasets.sample_data import load_sample_geo_data

__version__ = "0.1.0"

__all__ = [
    "GeoData",
    "ExperimentConfig",
    "LiftEstimate",
    "LifeXExperiment",
    "TriangulatedResult",
    "SCMEstimator",
    "BSTSEstimator",
    "DiDEstimator",
    "SCMDiagnostics",
    "DesignAdequacy",
    "HeteroResult",
    "MarketSelector",
    "MarketSelectionResult",
    "MarketCandidate",
    "PowerAnalysis",
    "PrePeriodValidator",
    "compute_ia_roas",
    "compute_ia_ltv_cac",
    "load_sample_geo_data",
    "__version__",
]
