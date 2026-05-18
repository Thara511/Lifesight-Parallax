"""End-to-end smoke test: known +10% injected lift should be detected by ensemble."""
import numpy as np

import parallax
from parallax.datasets.sample_data import load_synthetic_blackout


def test_full_pipeline_recovers_known_lift():
    df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)
    data = parallax.GeoData(
        df=df, location_col="location", time_col="time", y_col="Y",
        secondary_y_cols=["Y_secondary_trials", "Y_secondary_signups"],
    )
    config = parallax.ExperimentConfig(
        treatment_locations=["city_00", "city_01", "city_02"],
        treatment_start_time=90,
        treatment_end_time=119,
        primary_kpi="Y",
        secondary_kpis=["Y_secondary_trials"],
        spend=250_000,
        ltv_multiplier=2.5,
    )
    results = parallax.LifeXExperiment(data, config).run()
    assert len(results.primary_estimates) >= 2, results.summary()
    median_lift = results.median_lift
    # Loose bound: ensemble should land somewhere near 10% (allow generous slack).
    assert 0.04 < median_lift < 0.20, f"median_lift={median_lift}"
    assert results.ia_roas is not None
    d = results.to_dict()
    assert "ensemble" in d


def test_did_alone():
    df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)
    data = parallax.GeoData(df=df)
    config = parallax.ExperimentConfig(
        treatment_locations=["city_00", "city_01", "city_02"],
        treatment_start_time=90,
        treatment_end_time=119,
        primary_kpi="Y",
    )
    did = parallax.DiDEstimator().fit(data, config)
    ests = did.estimate()
    assert len(ests) == 1
    assert np.isfinite(ests[0].relative_effect)
