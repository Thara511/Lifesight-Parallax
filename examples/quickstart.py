"""Parallax quickstart: triangulated lift on a synthetic 40-city × 120-day blackout."""
import parallax

df = parallax.load_sample_geo_data.__wrapped__ if hasattr(parallax.load_sample_geo_data, "__wrapped__") else None  # noqa
from parallax.datasets.sample_data import load_synthetic_blackout

# 1. Data: 40 cities × 120 days, with a true +10% lift injected into the first 3 cities from day 90.
df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)

data = parallax.GeoData(
    df=df,
    location_col="location",
    time_col="time",
    y_col="Y",
    secondary_y_cols=["Y_secondary_trials", "Y_secondary_signups"],
)

# 2. Configure the experiment
config = parallax.ExperimentConfig(
    treatment_locations=["city_00", "city_01", "city_02"],
    treatment_start_time=90,
    treatment_end_time=119,
    primary_kpi="Y",
    secondary_kpis=["Y_secondary_trials", "Y_secondary_signups"],
    spend=250_000,
    ltv_multiplier=2.5,
    bsts_backend="tfcausalimpact",  # falls back to BayesianRidge if not installed
)

# 3. Run the triangulated experiment
exp = parallax.LifeXExperiment(data, config)
results = exp.run()

# 4. Inspect
print(results.summary())
print(f"\nTrue injected lift: 10.00%")
print(f"Ensembled (median) lift: {results.median_lift:.2%}")
print(f"IA-ROAS: {results.ia_roas:.2f}×")
print(f"IA LTV:CAC: {results.ia_ltv_cac:.2f}×")

# 5. Export
results.export("examples/parallax_report.html", format="html")
results.export("examples/parallax_results.json", format="json")
print("\nReport written to examples/parallax_report.html")
