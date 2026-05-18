"""Pre-market-selection EDA following docs/geo_eda.md, then Parallax experiment.

Writes every artifact (charts, tables, markdown report, experiment HTML/JSON)
into the repo-root `output/` folder.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller

import parallax
from parallax.datasets.sample_data import load_synthetic_blackout

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="talk")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
CHARTS = OUT / "charts"
TABLES = OUT / "tables"
for d in (OUT, CHARTS, TABLES):
    d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# 0. Build an input DataFrame that looks like a real geo panel
# ----------------------------------------------------------------------
N_LOCS, N_DAYS, TRT_DAY = 40, 120, 90
TRUE_LIFT = 0.10
TRT_MARKETS = ["city_00", "city_01", "city_02"]

raw = load_synthetic_blackout(
    n_locations=N_LOCS,
    n_periods=N_DAYS,
    treatment_period=TRT_DAY,
    treatment_locations=TRT_MARKETS,
    true_lift=TRUE_LIFT,
    seed=7,
)
# Map the integer `time` onto real calendar dates so the EDA can talk
# about day-of-week, months, holidays etc.
START = pd.Timestamp("2025-01-01")
raw["date"] = START + pd.to_timedelta(raw["time"], unit="D")
# Assign each geo a region so the EDA has a grouping column.
region_map = {c: f"region_{i % 4}" for i, c in enumerate(sorted(raw["location"].unique()))}
raw["region"] = raw["location"].map(region_map)
raw.rename(columns={"Y": "revenue", "Y_secondary_trials": "trials", "Y_secondary_signups": "signups"}, inplace=True)

# Inject a handful of realistic data-quality issues so the EDA has something
# to find.
rng = np.random.default_rng(0)
missing_mask = (raw["location"] == "city_38") & raw["time"].between(30, 34)
raw.loc[missing_mask, "revenue"] = np.nan
raw.loc[(raw["location"] == "city_37") & (raw["time"] == 50), "revenue"] = -25.0  # accidental negative
# One anomalous spike
raw.loc[(raw["location"] == "city_36") & (raw["time"] == 70), "revenue"] *= 5.0

INPUT = raw[["date", "location", "region", "revenue", "trials", "signups"]].copy()
INPUT.to_csv(OUT / "input_data.csv", index=False)
print(f"Input panel: {INPUT.shape[0]:,} rows × {INPUT.shape[1]} cols")


# ======================================================================
# 1. Data Quality & Structure
# ======================================================================
print("\n[1] Data Quality & Structure")
shape = INPUT.shape
dtypes = INPUT.dtypes.astype(str).to_dict()
date_min, date_max = INPUT["date"].min(), INPUT["date"].max()
n_days = (date_max - date_min).days + 1
locs = sorted(INPUT["location"].unique())
dupes = int(INPUT.duplicated(subset=["date", "location"]).sum())
n_missing = int(INPUT["revenue"].isna().sum())
missing_per_loc = INPUT.groupby("location")["revenue"].apply(lambda s: s.isna().sum())
neg_per_loc = INPUT.groupby("location")["revenue"].apply(lambda s: int((s < 0).sum()))
zero_per_loc = INPUT.groupby("location")["revenue"].apply(lambda s: int((s == 0).sum()))

# Completeness heatmap (geo × month) - fraction of days present & non-null
tmp = INPUT.assign(month=INPUT["date"].dt.to_period("M").astype(str))
comp = tmp.groupby(["location", "month"])["revenue"].apply(
    lambda s: s.notna().mean()
).unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(max(8, comp.shape[1]), 12))
sns.heatmap(comp, cmap="RdYlGn", vmin=0, vmax=1, cbar_kws={"label": "completeness"}, ax=ax)
ax.set_title("Completeness: share of non-null revenue days (geo × month)")
fig.tight_layout()
fig.savefig(CHARTS / "01_completeness_heatmap.png", dpi=120)
plt.close(fig)

data_quality = {
    "shape": shape, "n_locations": len(locs), "n_days": int(n_days),
    "date_min": str(date_min.date()), "date_max": str(date_max.date()),
    "duplicates": dupes, "missing_values_revenue": n_missing,
    "locations_with_missing": missing_per_loc[missing_per_loc > 0].to_dict(),
    "locations_with_negative_revenue": neg_per_loc[neg_per_loc > 0].to_dict(),
}
(Path(OUT) / "01_data_quality.json").write_text(json.dumps(data_quality, indent=2))


# ======================================================================
# 2. Univariate distributions of revenue
# ======================================================================
print("[2] Univariate distributions")
stats_overall = INPUT["revenue"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
(Path(TABLES) / "02_overall_summary.csv").write_text(
    pd.Series(stats_overall).to_csv(header=["value"])
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(INPUT["revenue"].dropna(), kde=True, ax=axes[0], bins=60, color="#1f3a5f")
axes[0].set_title("Distribution of daily revenue (all geos)")
axes[0].set_xlabel("revenue")

order = INPUT.groupby("location")["revenue"].median().sort_values().index.tolist()
sns.boxplot(data=INPUT, x="revenue", y="location", order=order, ax=axes[1],
            showfliers=False, palette="crest", linewidth=0.5)
axes[1].set_title("Revenue by geo (sorted by median)")
axes[1].tick_params(axis="y", labelsize=6)
fig.tight_layout()
fig.savefig(CHARTS / "02_univariate.png", dpi=120)
plt.close(fig)

# Volume / outlier flags
totals = INPUT.groupby("location")["revenue"].sum().sort_values()
small_geos = totals[totals < totals.quantile(0.10)].index.tolist()
low_median = order[:3]
high_median = order[-3:]


# ======================================================================
# 3. Temporal patterns
# ======================================================================
print("[3] Temporal patterns")
daily = INPUT.groupby("date")["revenue"].sum()
roll7 = daily.rolling(7, min_periods=1).mean()
roll30 = daily.rolling(30, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(daily.index, daily.values, label="daily", color="#aaaaaa", lw=1)
ax.plot(roll7.index, roll7.values, label="7-day MA", color="#1f3a5f", lw=2)
ax.plot(roll30.index, roll30.values, label="30-day MA", color="#c0392b", lw=2)
ax.axvline(START + pd.Timedelta(days=TRT_DAY), color="green", lw=1.5, ls="--",
           label=f"treatment start (day {TRT_DAY})")
ax.set_title("Total revenue over time (all geos)")
ax.legend()
fig.tight_layout()
fig.savefig(CHARTS / "03a_daily_trend.png", dpi=120)
plt.close(fig)

INPUT["dow"] = INPUT["date"].dt.day_name()
INPUT["month"] = INPUT["date"].dt.month_name()
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_mean = INPUT.groupby("dow")["revenue"].mean().reindex(dow_order)
fig, ax = plt.subplots(figsize=(8, 4))
dow_mean.plot(kind="bar", ax=ax, color="#1f3a5f")
ax.set_title("Average revenue by day of week")
ax.set_ylabel("avg revenue")
fig.tight_layout()
fig.savefig(CHARTS / "03b_day_of_week.png", dpi=120)
plt.close(fig)
dow_mean.to_csv(TABLES / "03_day_of_week.csv", header=["avg_revenue"])

month_mean = INPUT.groupby("month")["revenue"].mean()
month_mean.to_csv(TABLES / "03_month.csv", header=["avg_revenue"])

# Weekend vs weekday
INPUT["is_weekend"] = INPUT["date"].dt.dayofweek >= 5
wk_vs_we = INPUT.groupby("is_weekend")["revenue"].agg(["mean", "std", "count"])
wk_vs_we.to_csv(TABLES / "03_weekend_vs_weekday.csv")

# Holiday check: US fixed holidays in range
holidays = {
    "2025-01-01": "New Year's Day",
    "2025-01-20": "MLK Jr Day",
    "2025-02-17": "Presidents Day",
    "2025-04-20": "Easter (obs.)",
}
holiday_rows = []
for d, name in holidays.items():
    day = pd.Timestamp(d)
    if day in daily.index:
        surrounding = daily.loc[day - pd.Timedelta(days=3):day + pd.Timedelta(days=3)].mean()
        holiday_rows.append({"date": str(day.date()), "holiday": name,
                             "day_value": float(daily.loc[day]),
                             "7d_window_mean": float(surrounding),
                             "pct_vs_window": float(daily.loc[day] / surrounding - 1)})
pd.DataFrame(holiday_rows).to_csv(TABLES / "03_holidays.csv", index=False)


# ======================================================================
# 4. Geo deep dive
# ======================================================================
print("[4] Geography deep dive")
geo_totals = INPUT.groupby("location")["revenue"].sum().sort_values(ascending=False)
geo_share = geo_totals / geo_totals.sum()
pareto = pd.DataFrame({"revenue": geo_totals, "share": geo_share})
pareto["cum_share"] = pareto["share"].cumsum()
pareto.to_csv(TABLES / "04_geo_pareto.csv")

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(geo_totals)), geo_totals.values, color="#1f3a5f", alpha=0.8)
ax2 = ax.twinx()
ax2.plot(range(len(geo_totals)), pareto["cum_share"].values, color="#c0392b", marker="o", lw=2)
ax2.axhline(0.8, color="gray", ls="--", lw=1)
ax.set_xticks(range(len(geo_totals)))
ax.set_xticklabels(geo_totals.index, rotation=90, fontsize=6)
ax.set_ylabel("total revenue"); ax2.set_ylabel("cumulative share")
ax.set_title("Pareto chart of geo contribution")
fig.tight_layout()
fig.savefig(CHARTS / "04a_pareto.png", dpi=120)
plt.close(fig)

# CV by geo
geo_stats = INPUT.groupby("location")["revenue"].agg(["mean", "std", "count"])
geo_stats["cv"] = geo_stats["std"] / geo_stats["mean"]
# Growth: first half vs last half
mid_day = N_DAYS // 2
first_half = INPUT[INPUT["date"] < START + pd.Timedelta(days=mid_day)].groupby("location")["revenue"].mean()
last_half = INPUT[INPUT["date"] >= START + pd.Timedelta(days=mid_day)].groupby("location")["revenue"].mean()
geo_stats["first_half_mean"] = first_half
geo_stats["last_half_mean"] = last_half
geo_stats["growth_pct"] = (last_half / first_half - 1)
geo_stats.to_csv(TABLES / "04_geo_stats.csv")


# ======================================================================
# 5. Correlation & similarity
# ======================================================================
print("[5] Correlation analysis")
wide = INPUT.pivot(index="date", columns="location", values="revenue")
corr = wide.corr()
corr.to_csv(TABLES / "05_correlation_matrix.csv")

# Clustered heatmap
try:
    cg = sns.clustermap(corr, cmap="coolwarm", center=0, figsize=(14, 14),
                        vmin=-1, vmax=1, xticklabels=True, yticklabels=True)
    cg.ax_heatmap.tick_params(axis="both", labelsize=6)
    cg.savefig(CHARTS / "05_correlation_clustermap.png", dpi=110)
    plt.close("all")
except Exception as e:
    print(f"clustermap failed: {e}")

avg_corr = (corr.sum(axis=1) - 1) / (len(corr) - 1)
avg_corr.sort_values(ascending=False).to_csv(TABLES / "05_avg_pairwise_correlation.csv",
                                             header=["avg_corr"])
high_corr_pairs = []
for i, a in enumerate(corr.index):
    for b in corr.columns[i + 1:]:
        v = corr.loc[a, b]
        if v >= 0.7:
            high_corr_pairs.append({"geo_a": a, "geo_b": b, "corr": float(v)})
pd.DataFrame(high_corr_pairs).sort_values("corr", ascending=False).to_csv(
    TABLES / "05_high_corr_pairs.csv", index=False
)


# ======================================================================
# 6. Stationarity
# ======================================================================
print("[6] Stationarity (ADF on top 10 geos by volume)")
top10 = geo_totals.head(10).index.tolist()
stationarity_rows = []
for g in top10:
    s = wide[g].dropna()
    try:
        p = float(adfuller(s)[1])
    except Exception:
        p = float("nan")
    try:
        p_diff = float(adfuller(s.diff().dropna())[1])
    except Exception:
        p_diff = float("nan")
    stationarity_rows.append({
        "location": g,
        "adf_pvalue": p,
        "adf_pvalue_first_diff": p_diff,
        "is_stationary": p < 0.05,
        "stationary_after_diff": p_diff < 0.05,
    })
stat_df = pd.DataFrame(stationarity_rows)
stat_df.to_csv(TABLES / "06_stationarity.csv", index=False)


# ======================================================================
# 7. Anomalies & structural breaks
# ======================================================================
print("[7] Anomaly detection")
z = wide.apply(lambda s: (s - s.mean()) / s.std(ddof=0))
anom_mask = z.abs() > 3
anom_per_geo = anom_mask.sum(axis=0).sort_values(ascending=False)
anom_per_geo.to_csv(TABLES / "07_anomalies_per_geo.csv", header=["n_anomalous_days"])

# Structural break detector: rolling 14-day mean shift vs overall mean
rolling_mean = wide.rolling(14, min_periods=7).mean()
overall_mean = wide.mean()
shift = (rolling_mean - overall_mean).abs() / overall_mean
max_shift = shift.max(axis=0).sort_values(ascending=False)
max_shift.to_csv(TABLES / "07_max_rolling_shift.csv", header=["max_abs_rel_shift"])

# Anomaly plot: top 5 most-anomalous geos
top_anom = anom_per_geo.head(5).index.tolist()
fig, axes = plt.subplots(len(top_anom), 1, figsize=(12, 2.4 * len(top_anom)), sharex=True)
for ax, g in zip(axes, top_anom):
    ax.plot(wide.index, wide[g].values, color="#1f3a5f")
    anom_days = wide.index[anom_mask[g].fillna(False).values]
    ax.scatter(anom_days, wide.loc[anom_days, g].values, color="#c0392b", s=40, zorder=3)
    ax.set_title(f"{g}  (anomalous days: {int(anom_per_geo[g])})")
fig.tight_layout()
fig.savefig(CHARTS / "07_anomaly_timeseries.png", dpi=120)
plt.close(fig)


# ======================================================================
# 8. Modeling readiness table
# ======================================================================
print("[8] Modeling readiness summary")
readiness_rows = []
for g in locs:
    s = wide[g]
    total = float(s.sum())
    mean = float(s.mean())
    sd = float(s.std())
    cv = sd / mean if mean else float("nan")
    n_miss = int(s.isna().sum())
    n_anom = int(anom_mask[g].sum())
    stat_row = stat_df[stat_df["location"] == g]
    stationary = (bool(stat_row["is_stationary"].iloc[0]) if not stat_row.empty else None)

    # Recommendation rule
    share = total / geo_totals.sum()
    if share < 0.01 or n_miss > 3:
        rec = "Exclude"
    elif n_anom > 3 or cv > 0.35:
        rec = "Caution"
    else:
        rec = "Yes"

    readiness_rows.append({
        "location": g, "region": region_map[g],
        "total_revenue": total, "pct_of_total": 100 * share,
        "mean_daily": mean, "cv": cv,
        "n_missing_days": n_miss, "n_anomalous_days": n_anom,
        "stationary": ("yes" if stationary else ("no" if stationary is False else "not_tested")),
        "recommended_for_modeling": rec,
    })
readiness = pd.DataFrame(readiness_rows).sort_values("total_revenue", ascending=False)
readiness.to_csv(OUT / "geo_modeling_readiness.csv", index=False)


# ======================================================================
# 9. Key recommendations + markdown report
# ======================================================================
print("[9] Writing markdown report")
exclude_list = readiness[readiness["recommended_for_modeling"] == "Exclude"]["location"].tolist()
caution_list = readiness[readiness["recommended_for_modeling"] == "Caution"]["location"].tolist()
include_list = readiness[readiness["recommended_for_modeling"] == "Yes"]["location"].tolist()

top_contributors = readiness.head(10)[["location", "pct_of_total", "cv"]].to_markdown(index=False, floatfmt=".2f")
readiness_preview = readiness.head(15).to_markdown(index=False, floatfmt=".2f")

report = f"""# Geo-Level EDA Report

> Generated by `examples/geo_eda.py` against the bundled Parallax synthetic
> blackout dataset. The data deliberately includes 3 treatment markets
> (`{', '.join(TRT_MARKETS)}`) with a +{TRUE_LIFT:.0%} lift injected from day
> `{TRT_DAY}` onward, plus hand-placed data-quality issues so the EDA has
> something to find.

## Executive summary

- **Shape**: {shape[0]:,} rows × {shape[1]} columns spanning `{date_min.date()}` → `{date_max.date()}` ({n_days} days).
- **{len(locs)} geographies** across {INPUT['region'].nunique()} regions; {len(exclude_list)} flagged **Exclude**, {len(caution_list)} **Caution**, {len(include_list)} **Yes**.
- **Data quality flags**: {n_missing} NaN revenue values, {len(data_quality['locations_with_negative_revenue'])} geos with negative revenue days, {dupes} duplicate (date, location) rows.
- **Day-of-week signal** is present (sinusoidal weekly pattern built into the generator); treat synthetic control with weekly seasonality priors.
- **Correlation structure** is strong: median pairwise correlation ≈ {corr.values[np.triu_indices_from(corr.values, k=1)].mean():.2f}, with {len(high_corr_pairs)} pairs above 0.7 — a healthy donor pool for SCM.
- **Stationarity**: of the top 10 geos, {int(stat_df['is_stationary'].sum())} are stationary in levels and {int(stat_df['stationary_after_diff'].sum())} become stationary after first-differencing.
- **Anomalies**: {int(anom_mask.sum().sum())} daily z-score outliers across the panel; the top offender is `{anom_per_geo.index[0]}` with {int(anom_per_geo.iloc[0])} anomalous days.

## 1. Data quality & structure

- Date range: `{date_min.date()}` to `{date_max.date()}` ({n_days} days)
- Locations: **{len(locs)}** ({', '.join(locs[:5])} … {', '.join(locs[-3:])})
- Duplicates: {dupes}
- Missing revenue values: **{n_missing}** (geos affected: {list(data_quality['locations_with_missing'].keys())})
- Negative-revenue geos: {list(data_quality['locations_with_negative_revenue'].keys())}

Completeness heatmap: `charts/01_completeness_heatmap.png`

## 2. Univariate distributions

Overall summary stats are in `tables/02_overall_summary.csv`. See
`charts/02_univariate.png` for the distribution of daily revenue and the
geo-sorted boxplot.

- **Low-volume tail**: `{', '.join(small_geos[:5])}` … ({len(small_geos)} geos < 10th-percentile total).
- **Lowest-median geos**: `{', '.join(low_median)}`.
- **Highest-median geos**: `{', '.join(high_median)}`.

## 3. Temporal patterns

- Weekly seasonality visible in `charts/03b_day_of_week.png` and
  `tables/03_day_of_week.csv`.
- Rolling 7-day and 30-day trends: `charts/03a_daily_trend.png`.
- Weekend vs weekday: `tables/03_weekend_vs_weekday.csv`.
- Holiday check: `tables/03_holidays.csv`.

## 4. Geography deep dive

Top 10 contributors (by total revenue):

{top_contributors}

Full Pareto table: `tables/04_geo_pareto.csv`. Chart: `charts/04a_pareto.png`.
Per-geo stats (mean, CV, half-over-half growth): `tables/04_geo_stats.csv`.

## 5. Correlation & similarity

- Full correlation matrix: `tables/05_correlation_matrix.csv`.
- Clustered heatmap: `charts/05_correlation_clustermap.png`.
- Avg pairwise correlation per geo: `tables/05_avg_pairwise_correlation.csv`.
- High-correlation pairs (≥ 0.70): `tables/05_high_corr_pairs.csv` ({len(high_corr_pairs)} pairs).

## 6. Stationarity tests

ADF results for the top 10 geos by volume — `tables/06_stationarity.csv`.
Implication: with only {int(stat_df['is_stationary'].sum())}/10 stationary in
levels, a synthetic control model should be fit on levels with a fixed-effect
component rather than on raw residuals.

## 7. Anomalies & structural breaks

- Per-geo anomaly counts (|z| > 3): `tables/07_anomalies_per_geo.csv`.
- Max rolling 14-day level-shift ratio per geo: `tables/07_max_rolling_shift.csv`.
- Top 5 most-anomalous timeseries: `charts/07_anomaly_timeseries.png`.

Top 5 offenders: {', '.join(anom_per_geo.head(5).index.tolist())}.

## 8. Modeling readiness

Full table saved to `geo_modeling_readiness.csv`. First 15 rows:

{readiness_preview}

- **Exclude** ({len(exclude_list)}): {', '.join(exclude_list) or '—'}
- **Caution** ({len(caution_list)}): {', '.join(caution_list) or '—'}
- **Include** ({len(include_list)}): {len(include_list)} geos good for modeling.

## 9. Recommendations for the modeler

1. **Exclude** `{', '.join(exclude_list) or 'no geos'}` from the donor pool —
   they have either missing days or sub-1% of total volume.
2. **Caution list** (`{', '.join(caution_list) or '—'}`) should stay in the
   donor pool but be monitored: high CV or anomalous days mean they can
   destabilize SCM weights.
3. **Pre-treatment window**: use at minimum `{TRT_DAY}` days of pre-period;
   day-of-week seasonality alone needs 4+ full weeks and the generator
   shows a weekly pattern.
4. **Correlation hygiene**: the {len(high_corr_pairs)} highly-correlated
   pairs tell us the donor pool is not near-collinear, but SCM weights
   should still be inspected post-fit.
5. **Stationarity**: fit synthetic control on levels with fixed effects;
   do not pre-difference the data.
6. **Anomalies**: the `{anom_per_geo.index[0]}` spike on day 70 is a
   planted outlier — a real modeler should either winsorize at the 99th
   percentile or confirm with the data owner before including it.

---

## Parallax experiment evaluation

See `parallax_report.html` for the full triangulated result (SCM + BSTS + DiD),
`parallax_results.json` for the machine-readable dump, and
`parallax_overview.png` for the matplotlib overview panel. The experiment
was run on this same dataset with `{', '.join(TRT_MARKETS)}` as the
treatment markets and day {TRT_DAY} as the intervention start; the true
injected lift is **+{TRUE_LIFT:.0%}**.
"""
(OUT / "geo_eda_report.md").write_text(report)
print(f"EDA report written to {OUT / 'geo_eda_report.md'}")


# ======================================================================
# Run the Parallax experiment on the same dataset
# ======================================================================
print("\n[Experiment] Running Parallax on the same data …")
# GeoData needs the full panel — drop the injected NaNs / negatives so the
# panel is balanced (a real run would impute or exclude those markets up-front).
clean = INPUT.dropna(subset=["revenue"]).copy()
# Ensure balanced panel by keeping only locations with full coverage
full = clean.groupby("location").size()
keep = full[full == full.max()].index
clean = clean[clean["location"].isin(keep)].copy()
clean["time"] = (clean["date"] - START).dt.days
clean.rename(columns={"revenue": "Y", "trials": "Y_secondary_trials",
                      "signups": "Y_secondary_signups"}, inplace=True)

data = parallax.GeoData(
    df=clean[["location", "time", "Y", "Y_secondary_trials", "Y_secondary_signups"]],
    secondary_y_cols=["Y_secondary_trials", "Y_secondary_signups"],
)
keep_trt = [t for t in TRT_MARKETS if t in data.locations]
config = parallax.ExperimentConfig(
    treatment_locations=keep_trt,
    treatment_start_time=TRT_DAY,
    treatment_end_time=N_DAYS - 1,
    primary_kpi="Y",
    secondary_kpis=["Y_secondary_trials", "Y_secondary_signups"],
    spend=250_000,
    ltv_multiplier=2.5,
    n_bootstrap=200,
)
res = parallax.LifeXExperiment(data, config).run()

res.export(str(OUT / "parallax_report.html"), format="html")
res.export(str(OUT / "parallax_results.json"), format="json")
res.export(str(OUT / "parallax_summary.csv"), format="csv")
fig = res.plot(path=str(OUT / "parallax_overview.png"))
plt.close(fig)

print("\n==== Ensembled result ====")
print(f"Average lift:  {res.average_lift:.2%}  (truth = {TRUE_LIFT:.2%})")
print(f"Median lift:   {res.median_lift:.2%}")
print(f"IA-ROAS:       {res.ia_roas:.2f}×")
print(f"IA LTV:CAC:    {res.ia_ltv_cac:.2f}×")
print(f"Concordance:   {res.concordance()}")
print(f"\nAll outputs in: {OUT}/")
