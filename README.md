# Parallax — Geo-Experiment Causal Inference

[![Open Colab — Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thara511/Lifesight-Parallax/blob/main/examples/Parallax_Colab.ipynb) **Notebook (widget UI)** &nbsp;·&nbsp; [![Open Colab — Walkthrough](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thara511/Lifesight-Parallax/blob/main/examples/Parallax_Walkthrough.ipynb) **Walkthrough (code-first)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)

**Parallax** is a pure-Python library for triangulated geo-experiment causal inference.
It runs three independent methods — **Synthetic Control (SCM)**, **Bayesian Structural Time Series (BSTS)**, and **Difference-in-Differences (DiD)** — on the same blackout / lift test, then ensembles the results into a single incrementality report.

> **Why triangulate?** Any single estimator can be wrong — a bad donor pool, a violated parallel-trends assumption, a misspecified state component. When SCM, BSTS, and DiD all agree, you can trust the lift. When they disagree, you have a reason to dig deeper.

---

## Quickstart — Parallax Notebook (recommended)

The fastest path is `examples/Parallax_Colab.ipynb` — a two-phase interactive notebook that walks from raw data to experiment results without writing Python.

### Phase 1 — Pre-experiment planning

| Step | What happens |
|---|---|
| **1. Upload data** | CSV with geo × time × KPI. Accepts daily or weekly cadence. |
| **2. Map columns** | Pick which column is geo, time, and your KPI. |
| **3. Market selection** | Parallax sweeps every (duration × target × k) combination, applies the **trustworthiness gate** (MASE, BIAS, out-of-sample R² ≥ floor) and the **adequacy gate** (clears an MDE bar + meets the power floor), then ranks lexicographically: trustworthy & adequate first, ordered by cheapest investment (share × duration), then highest R² and lowest MDE. ✅ = both gates passed. |
| **4. Confirm markets** | Pick a ranked group from the dropdown. Pre-fills the design step. |

**Market selection widgets:**

| Widget | What it controls |
|---|---|
| Max duration (weeks) | Upper bound on test length — sweeps 2, 4, …, Max |
| Max test markets | Upper bound on k — sweeps k = 1, 2, …, Max |
| Max market share | Rejects any treatment group whose sales exceed this fraction of total panel sales (prevents underdetermined SCM) |
| Target lifts | The lift size(s) Power is computed at — multi-select to sweep several |
| Max MDE bars (≤) | Multi-select pass-thresholds; tightest cleared bar populates the **MDE≤** column |
| Min acceptable power | Power floor — half of the **adequacy** gate (the other half is "clears an MDE bar") |
| **Min counterfactual R²** | R² floor — joins MASE/BIAS in the **trustworthiness** gate. Default 0.5. Lower it for noisy panels; raise toward 0.8 (the library's "inadequate fit" line) to be strict |
| Significance level (α) | Two-sided alpha for power + MDE |

### Phase 2 — Post-experiment analysis

| Step | What happens |
|---|---|
| **5. Configure results** | Set spend, LTV multiplier, SCM knobs (lookback window, alpha). |
| **6. Run triangulation** | SCM + BSTS + DiD run in parallel on your primary KPI. DiD reruns on each secondary KPI. |
| **7. Read results** | Headline ensemble lift, concordance diagnostics (sign agreement, CI overlap), IA-ROAS, IA LTV:CAC. |
| **8. Export** | Download HTML report, JSON dump, or CSV of estimates. |

### Run in Google Colab (zero install — recommended)

Click the **Open in Colab** badge at the top of this README, then *Runtime → Run all*. The first cell installs Parallax from GitHub; nothing else to do.

### Run the notebook locally

```bash
git clone https://github.com/Thara511/Lifesight-Parallax.git
cd Lifesight-Parallax
pip install -e .
jupyter lab examples/Parallax_Colab.ipynb
```

JupyterLab opens at `http://localhost:8888`. Run cells top to bottom — the install cell is a no-op when Parallax is already importable.

---

## Install (library API)

```bash
pip install -e .
# with BSTS backend (TensorFlow Probability)
pip install -e .[bsts]
# everything
pip install -e .[all]
```

Parallax is **pure Python** — no R, no rpy2. The only optional heavyweight
dependency is `tfcausalimpact`; if it is not installed, BSTS gracefully falls
back to a Bayesian-Ridge counterfactual so the orchestrator still produces a
posterior-style estimate.

---

## 60-second Python example

```python
import parallax
from parallax.datasets.sample_data import load_synthetic_blackout

# 40 cities × 120 days, +10% lift injected into 3 treatment cities from day 90.
df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)

data = parallax.GeoData(
    df=df,
    location_col="location",
    time_col="time",
    y_col="Y",
)

config = parallax.ExperimentConfig(
    treatment_locations=["city_00", "city_01", "city_02"],
    treatment_start_time=90,
    treatment_end_time=119,
    primary_kpi="Y",
    spend=250_000,
    ltv_multiplier=2.5,
)

results = parallax.ParallaxExperiment(data, config).run()
print(results.summary())
results.export("report.html")
```

Output (verbatim from the bundled smoke test, true lift = 10.0%):

```
 method   relative_effect    p_value  pre_period_mape  significant
    SCM       0.0901          0.0263            0.27         True
   BSTS       0.0967          0.0000            0.01         True
    DiD       0.0987          0.0066            0.02         True
Average       0.0951            —                 —            —
 Median       0.0967            —                 —            —

Concordance: sign_agreement=True, ci_overlap=True, all_significant=True
```

All three methods land within ~1 percentage point of the truth, and the
ensemble is reported as the headline number.

---

## What you get

| Layer | Module | What it does |
|---|---|---|
| **Data** | `parallax.GeoData` | Long-format panel container with validation. |
| **Config** | `parallax.ExperimentConfig` | Every knob (treatment markets, KPIs, alpha, spend, LTV…). |
| **Pre-test** | `parallax.MarketSelector` | CV-based R² ranking (seasonal-weighted) with MASE gate, bias flag, and parallel-trends gate. |
| | `parallax.PowerAnalysis` | Frequentist + SCM-based power curves. |
| | `parallax.PrePeriodValidator` | Correlation, parallel-trends placebo, ADF + KPSS stationarity. |
| **Estimators** | `parallax.SCMEstimator` | Augmented synthetic control (SLSQP weights + ridge augmentation + conformal placebo inference). |
| | `parallax.BSTSEstimator` | CausalImpact wrapper (tfcausalimpact, with BayesianRidge fallback). |
| | `parallax.DiDEstimator` | Two-way DiD with cluster-robust SE and block bootstrap. |
| **Orchestration** | `parallax.ParallaxExperiment` | Runs all three estimators + secondary KPI DiD. |
| | `parallax.TriangulatedResult` | Ensemble lift, concordance diagnostics, IA-ROAS, IA LTV:CAC. |
| **Reporting** | `result.export("report.html")` | Self-contained HTML report (tables + embedded plots). |
| | `result.export("results.json")` | Reproducible JSON dump. |
| | `result.plot()` | Matplotlib overview figure. |

---

## Market selection methodology

Parallax selects treatment markets using **time-series cross-validated R²**, not in-sample MAPE:

- **Why R²?** CI width ∝ σ_residual / √T_post, and σ_residual² = (1−R²)×σ_treated². Higher R² → tighter CI → lower MDE.
- **Why CV?** SCM minimises in-sample reconstruction error. Selecting markets by in-sample fit is circular. Rolling-origin CV fits on an earlier window and evaluates on a held-out window it never saw.
- **Seasonal R²**: STL-decomposes the holdout series, computes R² on seasonal components. Combined metric = 0.5×seasonal_R² + 0.5×total_R². Falls back to total R² if holdout is too short.
- **MASE gate**: if the SCM counterfactual is worse than a random-walk naive forecast (MASE > 1), the candidate is flagged.
- **Bias flag**: systematic offset > 2% of treated mean on the holdout → flagged.
- **R² floor**: out-of-sample R² must be ≥ `min_r2` (default 0.5) for a candidate to count as trustworthy. Catches negative-R² counterfactuals (worse than predicting the mean) that the MASE gate misses on tiny markets where holdout MASE goes NaN.
- **Parallel-trends gate**: DiD test (model-free, independent of SCM) on the full pre-period. Low p-value → pre-trends already diverging → soft flag (tiebreak only, doesn't block ✅).
- **Ranking** (lexicographic — see `MarketCandidate.rank_tuple`):
  1. **trustworthy** — MASE-clean AND BIAS-clean AND R² ≥ floor
  2. **adequate** — clears your Max-MDE bar AND power ≥ floor
  3. **cheapest** — `market_share × treatment_periods` (the investment a test needs)
  4. **tiebreak** — highest R² → lowest MDE → no PT flag → fewest markets

---

## Workflow

```
GeoData  +  ExperimentConfig
        │
        ▼
   ┌────────────┐  ┌────────────┐  ┌────────────┐
   │   SCM       │  │  BSTS       │  │   DiD       │   ← Primary KPI
   │  (Aug-SCM   │  │ (per-market │  │ (cluster-SE │
   │   conformal)│  │  + group)   │  │   + boot)   │
   └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
         │               │               │
         └────────┬──────┴───────┬───────┘
                  ▼              ▼
            TriangulatedResult — concordance + ensembled lift
                  │
         ┌────────┴──────────┐
         ▼                   ▼
   IA-ROAS / IA LTV:CAC    HTML / JSON / PNG report
```

For each **secondary KPI** (e.g. trial-starts, sign-ups), DiD is rerun on the
*same* treatment / control split so that lifts are directly comparable.

---

## Algorithmic notes

- **SCM weights** solved as constrained QP (SLSQP, simplex constraints). Ridge augmentation on pre-period residuals.
- **Conformal inference**: donor-placebo permutation — every donor is pretended to be treated; actual effect rank-tested against null distribution.
- **BSTS** wraps `tfcausalimpact`. When unavailable, `BayesianRidge` fallback so the orchestrator never breaks.
- **DiD**: `Y ~ treat * post` via `statsmodels` with `cov_type='cluster'`. CIs are the wider of analytical and block-bootstrap intervals.

---

## Reference repos

Cloned alongside this project for algorithmic reference (not imported at
runtime):

- [`facebookincubator/GeoLift`](https://github.com/facebookincubator/GeoLift) — Meta's R package; SCM + market-selection algorithms ported to Python here.
- [`pymc-labs/CausalPy`](https://github.com/pymc-labs/CausalPy) — Bayesian SCM + DiD reference.
- [`WillianFuks/tfcausalimpact`](https://github.com/WillianFuks/tfcausalimpact) — TF-Probability backend used by `BSTSEstimator`.

---

## License

Apache-2.0 © Parallax contributors.

## Citation

```bibtex
@misc{parallax2026,
  title  = {Parallax: Triangulated Geo-Experiment Causal Inference},
  year   = {2026},
  url    = {https://github.com/Thara511/Lifesight-Parallax}
}
```
