# LifeX — Triangulated Geo-Experiment Causal Inference

> The library ships with a small web app called **Parallax** (in `web/`).
> If you just want to run an experiment without writing Python, jump to
> [Run Parallax locally](#run-parallax-locally).


[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)

**LifeX** is a pure-Python library that runs three independent geo-experiment
causal inference methods — **Synthetic Control (SCM)**, **Bayesian Structural
Time Series (BSTS / CausalImpact)**, and **Difference-in-Differences (DiD)** —
on the same blackout / lift test, then **ensembles** the results into a single
incrementality report with concordance diagnostics and incrementality-adjusted
profitability metrics (IA-ROAS, IA LTV:CAC).

It is the open-source companion to the methodology described in
*“From Attribution to Causality in Digital Advertising — Blackout Experiments
and Incrementality-Adjusted Profitability at Dropbox”* (Chivukula, Jin & Zhan,
IEEE Access, 2025).

> **Why triangulate?** Any single estimator can be wrong for boring reasons —
> a bad donor pool, a violated parallel-trends assumption, a misspecified state
> component. When SCM, BSTS, and DiD all agree on sign and magnitude, you can
> trust the lift; when they disagree, you have a reason to dig deeper. LifeX
> bakes that discipline into the workflow.

---

## Install

```bash
# from source (until first PyPI release)
pip install -e .

# with the BSTS posterior backend (TensorFlow Probability)
pip install -e .[bsts]

# everything (BSTS + Bayesian SCM via PyMC + plotly)
pip install -e .[all]
```

LifeX is **pure Python** — no R, no rpy2. The only optional heavyweight
dependency is `tfcausalimpact`; if it is not installed, BSTS gracefully falls
back to a Bayesian-Ridge counterfactual so the orchestrator still produces a
posterior-style estimate.

---

## Run Parallax locally

**Parallax** is the Flask web UI for LifeX — upload a CSV, map columns,
define test markets, get triangulated lift. It's stateless: nothing is
persisted to disk, so you can start it on any laptop in 30 seconds.

```bash
# 1. Clone + install
git clone https://github.com/Lifesight-Software-Pvt-Ltd/lifex.git
cd lifex
pip install -e . && pip install -r requirements.txt

# 2. Start the app
cd web && python app.py

# 3. Open http://localhost:5050 in your browser
```

That's it. Use `Ctrl+C` to stop. The app runs on Flask's dev server with
auto-reload, so edits to templates / Python show up on refresh.

### Run on another machine on your network

Pass a `0.0.0.0` host so others on your LAN can hit it:

```bash
cd web && FLASK_RUN_HOST=0.0.0.0 FLASK_RUN_PORT=5050 flask --app app run
# or directly:
cd web && python -c "from app import app; app.run(host='0.0.0.0', port=5050)"
```

Then your teammates open `http://<your-machine-ip>:5050`.

### Run in Google Colab (no install)

Prefer a notebook over the Flask UI? `examples/Parallax_Colab.ipynb` is the
Parallax workflow rebuilt with `ipywidgets` — same triangulation under the
hood, click-through cells instead of HTML forms. Upload the `.ipynb` to
[colab.research.google.com](https://colab.research.google.com) (or
`File → Upload notebook`), run the install cell, and step through:

1. Pick sample data or upload a CSV
2. Map geo / time / KPI columns
3. Select treatment markets + window
4. Set spend / LTV / SCM knobs
5. Run → summary + plot + downloadable HTML / JSON / CSV

Smoke-tested end-to-end on the bundled synthetic blackout — median lift 9.67 %
vs injected truth 10 %. See the notebook header for the `SMOKE_TEST` flag if
you want to drive it from `nbconvert --execute`.

### Production-style local run (gunicorn)

```bash
cd web && gunicorn app:app --bind 0.0.0.0:5050 --workers 1 --threads 4 --timeout 600
```

Tougher under load than the dev server (no auto-reload). `--workers 1` is
intentional — the in-memory `JOBS` dict isn't shared across workers.

---

## 60-second example

```python
import lifex
from lifex.datasets.sample_data import load_synthetic_blackout

# 40 cities × 120 days, +10% lift injected into 3 treatment cities from day 90.
df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)

data = lifex.GeoData(
    df=df,
    location_col="location",
    time_col="time",
    y_col="Y",
    secondary_y_cols=["Y_secondary_trials", "Y_secondary_signups"],
)

config = lifex.ExperimentConfig(
    treatment_locations=["city_00", "city_01", "city_02"],
    treatment_start_time=90,
    treatment_end_time=119,
    primary_kpi="Y",
    secondary_kpis=["Y_secondary_trials", "Y_secondary_signups"],
    spend=250_000,
    ltv_multiplier=2.5,
)

results = lifex.LifeXExperiment(data, config).run()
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
| **Data** | `lifex.GeoData` | Long-format panel container with validation. |
| **Config** | `lifex.ExperimentConfig` | Every knob (treatment markets, KPIs, alpha, spend, LTV…). |
| **Pre-test** | `lifex.MarketSelector` | GeoLift-style search over (k, subset) of treatment markets, ranked by MDE + pre-period fit. |
| | `lifex.PowerAnalysis` | Frequentist + SCM-based power curves. |
| | `lifex.PrePeriodValidator` | Correlation, parallel-trends placebo, ADF + KPSS stationarity. |
| **Estimators** | `lifex.SCMEstimator` | Augmented synthetic control (SLSQP weights + ridge augmentation + conformal placebo inference). |
| | `lifex.BSTSEstimator` | CausalImpact wrapper (tfcausalimpact, with BayesianRidge fallback). |
| | `lifex.DiDEstimator` | Two-way DiD with cluster-robust SE and block bootstrap. |
| **Orchestration** | `lifex.LifeXExperiment` | Runs all three on the primary KPI and DiD on each secondary KPI. |
| | `lifex.TriangulatedResult` | Average / median lift, concordance diagnostics, IA-ROAS, IA LTV:CAC. |
| **Reporting** | `result.export("report.html")` | Self-contained HTML report (tables + embedded plots). |
| | `result.export("results.json")` | Reproducible JSON dump of every estimate + config. |
| | `result.plot()` | Matplotlib overview figure (forest, SCM CF, BSTS effect, DiD bars). |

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

## Reading the report

The HTML report includes:

1. **Headline KPIs** — average lift, median lift, IA-ROAS, IA LTV:CAC.
2. **Triangulated estimates table** — one row per estimator, plus average and
   median rows. Includes p-values, CIs, and pre-period MAPE.
3. **Secondary KPI table** — DiD lift + CI + parallel-trends p-value per KPI.
4. **Profitability table** — incremental revenue, spend, IA-ROAS, IA LTV:CAC.
5. **Concordance diagnostics** — sign agreement, CI overlap, effect range,
   coefficient of variation across estimators, all-significant flag.
6. **Diagnostic plots** — forest plot of estimates, SCM observed-vs-CF,
   BSTS pointwise effect, DiD pre/post bars.

If `sign_agreement` is `True` *and* `ci_overlap` is `True`, the ensemble is the
number you should defend. If either is `False`, the report itself is your
warning that the experiment design or one of the assumptions is off — re-run
`PrePeriodValidator` and inspect each estimator’s pre-period MAPE.

---

## Algorithmic notes

* **SCM weights** are solved as a constrained QP (`scipy.optimize.minimize`,
  SLSQP, simplex constraints). Ridge augmentation is fit with `sklearn.Ridge`
  on pre-period residuals.
* **Conformal inference** uses donor-placebo permutation: every donor is
  pretended to be treated, the resulting placebo effects form the null
  distribution, and the actual treatment effect is rank-tested.
* **BSTS** wraps `tfcausalimpact` (`from causalimpact import CausalImpact`).
  When unavailable, a `BayesianRidge` fallback fits the same control-panel
  regression and reports a posterior mean ± std as an approximation, so the
  orchestrator never breaks.
* **DiD** is `Y ~ treat * post` via `statsmodels.formula.api.ols` with
  `cov_type='cluster'` on the location id. CIs are the wider of analytical
  and block-bootstrap intervals.

The full design spec lives in [`docs/LifeX.md`](docs/LifeX.md).

---

## Reference repos

Cloned alongside this project for algorithmic reference (not imported at
runtime):

* [`facebookincubator/GeoLift`](https://github.com/facebookincubator/GeoLift)
  — Meta’s R package; SCM + market-selection algorithms ported to Python here.
* [`pymc-labs/CausalPy`](https://github.com/pymc-labs/CausalPy)
  — Bayesian SCM + DiD reference.
* [`WillianFuks/tfcausalimpact`](https://github.com/WillianFuks/tfcausalimpact)
  — TF-Probability backend used by `BSTSEstimator`.

---

## Status

Phase 1 (deployable MVP) — covers the full triangulated pipeline end-to-end
on the bundled synthetic dataset and the [`docs/LifeX.md`](docs/LifeX.md)
spec. Phase 2 work (full augsynth port, multiple BSTS backends, A/A
validation harness, Sphinx docs) is tracked in the spec.

## License

Apache-2.0 © LifeX contributors.

## Citation

```bibtex
@misc{lifex2026,
  title  = {LifeX: Triangulated Geo-Experiment Causal Inference},
  year   = {2026},
  url    = {https://github.com/Lifesight-Software-Pvt-Ltd/lifex}
}
```
