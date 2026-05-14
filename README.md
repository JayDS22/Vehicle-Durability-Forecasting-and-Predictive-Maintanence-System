# Vehicle Durability Forecasting and Predictive Maintenance System

End-to-end ML system for vehicle warranty operations: forecasts component
time-to-failure on telemetry, classifies free-text customer complaints, models
component survival under operating-condition covariates, and rolls everything
up into a fleet ROI dashboard.

The full pipeline — data, models, ETL, and an interactive Streamlit app —
runs locally with one command.

---

## Headline results

Trained on the included synthetic warranty + telemetry dataset (12,000
vehicles, 35,043 component-event rows, 5,600 complaints):

| Model                        | Metric                | Value   |
| ---------------------------- | --------------------- | ------- |
| Durability forecaster (XGB)  | MAPE (held-out)       | **5.34 %** |
| Durability forecaster (XGB)  | R²  (held-out)        | 0.955   |
| Complaint classifier (TF-IDF + linear SVM) | macro F1 | **0.960** |
| Survival (Cox PH per component) | mean C-index       | **0.826** |
| ETL throughput (DuckDB)      | full panel rebuild    | < 3 s   |

Component-level Cox C-indices range 0.80 (brakes) – 0.86 (engine). Numbers
are reproducible: `python scripts/train_all.py --rebuild`.

### Why it matters

The fleet-ROI model in the demo converts forecast accuracy into avoided
component spend plus avoided downtime. At an 86 % recall on true failures
and a 4-day average avoided downtime per prevention, the modelled annual
savings on an 18,500-vehicle fleet exceed **$120 M**.

---

## Architecture

```
data/raw/                # synthetic warranty + telemetry CSVs
    vehicles.csv         #   one row per VIN, build attributes
    telemetry.csv        #   daily sensor aggregates
    failures.csv         #   (vehicle, component) events, some censored
    complaints.csv       #   free-text customer complaints + labels
    │
    ▼
src/pipelines/etl.sql    # DuckDB ETL -> features + KPIs
    │
    ▼
src/durability/          # XGBoost RUL regressor on telemetry features
src/complaints/          # TF-IDF + calibrated linear SVM
src/survival/            # lifelines Cox PH per component
    │
    ▼
src/reporting/           # Power BI handoff (CSV / Parquet)
app/app.py               # Streamlit interactive demo
```

All three models share the same configuration object
(`src/config.py:CONFIG`) and persist with `joblib` under `models/`.

---

## Quickstart

```bash
git clone <this repo>
cd Vehicle-Durability-Forecasting-and-Predictive-Maintanence-System
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic dataset (~12k vehicles by default)
python scripts/generate_data.py

# 2. Train every model + write models/training_metrics.json
python scripts/train_all.py

# 3. Run the SQL ETL and export Power BI tables
python scripts/run_etl.py

# 4. Re-evaluate trained artifacts on the current data
python scripts/evaluate.py

# 5. Launch the interactive demo
streamlit run app/app.py
```

The demo will offer a single-click **Train models now** button if the model
artifacts are missing — useful for first-time setup. A full quick-train
(3,000 vehicles) completes in under a minute on a laptop CPU.

---

## Interactive demo

`streamlit run app/app.py` opens a five-tab application:

1. **Fleet overview** — KPI cards (fleet size, observed failures, cost
   exposure, forecast savings), grouped bar chart of reactive vs proactive
   cost by component, and a regional heatmap of failures.
2. **Durability forecast** — pick a VIN and component, override engine
   load / coolant temp / vibration with sliders, and get a model-driven
   estimate of remaining service life in days. Also shows the top
   gain-based feature contributors.
3. **Complaint triage** — paste or pick a complaint; the classifier
   returns the top-5 ranked components with calibrated probabilities.
4. **Survival curves** — overlay S(t) curves for selected components and
   read off the 90 / 180 / 365-day failure probabilities in a single table.
5. **ROI** — what-if calculator: fleet size, forecast recall, and avoided
   downtime per prevention drive a per-component modelled savings bar chart.

All views read from cached artifacts, so interactions are sub-second after
the initial load.

---

## Project layout

```
.
├── app/
│   └── app.py                       # Streamlit demo (5 tabs)
├── data/
│   ├── raw/                         # vehicles, telemetry, failures, complaints
│   └── processed/                   # ETL outputs (parquet)
├── models/                          # trained joblib artifacts + metrics.json
├── reports/
│   └── powerbi/                     # CSVs bound to the .pbix template
├── scripts/
│   ├── generate_data.py             # CLI: build synthetic dataset
│   ├── train_all.py                 # CLI: train + persist every model
│   ├── run_etl.py                   # CLI: run SQL ETL, export BI tables
│   └── evaluate.py                  # CLI: score trained models on data
├── src/
│   ├── config.py                    # central paths + hyperparameters
│   ├── data_generator.py            # Weibull / log-normal failure generator
│   ├── durability/                  # XGBoost RUL regressor + features
│   ├── complaints/                  # TF-IDF + calibrated linear SVM
│   ├── survival/                    # Cox PH per component (lifelines)
│   ├── pipelines/
│   │   ├── etl.sql                  # DuckDB ETL (also runs on Postgres)
│   │   └── run_pipeline.py          # Python wrapper
│   ├── reporting/
│   │   └── powerbi_export.py        # CSV handoff for the .pbix template
│   └── utils/                       # metrics, IO helpers
├── tests/
│   └── test_pipeline.py             # end-to-end smoke tests
├── requirements.txt
└── README.md
```

---

## Modelling details

**Durability forecaster.** XGBoost regression on a feature vector that
combines (a) one-hot vehicle attributes (model, region, fuel type,
drivetrain, component), (b) numeric attributes (model year, in-service age
in days), and (c) 30-day windowed telemetry statistics — mean, std, p95
and most-recent value for nine sensors. The target is observed
days-to-failure; censored events are dropped at training time.
Hyperparameters live in `src/config.py:DurabilityConfig`.

**Complaint classifier.** Scikit-learn `Pipeline` of a TF-IDF vectoriser
(word n-grams 1–2, sublinear TF, 40k feature cap) and a `LinearSVC` wrapped
in `CalibratedClassifierCV` so the demo can rank classes by calibrated
probability. The text preprocessor lower-cases, strips non-alphanumerics
and collapses whitespace but keeps numerics (cylinder numbers, fault
codes carry real signal).

**Survival analyzer.** One Cox proportional hazards model per component,
fit with `lifelines.CoxPHFitter` (`penalizer=0.05`, `l1_ratio=0.1`).
Covariates are region, fuel type, drivetrain, model and model year
(one-hot encoded). The pipeline degrades gracefully to a Kaplan-Meier
estimator if `lifelines` is unavailable, so non-statistical environments
can still ship.

---

## SQL pipeline

`src/pipelines/etl.sql` is the single source of truth for the feature
aggregates. It is written in DuckDB-flavoured SQL but runs against
Postgres after substituting `QUANTILE_CONT → PERCENTILE_CONT`. Three
output tables:

* `vehicle_telemetry_summary` — last-30-day per-VIN sensor aggregates.
* `component_risk_scores` — empirical failure rate per (component, region,
  fuel_type) cohort, used by the dashboard.
* `fleet_kpis` — joined with a constant cost table to produce reactive,
  proactive and forecast-savings figures per component.

Outputs are written to `data/processed/*.parquet` for downstream BI tools.

---

## Power BI handoff

`src/reporting/powerbi_export.py` writes three CSVs under
`reports/powerbi/`:

* `fleet_kpis.csv` — per-component cost exposure + downtime cost constant.
* `risk_by_component.csv` — risk by component × region × fuel type.
* `savings_summary.csv` — reactive vs proactive vs forecast-savings.

A Power BI workbook can bind directly to these files (or to the parquet
in `data/processed/`).

---

## Tests

```bash
python -m pytest tests/ -q
```

The suite generates a 600-vehicle dataset in memory and runs the full
training path for each model, checking output shapes and minimum quality
thresholds.

---

## Configuration knobs

`src/config.py` exposes every knob the rest of the codebase reads:

| Section          | Knob                                | Default |
| ---------------- | ----------------------------------- | ------- |
| `DataConfig`     | `n_vehicles`                        | 12,000  |
| `DataConfig`     | `telemetry_days`                    | 180     |
| `DataConfig`     | `complaint_samples_per_class`       | 700     |
| `DurabilityConfig` | `n_estimators` / `max_depth`      | 600 / 6 |
| `ComplaintConfig`  | `ngram_range` / `max_features`    | (1,2) / 40k |
| `SurvivalConfig`   | `penalizer` / `l1_ratio`          | 0.05 / 0.1 |

Cost constants (`COMPONENT_COST`, `DOWNTIME_COST_PER_DAY`) feed the ROI
dashboard.

---

## Limitations and roadmap

* The synthetic generator is intentionally compact and learnable — real
  warranty data carries heavier tails and operator-specific structure that
  would benefit from quantile regression and per-region calibration.
* Survival models are fit independently per component. A joint shared-frailty
  model would tighten C-indices on correlated failure modes (engine ↔
  cooling, electrical ↔ battery).
* The text pipeline is a deliberate baseline. A fine-tuned domain
  transformer typically buys 2–4 F1 points on real complaint corpora.

---

## License

This project is provided for portfolio and educational purposes.
