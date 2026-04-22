# Waimea Bay Wave Forecaster

A Python package for forecasting wave heights at Waimea Bay to help the World Surf League schedule big-wave surf contests.

---

## Table of Contents

1. [Part 1: Open Questions](#part-1-open-questions)
2. [Package Overview](#package-overview)
3. [Installation](#installation)
4. [Data Setup](#data-setup)
5. [Training](#training)
6. [Inference](#inference)
7. [Running Tests](#running-tests)
8. [Design Assumptions](#design-assumptions)
9. [Next Steps (with a full month)](#next-steps-with-a-full-month)

---

## Part 1: Open Questions

### 1. Framing the Problem

Before starting, I would ask the WSL the following questions on a kick-off call:

**Operational**
- How far in advance do you need the forecast to be useful? (24h, 3 days, 7 days, 2 weeks?)
- What is the minimum surfable window — how many consecutive days of ≥3m waves are required to run the contest?
- What is the cost of a false positive (mobilising athletes and cameras to a flat ocean) vs. a false negative (missing a legitimate swell window)? This drives model optimisation decisions.
- What is the lead time required to notify athletes and arrange logistics once a window is identified?

**Data & Technical**
- Do you have access to any historical contest schedule data or internal wave quality ratings?
- Are there any specific time-of-year constraints (e.g., the contest window is November–February only)?
- How will the forecast be consumed — a dashboard, an email alert, an API?
- Who is the end user: a data team that can handle probabilistic outputs, or contest directors who need a simple green/red flag?

**Success**
- How do you currently decide when to run the contest — gut feel, third-party surf forecasts, both?
- What would "sufficiently accurate" look like to you? Is an 80% hit rate acceptable?

---

### 2. Enrichment

The buoy data is a solid foundation but covers only four measured variables. I would enrich it with:

**Atmospheric & ocean model data**
- **NOAA WAVEWATCH III / ECMWF WAM** — gridded wave model output for the North Pacific. These models ingest wind fields globally and produce swell height, period, and direction forecasts 7–10 days out. They are the most direct complement to buoy observations and are freely available via NOAA's API.
- **Wind speed and direction** at each buoy location (NOAA NDBC). Wind-generated chop is noise for big-wave surfing; dominant swell period is signal. Separating the two requires wind context.
- **Sea surface temperature (SST)** — large thermal gradients correlate with storm intensity in the North Pacific, which is the primary swell-generation region for Waimea.

**Upstream storm track data**
- **NOAA storm track / cyclone archive** — North Pacific low-pressure systems generate the long-period swells that reach Waimea. Knowing a storm's intensity and position 5–10 days in advance is a leading indicator with high predictive value.

**Ongoing use**
- Pull all of the above daily via scheduled API calls (NOAA NDBC, ECMWF open data).
- Store in a time-series database (e.g., TimescaleDB or Parquet on S3) partitioned by date.
- Re-train or fine-tune the model monthly to incorporate the latest seasonal patterns.

---

### 3. Data Integrity

The buoy dataset has scattered missing values across multiple columns and buoys. My strategy:

1. **Understand the missingness pattern first.** Are gaps random (sensor outages) or systematic (a buoy goes offline for weeks)? Random short gaps are safe to interpolate; long systematic gaps may bias the model.

2. **Short gaps (≤3 days): linear interpolation.** Wave conditions change gradually; a 1–2 day interpolation is physically reasonable and preserves time-series continuity.

3. **Longer gaps: forward-fill, then flag.** Rather than fabricating values, I forward-fill as a last resort and add a binary `{col}_missing` indicator column. The model can then learn that missingness itself is informative (e.g., a buoy offline during a storm).

4. **Cross-buoy imputation for critical columns.** The Waimea target buoy is most important. If it has gaps, I would regress it against the other North Shore buoys (which are spatially close and highly correlated) to produce a better imputed value than interpolation alone.

5. **Never impute the target variable for training rows.** If the Waimea wave height is missing on a given day, that row is excluded from training entirely — imputing the label introduces noise into the loss function.

---

### 4. Approaches

*Addressed to the CEO of WSL:*

> Forecasting wave heights is a time-series problem — we want to look at today's ocean conditions and predict what waves will look like tomorrow or next week. Think of it like a weather forecast, but specifically for surf.
>
> We have three classes of approaches, each with a different accuracy/complexity trade-off:
>
> **Option 1 — Seasonal baseline (fastest to build, least accurate)**
> We use historical averages: "In past years, Waimea averages 3.5m in January and 1.2m in July." This is a useful benchmark and a sanity check, but it cannot predict the specific swells that make a contest possible.
>
> **Option 2 — Statistical time-series model (SARIMA / Facebook Prophet)**
> These models explicitly capture weekly and seasonal patterns and are straightforward to explain and audit. They work well when wave heights follow regular cycles. The limitation is that they struggle to incorporate signals from remote buoys (e.g., the Alaska buoy that sees a swell 3–5 days before it reaches Waimea).
>
> **Option 3 — Gradient Boosting with multi-buoy lag features (recommended starting point)**
> This is the approach we have implemented. We treat the Alaska and Tokyo buoys as "upstream sensors" — a large swell generated near Alaska takes several days to travel to Waimea, so yesterday's Alaska reading is a leading indicator for tomorrow's Waimea waves. We train an XGBoost model on hundreds of such lag and rolling-window features. This approach has consistently outperformed statistical methods in wave forecasting research.
>
> Our recommendation is to launch with Option 3 as a proof of concept, validate it against historical swell events you know occurred, and progressively enrich it with weather-model data (Option 2 hybrids) over the following months.

---

### 5. Communication

I would recommend a **lightweight automated dashboard** updated daily:

- **7-day wave height forecast chart** for Waimea Bay, with a shaded zone above 3m and confidence bands.
- **"Contest window" alert**: a green banner when ≥3m waves are predicted for 3+ consecutive days within the next 7 days.
- Delivered via:
  - A **weekly email digest** (Monday morning, summarising the week's outlook) — low friction, no login required.
  - A **live dashboard** (Streamlit or Metabase) for the operations team who want to monitor day-by-day.
  - Optionally, a **push notification / SMS** when a contest-viable window is first detected.

The key design principle: **reduce cognitive load**. The WSL team should not need to interpret numbers — they need a clear green/red signal with the confidence level stated plainly (e.g., "70% probability of ≥3m waves on Dec 15–17").

---

## Package Overview

```
waimea_bay_waves/
├── waimea/
│   ├── data/
│   │   ├── loader.py          # CSV loading utilities
│   │   └── preprocessor.py    # Missing value handling, reindexing
│   ├── features/
│   │   └── engineer.py        # Lag, rolling, and calendar features
│   └── model/
│       └── forecaster.py      # WaveForecaster class (fit / predict / save / load)
├── scripts/
│   ├── train.py               # Training entry point
│   └── predict.py             # Inference entry point
├── tests/
│   └── test_forecaster.py
├── data/                      # Place buoy-data.csv and wide.csv here
├── pyproject.toml
└── README.md
```

---

## Installation

```bash
# Clone the repo
git clone <repo-url>
cd waimea_bay_waves

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install the package
pip install -e .

# Install dev dependencies (for tests)
pip install -e ".[dev]"
```

---

## Data Setup

Download the two CSV files from the project GitHub and place them in the `data/` directory:

```
data/
├── buoy-data.csv
└── wide.csv
```

To inspect the column names in wide.csv (you will need the exact Waimea wave height column name for training):

```bash
python - <<'EOF'
import pandas as pd
df = pd.read_csv("data/wide.csv")
print(df.columns.tolist())
EOF
```

---

## Training

```bash
python scripts/train.py \
  --data data/wide.csv \
  --target <waimea_wave_height_column_name> \
  --horizon 1 \
  --output model.joblib
```

| Argument | Description | Default |
|---|---|---|
| `--data` | Path to wide.csv | `data/wide.csv` |
| `--target` | Exact column name for Waimea wave height | required |
| `--horizon` | Forecast horizon in days | `1` |
| `--output` | Where to save the model | `model.joblib` |
| `--no-cv` | Skip cross-validation | off |

During training, 5-fold time-series cross-validation metrics (MAE, RMSE) are printed to stdout.

---

## Inference

```bash
python scripts/predict.py \
  --data data/wide.csv \
  --model model.joblib \
  --output predictions.csv
```

Output CSV columns:

| Column | Description |
|---|---|
| `date` | Date of the forecast |
| `predicted_wave_height_t+N` | Predicted wave height N days ahead (metres) |
| `surf_alert` | `True` if predicted height ≥ 3m |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Design Assumptions

- **Wide format is the primary input.** The long format (`buoy-data.csv`) is available for EDA but the model uses the wide format where all buoys are columns.
- **Target column must be specified explicitly** because the exact column names depend on the raw data, which we inspect at runtime. This avoids hardcoding names that may vary.
- **Horizon = 1 by default** (predict tomorrow's wave height). The architecture supports any horizon; longer horizons will degrade accuracy as uncertainty accumulates.
- **XGBoost was chosen** over SARIMA/Prophet because it naturally handles multivariate inputs (all five buoys), non-linear interactions between features, and irregular gaps — all present in this dataset.
- **Upstream buoys as leading indicators.** The Alaska buoy is approximately 3–5 days of swell travel time from Oahu; the Tokyo buoy covers a different swell pathway. Lag features at 3, 7, and 14 days are therefore physically motivated, not just statistical choices.

---

## Next Steps (with a full month)

1. **EDA notebook** — visualise swell seasonality, buoy correlations, and the lead-lag relationship between Alaska/Tokyo buoys and Waimea. Validate the lag assumptions quantitatively.
2. **Better target engineering** — predict a 3-day rolling max (the contest window) rather than a single next-day value. The WSL cares about sustained swell, not a single-day spike.
3. **Probabilistic forecasts** — replace point estimates with quantile regression or conformal prediction intervals. A "70% chance of ≥3m" is more actionable than a single number.
4. **Weather model integration** — ingest NOAA WAVEWATCH III gridded forecasts as additional features. These are available 7–10 days ahead and would dramatically extend the useful forecast horizon.
5. **Hyperparameter tuning** — Optuna or scikit-learn's `HalvingGridSearchCV` on the XGBoost parameters.
6. **Multi-horizon model** — train separate models (or a multi-output model) for 1-day, 3-day, and 7-day horizons.
7. **Retrain pipeline** — automated weekly retraining with fresh buoy data, model versioning with MLflow, and drift detection.
8. **Deployment** — wrap `WaveForecaster.predict()` in a FastAPI endpoint; serve the forecast dashboard via Streamlit Cloud or a lightweight BI tool.
