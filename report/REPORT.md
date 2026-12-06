# Network Future LK: Forecasting Sri Lanka's Internet One Year Ahead

**CM3720 Machine Learning, Continuous Assessment**

**Student:** Bandara KKMN &nbsp;|&nbsp; **Index number:** 235510J &nbsp;|&nbsp; **Date:** December 2026

| Deliverable | Link |
|---|---|
| Public GitHub repository | https://github.com/kavindamihiran/network-future-lk |
| Published dataset (Kaggle) | https://www.kaggle.com/datasets/kavindamihiran/network-future-lk |
| Data card | https://github.com/kavindamihiran/network-future-lk/blob/main/data_card.md |
| Deployed application (Streamlit) | https://network-future-prediction-ml-assignment-bandarakkmn.streamlit.app/ |

---

## 1. Problem statement

Public speed maps show how fast the internet is **today**, but the people who depend on it have to decide for
**next year**:

- students and remote workers choosing where to live;
- small businesses and freelancers choosing a location;
- internet providers and the regulator (TRCSL) choosing where to upgrade first.

Sri Lanka's digital divide makes this matter. Uva, Sabaragamuwa and Central are the slowest provinces, and areas
within 30 km of Colombo were **1.40× faster** than areas 150 km or more away in 2026, up from 1.07× in 2021.

**Goal:** for every ~2.4 km area with reliable data (and for each of 77 towns, read at the town's centre), forecast one
year ahead and answer three yes/no questions, each with a tested confidence level:

1. **Will download speed go up?** (households, students)
2. **Will upload speed go up?** (remote workers, video calls, businesses)
3. **Will the area be among Sri Lanka's slowest 20%?** (internet providers, TRCSL priority list)

The app also gives a rough next-year speed figure with a calibrated 80% range.

## 2. Dataset description

The dataset was built for this project from public sources and published on Kaggle with a data card.

| Source | What was used | Licence |
|---|---|---|
| Ookla Open Data (Speedtest by Ookla Global Fixed and Mobile Network Performance Maps) | Quarterly ~600 m tiles, 2019 Q1 to 2026 Q3: download, upload, latency, tests, devices | CC BY-NC-SA 4.0 |
| GeoNames, Sri Lanka gazetteer | 79 towns (population 1,000+ plus all district capitals) | CC BY 4.0 |
| geoBoundaries, LKA ADM1/ADM2 | Province and district boundaries | CC BY 4.0 |
| OpenTopoData, SRTM 90 m | Elevation | Public domain |

| Property | Value |
|---|---|
| Unit of a row | One ~2.4 km area × one network type (fixed broadband or mobile) × one quarter |
| Labelled rows | **25,387** (fixed broadband 14,911, mobile 10,476) |
| Columns | 79: identifiers, 55 model features, 3 targets and future values (analysis only) |
| Areas | 1,979 distinct areas in all 25 districts |
| Time span | Features 2019 Q1 to 2025 Q3; outcomes up to 2026 Q3 (31 quarters × 2 network types) |
| Forecast rows | Latest quarter (2026 Q3): 2,628 areas with 20+ tests |

**Targets (measured four quarters later, same area and network):** `y_speed_up` (yes 64.9%), `y_upload_up`
(yes 62.1%) and `y_slowest20` (yes 19.9%; slowest 20% of labelled areas of the same network type in that quarter).

**Known limitations of the data:** tests are crowd-sourced, so busy towns are measured far better than quiet rural
areas; values are area averages over every provider and plan, not one home; coverage grows over time (1,400 rows in
2019, 4,300 to 5,000 a year from 2022); 2026 is partial (Q1 to Q3); the slowest-20% label is relative.

![Speeds have about tripled since 2019](figures/national_trend.png)

## 3. Preprocessing and feature engineering

1. **Collection** (`src/collect_ookla.py`). Each global quarterly Ookla file is 150 to 330 MB. HTTP range requests
   read only the parquet row groups whose quadkeys cover Sri Lanka (79.4 to 82.0 E, 5.85 to 9.95 N): 62 files.
2. **Aggregation to areas** (`src/build_panel.py`). The ~600 m tiles are grouped into zoom-14 quadkeys (~2.4 km),
   weighted by test count, with speeds averaged on a log scale (`log(1 + Mbps)`). Single tiles often double or halve
   between quarters just because different people tested; grouping makes the series far more stable.
3. **Location** (`src/collect_context.py`, `src/geo.py`). Each area gets a district and province (geoBoundaries
   polygons with a 3 km coastal buffer; squares outside Sri Lanka are dropped), nearest town, distances to Colombo and
   to the nearest large town, and elevation.
4. **Reliability filter.** A row is labelled only if the area had at least 20 tests both at quarter *t* and at
   *t + 4*. Quarters with fewer than 5 tests count as missing in history windows.
5. **55 features in four groups**, all computed only from data available at quarter *t*:

| Group | Count | Examples |
|---|---|---|
| Snapshot (this quarter) | 8 | log download/upload, latency, log tests, devices, active tiles, network type, quarter of year |
| Own history (time series) | 24 | lags 1, 2, 4; 1-quarter and 1-year changes; 4-quarter rolling mean and volatility; 8-quarter trend slope; EWM level; gap from recent level |
| Neighbourhood and national | 15 | average speed within ~10 km and ~40 km and the gap to them; national level and change; speed rank; other network's speed |
| Location | 8 | latitude, longitude, district, province, distances, elevation |

**Missing values.** History is empty when an area had no tests in an earlier quarter (~9% for 1-year lags).
LightGBM and CatBoost handle gaps natively; Logistic Regression uses median imputation plus missing-value flags
and standard scaling. District and province are categorical (native in CatBoost/LightGBM, one-hot for LR).

**Leakage control.** Every `future_*` and `y_*` column is excluded from the features. The split is **by time,
never random**: training uses quarters up to 2024 Q2, testing uses 2025 Q2 and Q3, with a four-quarter gap so no
training label overlaps the test period.

## 4. Model selection and hyperparameter tuning

**Baselines** (allowed only for comparison): a simple rule ("always yes" for the two "go up" questions; "the area
stays as slow as it is now" for the slowest-20% question), **Logistic Regression** and a single **Decision Tree**.

**Complex models compared:** Random Forest, **LightGBM**, **CatBoost**, a **soft voting ensemble** (Logistic
Regression + LightGBM + CatBoost, averaging predicted probabilities) and a **stacking ensemble** (a meta Logistic
Regression trained only on walk-forward out-of-fold predictions). Per-area **ARIMA** and **ETS** time-series models
were also compared (Section 5.4).

**Why these models.** The data is tabular with mixed numeric and categorical features, missing values, non-linear
effects (mean reversion: areas far from their neighbours or their own recent level tend to move back) and only
~30 short, noisy quarters per area. Gradient-boosted trees suit this well; CatBoost handles categories and
missing values natively. A soft vote of a linear model and two differently built boosting models reduces variance
and gives better-calibrated probabilities, which the app needs for its confidence labels.

**Tuning.** LightGBM and CatBoost were tuned with **Optuna** (TPE sampler) per question: **30 trials for
LightGBM and 10 for CatBoost**, each scored by ROC-AUC on time-ordered validation periods (never a random split).
Search space: LightGBM trees 150 to 900, learning rate 0.01 to 0.1 (log), leaves 7 to 63, minimum child samples
20 to 200, row subsample 0.6 to 1.0, column subsample 0.4 to 1.0, L2 0.001 to 10 (log); CatBoost iterations 300 to
1,000, learning rate 0.02 to 0.15 (log), depth 4 to 8, L2 1 to 20 (log). Chosen settings:

| Question | LightGBM (trees, lr, leaves, min child, subsample, colsample, λ) | CatBoost (iterations, lr, depth, l2) | Validation AUC (LGBM / CB) |
|---|---|---|---|
| Download up | 250, 0.011, 41, 65, 0.63, 0.94, 9.14 | 700, 0.022, 7, 1.67 | 0.759 / 0.757 |
| Upload up | 400, 0.023, 31, 194, 0.62, 0.43, 2.72 | 500, 0.024, 7, 3.74 | 0.747 / 0.744 |
| Slowest 20% | 350, 0.016, 8, 25, 0.71, 0.46, 0.15 | 400, 0.027, 4, 13.39 | 0.851 / 0.854 |

**Model choice by rolling backtest.** Five periods from 2022 Q3 to 2024 Q3; each trains only on data at least four
quarters earlier. The **soft voting ensemble** had the highest mean backtest ROC-AUC among the complex models for all
three questions (0.756, 0.740 and 0.852) and was deployed for all three.

## 5. Evaluation results

The held-out test set is **3,043 area-quarters** forecast from 2025 Q2 and Q3 and checked against what really
happened in 2026. Metrics: accuracy, ROC-AUC (ranking quality, robust to class imbalance), balanced accuracy, F1
and Brier score (probability calibration).

### 5.1 All models on the test set (accuracy / ROC-AUC)

| Model | Download up | Upload up | Slowest 20% |
|---|---|---|---|
| Simple rule | 69.5% / – | 61.2% / – | 73.9% / 0.785 |
| Always the common answer | 69.5% | 61.2% | 80.1% |
| Logistic Regression (baseline) | 74.9% / 0.764 | 70.7% / 0.755 | 84.0% / 0.859 |
| Decision Tree (baseline) | 72.8% / 0.744 | 68.3% / 0.705 | 81.6% / 0.832 |
| Random Forest | 76.0% / 0.780 | 71.1% / 0.755 | 84.6% / 0.861 |
| LightGBM | 76.1% / 0.780 | 69.9% / 0.760 | 84.6% / 0.864 |
| CatBoost | 74.6% / 0.771 | 69.8% / 0.752 | 84.6% / 0.864 |
| **Soft voting ensemble (deployed)** | **75.6% / 0.777** | **70.9% / 0.763** | **84.4% / 0.865** |
| Stacking ensemble | 75.8% / 0.777 | 69.7% / 0.753 | 84.2% / 0.865 |

Brier scores of the deployed model: 0.168, 0.189 and 0.109 (Logistic Regression: 0.174, 0.195, 0.111).

**Confidence that holds up.** When the app says "High confidence" the answer is right **88.8%** (download, 36% of
areas) and **87.9%** (upload, 28% of areas) of the time. For the slowest-20% question, the top 100 areas ranked by
risk are 89% correct (today's speed alone: 75%; random: 20%), so the app uses it as a ranked priority list.

### 5.2 Significance

- **Against the simple rule:** McNemar test p = 4e-11, 7e-21 and 3e-37.
- **Against Logistic Regression:** the 95% cluster-bootstrap CI of the ROC-AUC gain is above zero for all three
  questions: [+0.006, +0.020], [+0.001, +0.016], [+0.002, +0.008]. The ensemble beat LR in 4, 5 and 5 of the
  5 backtest periods. The accuracy gain over LR is small and not significant (McNemar p = 0.10, 0.69, 0.33), so the
  honest summary is: better ranking and calibration than the baseline, similar accuracy.

### 5.3 Ablation: what the features add (test ROC-AUC)

| Features | Download up | Upload up | Slowest 20% |
|---|---|---|---|
| This quarter only (8) | 0.674 | 0.695 | 0.845 |
| + own history, time series (32) | 0.777 | 0.768 | 0.870 |
| All 55 features | 0.780 | 0.760 | 0.864 |
| All except own history | 0.760 | 0.734 | 0.846 |

The area's own time-series history adds the most. SHAP values (LightGBM's built-in TreeSHAP) confirm this: the top features are gaps from the
neighbourhood or from the area's own recent level (`gap_near12`, `down_vs_ewm`, `up_vs_mean4`), history length and
device count.

### 5.4 Time-series models (ARIMA and ETS) and the speed figure

Per-area ARIMA(p,1,q) with drift (order chosen by AIC) and damped-trend ETS were fitted to each area's own quarterly
log speed and compared on the same 3,038 test areas with at least 8 quarters of history:

| | ARIMA | ETS | ML ensemble |
|---|---|---|---|
| Download up (ROC-AUC) | 0.588 | 0.654 | **0.776** |
| Upload up (ROC-AUC) | 0.597 | 0.649 | **0.763** |
| Slowest 20% (ROC-AUC) | 0.814 | 0.828 | **0.865** |
| Speed figure, median error (Mbps) | 16.0 | 16.3 | **12.3** (global LightGBM) |

A single model learned across all areas, with neighbourhood and national context, beats a separate short model per
area. For the speed figure, quantile LightGBM gives a range calibrated to contain the true speed **79.7%** of the
time (target 80%); its mean absolute error is 22.3 Mbps against 26.2 Mbps for "no change".

### 5.5 Town centres (what the app shows)

Scored only on the 292 test forecasts at town centres, the deployed models reach **79.8% / 0.803**, **66.4% / 0.702**
and **94.9% / 0.877** (accuracy / ROC-AUC). Retraining on town centres only (2,774 rows instead of 18,358) did not help
(ROC-AUC 0.794, 0.696, 0.848), so the app keeps the all-area models and reads them at each town's centre.

![The gap between Colombo and distant areas is widening again](figures/city_gap.png)

## 6. Application and deployment

**Application.** A Streamlit web app (`app/streamlit_app.py`, Plotly charts, light and dark themes) with six tabs:

- **Overview:** what the app answers and the national picture at a glance.
- **Map:** each town coloured by its centre's forecast; clicking a town opens its report card and a history chart
  with the ARIMA forecast and 80% band. The *Show* choice switches between download, upload and slowest 20%.
- **Try it yourself:** start from a town's real numbers, enter your own speed-test results, and the saved models
  predict live (with a live ARIMA refit).
- **Priority list:** towns ranked by the chance of being among the slowest 20% next year.
- **Insights:** four national patterns with statistical tests.
- **How it works:** pipeline, all test results, backtest, ablation, calibration and confidence.

Every answer shows a chance and a tested confidence label (High, Medium, Low), and every Mbps figure is labelled an
area average.

**Deployment.** The app is deployed on **Streamlit Community Cloud** from the `main` branch of the public GitHub
repository: https://network-future-prediction-ml-assignment-bandarakkmn.streamlit.app/. It installs only
`app/requirements.txt`, reads precomputed forecasts from `app/data/` and loads the saved models from `models/` for
live predictions.

**Automatic updates (MLOps).** A GitHub Actions workflow (`.github/workflows/retrain.yml`) runs on the 1st of every
month. It downloads the newest version of the Kaggle dataset, stops if nothing changed, otherwise rebuilds the
dataset, retrains, re-evaluates, regenerates the forecasts and merges a pull request; Streamlit then redeploys with the
forecast for one year after the newest quarter.

**Reproducing.** `./run.sh` sets up a virtual environment and starts the app; `./run.sh train` retrains;
`./run.sh all` rebuilds everything from the raw data. Step-by-step commands are in the README, and
`notebooks/walkthrough.ipynb` walks through the whole pipeline.

## 7. Limitations

- **Crowd-sourced data:** tests come from people who chose to run them, so rural areas are under-represented and
  areas with fewer than 20 tests are excluded.
- **Area averages:** figures mix every provider and plan in a 2.4 km square; one home's plan limit still applies.
- **Modest gains over the baseline:** the ensemble's ROC-AUC gain over Logistic Regression is small (though
  significant); upload changes are noisy, so that question is right about 7 times in 10 overall.
- **Fixed horizon:** one year ahead only; 2026 data is partial (Q1 to Q3).
- **Relative label:** an area can improve and still be in the slowest 20% if others improve more.
- **Licence:** the Ookla data is CC BY-NC-SA, so the dataset and app are for non-commercial, educational use.

## 8. Future improvements

- Add tower locations, fibre roll-out plans, population and electricity data to explain *why* areas change.
- Provider-level forecasts if such data becomes public.
- Multiple horizons (one quarter, two years) and probabilistic speed forecasts per town.
- District dashboards and alerts for TRCSL and providers.
- Try newer gradient-boosting/tabular models and conformal prediction for every question.

## 9. References and credits

1. Ookla, *Speedtest by Ookla Global Fixed and Mobile Network Performance Maps*, https://github.com/teamookla/ookla-open-data
   (CC BY-NC-SA 4.0). Based on analysis by Ookla of Speedtest Intelligence data.
2. GeoNames, https://www.geonames.org (CC BY 4.0).
3. geoBoundaries, Runfola et al., https://www.geoboundaries.org (CC BY 4.0).
4. OpenTopoData, SRTM 90 m, https://www.opentopodata.org.
5. Libraries: scikit-learn, LightGBM, CatBoost, Optuna, statsmodels, pandas, NumPy, Streamlit, Plotly.
