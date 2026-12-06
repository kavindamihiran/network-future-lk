# Network Future LK

**A next-year internet report card for 77 towns of Sri Lanka, read at each town's centre**, built from 8 years of public Ookla
speed-test data with classical machine learning and time-series models (CM3720 coursework). No neural networks or
deep learning are used.

- **Live app:** https://network-future-prediction-ml-assignment-bandarakkmn.streamlit.app/
- **Releases:** https://github.com/kavindamihiran/network-future-lk/releases
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/kavindamihiran/network-future-lk
- **Data card:** [data_card.md](data_card.md)
- **Report:** [report/Network_Future_LK_Report.pdf](report/Network_Future_LK_Report.pdf) (source: [report/REPORT.md](report/REPORT.md))
- **Slides:** [report/Network_Future_LK_Slides.pdf](report/Network_Future_LK_Slides.pdf)
- **All 55 features explained:** [docs/features_explained.md](docs/features_explained.md)

## The problem
Speed maps show how the internet is **today**. People and planners have to decide for **next year**:
- a student or remote worker choosing where to live;
- a small business or freelancer choosing a location;
- an internet provider or the regulator (TRCSL) deciding where to upgrade first.

No one tells them what a town's internet will be like a year from now. Sri Lanka's digital divide makes this
matter more:
- Uva, Sabaragamuwa and Central are the slowest provinces.
- Areas within 30 km of Colombo were 1.40× faster than areas 150 km or more away in 2026, up from 1.07× in 2021.

## The solution
The models forecast one year ahead for every ~2.4 km area with reliable data and answer three plain questions. Each
answer has a confidence level that was checked against what really happened. To keep the app simple, **each town is
shown by its centre only**: the ~2.4 km area nearest the town's point (77 towns, for mobile and for fixed broadband).
The table below scores every test area; the town-centre results follow it.

| Question | Who it helps | Deployed model: accuracy (ROC-AUC) | Logistic Regression baseline | Simple rule / always the common answer | Right when "High confidence" |
|---|---|---|---|---|---|
| Will download speed go up? | Households, students | **75.6% (0.777)** | 74.9% (0.764) | 69.5% | 88.8% (36% of areas) |
| Will upload speed go up? | Remote workers, businesses | **70.9% (0.763)** | 70.7% (0.755) | 61.2% | 87.9% (28% of areas) |
| Will the area be among Sri Lanka's slowest 20%? | Internet providers, TRCSL | **84.4% (0.865)** | 84.0% (0.859) | 80.1% | top 100 areas by risk: 89% are right (today's speed alone: 75%) |

The deployed model for all three questions is a **soft voting ensemble** of Logistic Regression, LightGBM and
CatBoost. It was chosen by the rolling backtest from the complex models only.

The upload question is harder than the download one. Upload in an area moves up and down more from one quarter to
the next, so the model is right about 7 times in 10 overall. When it says "High confidence", it is right almost 9
times in 10.

The slowest-20% question needs a note. Only 1 area in 5 is a "yes", so plain accuracy flatters it, and its real
strength is ranking. The app therefore uses it as a ranked **priority list**.

**Town centres (what the app shows).** The same deployed models, scored only on the 292 test forecasts for town
centres (`src/town_centres.py`):

| Question | Accuracy | ROC-AUC |
|---|---|---|
| Will download speed go up? | 79.8% | 0.803 |
| Will upload speed go up? | 66.4% | 0.702 |
| Among the slowest 20%? | 94.9% | 0.877 |

Retraining the same model types on town centres only (2,774 training rows instead of 18,358) did not help: the
centre-only soft voting ensemble scored ROC-AUC 0.794, 0.696 and 0.848. So the app keeps the models trained on every
area, which learn from far more data, and simply reads their forecast at each town's centre.

The app also gives:
- **A rough speed figure:** "about X Mbps, likely A to B", where the range is calibrated to contain the real speed
  80% of the time.
- **A time-series forecast:** an ARIMA model fitted to the town centre's own history (see below).

**App tabs** (large buttons at the top of the page; the app follows the light or dark theme):
- **Overview:** where first-time visitors land. It explains the three questions, shows the national picture at a
  glance (how many towns will get faster, typical speeds now and next year, what that speed is good for) and how to
  read the chances and confidence labels.
- **Map:** each town is one point, coloured by its centre's forecast. Click a town on the map, or pick it in the list,
  for its report card and history chart. The **Show** choice (download, upload or slowest 20%) sets the map colours,
  the hover text and the card's headline numbers, answer and chart.
- **Try it yourself:** start from a town centre's real numbers, enter your own speed-test results, and the trained
  models predict live, including a live ARIMA refit.
- **Priority list:** towns ranked by the chance that their centre is among the slowest 20% next year.
- **Insights:** the four national patterns below, with their statistical tests.
- **How it works:** the develop, test and forecast steps, every model's test results, the backtest, ablation,
  calibration, the time-series comparison and how confidence is shown.

Every predicted number carries a confidence label (High, Medium or Low) taken from how answers like it did in
testing. For the rare slowest-20% outcome, an "at risk" answer shows its precision and a "not at risk" answer shows how
often such answers were missed, because plain accuracy is inflated by the many easy "no"s.

Every Mbps figure in the app is an **area average**: the average of all speed tests in that ~2.4 km area, across
every provider and plan (fibre, ADSL, 4G home). Fast fibre users raise it, so a plan capped at 8 Mbps upload can sit
in an area whose average is 30 Mbps. Your own plan's limit still applies.

## How the models were built
1. **Develop (2019 to 2024).** Train baselines and complex models, tune them, and compare them in a rolling
   backtest: five periods from 2022 Q3 to 2024 Q3. Each period trains only on data from at least 4 quarters earlier,
   so no training label overlaps the evaluated period.
2. **Test (2025, checked against 2026).** The chosen models forecast 3,043 area-quarters they never saw. The forecasts
   were made in 2025 Q2 and Q3 and compared with what really happened one year later.
3. **Forecast (2027).** The chosen models are retrained on all data (2019 to 2026 Q3) and forecast 2027 Q3.

**Models (classical ML only):**
- **Baselines:** a simple rule, Logistic Regression and a single Decision Tree.
- **Complex models:**
  - Random Forest.
  - **LightGBM** and **CatBoost**, tuned with Optuna: 30 and 10 trials per question, scored on time-ordered
    validation periods.
  - **Soft voting ensemble.**
  - **Stacking ensemble:** a meta Logistic Regression trained only on walk-forward out-of-fold predictions.

Training runs automatically on GitHub Actions when the Kaggle dataset gets a new version (see
[Automatic updates](#automatic-updates)), or locally (`./run.sh train`).

**Time-series features** come from each area's own quarterly series, using past quarters only:
- lags of 1, 2 and 4 quarters, and changes;
- a 4-quarter rolling mean and volatility;
- an 8-quarter trend slope;
- an exponentially weighted level;
- the gap from the recent level.

The ablation study on the held-out test shows they add the most:

| Question | This quarter only | + own history (time series) | All 55 features |
|---|---|---|---|
| Download going up (ROC-AUC) | 0.674 | 0.777 | 0.780 |
| Upload going up | 0.695 | 0.768 | 0.760 |
| Slowest 20% | 0.845 | 0.870 | 0.864 |

**Significance.**
- **Against the simple rule:** the deployed models are more accurate (McNemar test p = 4e-11, 7e-21 and 3e-37).
- **Against Logistic Regression:** the ROC-AUC gain's 95% cluster-bootstrap confidence intervals are all above zero:
  [+0.006, +0.020], [+0.001, +0.016] and [+0.002, +0.008].
- **Backtest:** the ensemble beat Logistic Regression in 4, 5 and 5 of the 5 periods.
- **Calibration:** reliability curves and Brier scores are shown in the app.

## Time-series models: ARIMA and ETS
Besides the global ML models, every area also gets its own classical time-series models, fitted only to its own
quarterly log speed (`src/time_series.py`, statsmodels):
- **ARIMA(p,1,q) with drift.** The order is chosen per area by AIC from (0,1,0), (0,1,1), (1,1,0) and (1,1,1);
  (0,1,1) was chosen most often.
- **ETS.** Exponential smoothing with a damped additive trend.

Their 4-quarter-ahead forecast distributions answer the same three questions and give a speed range. They were
compared with the ML ensemble on the same 3,038 test areas with at least 8 quarters of history:

| | ARIMA | ETS | ML ensemble |
|---|---|---|---|
| Download going up (ROC-AUC) | 0.588 | 0.654 | **0.776** |
| Upload going up (ROC-AUC) | 0.597 | 0.649 | **0.763** |
| Slowest 20% (ROC-AUC) | 0.814 | 0.828 | **0.865** |
| Speed figure, median error (Mbps) | 16.0 | 16.3 | **12.3** (global LightGBM) |

Each area has only ~30 short, noisy quarters. A model per area sometimes extrapolates a noisy trend too far, while one
model learned across all areas, with neighbourhood and national context, is more accurate. The app still shows the
ARIMA forecast for every town centre: a purple dashed line with an 80% band on the town chart, and a live refit in
"Try it yourself".

## What the data shows
Each pattern below comes with a statistical test, computed by `src/insights.py`:
1. **Speeds have about tripled since 2019.** Mobile went from 22 to 64 Mbps and fixed broadband from 18 to 49 Mbps,
   both test-weighted (2026 covers Q1 to Q3).
2. **Slow areas catch up.** The slowest 20% of areas grew by a median of 50% the next year, while the fastest 20%
   fell by 7% (Spearman −0.39, p < 0.001).
3. **The city-versus-distant gap is widening again.** The near-Colombo versus 150+ km speed ratio fell from 1.30 in
   2019 to 1.07 in 2021, then rose to 1.40 in 2026 (p < 0.001 in every year).
4. **Provinces differ strongly** (Kruskal-Wallis p = 2e-139). In 2025, Uva had the lowest median at 20 Mbps.

## Automatic updates
The forecast keeps itself up to date from the Kaggle dataset:

1. Build the new data locally (`python src/collect_ookla.py`, then `python src/build_panel.py`) and upload a new
   version of the Kaggle dataset that includes `data/processed/areas_all.parquet`. This is the file the pipeline
   watches; it holds every area-quarter, including the latest quarters that have no label yet.
2. On the 1st of every month at 03:00 UTC, the GitHub Actions workflow `.github/workflows/retrain.yml` runs
   `kaggle/auto_update.sh`. It finds the newest version of the public dataset by number (no Kaggle account or token
   needed) and stops if `areas_all.parquet` has not changed.
3. If it changed, the script rebuilds the labelled dataset, runs `insights`, `train`, `town_centres`, `time_series`
   and `forecast`, and the workflow opens a pull request with the new `models/`, `report/` and `app/data/` and
   merges it straight away. Streamlit redeploys the app with the forecast for one year after the newest quarter;
   nothing needs to be done by hand. The merged pull requests are a record of each update.

To update straight away, run the workflow by hand: Actions → "Retrain on new Kaggle data" → Run workflow (tick
**force** to retrain even when the data has not changed). If a run fails, nothing is merged and the app keeps the
previous forecast.

## Run it yourself
Quick start (Linux or macOS, Python 3.11+):
```bash
./run.sh            # sets up .venv the first time, then opens the app at http://localhost:8501
./run.sh train      # retrain the models and refresh the forecasts (locally)
./run.sh all        # full rebuild: download the data, build the dataset, train, forecast
```

Or step by step:
```bash
pip install -r requirements.txt
python src/collect_ookla.py       # Ookla tiles for Sri Lanka, 2019 Q1 onwards (HTTP range reads)
python src/collect_context.py     # boundaries, towns, elevation
python src/build_panel.py         # areas, time-series features, targets -> data/processed/
python src/insights.py            # national patterns + figures
python src/train.py               # tuning, backtest, test, significance, ablation -> models/, report/metrics.json
python src/town_centres.py        # the models scored on town centres only -> report/centre_metrics.json
python src/time_series.py         # ARIMA and ETS per area -> report/ts_metrics.json, app/data/
python src/forecast.py            # next-year forecasts, one centre per town -> app/data/
streamlit run app/streamlit_app.py
```
The app needs only `app/requirements.txt`. It reads the precomputed forecasts and uses the saved models for live
predictions.

## Repository layout
```
src/collect_ookla.py     download Sri Lanka's Ookla tiles with HTTP range requests
src/collect_context.py   districts/provinces (geoBoundaries), towns (GeoNames), elevation (OpenTopoData)
src/geo.py               quadkeys, distances, region, nearest-town and town-centre lookup
src/build_panel.py       2.4 km areas, 55 model features (incl. time-series windows), three next-year targets
src/train.py             baselines, ensembles, stacking, Optuna tuning, backtest, test, significance, ablation
src/predictor.py         shared prediction code (forecasts and the app's live predictions)
src/time_series.py       ARIMA and ETS per area, evaluation and forecasts
src/town_centres.py      town-centre test results, and a check of models retrained on centres only
src/forecast.py          forecasts for the latest quarter, each town's centre area, app data
src/insights.py          national patterns with statistical tests, report figures
app/streamlit_app.py     the web app (light and dark themes)
app/assets/              the app's logo
kaggle/auto_update.sh    download the newest Kaggle dataset version; retrain and forecast if it changed
.github/workflows/       monthly automatic retraining (retrain.yml)
models/                  saved models and feature list
report/                  metrics, figures, report
```

## Data and credits
| Source | What was used | Link | Downloaded from | Licence |
|---|---|---|---|---|
| Ookla Open Data (Speedtest by Ookla Global Fixed and Mobile Network Performance Maps) | Quarterly speed-test tiles, 2019 Q1 to 2026 Q3 | https://github.com/teamookla/ookla-open-data | https://ookla-open-data.s3.amazonaws.com/parquet/performance | CC BY-NC-SA 4.0 |
| GeoNames, Sri Lanka gazetteer | 79 towns | https://www.geonames.org | https://download.geonames.org/export/dump/LK.zip | CC BY 4.0 |
| geoBoundaries, LKA ADM1/ADM2 | Province and district boundaries | https://www.geoboundaries.org | https://www.geoboundaries.org/api/current/gbOpen/LKA/ | CC BY 4.0 |
| OpenTopoData, SRTM 90 m | Elevation of each cell | https://www.opentopodata.org | https://api.opentopodata.org/v1/srtm90m | Public domain |

Speedtest by Ookla Global Fixed and Mobile Network Performance Maps. Based on analysis by Ookla of Speedtest
Intelligence data. Non-commercial use only.

Published by this project:
- Final dataset: https://www.kaggle.com/datasets/kavindamihiran/network-future-lk
- Training inputs (original coursework run): https://www.kaggle.com/datasets/kavindamihiran/network-future-lk-inputs
- Training notebook (original coursework run): https://www.kaggle.com/code/kavindamihiran/network-future-lk-training
- Live app: https://network-future-prediction-ml-assignment-bandarakkmn.streamlit.app/

Libraries: scikit-learn, LightGBM, CatBoost, Optuna, statsmodels, pandas, Streamlit, Plotly.
