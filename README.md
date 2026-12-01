# Network Future LK

**A next-year internet report card for every ~2.4 km area of Sri Lanka**, built from 8 years of public Ookla
speed-test data with classical machine learning (CM3720 coursework).

- **Live app:** _link added after deployment_
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/kavindamihiran/network-future-lk
- **Data card:** [data_card.md](data_card.md)

## The problem
Speed maps show how the internet is **today**. People and planners have to decide for **next year**:
- a student or remote worker choosing where to live;
- a small business or freelancer choosing a location;
- an internet provider or the regulator (TRCSL) deciding where to upgrade first.

No one tells them what an area's internet will be like a year from now. Sri Lanka's digital divide makes this
matter more:
- Uva, Sabaragamuwa and Central are the slowest provinces.
- Areas within 30 km of Colombo were 1.40× faster than areas 150 km or more away in 2026, up from 1.07× in 2021.

## The solution
For every area with reliable data, the app forecasts one year ahead and answers three plain questions. Each answer
has a confidence level that was checked against what really happened.

| Question | Who it helps | Model | Accuracy | Right when "High confidence" |
|---|---|---|---|---|
| Will download speed go up? | Households, students | Logistic Regression | 74.9% (always "yes": 69.5%) | 87.4% (39% of areas) |
| Will upload be 10 Mbps or more (enough for video calls and working from home)? | Remote workers, businesses | Soft voting ensemble | 79.5% (no change: 75.7%) | 92.6% (56% of areas) |
| Will the area be among Sri Lanka's slowest 20%? | Internet providers, TRCSL | Soft voting ensemble | used as a ranked priority list: 87% of its top 100 areas were right (ranking by today's speed: 75%, random: 20%); ROC-AUC 0.863 | see note below |

Note on the slowest-20% question: only 1 area in 5 is a "yes", so plain accuracy flatters it (84.4% versus 80.1% for
always answering "no"). At the 50% cut-off its balanced accuracy (0.69) is no better than the simple rule's (0.72);
its real strength is ranking, so the app uses it as a priority list.

Each answer also comes with a rough speed figure: "about X Mbps, likely A to B". The range is calibrated to contain
the real speed about 80% of the time (81% in testing).

The map shows **towns as points**: 79 GeoNames towns, 78 of which have at least one forecast area. Pick a town and its areas light up as squares, each with
its own report card. A **priority list** ranks the areas most likely to stay among the slowest 20%. Of its top 100
areas in testing:
- 87% really ended up among the slowest 20%;
- ranking by today's speed alone gives 75%;
- picking at random gives 20%.

## How it was tested
Everything was tested by time, so that nothing from the future leaked into training:

- **Held-out test.**
  - **Training:** data up to 2024 Q2.
  - **Test set:** forecasts made in 2025 Q2 and Q3, checked against what really happened in 2026 Q2 and Q3.
  - **Size:** 3,043 area forecasts the models never saw.
- **Rolling backtest.** Five periods (2022 Q3 to 2024 Q3). Each period trains on data from at least 4 quarters
  earlier, so no training label overlaps the evaluation period.
- **Models.**
  - Simple rule (no ML).
  - Logistic Regression as the baseline.
  - Random Forest.
  - LightGBM and CatBoost, both tuned with Optuna.
  - Soft voting ensemble (Logistic Regression + LightGBM + CatBoost).
  - The deployed model for each question is the one with the best mean backtest ROC-AUC.
- **Significance.**
  - **Against the simple rule:** every deployed model is more accurate (McNemar test: p = 9e-9, 2e-8 and 5e-38).
    For the slowest-20% question this holds for plain accuracy only, not balanced accuracy (see the note above).
  - **Ensemble against Logistic Regression:** for upload and slowest 20%, the ensemble beat it in 5 of 5 backtest
    periods (sign test p = 0.031). The ROC-AUC gain's 95% cluster-bootstrap confidence intervals exclude zero:
    [+0.012, +0.021] and [+0.002, +0.009].
  - **Speed going up:** the complex models were no better than Logistic Regression, so the simpler model is
    deployed.
- **Speed figure.** The middle estimate has a mean absolute error of 22.2 Mbps; assuming no change gives 26.2 Mbps.
  It is within 25% of the real speed for only 39% of areas, so the app shows it as a rough figure with a range.

## What the data shows
Each pattern below comes with a statistical test, computed by `src/insights.py`:
1. **Speeds have about tripled since 2019.** Typical mobile download speed went from 22 to 64 Mbps and fixed
   broadband from 18 to 49 Mbps, both test-weighted (2026 covers Q1 to Q3).
2. **Slow areas catch up.** The slowest 20% of areas grew by a median of 50% the next year, while the fastest 20%
   fell by 7% (Spearman −0.39, p < 0.001, 25,387 area-years).
3. **The city-versus-distant gap is widening again.** The near-Colombo versus 150+ km speed ratio fell from 1.30 in
   2019 to 1.07 in 2021, then rose to 1.40 in 2026. Distance from Colombo is linked to lower speed in every year
   (p < 0.001).
4. **Provinces differ strongly** (Kruskal-Wallis p = 2e-139). In 2025, Uva had the lowest median at 20 Mbps and
   Northern the highest at 37 Mbps.

## Run it yourself
Quick start (Linux or macOS, Python 3.11+):
```bash
./run.sh            # sets up .venv the first time, then opens the app at http://localhost:8501
./run.sh train      # retrain the models and refresh the forecasts
./run.sh all        # full rebuild: download the data, build the dataset, train, forecast
./run.sh help       # all commands
```

Or step by step:
```bash
python3.14 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.14
pip install -r requirements.txt

python src/collect_ookla.py       # Ookla tiles for Sri Lanka, 2019 Q1 onwards (range reads, ~1 GB transferred)
python src/collect_context.py     # boundaries, towns, elevation
python src/build_panel.py         # areas, features, targets -> data/processed/
python src/insights.py            # national patterns + figures
python src/train.py               # tuning, backtest, test, significance -> models/, report/metrics.json
python src/forecast.py            # next-year forecasts -> app/data/
streamlit run app/streamlit_app.py
```
The app only reads the precomputed files in `app/data/`, so deploying it needs only `app/requirements.txt`.

## Repository layout
```
src/collect_ookla.py     download Sri Lanka's Ookla tiles with HTTP range requests
src/collect_context.py   districts/provinces (geoBoundaries), towns (GeoNames), elevation (OpenTopoData)
src/geo.py               quadkeys, distances, region and nearest-town lookup
src/build_panel.py       2.4 km areas, 43 model features, three next-year targets
src/train.py             models, Optuna tuning, rolling backtest, held-out test, significance, confidence
src/forecast.py          forecasts for the latest quarter, town summaries, app data
src/insights.py          national patterns with statistical tests, report figures
app/streamlit_app.py     the web app
data/external/           boundaries, towns.csv, elevation.parquet
data/processed/          labelled dataset (network_future_lk.parquet)
models/                  saved models and feature list
report/                  metrics.json, figures, report
```

## Data and credits
- Speedtest by Ookla Global Fixed and Mobile Network Performance Maps. Based on analysis by Ookla of Speedtest
  Intelligence data. [Ookla Open Data](https://github.com/teamookla/ookla-open-data), CC BY-NC-SA 4.0.
  Non-commercial use only.
- Towns: [GeoNames](https://www.geonames.org), CC BY 4.0.
- Boundaries: [geoBoundaries](https://www.geoboundaries.org), CC BY 4.0.
- Elevation: SRTM 90 m via [OpenTopoData](https://www.opentopodata.org).
