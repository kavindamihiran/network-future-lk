# Network Future LK: 5-minute presentation outline

Target: 8 slides, about 35 seconds each, plus a ~90 second live demo.
Guideline coverage (section 4): problem and Sri Lankan relevance, dataset, model and results, deployed app, live demo.

## 1. Title (10 s)
- **Network Future LK**
- A next-year internet report card for 77 Sri Lankan towns, read at each town's centre (~2.4 km area)
- CM3720 Machine Learning, continuous assessment, [name / index number]
- Links: app, Kaggle dataset, GitHub (small, bottom)

## 2. The problem (30 s)
- Speed maps show today's internet. People decide for next year.
- Who decides: students and remote workers choosing where to live, small businesses choosing a location,
  ISPs and TRCSL choosing where to upgrade.
- Sri Lanka's digital divide: areas near Colombo were 1.40x faster than areas 150 km+ away in 2026 (1.07x in 2021).
- Uva, Sabaragamuwa and Central are the slowest provinces.
- Visual: `report/figures/city_gap.png`

## 3. The dataset (35 s)
- Source: Ookla Open Data speed tests, 2019 Q1 to 2026 Q3 (31 quarters, fixed + mobile)
- Plus GeoNames towns, geoBoundaries provinces/districts, SRTM elevation
- 25,387 labelled area-quarters, 1,979 areas in all 25 districts, 79 columns, 55 features
- Published on Kaggle with a data card: kaggle.com/datasets/kavindamihiran/network-future-lk
- Visual: `report/figures/national_trend.png` (speeds about tripled since 2019)

## 4. Three questions, one year ahead (30 s)
- Will download speed go up? (households, students)
- Will upload speed go up? (video calls, remote work)
- Will the area be among Sri Lanka's slowest 20%? (ISPs, TRCSL priority list)
- Features: today's speeds + the area's own time series (lags, rolling mean/volatility, 8-quarter trend, EWM)
  + neighbourhood + location

## 5. Model and tuning (35 s)
- Deployed: **soft voting ensemble** of Logistic Regression + LightGBM + CatBoost
- Also compared: Random Forest, stacking ensemble; per-area ARIMA and ETS
- Baselines: simple rule, Logistic Regression, single Decision Tree
- Tuning: Optuna (30 trials LightGBM, 10 CatBoost per question) on time-ordered validation
- Rolling backtest, 5 periods 2022 Q3 to 2024 Q3, no label leakage; trained on Kaggle
- Why: tabular data, mixed numeric + categorical, small noisy series per area

## 6. Results (40 s)
| Question | Ensemble acc (AUC) | Logistic Reg. | Simple rule |
|---|---|---|---|
| Download going up | 75.6% (0.777) | 74.9% (0.764) | 69.5% |
| Upload going up | 70.9% (0.763) | 70.7% (0.755) | 61.2% |
| Slowest 20% | 84.4% (0.865) | 84.0% (0.859) | 80.1% |
- Held-out test: 3,043 area-quarters forecast in 2025, checked against 2026
- "High confidence" answers right 88.8% / 87.9% of the time; top 100 areas by slowest-20% risk: 89% right
- On town centres (what the app shows): 79.8% / 66.4% / 94.9% accuracy (AUC 0.803 / 0.702 / 0.877);
  retraining on centres only was not better, so the all-area models are kept
- Significant: McNemar p < 1e-6 vs rule; bootstrap AUC gain CI above zero vs LR
- Time-series history added the most (ablation 0.674 -> 0.777 AUC); ML ensemble beat ARIMA (0.588) and ETS (0.654)

## 7. The app + live demo (90 s)
- Streamlit app: network-future-prediction-ml-assignment-bandarakkmn.streamlit.app
- Demo path: Overview (what the app answers, national picture) -> Map -> click a town (e.g. Badulla) -> town-centre report card + history chart with ARIMA forecast
  -> switch Show (download / upload / slowest 20%): map, hover and card follow it
  -> Try it yourself (enter speeds, live prediction) -> Priority list
- Screenshot of the Map tab as the slide visual (backup if Wi-Fi fails)

## 8. Limitations, future work, thanks (30 s)
- Crowd-sourced tests: biased toward areas where people test; small areas are noisy
- Mbps figures are area averages over every provider and plan, not one home's plan
- One-year horizon only; non-commercial licence (Ookla CC BY-NC-SA)
- Future: add ISP tower / population data, monthly updates, district-level dashboards for TRCSL
- Links: GitHub, Kaggle dataset, live app. Thank you / questions
