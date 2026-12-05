# Data card: Network Future LK

## Summary
**Network Future LK** is a quarterly panel of internet performance for small areas of Sri Lanka, built for forecasting
one year ahead. Each row is one area of about 2.4 km × 2.4 km, for one network type (fixed broadband or mobile), in
one quarter. It holds:
- what the area's internet looked like that quarter: download, upload, latency and the number of tests;
- its recent history, its neighbourhood and its location;
- three yes/no outcomes measured **one year later**.

| | |
|---|---|
| Rows | 25,387 labelled area-quarters (fixed broadband 14,911, mobile 10,476) |
| Columns | 79: identifiers, the 55 model features (53 numeric plus district and province), 3 targets and future values |
| Areas | 1,979 distinct ~2.4 km squares (2,869 square and network pairs) in all 25 districts, linked to 79 towns |
| Time span | Features from 2019 Q1 to 2025 Q3; outcomes up to 2026 Q3 |
| Unlabelled forecast rows | Latest quarter (2026 Q3), 2,628 areas with 20+ tests. The app shows each town by its centre: the area nearest the town's point (77 towns per network type) |
| Files | `network_future_lk.csv` (labelled rows, also `data/processed/network_future_lk.parquet`); `areas_all.parquet` (every area-quarter, including the unlabelled latest quarters used for the forecast); `towns.csv`. On Kaggle as `kavindamihiran/network-future-lk`; a new version that changes `areas_all.parquet` retrains the models and refreshes the app's forecast automatically |

## Why it was built
Public speed maps show how the internet is today. Families, students, remote workers, small businesses, internet
providers and the regulator (TRCSL) need to decide for next year. This dataset turns 8 years of crowd-sourced speed
tests into a supervised learning problem: given an area today, what will its internet look like one year from now?

## Sources and licences
| Source | What was used | Licence |
|---|---|---|
| [Ookla Open Data](https://github.com/teamookla/ookla-open-data), "Speedtest by Ookla Global Fixed and Mobile Network Performance Maps" | Quarterly performance tiles (~600 m), 2019 Q1 to 2026 Q3: average download, upload, latency, tests, devices | CC BY-NC-SA 4.0 |
| [GeoNames](https://www.geonames.org) Sri Lanka gazetteer | 79 towns (population 1,000+ plus all district capitals) | CC BY 4.0 |
| [geoBoundaries](https://www.geoboundaries.org) LKA ADM1/ADM2 | Province and district boundaries | CC BY 4.0 |
| [OpenTopoData](https://www.opentopodata.org), SRTM 90 m | Elevation of each ~4.9 km cell | Public domain (SRTM) |

Because the Ookla data is non-commercial (NC), this dataset and app are for non-commercial, educational use. Credit:
"Speedtest by Ookla Global Fixed and Mobile Network Performance Maps. Based on analysis by Ookla of Speedtest
Intelligence data."

## How it was made
1. **Collection** (`src/collect_ookla.py`): each quarterly global file is 150-330 MB. HTTP range requests read only
   the parquet row groups whose quadkeys cover Sri Lanka's bounding box (79.4-82.0 E, 5.85-9.95 N). There are 62 files
   (31 quarters × 2 network types).
2. **Areas** (`src/build_panel.py`): the ~600 m tiles are grouped into zoom-14 quadkeys (~2.4 km). Values are averaged
   and weighted by test count; speeds are averaged on a log scale. A single tile often doubles or halves from one
   quarter to the next just because different people tested, so grouping makes the numbers far more stable.
3. **Location**: each area's centre gets:
   - a district and province from the geoBoundaries polygons, with a 3 km buffer for coastal squares; squares
     outside Sri Lanka are dropped;
   - its nearest town and the distance to it;
   - its distance to Colombo and to the nearest large town;
   - its elevation.
4. **Features at quarter t** (only information available at t):
   - **Now:** log download and upload, latency, tests, devices, active tiles, network type, quarter of year.
   - **History (time series):** values 1, 2 and 4 quarters earlier; 1-quarter and 1-year changes in download,
     upload, latency and test count; how long the area has been observed. For download and upload, rolling-window
     features from the area's own series:
     - the 4-quarter rolling mean and standard deviation (level and volatility);
     - the 8-quarter least-squares trend slope;
     - an exponentially weighted mean (alpha 0.5);
     - how far today's value is from the recent level.

     Every window uses only quarters up to t. Quarters with fewer than 5 tests count as missing, and the slope uses
     the real quarter index, because series have gaps.
   - **Neighbourhood:** average speed within ~10 km and ~40 km, and the area's gap to them; national level and
     1-year and 1-quarter national change; the area's speed rank among all reliable areas; the other network's speed in the same
     square.
   - **Location:** latitude, longitude, district, province, distances, elevation.
5. **Targets at t + 4 (one year later)**, for the same area and network:
   - `y_speed_up`: is the download speed higher than at t? (yes: 64.9%)
   - `y_upload_up`: is the upload speed higher than at t? (yes: 62.1%)
   - `y_slowest20`: is the area among the slowest 20% of labelled areas of the same network type in that quarter?
     (yes: 19.9%)
   - The future download, upload and test values are also kept. Use them for analysis only, never as features.
6. **Reliability filter**: a row is labelled only if the area had **at least 20 tests both at t and at t + 4**.

## Using it correctly
- **Split by time, never at random.** Rows of the same area in nearby quarters are strongly related. The project trains
  on quarters up to 2024 Q2 and tests on 2025 Q2-Q3, with a 4-quarter gap so that no training label overlaps the test
  period. It also uses a rolling backtest.
- **Leakage:** every column starting with `future_` or `y_` describes the future. All other columns use only data
  available at quarter t.
- **Missing values:**
  - History columns are empty when the area had no tests in that earlier quarter (~9% for 1-year lags).
  - `other_*` columns are empty when the other network was not measured in that square.
  - LightGBM and CatBoost handle these gaps directly; Logistic Regression uses median imputation with missing flags.

## Known limitations and biases
- **Who tests:** Ookla data comes from people who chose to run a speed test. Busy towns are measured far better than
  quiet rural areas, and an area's average depends on who tested that quarter. Rural Sri Lanka is under-represented,
  and areas with fewer than 20 tests are excluded entirely.
- **Not one home or one provider:** values describe typical performance across all providers and devices in a
  2.4 km square.
- **Growing coverage:** 2019 has the fewest reliable areas (1,400 rows), rising to 2,100 in 2020 and 3,600 in 2021,
  then 4,300-5,000 a year from 2022.
- **2026 is partial:** only Q1 to Q3 were published when the data was collected (1 December 2026).
- **Slowest-20% label is relative:** an area can get faster and still be in the slowest 20% if others improve more.

## Ethics and privacy
- **Personal data:** none. Ookla publishes tile-level aggregates only, never individual tests or devices.
- **Neighbourhood labels:** areas may be labelled "slow" or "at risk". These labels describe measured network
  performance, not the people who live there.
- **Possible misuse:** the forecasts must not be used to justify excluding areas from investment. The intended use is
  the opposite: finding areas that need upgrades first.

## Maintenance
Re-running the scripts in `src/` (`collect_ookla.py`, `collect_context.py`, `build_panel.py`) rebuilds the dataset and
adds new quarters as Ookla publishes them.
