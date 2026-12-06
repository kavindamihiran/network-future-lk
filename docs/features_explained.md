# Network Future LK: the 55 features explained

The model uses **55 features**, in 4 groups (defined in `FEATURE_GROUPS` in `src/predictor.py`).
Each row is **one area (a square of about 2.4 km) in one quarter**, for fixed broadband or mobile.

Speeds are stored as `log(1 + Mbps)`, so a jump from 10 to 20 Mbps counts like a jump from 100 to 200 Mbps.

---

## The main features (most important, by SHAP)

| Question | Top features |
|---|---|
| Download up | `gap_near12`, `quarters_seen`, `down_vs_ewm`, `gap_near10`, `devices`, `speed_rank`, `down_chg_1y` |
| Upload up | `log_up`, `up_vs_mean4`, `is_mobile`, `devices`, `quarters_seen`, `up_chg_1q`, `up_slope8` |
| Slowest 20% | `devices`, `down_mean4`, `speed_rank`, `district`, `gap_national`, `up_mean4`, `log_tests` |

**The common idea:** the models mostly ask "is this area unusually high or low right now, compared with its
neighbours or its own recent level?" Areas far from normal tend to move back toward it (mean reversion).

---

## All 55 features

### 1. Snapshot: this quarter (8)

| Feature | Meaning |
|---|---|
| `log_down` | Download speed now |
| `log_up` | Upload speed now |
| `lat_ms` | Latency (ping) now, in ms |
| `log_tests` | Number of speed tests (log), a sign of how reliable the numbers are |
| `devices` | Number of devices that ran tests, roughly how many users |
| `tiles_active` | How many of the small 600 m tiles inside the area had tests |
| `is_mobile` | 1 = mobile network, 0 = fixed broadband |
| `quarter_of_year` | Q1 to Q4, for seasonal patterns |

### 2. Own history: time series (24)

Built only from this area's past quarters, so nothing from the future leaks in.

**Lags (past values)**

| Feature | Meaning |
|---|---|
| `log_down_lag1`, `log_down_lag2`, `log_down_lag4` | Download speed 1, 2 and 4 quarters ago |
| `log_up_lag4` | Upload speed one year ago |
| `lat_ms_lag4` | Latency one year ago |

**Changes**

| Feature | Meaning |
|---|---|
| `down_chg_1q`, `down_chg_1y` | Download change over the last quarter and the last year |
| `up_chg_1q`, `up_chg_1y` | Upload change over the last quarter and the last year |
| `lat_chg_1y` | Latency change over the last year |
| `tests_chg_1y` | Change in test count over the last year (is usage growing?) |

**History length**

| Feature | Meaning |
|---|---|
| `quarters_seen` | How many quarters since the area first appeared (new or established area) |
| `n_obs_last4` | How many of the last few quarters had data (0 to 3) |

**Rolling statistics (download)**

| Feature | Meaning |
|---|---|
| `down_mean4` | Average over the last 4 quarters |
| `down_std4` | How much it jumps around (volatility) |
| `down_slope8` | Trend over the last 8 quarters (rising or falling) |
| `down_ewm` | Smoothed level with more weight on recent quarters |
| `down_vs_mean4` | Today minus the 4-quarter average |
| `down_vs_ewm` | Today minus the smoothed level |

**Rolling statistics (upload)**

| Feature | Meaning |
|---|---|
| `up_mean4`, `up_std4`, `up_slope8`, `up_ewm` | Same as above, for upload |
| `up_vs_mean4` | Today's upload minus its 4-quarter average |

### 3. Neighbourhood and national (15)

| Feature | Meaning |
|---|---|
| `near12_log_down` | Average download of the surroundings (~10 km square) |
| `near12_areas` | Number of areas in that ~10 km square |
| `gap_near12` | This area minus its ~10 km surroundings (top feature for download) |
| `near12_chg_1y` | How much the surroundings changed in a year |
| `near10_log_down` | Average download of the wider region (~40 km square) |
| `near10_areas` | Number of areas in that ~40 km square |
| `gap_near10` | This area minus the ~40 km region |
| `nat_log_down` | National average download (same network type) |
| `nat_change_1y`, `nat_change_1q` | National change over the last year and the last quarter |
| `gap_national` | This area minus the national average |
| `speed_rank` | Rank among all areas this quarter (0 = slowest, 1 = fastest) |
| `other_log_down`, `other_log_up` | The other network's speed in the same area (mobile rows get fixed, and fixed rows get mobile) |
| `gap_other_net` | This network minus the other network |

### 4. Location (8)

| Feature | Meaning |
|---|---|
| `lat`, `lon` | Position of the area |
| `dist_colombo_km` | Distance to Colombo |
| `dist_big_town_km` | Distance to the nearest town with 50,000 or more people |
| `town_km` | Distance to the nearest town |
| `elevation_m` | Height above sea level (hills can affect signal) |
| `district`, `province` | Administrative region (the only 2 categorical features) |

---

## "Isn't 55 features too many?"

- **Not for this much data.** There are 18,358 training rows for 55 features, about 330 rows per feature.
  LightGBM and CatBoost pick their own splits and are regularised, so weak features are mostly ignored.
- **They come from only 4 raw measurements:** download, upload, latency and test count. Each is viewed now, in
  the past, as a change, as a trend, against the neighbours and against the country.
- **Ablation study** (test ROC-AUC as feature groups are added):

| Features | Count | Download up | Upload up | Slowest 20% |
|---|---|---|---|---|
| Snapshot only | 8 | 0.674 | 0.695 | 0.845 |
| + own history (time series) | 32 | 0.778 | **0.768** | **0.870** |
| + neighbourhood and national | 47 | 0.778 | 0.765 | 0.867 |
| All (+ location) | 55 | **0.780** | 0.761 | 0.864 |

- **The time-series features matter most:** about +0.10 AUC for download. Removing them hurts every question.
- **Neighbourhood and location add little:** within about ±0.007 AUC. A smaller 32-feature model would perform
  about the same.
- **Watch out:** `gap_near12` is the top SHAP feature for download, yet the neighbourhood group adds only about
  0.002 AUC once history is included. The groups overlap, so "important" does not mean "can't be removed".

**Short answer:**
> "We have about 330 training rows per feature, and the tree models are regularised and pick their own splits,
> so 55 is not too many for this data. An ablation study shows the time-series features give the big gain
> (about +0.10 AUC). The neighbourhood and location features add little (within about ±0.007 AUC). We kept them
> because they help the download question slightly and the app uses them to explain forecasts, but a smaller
> 32-feature model would perform about the same."
