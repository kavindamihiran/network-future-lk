"""Build the Network Future LK dataset.

One row per (network type, area, quarter t). Features describe the area at quarter t; targets describe
the same area one year later (t + 4).

Areas: Ookla's ~600 m tiles are grouped into ~2.4 km squares (zoom-14 quadkeys) with test-weighted averages.
Single tiles are very noisy (a tile's speed often doubles or halves from one quarter to the next just because
different people ran tests), so areas with at least 20 tests give much more reliable numbers.

Time-series features: lags (1, 2, 4 quarters), changes, 4-quarter rolling mean and volatility, 8-quarter trend slope,
exponentially weighted level, and the gap between today and the recent level, all computed from quarters <= t only.

Targets (the three questions the app answers):
    y_speed_up   will the area's download speed be higher one year from now?
    y_upload_ok  will the area's upload speed be at least 10 Mbps one year from now?
                 (enough for HD video calls and working from home)
    y_slowest20  will the area be among the slowest 20% of Sri Lankan areas (same network type) one year from now?
plus future_down_mbps, used for the rough "about X Mbps" forecast.

Input : data/raw/ookla/*.parquet, data/external/*  (collect_ookla.py, collect_context.py)
Output: data/processed/areas_all.parquet          every area-quarter, used for forecasting and the app
        data/processed/network_future_lk.parquet  labelled modelling dataset (also .csv for Kaggle)
"""
from __future__ import annotations

import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from geo import COLOMBO, assign_regions, haversine_km, load_towns, nearest_town, quadkey_to_latlon

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ookla"
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "processed"

AREA_ZOOM = 14      # ~2.4 km squares
MIN_TESTS = 20      # minimum speed tests in an area-quarter, now and one year later
HORIZON = 4         # quarters ahead (one year)
UPLOAD_OK = 10.0    # Mbps
SLOWEST = 0.20      # bottom share of areas


def load_areas() -> pd.DataFrame:
    """Aggregate raw tiles into areas: test-weighted mean of log speeds and latency."""
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(RAW / "*.parquet")))], ignore_index=True)
    df["t"] = (df["year"] - 2019) * 4 + (df["quarter"] - 1)
    w = df["tests"].astype(float)
    df["wl_down"] = np.log1p(df["avg_d_kbps"] / 1000.0) * w
    df["wl_up"] = np.log1p(df["avg_u_kbps"] / 1000.0) * w
    df["w_lat"] = df["avg_lat_ms"].astype(float) * w
    df["area"] = df["quadkey"].str[:AREA_ZOOM]
    g = (df.groupby(["net_type", "area", "year", "quarter", "t"], as_index=False)
           .agg(wl_down=("wl_down", "sum"), wl_up=("wl_up", "sum"), w_lat=("w_lat", "sum"),
                tests=("tests", "sum"), devices=("devices", "sum"), tiles_active=("quadkey", "size")))
    g["down_mbps"] = np.expm1(g["wl_down"] / g["tests"])
    g["up_mbps"] = np.expm1(g["wl_up"] / g["tests"])
    g["lat_ms"] = g["w_lat"] / g["tests"]
    return g.drop(columns=["wl_down", "wl_up", "w_lat"]).rename(columns={"area": "quadkey"})


def add_location(df: pd.DataFrame) -> pd.DataFrame:
    """Static location features per area; drops areas outside Sri Lanka (south India is inside the bounding box)."""
    a = pd.DataFrame({"quadkey": df["quadkey"].unique()})
    a["lat"], a["lon"] = quadkey_to_latlon(a["quadkey"].tolist())
    a["district"], a["province"] = assign_regions(a["lat"].values, a["lon"].values)
    a = a[a["district"] != ""].copy()
    towns = load_towns()
    a["town"], a["town_km"] = nearest_town(a["lat"].values, a["lon"].values, towns)
    a["dist_colombo_km"] = haversine_km(a["lat"].values, a["lon"].values, *COLOMBO)
    big = towns[towns["population"] >= 50_000]
    a["dist_big_town_km"] = nearest_town(a["lat"].values, a["lon"].values, big)[1]
    elev = EXT / "elevation.parquet"
    if elev.exists():
        a = a.assign(qk13=a["quadkey"].str[:13]).merge(pd.read_parquet(elev), on="qk13", how="left").drop(columns="qk13")
    else:
        a["elevation_m"] = np.nan
    return df.merge(a, on="quadkey", how="inner")


def add_neighbourhood(df: pd.DataFrame) -> pd.DataFrame:
    """Speed of the surroundings (~10 km and ~40 km), the national level, and the area's rank."""
    df["log_down"] = np.log1p(df["down_mbps"])
    df["log_up"] = np.log1p(df["up_mbps"])
    for z in (12, 10):
        key = f"qk{z}"
        df[key] = df["quadkey"].str[:z]
        g = (df.assign(wl=df["log_down"] * df["tests"]).groupby(["net_type", "t", key])
               .agg(wl=("wl", "sum"), w=("tests", "sum"), n=("quadkey", "size")).reset_index())
        g[f"near{z}_log_down"] = g["wl"] / g["w"]
        g[f"near{z}_areas"] = g["n"]
        df = df.merge(g[["net_type", "t", key, f"near{z}_log_down", f"near{z}_areas"]], on=["net_type", "t", key], how="left")
        df[f"gap_near{z}"] = df["log_down"] - df[f"near{z}_log_down"]
    nat = (df.assign(wl=df["log_down"] * df["tests"]).groupby(["net_type", "t"])
             .agg(wl=("wl", "sum"), w=("tests", "sum")).reset_index().sort_values(["net_type", "t"]))
    nat["nat_log_down"] = nat["wl"] / nat["w"]
    nat["nat_change_1y"] = nat.groupby("net_type")["nat_log_down"].diff(4)
    nat["nat_change_1q"] = nat.groupby("net_type")["nat_log_down"].diff(1)
    df = df.merge(nat[["net_type", "t", "nat_log_down", "nat_change_1y", "nat_change_1q"]], on=["net_type", "t"], how="left")
    df["gap_national"] = df["log_down"] - df["nat_log_down"]
    # percentile rank of current speed among reliable areas (>= MIN_TESTS) of the same network type and quarter
    ok = df["tests"] >= MIN_TESTS
    df["speed_rank"] = np.nan
    df.loc[ok, "speed_rank"] = df[ok].groupby(["net_type", "t"])["down_mbps"].rank(pct=True)
    return df.drop(columns=["qk12", "qk10"])


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Values of the same area 1, 2 and 4 quarters earlier (NaN when it had no tests then)."""
    cols = ["log_down", "log_up", "lat_ms", "tests", "near12_log_down"]
    base = df[["net_type", "quadkey", "t"] + cols]
    for lag in (1, 2, 4):
        df = df.merge(base.assign(t=base["t"] + lag).rename(columns={c: f"{c}_lag{lag}" for c in cols}),
                      on=["net_type", "quadkey", "t"], how="left")
    df["down_chg_1q"] = df["log_down"] - df["log_down_lag1"]
    df["down_chg_1y"] = df["log_down"] - df["log_down_lag4"]
    df["up_chg_1q"] = df["log_up"] - df["log_up_lag1"]
    df["up_chg_1y"] = df["log_up"] - df["log_up_lag4"]
    df["near12_chg_1y"] = df["near12_log_down"] - df["near12_log_down_lag4"]
    df["lat_chg_1y"] = df["lat_ms"] - df["lat_ms_lag4"]
    df["tests_chg_1y"] = np.log1p(df["tests"]) - np.log1p(df["tests_lag4"])
    df["quarters_seen"] = df["t"] - df.groupby(["net_type", "quadkey"])["t"].transform("min")
    df["n_obs_last4"] = df[["log_down_lag1", "log_down_lag2", "log_down_lag4"]].notna().sum(axis=1)
    return df


def _window_features(A: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Rolling-window statistics of each row's quarterly series (areas x quarters, NaN = no data).

    Every value at column t uses only columns <= t, so nothing from the future leaks in. Series have gaps,
    so the trend slope uses the real quarter index as x and needs at least 4 observed quarters.
    """
    n, T = A.shape
    out = {f"{prefix}_mean4": np.full((n, T), np.nan), f"{prefix}_std4": np.full((n, T), np.nan),
           f"{prefix}_slope8": np.full((n, T), np.nan), f"{prefix}_ewm": np.full((n, T), np.nan)}
    ewm = np.full(n, np.nan)
    for t in range(T):
        w = A[:, max(0, t - 3):t + 1]
        cnt = np.isfinite(w).sum(axis=1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # empty windows give NaN, which is intended
            out[f"{prefix}_mean4"][:, t] = np.where(cnt >= 2, np.nanmean(w, axis=1), np.nan)
            out[f"{prefix}_std4"][:, t] = np.where(cnt >= 3, np.nanstd(w, axis=1), np.nan)
            # least-squares slope over the last 8 quarters (log change per quarter)
            y = A[:, max(0, t - 7):t + 1]
            x = np.arange(max(0, t - 7), t + 1, dtype=float)[None, :].repeat(n, axis=0)
            m = np.isfinite(y)
            k = m.sum(axis=1)
            xm = np.where(m, x, 0).sum(axis=1) / np.maximum(k, 1)
            ym = np.where(m, y, 0).sum(axis=1) / np.maximum(k, 1)
            cov = np.where(m, (x - xm[:, None]) * (np.nan_to_num(y) - ym[:, None]), 0).sum(axis=1)
            var = np.where(m, (x - xm[:, None]) ** 2, 0).sum(axis=1)
            out[f"{prefix}_slope8"][:, t] = np.where((k >= 4) & (var > 0), cov / np.where(var > 0, var, 1), np.nan)
        # exponentially weighted mean (alpha 0.5); carries the last value through quarters without data
        cur = A[:, t]
        has = np.isfinite(cur)
        ewm = np.where(has, np.where(np.isfinite(ewm), 0.5 * cur + 0.5 * ewm, cur), ewm)
        out[f"{prefix}_ewm"][:, t] = ewm
    return out


def add_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """Time-series features from each area's own quarterly series: rolling level and volatility (4 quarters),
    trend slope (8 quarters), exponentially weighted level, and how far today is from the recent level.
    Quarters with fewer than 5 tests are treated as missing because they are too noisy."""
    T = int(df["t"].max()) + 1
    key = df["net_type"] + "_" + df["quadkey"]
    ok = df["tests"] >= 5
    feats = []
    for col, prefix in (("log_down", "down"), ("log_up", "up")):
        wide = (df[ok].assign(k=key[ok]).pivot_table(index="k", columns="t", values=col).reindex(columns=range(T)))
        res = _window_features(wide.to_numpy(), prefix)
        long = pd.DataFrame({name: arr.ravel() for name, arr in res.items()})
        long["k"] = np.repeat(wide.index.values, T)
        long["t"] = np.tile(np.arange(T), len(wide))
        feats.append(long.set_index(["k", "t"]))
    f = pd.concat(feats, axis=1).reset_index()
    df = df.assign(k=key).merge(f, on=["k", "t"], how="left").drop(columns="k")
    df["down_vs_mean4"] = df["log_down"] - df["down_mean4"]
    df["down_vs_ewm"] = df["log_down"] - df["down_ewm"]
    df["up_vs_mean4"] = df["log_up"] - df["up_mean4"]
    return df


def add_other_network(df: pd.DataFrame) -> pd.DataFrame:
    """The other network's speed in the same area (a mobile row gets fixed broadband and vice versa)."""
    o = df[["quadkey", "t", "net_type", "log_down", "log_up"]].copy()
    o["net_type"] = o["net_type"].map({"mobile": "fixed", "fixed": "mobile"})
    df = df.merge(o.rename(columns={"log_down": "other_log_down", "log_up": "other_log_up"}),
                  on=["quadkey", "t", "net_type"], how="left")
    df["gap_other_net"] = df["log_down"] - df["other_log_down"]
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    f = df[["net_type", "quadkey", "t", "down_mbps", "up_mbps", "tests"]].copy()
    f["t"] = f["t"] - HORIZON
    df = df.merge(f.rename(columns={"down_mbps": "future_down_mbps", "up_mbps": "future_up_mbps",
                                    "tests": "future_tests"}), on=["net_type", "quadkey", "t"], how="left")
    labelled = (df["tests"] >= MIN_TESTS) & (df["future_tests"] >= MIN_TESTS)
    df["labelled"] = labelled
    df["y_speed_up"] = np.where(labelled, (df["future_down_mbps"] > df["down_mbps"]).astype(float), np.nan)
    df["y_upload_ok"] = np.where(labelled, (df["future_up_mbps"] >= UPLOAD_OK).astype(float), np.nan)
    # slowest 20% one year later, ranked among the labelled areas of the same network type and quarter
    rank = df[labelled].groupby(["net_type", "t"])["future_down_mbps"].rank(pct=True)
    df["y_slowest20"] = np.nan
    df.loc[labelled, "y_slowest20"] = (rank <= SLOWEST).astype(float)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_areas()
    print("area-quarters in the bounding box:", len(df))
    df = add_location(df)
    print("inside Sri Lanka:", len(df), "| unique areas:", df["quadkey"].nunique())
    df = add_neighbourhood(df)
    df = add_history(df)
    df = add_time_series(df)
    df = add_other_network(df)
    df = add_targets(df)
    df["quarter_of_year"] = df["quarter"]
    df["is_mobile"] = (df["net_type"] == "mobile").astype(int)
    df = df.sort_values(["net_type", "t", "quadkey"]).reset_index(drop=True)
    df.to_parquet(OUT / "areas_all.parquet", index=False)

    panel = df[df["labelled"]].drop(columns="labelled")
    panel.to_parquet(OUT / "network_future_lk.parquet", index=False)
    panel.to_csv(OUT / "network_future_lk.csv", index=False, float_format="%.5g")
    print(f"labelled rows: {len(panel)}, columns: {panel.shape[1]}, quarters t={panel.t.min()}..{panel.t.max()}")
    print(panel[["y_speed_up", "y_upload_ok", "y_slowest20"]].mean().round(3).to_string())
    print(panel.groupby("net_type").size().to_string())


if __name__ == "__main__":
    main()
