"""Classical time-series models fitted to each area's own quarterly series: ARIMA and ETS.

These are the project's time-series models. They complement the machine-learning models, which learn one global
model across all areas. Here every area gets its own model, fitted only to its own past:

    ARIMA(p, 1, q) with drift, on log speed. The order is chosen per area by AIC from
                   (0,1,0), (0,1,1), (1,1,0), (1,1,1). It forecasts 4 quarters (one year) ahead with a prediction
                   standard error, giving a full forecast distribution.
    ETS            exponential smoothing with additive errors and a damped additive trend (statsmodels ETSModel).

From the forecast distribution of log speed (approximately normal), each model answers the same three questions:
    speed_up   P(log speed in a year > log speed now)
    upload_ok  P(log upload in a year >= log(1 + 10 Mbps))
    slowest20  P(next-year speed below the 20th percentile of all areas' forecasts, same network and quarter)
and gives the speed figure (median and 80% interval).

Evaluation uses the same held-out test as src/train.py (forecasts made in 2025 Q2-Q3, checked against 2026), on the
areas with enough history (at least 8 observed quarters), with the deployed ML model scored on exactly the same
areas. Each series uses only quarters up to the forecast quarter t.

Input : data/processed/*.parquet, report/test_predictions.parquet (from train.py)
Output: report/ts_metrics.json, app/data/ts_metrics.json, app/data/ts_forecast.parquet
Usage : python src/time_series.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
ORDERS = ((0, 1, 0), (0, 1, 1), (1, 1, 0), (1, 1, 1))
H = 4               # quarters ahead
MIN_POINTS = 8      # observed quarters needed to fit a model
UPLOAD_OK = np.log1p(10.0)
Z80 = norm.ppf(0.9)


def clean_series(values: np.ndarray) -> np.ndarray:
    """Quarterly log values up to the forecast quarter: drop leading gaps, fill interior gaps linearly."""
    s = pd.Series(values, dtype=float)
    first = s.first_valid_index()
    if first is None:
        return np.array([])
    return s.loc[first:].interpolate(limit_area="inside").to_numpy()


def fit_arima(y: np.ndarray, h: int = H) -> dict:
    """ARIMA(p,1,q) with drift; order chosen by AIC. Returns the h-step path (mean and standard error)."""
    from statsmodels.tsa.arima.model import ARIMA

    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in ORDERS:
            try:
                r = ARIMA(y, order=order, trend="t").fit()
            except Exception:
                continue
            if best is None or r.aic < best[0]:
                best = (r.aic, order, r)
    if best is None:
        return dict(order="", mean=np.full(h, np.nan), se=np.full(h, np.nan))
    f = best[2].get_forecast(h)
    return dict(order=str(best[1]), mean=np.asarray(f.predicted_mean), se=np.asarray(f.se_mean))


def fit_ets(y: np.ndarray, h: int = H) -> dict:
    """Exponential smoothing: additive error, damped additive trend. Returns the h-step mean and standard error."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = ETSModel(pd.Series(y), error="add", trend="add", damped_trend=True).fit(disp=False)
            p = r.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=0.2)
            return dict(mean=p["mean"].to_numpy(), se=((p["pi_upper"] - p["pi_lower"]) / (2 * Z80)).to_numpy())
        except Exception:
            return dict(mean=np.full(h, np.nan), se=np.full(h, np.nan))


def fit_area(down: np.ndarray, up: np.ndarray) -> dict:
    """Fit ARIMA and ETS to one area's download and upload series (log scale)."""
    out = {}
    for name, y in (("down", clean_series(down)), ("up", clean_series(up))):
        if np.isfinite(y).sum() < MIN_POINTS:
            out[name] = None
            continue
        out[name] = dict(arima=fit_arima(y), ets=fit_ets(y), last=float(y[-1]))
    return out


def series_until(allq: pd.DataFrame, rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each (net_type, quadkey, t) row: the area's log download and log upload series for quarters 0..t
    (quarters with fewer than 5 tests are missing)."""
    a = allq[allq["tests"] >= 5]
    key = a["net_type"] + "_" + a["quadkey"]
    T = int(allq["t"].max()) + 1
    wide = {c: a.assign(k=key).pivot_table(index="k", columns="t", values=c).reindex(columns=range(T))
            for c in ("log_down", "log_up")}
    keys = (rows["net_type"] + "_" + rows["quadkey"]).values
    D, U = wide["log_down"].reindex(keys).to_numpy(), wide["log_up"].reindex(keys).to_numpy()
    return [(D[i, :t + 1], U[i, :t + 1]) for i, t in enumerate(rows["t"].values)]


def fit_many(series: list, n_jobs: int = -1) -> list[dict]:
    from joblib import Parallel, delayed

    return Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fit_area)(d, u) for d, u in series)


def to_frame(fits: list[dict], index) -> pd.DataFrame:
    """Flatten fits into columns: {var}_{model}_mean / _se (log scale, h = 4) and the ARIMA order and path."""
    rows = []
    for f in fits:
        r = {}
        for var in ("down", "up"):
            g = f.get(var)
            for m in ("arima", "ets"):
                r[f"{var}_{m}_mean"] = g[m]["mean"][-1] if g else np.nan
                r[f"{var}_{m}_se"] = g[m]["se"][-1] if g else np.nan
            r[f"{var}_last"] = g["last"] if g else np.nan
            if var == "down":
                r["arima_order"] = g["arima"]["order"] if g else ""
                for h in range(H):
                    r[f"arima_path{h + 1}"] = g["arima"]["mean"][h] if g else np.nan
                    r[f"arima_se{h + 1}"] = g["arima"]["se"][h] if g else np.nan
        rows.append(r)
    return pd.DataFrame(rows, index=index)


def cached_fits(allq: pd.DataFrame, rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Fit (or reload) ARIMA and ETS for the given rows; fits are cached because they take several minutes."""
    keys = rows[["net_type", "quadkey", "t"]].reset_index(drop=True)
    if path.exists():
        c = pd.read_parquet(path)
        if len(c) == len(keys) and (c[["net_type", "quadkey", "t"]].values == keys.values).all():
            return c.drop(columns=["net_type", "quadkey", "t"]).set_index(rows.index)
    print(f"fitting ARIMA and ETS to {len(rows)} areas (download and upload series)...", flush=True)
    f = to_frame(fit_many(series_until(allq, rows)), rows.index)
    pd.concat([keys, f.reset_index(drop=True)], axis=1).to_parquet(path, index=False)
    return f


def answers(f: pd.DataFrame, model: str, groups: pd.Series) -> pd.DataFrame:
    """The three answers from a time-series model's forecast distribution (normal on log scale)."""
    m, s = f[f"down_{model}_mean"], f[f"down_{model}_se"].clip(lower=1e-3)
    mu, su = f[f"up_{model}_mean"], f[f"up_{model}_se"].clip(lower=1e-3)
    thr = m.groupby(groups).transform(lambda x: x.quantile(0.2))
    return pd.DataFrame({
        "p_speed_up": 1 - norm.cdf((f["down_last"] - m) / s),
        "p_upload_ok": 1 - norm.cdf((UPLOAD_OK - mu) / su),
        "p_slowest20": norm.cdf((thr - m) / s),
        "speed_q50": np.expm1(m), "speed_q10": np.expm1(m - Z80 * s), "speed_q90": np.expm1(m + Z80 * s),
    }, index=f.index)


def evaluate() -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

    panel = pd.read_parquet(DATA / "network_future_lk.parquet")
    allq = pd.read_parquet(DATA / "areas_all.parquet", columns=["net_type", "quadkey", "t", "tests", "log_down", "log_up"])
    te = panel[panel["t"].isin((25, 26))].reset_index(drop=True)
    tp = pd.read_parquet(ROOT / "report" / "test_predictions.parquet")
    te = te.merge(tp[["net_type", "quadkey", "t"] + [c for c in tp.columns if c.startswith("p_")]],
                  on=["net_type", "quadkey", "t"], how="left")
    f = cached_fits(allq, te, DATA / "ts_test_fits.parquet")
    ok = f[["down_arima_mean", "up_arima_mean", "down_ets_mean", "up_ets_mean"]].notna().all(axis=1)
    groups = te["net_type"] + te["t"].astype(str)
    res = {"n_areas": int(ok.sum()), "n_test": len(te), "orders": f.loc[ok, "arima_order"].value_counts().to_dict(),
           "questions": {}, "speed": {}}
    truth = {"speed_up": te["y_speed_up"], "upload_ok": te["y_upload_ok"], "slowest20": te["y_slowest20"]}
    preds = {m: answers(f, m, groups) for m in ("arima", "ets")}
    for k, y in truth.items():
        y = y[ok].astype(int).values
        rows = {}
        for name, p in (("ARIMA (per area)", preds["arima"][f"p_{k}"][ok]), ("ETS (per area)", preds["ets"][f"p_{k}"][ok]),
                        ("Chosen ML model", te.loc[ok, f"p_{k}"]), ("Logistic Regression (baseline)", te.loc[ok, f"p_{k}_lr"])):
            p = np.asarray(p, dtype=float)
            rows[name] = dict(accuracy=float(accuracy_score(y, p >= .5)), balanced_accuracy=float(balanced_accuracy_score(y, p >= .5)),
                              auc=float(roc_auc_score(y, p)))
        res["questions"][k] = rows
    yt = te.loc[ok, "future_down_mbps"].values
    for name, src in (("ARIMA (per area)", preds["arima"]), ("ETS (per area)", preds["ets"])):
        q50, q10, q90 = src.loc[ok, "speed_q50"].values, src.loc[ok, "speed_q10"].values, src.loc[ok, "speed_q90"].values
        e = np.abs(q50 - yt) / yt
        res["speed"][name] = dict(mae_mbps=float(np.mean(np.abs(q50 - yt))), median_ae_mbps=float(np.median(np.abs(q50 - yt))),
                                  within_25pct=float(np.mean(e <= .25)), range_coverage=float(np.mean((yt >= q10) & (yt <= q90))))
    # the global LightGBM speed model on the same areas (same training setup as src/train.py)
    from train import Models, quantile_models, load
    df, levels = load()
    qm = quantile_models(df[df.t <= 21], levels)
    tef = te.copy()
    tef["log_tests"] = np.log1p(tef["tests"])
    mid = np.expm1(qm[0.5].predict(Models(levels).lgb_frame(tef)))[ok.values]
    e = np.abs(mid - yt) / yt
    res["speed"]["Global LightGBM"] = dict(mae_mbps=float(np.mean(np.abs(mid - yt))), median_ae_mbps=float(np.median(np.abs(mid - yt))),
                                           within_25pct=float(np.mean(e <= .25)))
    nai = te.loc[ok, "down_mbps"].values
    e = np.abs(nai - yt) / yt
    res["speed"]["Naive (no change)"] = dict(mae_mbps=float(np.mean(np.abs(nai - yt))), median_ae_mbps=float(np.median(np.abs(nai - yt))),
                                             within_25pct=float(np.mean(e <= .25)))
    return res


def forecast_current() -> pd.DataFrame:
    """ARIMA and ETS forecasts for every area in the app (latest quarter, 20+ tests)."""
    allq = pd.read_parquet(DATA / "areas_all.parquet", columns=["net_type", "quadkey", "t", "tests", "log_down", "log_up"])
    T = int(allq["t"].max())
    now = allq[(allq["t"] == T) & (allq["tests"] >= 20)].reset_index(drop=True)
    f = cached_fits(allq, now, DATA / f"ts_current_fits_t{T}.parquet")
    a = answers(f, "arima", now["net_type"]).add_prefix("arima_")
    out = pd.concat([now[["net_type", "quadkey"]], f[["arima_order"] + [c for c in f if c.startswith("arima_path") or
                                                                         c.startswith("arima_se")]], a,
                     answers(f, "ets", now["net_type"])[["speed_q50"]].rename(columns={"speed_q50": "ets_speed_q50"})], axis=1)
    return out


def main() -> None:
    res = evaluate()
    for k, rows in res["questions"].items():
        print(k, {n: round(v["auc"], 3) for n, v in rows.items()})
    print("speed", {n: round(v["mae_mbps"], 1) for n, v in res["speed"].items()})
    json.dump(res, open(ROOT / "report" / "ts_metrics.json", "w"), indent=1)
    (ROOT / "app" / "data").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / "app" / "data" / "ts_metrics.json", "w"), indent=1)
    forecast_current().to_parquet(ROOT / "app" / "data" / "ts_forecast.parquet", index=False)
    print("saved report/ts_metrics.json, app/data/ts_metrics.json, app/data/ts_forecast.parquet")


if __name__ == "__main__":
    main()
