"""Make next-year forecasts for every area with reliable recent data and prepare everything the app shows.

Uses the latest quarter in the data (e.g. 2026 Q3) and forecasts the same quarter one year later.
Each area gets the three report-card answers with a confidence band, plus a rough speed range.
Areas are also summarised by their nearest town, so the map can show town points.

Input : data/processed/areas_all.parquet, models/*, report/metrics.json
Output: app/data/areas.parquet     one row per forecast area (with square corners for the map)
        app/data/towns.parquet     one row per town and network type
        app/data/history.parquet   quarterly speed of each forecast area (for the area chart)
        app/data/national.parquet  national quarterly speed per network type
        app/data/meta.json         dates, model names and headline test results
Usage : python src/forecast.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from build_panel import HORIZON, MIN_TESTS
from geo import load_towns, quadkey_bounds
from train import NAMES, quarter_name

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
APP = ROOT / "app" / "data"


def frame(d: pd.DataFrame, feats: dict) -> pd.DataFrame:
    X = d[feats["num"] + feats["cat"]].copy()
    for c in feats["cat"]:
        X[c] = pd.Categorical(X[c], categories=feats["levels"][c])
    return X


def band(p: np.ndarray, feats: dict) -> np.ndarray:
    c = np.maximum(p, 1 - p)
    return np.where(c >= feats["high"], "High", np.where(c >= feats["medium"], "Medium", "Low"))


def main() -> None:
    APP.mkdir(parents=True, exist_ok=True)
    feats = json.load(open(MODELS / "features.json"))
    metrics = json.load(open(ROOT / "report" / "metrics.json"))
    allq = pd.read_parquet(ROOT / "data" / "processed" / "areas_all.parquet")
    allq["log_tests"] = np.log1p(allq["tests"])
    T = int(allq["t"].max())
    now = allq[(allq["t"] == T) & (allq["tests"] >= MIN_TESTS)].copy().reset_index(drop=True)
    X = frame(now, feats)
    print(f"latest quarter {quarter_name(T)}: {len(now)} areas with >= {MIN_TESTS} tests -> forecast for {quarter_name(T + HORIZON)}")

    for key, kind in feats["deployed"].items():
        p = {}
        if kind in ("lgbm", "vote"):
            p["lgbm"] = lgb.Booster(model_file=str(MODELS / f"{key}_lgbm.txt")).predict(X)
        if kind in ("cb", "vote"):
            m = CatBoostClassifier()
            m.load_model(str(MODELS / f"{key}_catboost.cbm"))
            p["cb"] = m.predict_proba(now[feats["num"] + feats["cat"]])[:, 1]
        if kind in ("lr", "vote"):
            p["lr"] = joblib.load(MODELS / f"{key}_lr.joblib").predict_proba(now[feats["num"] + feats["cat"]])[:, 1]
        now[f"p_{key}"] = np.mean(list(p.values()), axis=0)
        now[f"conf_{key}"] = band(now[f"p_{key}"].values, feats)

    widen = {10: -feats["speed_margin"], 50: 0.0, 90: feats["speed_margin"]}  # conformal margin, log scale
    for a in (10, 50, 90):
        now[f"speed_q{a}"] = np.expm1(lgb.Booster(model_file=str(MODELS / f"speed_q{a}.txt")).predict(X) + widen[a])
    # keep the range ordered and around the median
    now["speed_q10"] = np.minimum(now["speed_q10"], now["speed_q50"])
    now["speed_q90"] = np.maximum(now["speed_q90"], now["speed_q50"])

    # "likely to get faster" only when the yes/no model and the speed estimate agree (the app says
    # "about the same" when they disagree), so town counts match the area cards
    now["likely_up"] = (now["p_speed_up"] >= .5) & (now["speed_q50"] > now["down_mbps"])

    b = np.array([quadkey_bounds(q) for q in now["quadkey"]])
    now["west"], now["south"], now["east"], now["north"] = b.T
    keep = ["net_type", "quadkey", "lat", "lon", "west", "south", "east", "north", "district", "province", "town", "town_km",
            "tests", "down_mbps", "up_mbps", "lat_ms", "speed_rank", "speed_q10", "speed_q50", "speed_q90", "likely_up"] + \
           [c for c in now.columns if c.startswith(("p_", "conf_"))]
    areas = now[keep].copy()
    areas.to_parquet(APP / "areas.parquet", index=False)

    # town summaries (per network type and for both together)
    towns = load_towns().set_index("town")
    rows = []
    for net in ("fixed", "mobile", "all"):
        d = areas if net == "all" else areas[areas["net_type"] == net]
        for town, g in d.groupby("town"):
            rows.append(dict(town=town, net_type=net, lat=towns.loc[town, "lat"], lon=towns.loc[town, "lon"],
                             population=int(towns.loc[town, "population"]), district=g["district"].mode().iat[0],
                             areas=len(g), median_km=float(g["town_km"].median()),
                             speed_now=float(g["down_mbps"].median()), speed_next=float(g["speed_q50"].median()),
                             upload_now=float(g["up_mbps"].median()),
                             share_speed_up=float(g["likely_up"].mean()),
                             share_upload_ok=float((g["p_upload_ok"] >= .5).mean()),
                             n_slowest20=int((g["p_slowest20"] >= .5).sum()),
                             mean_p_slowest20=float(g["p_slowest20"].mean())))
    pd.DataFrame(rows).to_parquet(APP / "towns.parquet", index=False)

    keys = areas[["net_type", "quadkey"]]
    hist = allq.merge(keys, on=["net_type", "quadkey"])[["net_type", "quadkey", "t", "down_mbps", "up_mbps", "tests"]]
    hist[hist["tests"] >= 5].to_parquet(APP / "history.parquet", index=False)
    nat = (allq[allq["tests"] >= MIN_TESTS].assign(w=lambda d: d["log_down"] * d["tests"])
           .groupby(["net_type", "t"]).agg(w=("w", "sum"), n=("tests", "sum"), areas=("quadkey", "size")).reset_index())
    nat["down_mbps"] = np.expm1(nat["w"] / nat["n"])
    nat[["net_type", "t", "down_mbps", "areas"]].to_parquet(APP / "national.parquet", index=False)

    head = {}
    for key, m in metrics["questions"].items():
        dep = m["deployed_name"]
        high = next((c for c in m["confidence"] if c["band"] == "High"), None)
        head[key] = dict(title=m["title"], model=dep, accuracy=m["test"][dep]["accuracy"], auc=m["test"][dep]["auc"],
                         rule_accuracy=m["test"]["Simple rule"]["accuracy"], rule=m["rule"],
                         lr_accuracy=m["test"][NAMES["lr"]]["accuracy"], lr_auc=m["test"][NAMES["lr"]]["auc"],
                         majority=m["test"]["majority"]["accuracy"], confidence=m["confidence"],
                         high_accuracy=high["accuracy"] if high else None, high_share=high["share"] if high else None,
                         p_vs_rule=m["significance"]["mcnemar_vs_rule_p"], top_features=m["top_features"],
                         priority=m.get("priority_precision"), bt_wins=m["significance"]["backtest_wins_vs_lr"],
                         bt_blocks=m["significance"]["backtest_blocks"], sign_p=m["significance"]["sign_test_vs_lr_p"],
                         auc_gain_ci=m["significance"]["auc_gain_vs_lr_ci"])
    meta = dict(latest=quarter_name(T), target=quarter_name(T + HORIZON), first=quarter_name(int(allq["t"].min())),
                areas=len(areas), towns=int(areas["town"].nunique()), min_tests=MIN_TESTS,
                questions=head, speed_range=metrics["speed_range"], data=metrics["data"])
    json.dump(meta, open(APP / "meta.json", "w"), indent=1, default=float)
    print(f"saved app/data: {len(areas)} areas, {areas['town'].nunique()} towns")


if __name__ == "__main__":
    main()
