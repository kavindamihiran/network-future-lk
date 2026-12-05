"""Make next-year forecasts for every area with reliable recent data and prepare everything the app shows.

Uses the latest quarter in the data (e.g. 2026 Q3) and forecasts the same quarter one year later.
Each area gets the three report-card answers with a confidence band, plus a rough speed range.
Each town is represented by its centre area (the area nearest the town's point); the app shows only these.

Input : data/processed/areas_all.parquet, models/*, report/metrics.json, report/centre_metrics.json
Output: app/data/areas.parquet     one row per forecast area
        app/data/towns.parquet     one row per town and network type: the town's centre area
        app/data/history.parquet   quarterly speed of each forecast area (for the town chart)
        app/data/national.parquet  national quarterly speed per network type
        app/data/meta.json         dates, model names and headline test results
Usage : python src/forecast.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_panel import HORIZON, MIN_TESTS
from geo import load_towns, town_centres
from predictor import CAT, NUM, Predictor
from train import NAMES, quarter_name

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
APP = ROOT / "app" / "data"


def main() -> None:
    APP.mkdir(parents=True, exist_ok=True)
    metrics = json.load(open(ROOT / "report" / "metrics.json"))
    allq = pd.read_parquet(ROOT / "data" / "processed" / "areas_all.parquet")
    allq["log_tests"] = np.log1p(allq["tests"])
    T = int(allq["t"].max())
    now = allq[(allq["t"] == T) & (allq["tests"] >= MIN_TESTS)].copy().reset_index(drop=True)
    print(f"latest quarter {quarter_name(T)}: {len(now)} areas with >= {MIN_TESTS} tests -> forecast for {quarter_name(T + HORIZON)}")

    # the same Predictor class is used by the app's live input tab
    pred = Predictor(MODELS).predict(now)
    now = pd.concat([now, pred], axis=1)
    # model features of every current area, so the app can rebuild an area's inputs for live predictions
    now[["net_type", "quadkey", "town", "down_mbps", "up_mbps", "tests"] + [c for c in NUM + CAT if c not in ("tests",)]] \
        .to_parquet(APP / "features_latest.parquet", index=False)

    keep = ["net_type", "quadkey", "lat", "lon", "district", "province", "town", "town_km",
            "tests", "down_mbps", "up_mbps", "lat_ms", "speed_rank", "speed_q10", "speed_q50", "speed_q90", "likely_up"] + \
           [c for c in now.columns if c.startswith(("p_", "conf_"))]
    areas = now[keep].copy()
    areas.to_parquet(APP / "areas.parquet", index=False)

    # one row per town and network: the town's centre area (the area nearest the town's point) stands for the town
    towns = load_towns().set_index("town")
    tc = town_centres(areas).rename(columns={"lat": "area_lat", "lon": "area_lon", "town_km": "centre_km"})
    tc.insert(1, "lat", tc["town"].map(towns["lat"]))
    tc.insert(2, "lon", tc["town"].map(towns["lon"]))
    tc.insert(3, "population", tc["town"].map(towns["population"]).astype(int))
    tc.to_parquet(APP / "towns.parquet", index=False)

    keys = areas[["net_type", "quadkey"]]
    hist = allq.merge(keys, on=["net_type", "quadkey"])[["net_type", "quadkey", "t", "down_mbps", "up_mbps", "tests"]]
    hist[hist["tests"] >= 5].to_parquet(APP / "history.parquet", index=False)
    nat = (allq[allq["tests"] >= MIN_TESTS].assign(w=lambda d: d["log_down"] * d["tests"])
           .groupby(["net_type", "t"]).agg(w=("w", "sum"), n=("tests", "sum"), areas=("quadkey", "size")).reset_index())
    nat["down_mbps"] = np.expm1(nat["w"] / nat["n"])
    nat[["net_type", "t", "down_mbps", "areas"]].to_parquet(APP / "national.parquet", index=False)

    head = {}
    for key, m in metrics["questions"].items():
        m = dict(m)
        dep = m["deployed_name"]
        high = next((c for c in m["confidence"] if c["band"] == "High"), None)
        head[key] = dict(title=m["title"], model=dep, deployed=m["deployed"], accuracy=m["test"][dep]["accuracy"], auc=m["test"][dep]["auc"],
                         rule_accuracy=m["test"]["Simple rule"]["accuracy"], rule=m["rule"],
                         lr_accuracy=m["test"][NAMES["lr"]]["accuracy"], lr_auc=m["test"][NAMES["lr"]]["auc"],
                         majority=m["test"][NAMES["majority"]]["accuracy"], confidence=m["confidence"], outcome=m.get("outcome"),
                         high_accuracy=high["accuracy"] if high else None, high_share=high["share"] if high else None,
                         p_vs_rule=m["significance"]["mcnemar_vs_rule_p"], top_features=m["top_features"],
                         priority=m.get("priority_precision"), bt_wins=m["significance"]["backtest_wins_vs_lr"],
                         bt_blocks=m["significance"]["backtest_blocks"], sign_p=m["significance"]["sign_test_vs_lr_p"],
                         auc_gain_ci=m["significance"]["auc_gain_vs_lr_ci"], test=m["test"], ablation=m["ablation"],
                         reliability=m["reliability"], backtest=m["backtest"], importance_by_group=m["importance_by_group"],
                         stack_weights=m["stack_weights"], tuned=m["tuned"])
    meta = dict(latest=quarter_name(T), target=quarter_name(T + HORIZON), first=quarter_name(int(allq["t"].min())),
                areas=len(areas), towns=int(areas["town"].nunique()), min_tests=MIN_TESTS,
                questions=head, speed=metrics["speed_forecast"], data=metrics["data"],
                centres=json.load(open(ROOT / "report" / "centre_metrics.json")))
    json.dump(meta, open(APP / "meta.json", "w"), indent=1, default=float)
    print(f"saved app/data: {len(areas)} areas, {areas['town'].nunique()} towns")


if __name__ == "__main__":
    main()
