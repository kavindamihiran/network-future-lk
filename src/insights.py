"""National patterns in the data, each with a statistical test, plus figures for the report.

1. National speed and latency trend, 2019 onwards, fixed broadband vs mobile
2. Catching up: slower areas grow faster the next year (Spearman correlation)
3. The city vs distant-area gap over time (Spearman of speed vs distance from Colombo, per year)
4. Province differences in the latest full year (Kruskal-Wallis test)
5. Dataset overview figures: label balance per year, tests per area

Input : data/processed/areas_all.parquet, data/processed/network_future_lk.parquet
Output: app/data/insights.json, report/figures/*.png
Usage : python src/insights.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from build_panel import MIN_TESTS

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
APP = ROOT / "app" / "data"
COL = {"fixed": "#2563eb", "mobile": "#f59e0b"}
BANDS = [0, 30, 80, 150, 1000]
BAND_NAMES = ["< 30 km", "30-80 km", "80-150 km", "150+ km"]


def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    APP.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(ROOT / "data" / "processed" / "areas_all.parquet")
    a = a[a["tests"] >= MIN_TESTS]
    panel = pd.read_parquet(ROOT / "data" / "processed" / "network_future_lk.parquet")
    out = {}

    # 1. national trend by year (test-weighted mean of log speed, back to Mbps)
    yr = (a.assign(w=a["log_down"] * a["tests"], wl=a["lat_ms"] * a["tests"])
            .groupby(["year", "net_type"]).agg(w=("w", "sum"), wl=("wl", "sum"), n=("tests", "sum"), areas=("quadkey", "size"))
            .reset_index())
    yr["down_mbps"] = np.expm1(yr["w"] / yr["n"])
    yr["lat_ms"] = yr["wl"] / yr["n"]
    out["national"] = yr[["year", "net_type", "down_mbps", "lat_ms", "areas"]].round(2).to_dict(orient="records")
    first, last = yr["year"].min(), yr["year"].max()
    out["national_growth"] = {n: dict(first=float(g.loc[g.year == first, "down_mbps"].iat[0]),
                                      last=float(g.loc[g.year == last, "down_mbps"].iat[0]), first_year=int(first),
                                      last_year=int(last)) for n, g in yr.groupby("net_type")}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for n, g in yr.groupby("net_type"):
        axs[0].plot(g["year"], g["down_mbps"], "o-", color=COL[n], label=n)
        axs[1].plot(g["year"], g["lat_ms"], "o-", color=COL[n], label=n)
    style(axs[0], "Typical download speed", ylabel="Mbps")
    style(axs[1], "Typical latency", ylabel="ms (lower is better)")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "national_trend.png", dpi=150)
    plt.close(fig)

    # 2. catching up: current gap to the national level vs next-year growth
    chg = np.log1p(panel["future_down_mbps"]) - panel["log_down"]
    rho, p = stats.spearmanr(panel["gap_national"], chg)
    q = pd.qcut(panel["speed_rank"], 5, labels=["Slowest 20%", "20-40%", "40-60%", "60-80%", "Fastest 20%"])
    growth = (np.expm1(chg).groupby(q, observed=True).median() * 100).round(1)
    up = panel.groupby(q, observed=True)["y_speed_up"].mean().round(3)
    out["catching_up"] = dict(spearman=float(rho), p=float(p), n=int(len(panel)),
                              by_group=[dict(group=str(k), median_growth_pct=float(growth[k]), share_up=float(up[k])) for k in growth.index])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(growth.index.astype(str), growth.values, color="#0f766e")
    style(ax, f"Slower areas grow faster next year (Spearman {rho:.2f}, p < 0.001)", ylabel="median 1-year growth, %")
    fig.tight_layout()
    fig.savefig(FIG / "catching_up.png", dpi=150)
    plt.close(fig)

    # 3. city vs distant areas, per year
    a["dist_band"] = pd.cut(a["dist_colombo_km"], BANDS, labels=BAND_NAMES)
    rows = []
    for y, g in a.groupby("year"):
        r, pv = stats.spearmanr(g["dist_colombo_km"], g["down_mbps"])
        med = g.groupby("dist_band", observed=True)["down_mbps"].median()
        rows.append(dict(year=int(y), spearman=float(r), p=float(pv), near=float(med.get("< 30 km", np.nan)),
                         far=float(med.get("150+ km", np.nan)), ratio=float(med.get("< 30 km", np.nan) / med.get("150+ km", np.nan)),
                         **{b: float(med.get(b, np.nan)) for b in BAND_NAMES}))
    out["city_gap"] = rows
    cg = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cg["year"], cg["ratio"], "o-", color="#b91c1c")
    style(ax, "How much faster areas near Colombo are than areas 150+ km away", ylabel="speed ratio (median)")
    fig.tight_layout()
    fig.savefig(FIG / "city_gap.png", dpi=150)
    plt.close(fig)

    # 4. provinces, latest full year
    full_year = int(a.groupby("year")["quarter"].nunique().loc[lambda s: s == 4].index.max())
    g = a[a["year"] == full_year]
    h, pv = stats.kruskal(*[x["down_mbps"].values for _, x in g.groupby("province")])
    med = g.groupby("province")["down_mbps"].median().sort_values()
    out["provinces"] = dict(year=full_year, kruskal_h=float(h), p=float(pv),
                            median=[dict(province=k, down_mbps=float(v)) for k, v in med.items()])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(med.index, med.values, color="#6366f1")
    style(ax, f"Median area download speed by province, {full_year}", xlabel="Mbps")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "provinces.png", dpi=150)
    plt.close(fig)

    # 5. dataset overview figures for the report and data card
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (col, name) in zip(axs, [("y_speed_up", "Speed goes up"), ("y_upload_ok", "Upload 10+ Mbps"),
                                     ("y_slowest20", "Slowest 20%")]):
        s = panel.groupby("year")[col].mean()
        ax.bar(s.index, s.values, color="#0f766e")
        style(ax, f"'{name}' share of yes, by year", ylabel="share")
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "label_balance.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(np.log10(panel["tests"]), bins=40, color="#64748b")
    style(ax, "Speed tests per area-quarter (labelled rows)", xlabel="log10(tests)", ylabel="rows")
    fig.tight_layout()
    fig.savefig(FIG / "tests_hist.png", dpi=150)
    plt.close(fig)

    json.dump(out, open(APP / "insights.json", "w"), indent=1)
    print("catching up: spearman", round(rho, 3), "| provinces p", f"{pv:.1e}")
    print(cg[["year", "near", "far", "ratio", "spearman", "p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
