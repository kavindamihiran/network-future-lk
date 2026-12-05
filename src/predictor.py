"""Feature list and the shared prediction code, used by both src/forecast.py and the app's live input tab,
so precomputed forecasts and live predictions always come from exactly the same models and features.

Needs only numpy, pandas, scikit-learn, lightgbm, catboost and joblib (no training libraries).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    "Snapshot (this quarter)": [
        "log_down", "log_up", "lat_ms", "log_tests", "devices", "tiles_active", "is_mobile", "quarter_of_year"],
    "Own history (time series)": [
        "log_down_lag1", "log_down_lag2", "log_down_lag4", "log_up_lag4", "lat_ms_lag4",
        "down_chg_1q", "down_chg_1y", "up_chg_1q", "up_chg_1y", "lat_chg_1y", "tests_chg_1y",
        "quarters_seen", "n_obs_last4",
        "down_mean4", "down_std4", "down_slope8", "down_ewm", "down_vs_mean4", "down_vs_ewm",
        "up_mean4", "up_std4", "up_slope8", "up_ewm", "up_vs_mean4"],
    "Neighbourhood and national": [
        "near12_log_down", "near12_areas", "gap_near12", "near12_chg_1y", "near10_log_down", "near10_areas",
        "gap_near10", "nat_log_down", "nat_change_1y", "nat_change_1q", "gap_national", "speed_rank",
        "other_log_down", "other_log_up", "gap_other_net"],
    "Location": ["lat", "lon", "dist_colombo_km", "dist_big_town_km", "town_km", "elevation_m", "district", "province"],
}
CAT = ["district", "province"]
NUM = [f for fs in FEATURE_GROUPS.values() for f in fs if f not in CAT]
KEYS = ("speed_up", "upload_up", "slowest20")


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Predictor:
    """Loads the saved models once and predicts the three answers and the speed range for any feature rows."""

    def __init__(self, models_dir: Path):
        # The joblib files are scikit-learn models written by this project's own src/train.py and shipped in the
        # repository's models/ folder; joblib (pickle) must never be used to load model files from other sources.
        import joblib
        import lightgbm as lgb
        from catboost import CatBoostClassifier

        d = Path(models_dir)
        self.f = json.load(open(d / "features.json"))
        self.num, self.cat, self.levels = self.f["num"], self.f["cat"], self.f["levels"]
        self.m = {}
        for k in KEYS:
            cb = CatBoostClassifier()
            cb.load_model(str(d / f"{k}_catboost.cbm"))
            self.m[k] = dict(lgbm=lgb.Booster(model_file=str(d / f"{k}_lgbm.txt")), cb=cb,
                             lr=joblib.load(d / f"{k}_lr.joblib"), stack=joblib.load(d / f"{k}_stack.joblib"))
        self.q = {a: lgb.Booster(model_file=str(d / f"speed_q{a}.txt")) for a in (10, 50, 90)}

    def frame(self, d: pd.DataFrame) -> pd.DataFrame:
        X = d[self.num + self.cat].copy()
        for c in self.cat:
            X[c] = pd.Categorical(X[c], categories=self.levels[c])
        return X

    def band(self, p):
        c = np.maximum(p, 1 - p)
        return np.where(c >= self.f["high"], "High", np.where(c >= self.f["medium"], "Medium", "Low"))

    def predict(self, d: pd.DataFrame) -> pd.DataFrame:
        X, Xc = self.frame(d), d[self.num + self.cat]
        out = pd.DataFrame(index=d.index)
        for k in KEYS:
            m, kind = self.m[k], self.f["deployed"][k]
            p = dict(lgbm=m["lgbm"].predict(X), cb=m["cb"].predict_proba(Xc)[:, 1], lr=m["lr"].predict_proba(Xc)[:, 1])
            if kind == "stack":
                pk = m["stack"].predict_proba(np.column_stack([logit(p["lr"]), logit(p["lgbm"]), logit(p["cb"])]))[:, 1]
            elif kind == "vote":
                pk = (p["lr"] + p["lgbm"] + p["cb"]) / 3
            else:
                pk = p[kind]
            out[f"p_{k}"] = pk
            out[f"conf_{k}"] = self.band(pk)
        margin = self.f["speed_margin"]
        for a, w in ((10, -margin), (50, 0.0), (90, margin)):
            out[f"speed_q{a}"] = np.expm1(self.q[a].predict(X) + w)
        out["speed_q10"] = np.minimum(out["speed_q10"], out["speed_q50"])
        out["speed_q90"] = np.maximum(out["speed_q90"], out["speed_q50"])
        out["likely_up"] = (out["p_speed_up"] >= .5) & (out["speed_q50"] > d["down_mbps"].values)
        return out


# ---------------------------------------------------------------- live inputs -> model features
INPUTS = {  # user-facing input -> how it is read from an area's stored features
    "down_now": lambda r: np.expm1(r["log_down"]),
    "down_3m": lambda r: np.expm1(r["log_down_lag1"]),
    "down_6m": lambda r: np.expm1(r["log_down_lag2"]),
    "down_1y": lambda r: np.expm1(r["log_down_lag4"]),
    "up_now": lambda r: np.expm1(r["log_up"]),
    "up_1y": lambda r: np.expm1(r["log_up_lag4"]),
    "latency_now": lambda r: r["lat_ms"],
    "tests_now": lambda r: np.expm1(r["log_tests"]),
}


def defaults_from_row(row: pd.Series) -> dict:
    """The user-facing input values that describe a stored area (NaN where that history is missing)."""
    return {k: float(f(row)) for k, f in INPUTS.items()}


def _derive(v: dict, row: pd.Series, ref_down: np.ndarray) -> dict:
    """Features that depend on the user inputs, computed from the inputs plus the area's fixed context."""
    ld, l1, l2, l4 = (np.log1p(v[k]) for k in ("down_now", "down_3m", "down_6m", "down_1y"))
    lu, lu4 = np.log1p(v["up_now"]), np.log1p(v["up_1y"])
    l3 = np.nanmean([l2, l4])                       # quarter t-3 is not asked; interpolate it
    pts = np.array([l4, l3, l2, l1, ld])            # quarters t-4 .. t
    x = np.arange(-4, 1, dtype=float)
    m = np.isfinite(pts)
    slope = np.polyfit(x[m], pts[m], 1)[0] if m.sum() >= 3 else np.nan
    win = pts[1:][np.isfinite(pts[1:])]
    e = np.nan
    for y in pts:
        if np.isfinite(y):
            e = y if not np.isfinite(e) else 0.5 * y + 0.5 * e
    up_prev = row["log_up"] - row["up_chg_1q"] if np.isfinite(row.get("up_chg_1q", np.nan)) else np.nan
    return {
        "log_down": ld, "log_down_lag1": l1, "log_down_lag2": l2, "log_down_lag4": l4,
        "log_up": lu, "log_up_lag4": lu4, "lat_ms": v["latency_now"], "log_tests": np.log1p(v["tests_now"]),
        "down_chg_1q": ld - l1, "down_chg_1y": ld - l4, "up_chg_1y": lu - lu4, "up_chg_1q": lu - up_prev,
        "lat_chg_1y": v["latency_now"] - row["lat_ms_lag4"],
        "down_mean4": float(np.mean(win)) if len(win) >= 2 else np.nan,
        "down_std4": float(np.std(win)) if len(win) >= 3 else np.nan,
        "down_slope8": slope, "down_ewm": e,
        "gap_national": ld - row["nat_log_down"], "gap_near12": ld - row["near12_log_down"],
        "gap_near10": ld - row["near10_log_down"], "gap_other_net": ld - row["other_log_down"],
        "speed_rank": float(np.mean(ref_down <= v["down_now"])),
        # upload windows: only the effect of the changed points is known, so these are used as differences only
        # (the newest point's weight in a 4-quarter mean, an alpha 0.5 EWM and an 8-quarter least-squares slope)
        "up_mean4": lu / 4, "up_ewm": 0.5 * lu, "up_slope8": lu * 3.5 / 42 - lu4 * 0.5 / 42,
    }


DELTA_ONLY = {"up_mean4", "up_ewm", "up_slope8"}


def features_from_inputs(row: pd.Series, inputs: dict, ref_down: np.ndarray) -> pd.DataFrame:
    """One model-ready row: the stored area `row`, changed to match the user's `inputs`.

    Changes are applied as differences from the area's own stored values, so unchanged inputs give exactly the
    stored features (and the same prediction as the precomputed forecast). ref_down holds the current download
    speeds of all areas of the same network type, for the speed rank."""
    base = defaults_from_row(row)
    new = {k: (inputs.get(k, base[k]) if inputs.get(k) is not None else base[k]) for k in base}
    out = row.copy()
    if any(not np.isclose(new[k], base[k], equal_nan=True) for k in base):
        d0, d1 = _derive(base, row, ref_down), _derive(new, row, ref_down)
        for k in d1:
            if np.isfinite(d1[k]) and np.isfinite(d0[k]) and np.isfinite(out.get(k, np.nan)):
                out[k] = out[k] + (d1[k] - d0[k])
            elif np.isfinite(d1[k]) and k not in DELTA_ONLY:
                out[k] = d1[k]
        out["down_vs_mean4"] = out["log_down"] - out["down_mean4"]
        out["down_vs_ewm"] = out["log_down"] - out["down_ewm"]
        out["up_vs_mean4"] = out["log_up"] - out["up_mean4"]
        out["down_mbps"] = new["down_now"]
    return out.to_frame().T.infer_objects()
