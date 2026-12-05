"""Train, compare and evaluate the models for the three next-year questions and the speed forecast.

Questions (binary classification, one year = 4 quarters ahead):
    speed_up   will download speed be higher?
    upload_up  will upload speed be higher?
    slowest20  will the area be among the slowest 20% of Sri Lankan areas?

Models (classical machine learning only, no neural networks):
    baselines   simple rule (no ML), Logistic Regression, a single Decision Tree
    complex     Random Forest, LightGBM and CatBoost (both tuned with Optuna), soft voting ensemble,
                stacking ensemble (meta Logistic Regression trained on walk-forward out-of-fold predictions)
The deployed model is chosen only among the complex models (LightGBM, CatBoost, voting, stacking), by mean
ROC-AUC in the rolling backtest. Simple models are used as baselines only.

Time-series validation (nothing from the future leaks into training):
    walk-forward blocks   for s = 8, 10, ..., 22: train on quarters <= s-4, predict quarters s and s+1.
                          The 4-quarter gap ("purge") means no training label overlaps the predicted period.
                          Blocks s >= 14 form the rolling backtest; all blocks give out-of-fold predictions
                          for the stacking meta-model (trained, for each block, only on rows with t <= s-4).
    held-out test         base models trained on t <= 21 (labels up to 2025 Q2), meta-model on out-of-fold rows
                          with t <= 21; tested on t = 25, 26 (forecasts made in 2025 Q2-Q3, checked against 2026).

Also: feature-group ablation (what the time-series features add), calibration (Brier score, reliability curve),
significance tests, and for the speed figure a comparison of the global LightGBM with classical time-series
forecasting methods fitted per area (naive, moving average, drift, damped Holt exponential smoothing).

Outputs: models/*, models/features.json, report/metrics.json, report/test_predictions.parquet
Usage  : python src/train.py [--trials-lgbm 30 --trials-cb 10]
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, log_loss,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from predictor import CAT, FEATURE_GROUPS, NUM, logit

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORT = ROOT / "report"
SEED = 42

QUESTIONS = {
    "speed_up": dict(target="y_speed_up", title="Will download speed go up?",
                     rule="Always yes (speeds usually rise)", rule_score=lambda d: pd.Series(0.0, index=d.index)),
    "upload_up": dict(target="y_upload_up", title="Will upload speed go up?",
                      rule="Always yes (upload usually rises)", rule_score=lambda d: pd.Series(0.0, index=d.index)),
    "slowest20": dict(target="y_slowest20", title="Will the area be in the slowest 20%?",
                      rule="Area stays as slow as it is now", rule_score=lambda d: -d["speed_rank"]),
}
TRAIN_END, TEST_T = 21, (25, 26)
BLOCKS = (8, 10, 12, 14, 16, 18, 20, 22)
BACKTEST = (14, 16, 18, 20, 22)
TUNE_STARTS = (18, 20)
HIGH, MEDIUM = 0.80, 0.65
BASE = ("lr", "dt", "rf", "lgbm", "cb")
COMPLEX = ("lgbm", "cb", "vote", "stack")
NAMES = {"rule": "Simple rule", "majority": "Always the common answer", "lr": "Logistic Regression (baseline)",
         "dt": "Decision Tree (baseline)", "rf": "Random Forest", "lgbm": "LightGBM", "cb": "CatBoost",
         "vote": "Soft voting ensemble", "stack": "Stacking ensemble"}


def quarter_name(t: int) -> str:
    return f"{2019 + t // 4} Q{t % 4 + 1}"


def load():
    df = pd.read_parquet(DATA / "network_future_lk.parquet")
    df["log_tests"] = np.log1p(df["tests"])
    levels = {c: sorted(df[c].unique()) for c in CAT}
    return df, levels


# ---------------------------------------------------------------- models
class Models:
    """Builds and fits the base models on a given feature list; predicts probabilities."""

    def __init__(self, levels, lgb_params=None, cb_params=None, num=NUM, cat=CAT):
        self.levels, self.num, self.cat = levels, list(num), list(cat)
        self.lgb_params = lgb_params or dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50)
        self.cb_params = cb_params or dict(iterations=600, learning_rate=0.05, depth=6)

    def lgb_frame(self, d):
        X = d[self.num + self.cat].copy()
        for c in self.cat:
            X[c] = pd.Categorical(X[c], categories=self.levels[c])
        return X

    def _pre(self, scale):
        num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()) if scale else \
            SimpleImputer(strategy="median", add_indicator=True)
        cat = OneHotEncoder(handle_unknown="ignore", min_frequency=20) if scale else \
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        return ColumnTransformer([("num", num, self.num), ("cat", cat, self.cat)])

    def build(self, kind, lgb_params=None, cb_params=None):
        if kind == "lr":
            return make_pipeline(self._pre(True), LogisticRegression(C=0.5, max_iter=4000))
        if kind == "dt":
            return make_pipeline(self._pre(False), DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED))
        if kind == "rf":
            return make_pipeline(self._pre(False), RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
                                                                          max_features=0.3, n_jobs=-1, random_state=SEED))
        if kind == "lgbm":
            return lgb.LGBMClassifier(**(lgb_params or self.lgb_params), random_state=SEED, verbosity=-1)
        if kind == "cb":
            return CatBoostClassifier(**(cb_params or self.cb_params), random_seed=SEED, verbose=0,
                                      allow_writing_files=False, cat_features=self.cat)

    def X(self, kind, d):
        return self.lgb_frame(d) if kind == "lgbm" else d[self.num + self.cat]

    def fit(self, d, y, kinds=BASE):
        self.m = {k: self.build(k).fit(self.X(k, d), y) for k in kinds}
        return self

    def predict(self, d) -> dict[str, np.ndarray]:
        return {k: m.predict_proba(self.X(k, d))[:, 1] for k, m in self.m.items()}


def stack_features(p: dict) -> np.ndarray:
    return np.column_stack([logit(p["lr"]), logit(p["lgbm"]), logit(p["cb"])])


def fit_meta(oof: pd.DataFrame, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000).fit(stack_features(oof), y)


def add_ensembles(p: dict, meta) -> dict:
    p = dict(p)
    p["vote"] = (p["lr"] + p["lgbm"] + p["cb"]) / 3
    if meta is not None:
        p["stack"] = meta.predict_proba(stack_features(p))[:, 1]
    return p


def rule_predict(q, tr, te):
    """Simple rule: threshold the obvious score; threshold chosen on training data (best balanced accuracy)."""
    s_tr, s_te = q["rule_score"](tr).values, q["rule_score"](te).values
    y = tr[q["target"]].values
    cands = np.unique(np.quantile(s_tr, np.linspace(0.02, 0.98, 97)))
    th = cands[np.argmax([balanced_accuracy_score(y, s_tr >= c) for c in cands])]
    return (s_te >= th).astype(int), s_te


def scores(y, p, pred=None):
    pred = (p >= 0.5).astype(int) if pred is None else pred
    out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               f1=f1_score(y, pred), n=int(len(y)))
    if len(np.unique(p)) > 2:
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        out.update(auc=roc_auc_score(y, p), brier=brier_score_loss(y, pc), log_loss=log_loss(y, pc))
    return out


# ---------------------------------------------------------------- tuning (time-series CV)
def tune(df, levels, target, trials_lgbm, trials_cb):
    blocks = [(df[df.t <= s - 4], df[df.t.isin([s, s + 1])]) for s in TUNE_STARTS]
    M = Models(levels)

    def auc_of(kind, params):
        out = []
        for a, b in blocks:
            m = M.build(kind, **({"lgb_params": params} if kind == "lgbm" else {"cb_params": params}))
            out.append(roc_auc_score(b[target], m.fit(M.X(kind, a), a[target]).predict_proba(M.X(kind, b))[:, 1]))
        return float(np.mean(out))

    def lgb_obj(tr):
        return auc_of("lgbm", dict(
            n_estimators=tr.suggest_int("n_estimators", 150, 900, step=50),
            learning_rate=tr.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=tr.suggest_int("num_leaves", 7, 63), min_child_samples=tr.suggest_int("min_child_samples", 20, 200),
            subsample=tr.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
            colsample_bytree=tr.suggest_float("colsample_bytree", 0.4, 1.0),
            reg_lambda=tr.suggest_float("reg_lambda", 1e-3, 10, log=True)))

    def cb_obj(tr):
        return auc_of("cb", dict(
            iterations=tr.suggest_int("iterations", 300, 1000, step=100),
            learning_rate=tr.suggest_float("learning_rate", 0.02, 0.15, log=True),
            depth=tr.suggest_int("depth", 4, 8), l2_leaf_reg=tr.suggest_float("l2_leaf_reg", 1, 20, log=True)))

    s1 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    s1.optimize(lgb_obj, n_trials=trials_lgbm)
    s2 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    s2.optimize(cb_obj, n_trials=trials_cb)
    return dict(s1.best_params, subsample_freq=1), s2.best_params, dict(
        lgbm_val_auc=s1.best_value, cb_val_auc=s2.best_value, lgbm_trials=trials_lgbm, cb_trials=trials_cb)


# ---------------------------------------------------------------- significance, calibration, explanation
def cluster_bootstrap(te, y, p_a, p_b, n=2000):
    """95% CIs resampling whole areas (an area appears in both test quarters, so rows are not independent)."""
    rng = np.random.default_rng(SEED)
    keys = (te["net_type"] + te["quadkey"]).values
    _, inv = np.unique(keys, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    acc, diff = [], []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        acc.append(np.mean((p_a[idx] >= 0.5) == y[idx]))
        diff.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    return dict(accuracy_ci=np.percentile(acc, [2.5, 97.5]).tolist(), auc_gain_vs_lr_ci=np.percentile(diff, [2.5, 97.5]).tolist())


def mcnemar_p(correct_a, correct_b):
    a_only, b_only = int(np.sum(correct_a & ~correct_b)), int(np.sum(~correct_a & correct_b))
    return float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0


def confidence_table(y, p):
    conf = np.maximum(p, 1 - p)
    band = np.where(conf >= HIGH, "High", np.where(conf >= MEDIUM, "Medium", "Low"))
    rows = []
    for b in ("High", "Medium", "Low"):
        m = band == b
        if m.sum():
            yes, no = m & (p >= 0.5), m & (p < 0.5)
            rows.append(dict(band=b, share=float(m.mean()), accuracy=float(np.mean((p[m] >= 0.5) == y[m])),
                             majority_in_band=float(max(y[m].mean(), 1 - y[m].mean())), n=int(m.sum()),
                             # per answer: how often a "yes" this sure came true (precision), and how often a "no"
                             # this sure turned out to be a yes after all (missed)
                             yes_n=int(yes.sum()), yes_precision=float(y[yes].mean()) if yes.any() else None,
                             no_n=int(no.sum()), no_missed=float(y[no].mean()) if no.any() else None))
    return rows


def outcome_scores(y, p):
    """Precision and recall of the "yes" answers at the 0.5 cut, for questions where "yes" is rare."""
    yes = p >= 0.5
    return dict(base_rate=float(y.mean()), precision=float(y[yes].mean()) if yes.any() else None,
                recall=float(yes[y == 1].mean()) if (y == 1).any() else None,
                specificity=float((~yes)[y == 0].mean()) if (y == 0).any() else None)


def reliability(y, p, bins=10):
    """Calibration curve: in each probability bin, the mean forecast vs how often the event really happened."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [dict(mean_forecast=float(p[idx == b].mean()), observed=float(y[idx == b].mean()), n=int((idx == b).sum()))
            for b in range(bins) if (idx == b).sum() >= 20]


def importance(model: lgb.LGBMClassifier, X: pd.DataFrame, k=12):
    """Mean absolute SHAP value per feature (LightGBM's built-in TreeSHAP contributions)."""
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=X.columns).sort_values(ascending=False)
    group = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    by_group = {g: float(imp[[f for f in fs if f in imp.index]].sum()) for g, fs in FEATURE_GROUPS.items()}
    return [dict(feature=f, group=group.get(f, ""), mean_abs_shap=float(v)) for f, v in imp.head(k).items()], by_group


def ablation(df, levels, target, lp):
    """Held-out test ROC-AUC of LightGBM (tuned parameters) as feature groups are added."""
    tr, te = df[df.t <= TRAIN_END], df[df.t.isin(TEST_T)]
    g = list(FEATURE_GROUPS)
    configs = {
        "Snapshot only": [g[0]],
        "+ own history (time series)": g[:2],
        "+ neighbourhood and national": g[:3],
        "All features (+ location)": g,
        "All except own history": [g[0]] + g[2:],
    }
    out = []
    for name, groups in configs.items():
        feats = [f for gg in groups for f in FEATURE_GROUPS[gg]]
        M = Models(levels, lp, num=[f for f in feats if f not in CAT], cat=[f for f in feats if f in CAT])
        p = M.build("lgbm").fit(M.lgb_frame(tr), tr[target]).predict_proba(M.lgb_frame(te))[:, 1]
        out.append(dict(config=name, features=len(feats), auc=float(roc_auc_score(te[target], p)),
                        accuracy=float(np.mean((p >= .5) == te[target].values))))
    return out


# ---------------------------------------------------------------- speed figure: global ML vs classical time series
def quantile_models(d, levels):
    M = Models(levels)
    y = np.log1p(d["future_down_mbps"])
    return {a: lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=500, learning_rate=0.03, num_leaves=31,
                                 min_child_samples=50, random_state=SEED, verbosity=-1).fit(M.lgb_frame(d), y)
            for a in (0.1, 0.5, 0.9)}


def conformal_margin(models, cal, levels, cover=0.8):
    """Conformalized quantile regression: widen the 10-90% range (log scale) until it covers 80% on calibration data."""
    X = Models(levels).lgb_frame(cal)
    y = np.log1p(cal["future_down_mbps"].values)
    e = np.maximum(models[0.1].predict(X) - y, y - models[0.9].predict(X))
    return float(np.quantile(e, min(1.0, cover * (1 + 1 / len(e)))))


def series_matrix(rows: pd.DataFrame) -> np.ndarray:
    """Each row's own log-speed series for quarters 0..t (quarters with < 5 tests are missing), as an array
    aligned so that column -1 is quarter t. Interior gaps are filled by linear interpolation."""
    allq = pd.read_parquet(DATA / "areas_all.parquet", columns=["net_type", "quadkey", "t", "tests", "log_down"])
    allq = allq[allq["tests"] >= 5]
    wide = allq.assign(k=allq["net_type"] + "_" + allq["quadkey"]).pivot_table(index="k", columns="t", values="log_down")
    wide = wide.reindex(columns=range(int(allq["t"].max()) + 1))
    keys = (rows["net_type"] + "_" + rows["quadkey"]).values
    W = wide.reindex(keys).to_numpy()
    out = np.full((len(rows), int(rows["t"].max()) + 1), np.nan)
    for i, t in enumerate(rows["t"].values):
        s = pd.Series(W[i, :t + 1]).interpolate(limit_area="inside").to_numpy()
        out[i, -len(s):] = s
    return out


def holt_damped(Y: np.ndarray, h: int = 4):
    """Damped-trend Holt exponential smoothing fitted per series (rows of Y, NaN before the series starts).

    Smoothing parameters are chosen for each series separately by grid search on its own one-step-ahead
    errors (a local model per area), then the series is forecast h quarters ahead."""
    grid = [(a, b, ph) for a in (0.2, 0.4, 0.6, 0.8) for b in (0.05, 0.1, 0.2, 0.3) for ph in (0.8, 0.9, 0.98)]
    n, T = Y.shape
    best_sse, best_fc = np.full(n, np.inf), np.full(n, np.nan)
    first = np.argmax(np.isfinite(Y), axis=1)
    for a, b, ph in grid:
        level = np.full(n, np.nan)
        trend = np.zeros(n)
        sse = np.zeros(n)
        for t in range(T):
            y = Y[:, t]
            ok = np.isfinite(y)
            start = ok & ~np.isfinite(level)
            level = np.where(start, y, level)
            upd = ok & ~start
            pred = level + ph * trend
            err = np.where(upd, y - pred, 0.0)
            sse += err ** 2
            new_level = np.where(upd, a * y + (1 - a) * pred, level)
            trend = np.where(upd, b * (new_level - level) + (1 - b) * ph * trend, trend)
            level = new_level
        damp = sum(ph ** i for i in range(1, h + 1))
        fc = level + damp * trend
        better = sse < best_sse
        best_sse, best_fc = np.where(better, sse, best_sse), np.where(better, fc, best_fc)
    return best_fc


def speed_forecast(df, levels):
    """Median next-year speed plus an 80% range; compared with classical per-area time-series forecasts."""
    tr, te = df[df.t <= TRAIN_END], df[df.t.isin(TEST_T)]
    margin = conformal_margin(quantile_models(df[df.t <= TRAIN_END - 6], levels), df[df.t.isin([19, 20, 21])], levels)
    qm = quantile_models(tr, levels)
    X = Models(levels).lgb_frame(te)
    lo, mid, hi = (qm[0.1].predict(X) - margin, qm[0.5].predict(X), qm[0.9].predict(X) + margin)
    truth = np.log1p(te["future_down_mbps"].values)

    # classical forecasts from each area's own history
    Y = series_matrix(te)
    recent = np.isfinite(Y[:, -8:]).sum(axis=1)
    nat_growth = float(np.median(np.log1p(tr["future_down_mbps"]) - tr["log_down"]))
    methods = {
        "Naive (no change)": te["log_down"].values,
        "Moving average (4 quarters)": np.nanmean(Y[:, -4:], axis=1),
        "Drift (8-quarter trend)": te["log_down"].values + 4 * te["down_slope8"].fillna(0).values,
        "Naive + typical yearly growth": te["log_down"].values + nat_growth,
        "Damped Holt, fitted per area": holt_damped(Y),
        "Global LightGBM (all areas, all features)": mid,
    }
    subset = recent >= 6  # compare all methods on the same areas: at least 6 of the last 8 quarters observed

    def err(p, m):
        f, t_ = np.expm1(p[m]), np.expm1(truth[m])
        e = np.abs(f - t_) / t_
        return dict(mae_mbps=float(np.mean(np.abs(f - t_))), median_ape=float(np.median(e)),
                    within_25pct=float(np.mean(e <= .25)), within_50pct=float(np.mean(e <= .5)), n=int(m.sum()))
    comp = [dict(method=k, **err(v, subset & np.isfinite(v))) for k, v in methods.items()]
    # paired bootstrap: LightGBM MAE minus the best classical method's MAE
    classical = [c for c in comp if not c["method"].startswith("Global")]
    best = min(classical, key=lambda c: c["mae_mbps"])
    m = subset & np.isfinite(methods[best["method"]])
    d_ = np.abs(np.expm1(mid[m]) - np.expm1(truth[m])) - np.abs(np.expm1(methods[best["method"]][m]) - np.expm1(truth[m]))
    rng = np.random.default_rng(SEED)
    boots = [d_[rng.integers(0, len(d_), len(d_))].mean() for _ in range(2000)]
    return dict(comparison=comp, comparison_subset="areas with at least 6 of the last 8 quarters observed",
                best_classical=best["method"], mae_diff_vs_best_classical=float(d_.mean()),
                mae_diff_ci=np.percentile(boots, [2.5, 97.5]).tolist(),
                model=err(mid, np.ones(len(te), bool)), same_as_now=err(te["log_down"].values, np.ones(len(te), bool)),
                range_coverage=float(np.mean((truth >= lo) & (truth <= hi))), conformal_margin_log=margin,
                range_median_width_ratio=float(np.median(np.expm1(hi) / np.expm1(lo))))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-lgbm", type=int, default=30)
    ap.add_argument("--trials-cb", type=int, default=10)
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)

    df, levels = load()
    tr, te = df[df.t <= TRAIN_END], df[df.t.isin(TEST_T)]
    print(f"labelled rows {len(df)} | features {len(NUM) + len(CAT)} | train t<={TRAIN_END} ({quarter_name(TRAIN_END)}): "
          f"{len(tr)} | test {quarter_name(TEST_T[0])}-{quarter_name(TEST_T[1])}: {len(te)}", flush=True)
    metrics = dict(data=dict(rows=len(df), train_rows=len(tr), test_rows=len(te), features=len(NUM) + len(CAT),
                             feature_groups={g: len(f) for g, f in FEATURE_GROUPS.items()},
                             train_until=quarter_name(TRAIN_END), test_quarters=[quarter_name(t) for t in TEST_T],
                             backtest_blocks=[quarter_name(s) for s in BACKTEST]), questions={})
    test_preds = te[["net_type", "quadkey", "t", "town", "district", "down_mbps", "future_down_mbps"]].copy()
    deployed = {}

    for key, q in QUESTIONS.items():
        target = q["target"]
        print(f"\n=== {key}: {q['title']} (yes rate {df[target].mean():.2f})", flush=True)
        lp, cp, tune_info = tune(df, levels, target, args.trials_lgbm, args.trials_cb)
        print("  tuned:", {k: round(v, 3) for k, v in tune_info.items()}, flush=True)

        # walk-forward: out-of-fold predictions for every block
        oof = []
        for s in BLOCKS:
            a, b = df[df.t <= s - 4], df[df.t.isin([s, s + 1])]
            p = Models(levels, lp, cp).fit(a, a[target]).predict(b)
            oof.append(pd.DataFrame(p, index=b.index).assign(t=b["t"].values, y=b[target].values, s=s))
        oof = pd.concat(oof)

        bt = []
        for s in BACKTEST:
            blk = oof[oof.s == s]
            hist = oof[oof.t <= s - 4]
            meta = fit_meta(hist, hist["y"].values)
            p = add_ensembles({k: blk[k].values for k in BASE}, meta)
            a, b = df[df.t <= s - 4], df.loc[blk.index]
            rp, _ = rule_predict(q, a, b)
            row = {"start": quarter_name(s), "n": len(blk), "rule_acc": float(accuracy_score(blk["y"], rp))}
            for k, v in p.items():
                row[k] = float(roc_auc_score(blk["y"], v))
                row[k + "_acc"] = float(np.mean((v >= .5) == blk["y"].values))
            bt.append(row)
        bt = pd.DataFrame(bt)
        mean_auc = {k: float(bt[k].mean()) for k in list(BASE) + ["vote", "stack"]}
        best = max(COMPLEX, key=lambda k: mean_auc[k])
        print("  backtest mean AUC:", {k: round(v, 3) for k, v in mean_auc.items()}, "-> deploy", best, flush=True)

        # held-out test, built exactly like deployment
        y = te[target].values.astype(int)
        M = Models(levels, lp, cp).fit(tr, tr[target])
        hist = oof[oof.t <= TRAIN_END]
        meta = fit_meta(hist, hist["y"].values)
        p = add_ensembles(M.predict(te), meta)
        rp, rs = rule_predict(q, tr, te)
        table = {"rule": scores(y, rs, rp), "majority": dict(accuracy=float(max(y.mean(), 1 - y.mean())))}
        for k, v in p.items():
            table[k] = scores(y, v)
        pb = p[best]
        corr_best, corr_rule, corr_lr = (pb >= .5) == y, rp == y, (p["lr"] >= .5) == y
        wins = int((bt[best] > bt["lr"]).sum())
        sig = dict(mcnemar_vs_rule_p=mcnemar_p(corr_best, corr_rule), mcnemar_vs_lr_p=mcnemar_p(corr_best, corr_lr),
                   binomial_vs_majority_p=float(binomtest(int(corr_best.sum()), len(y), table["majority"]["accuracy"],
                                                          alternative="greater").pvalue),
                   backtest_wins_vs_lr=wins, backtest_blocks=len(bt),
                   sign_test_vs_lr_p=float(binomtest(wins, len(bt), 0.5, alternative="greater").pvalue),
                   **cluster_bootstrap(te, y, pb, p["lr"]))
        extra = {}
        if key == "slowest20":
            om, orr = np.argsort(-pb), np.argsort(-rs)
            extra["priority_precision"] = {str(k): dict(model=float(y[om[:k]].mean()), rule=float(y[orr[:k]].mean()),
                                                        random=float(y.mean())) for k in (100, 300, 600)}
        imp, imp_groups = importance(M.m["lgbm"], M.lgb_frame(te))
        abl = ablation(df, levels, target, lp)
        print(f"  test AUC: " + " | ".join(f"{k} {table[k]['auc']:.3f}" for k in p) +
              f" | McNemar vs rule p={sig['mcnemar_vs_rule_p']:.2g}", flush=True)
        print("  ablation:", [(a_["config"], round(a_["auc"], 3)) for a_ in abl], flush=True)
        test_preds[f"p_{key}"], test_preds[f"y_{key}"], test_preds[f"p_{key}_lr"] = pb, y, p["lr"]

        # final models on all labelled data; meta-model on all out-of-fold rows plus the test-period predictions
        F = Models(levels, lp, cp).fit(df, df[target], kinds=("lr", "lgbm", "cb"))
        F.m["lgbm"].booster_.save_model(str(MODELS / f"{key}_lgbm.txt"))
        F.m["cb"].save_model(str(MODELS / f"{key}_catboost.cbm"))
        joblib.dump(F.m["lr"], MODELS / f"{key}_lr.joblib")
        allo = pd.concat([oof[["lr", "lgbm", "cb", "y"]],
                          pd.DataFrame({k: p[k] for k in ("lr", "lgbm", "cb")}, index=te.index).assign(y=y)])
        joblib.dump(fit_meta(allo, allo["y"].values), MODELS / f"{key}_stack.joblib")
        deployed[key] = best

        metrics["questions"][key] = dict(
            title=q["title"], rule=q["rule"], yes_rate_test=float(y.mean()), deployed=best, deployed_name=NAMES[best],
            tuned=dict(lgbm=lp, catboost=cp, **tune_info), backtest=bt.round(4).to_dict(orient="records"),
            backtest_mean_auc=mean_auc, test={NAMES[k]: v for k, v in table.items()}, significance=sig,
            confidence=confidence_table(y, pb), outcome=outcome_scores(y, pb), reliability=reliability(y, pb), top_features=imp,
            importance_by_group=imp_groups, ablation=abl,
            stack_weights=dict(zip(["lr", "lgbm", "cb"], fit_meta(allo, allo["y"].values).coef_[0].tolist())), **extra)

    print("\n=== speed figure: global LightGBM vs classical time-series forecasts", flush=True)
    metrics["speed_forecast"] = speed_forecast(df, levels)
    for c in metrics["speed_forecast"]["comparison"]:
        print(f"  {c['method']:45s} MAE {c['mae_mbps']:5.1f} Mbps | within 25% {c['within_25pct']:.3f} | n {c['n']}")
    print("  range coverage", round(metrics["speed_forecast"]["range_coverage"], 3))
    margin = conformal_margin(quantile_models(tr, levels), te, levels)
    for a, m in quantile_models(df, levels).items():
        m.booster_.save_model(str(MODELS / f"speed_q{int(a * 100)}.txt"))

    json.dump(dict(num=NUM, cat=CAT, levels=levels, deployed=deployed, high=HIGH, medium=MEDIUM, speed_margin=margin),
              open(MODELS / "features.json", "w"), indent=1)
    json.dump(metrics, open(REPORT / "metrics.json", "w"), indent=1, default=float)
    test_preds.to_parquet(REPORT / "test_predictions.parquet", index=False)
    print("\nsaved models/, report/metrics.json")


if __name__ == "__main__":
    main()
