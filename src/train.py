"""Train and evaluate the three next-year questions, plus the rough speed forecast.

Questions (binary classification, one year ahead):
    speed_up   will download speed be higher?
    upload_ok  will upload speed be at least 10 Mbps?
    slowest20  will the area be among the slowest 20% of Sri Lankan areas?

Models compared (classical ML only):
    simple rule          the obvious guess without ML (e.g. "upload stays as it is now")
    Logistic Regression  baseline ML model
    Random Forest, LightGBM, CatBoost (LightGBM and CatBoost tuned with Optuna)
    Soft voting ensemble (Logistic Regression + LightGBM + CatBoost)

Honest testing (time-based, nothing from the future leaks into training):
    rolling backtest  train on quarters <= s-4, evaluate on quarters s and s+1, for s = 14, 16, ..., 22
                      (the 4-quarter gap means no training label overlaps the evaluation period)
    held-out test     train on t <= 21 (labels up to 2025 Q2), test on t = 25, 26
                      (forecasts made in 2025 Q2-Q3, checked against what really happened in 2026 Q2-Q3)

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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "network_future_lk.parquet"
MODELS = ROOT / "models"
REPORT = ROOT / "report"
SEED = 42

QUESTIONS = {
    "speed_up": dict(target="y_speed_up", title="Will download speed go up?",
                     rule="Always yes (speeds usually rise)", rule_score=lambda d: pd.Series(0.0, index=d.index)),
    "upload_ok": dict(target="y_upload_ok", title="Will upload be 10 Mbps or more?",
                      rule="Upload stays as it is now", rule_score=lambda d: d["log_up"]),
    "slowest20": dict(target="y_slowest20", title="Will the area be in the slowest 20%?",
                      rule="Area stays as slow as it is now", rule_score=lambda d: -d["speed_rank"]),
}
CAT = ["district", "province"]
NUM = [
    # the area now
    "log_down", "log_up", "lat_ms", "log_tests", "devices", "tiles_active", "is_mobile", "quarter_of_year",
    # its recent history
    "log_down_lag1", "log_down_lag2", "log_down_lag4", "log_up_lag4", "lat_ms_lag4", "down_chg_1q", "down_chg_1y",
    "up_chg_1q", "up_chg_1y", "lat_chg_1y", "tests_chg_1y", "quarters_seen", "n_obs_last4",
    # neighbourhood and the whole country
    "near12_log_down", "near12_areas", "gap_near12", "near12_chg_1y", "near10_log_down", "near10_areas", "gap_near10",
    "nat_log_down", "nat_change_1y", "gap_national", "speed_rank", "other_log_down", "other_log_up", "gap_other_net",
    # location
    "lat", "lon", "dist_colombo_km", "dist_big_town_km", "town_km", "elevation_m",
]
TRAIN_END, TEST_T = 21, (25, 26)
BACKTEST_STARTS = (14, 16, 18, 20, 22)
TUNE_STARTS = (18, 20)
HIGH, MEDIUM = 0.80, 0.65   # confidence bands on max(p, 1-p)


def quarter_name(t: int) -> str:
    return f"{2019 + t // 4} Q{t % 4 + 1}"


def load():
    df = pd.read_parquet(DATA)
    df["log_tests"] = np.log1p(df["tests"])
    levels = {c: sorted(df[c].unique()) for c in CAT}
    return df, levels


# ---------------------------------------------------------------- models
class Models:
    """Builds, fits and predicts all model types on a given training frame."""

    def __init__(self, levels, lgb_params=None, cb_params=None):
        self.levels = levels
        self.lgb_params = lgb_params or dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50)
        self.cb_params = cb_params or dict(iterations=600, learning_rate=0.05, depth=6)

    def lgb_frame(self, d):
        X = d[NUM + CAT].copy()
        for c in CAT:
            X[c] = pd.Categorical(X[c], categories=self.levels[c])
        return X

    def lr(self):
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT)])
        return make_pipeline(pre, LogisticRegression(C=0.5, max_iter=4000))

    def rf(self):
        pre = ColumnTransformer([("num", "passthrough", NUM),
                                 ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
        return make_pipeline(pre, RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features=0.3,
                                                         n_jobs=-1, random_state=SEED))

    def lgbm(self, params=None):
        return lgb.LGBMClassifier(**(params or self.lgb_params), random_state=SEED, verbosity=-1)

    def cb(self, params=None):
        return CatBoostClassifier(**(params or self.cb_params), random_seed=SEED, verbose=0,
                                  allow_writing_files=False, cat_features=CAT)

    def fit(self, d, y, which=("lr", "rf", "lgbm", "cb")):
        self.m = {}
        if "lr" in which:
            self.m["lr"] = self.lr().fit(d[NUM + CAT], y)
        if "rf" in which:
            self.m["rf"] = self.rf().fit(d[NUM + CAT], y)
        if "lgbm" in which:
            self.m["lgbm"] = self.lgbm().fit(self.lgb_frame(d), y)
        if "cb" in which:
            self.m["cb"] = self.cb().fit(d[NUM + CAT], y)
        return self

    def predict(self, d) -> dict[str, np.ndarray]:
        p = {}
        for k, m in self.m.items():
            X = self.lgb_frame(d) if k == "lgbm" else d[NUM + CAT]
            p[k] = m.predict_proba(X)[:, 1]
        if {"lr", "lgbm", "cb"} <= p.keys():
            p["vote"] = (p["lr"] + p["lgbm"] + p["cb"]) / 3
        return p


NAMES = {"rule": "Simple rule", "lr": "Logistic Regression (baseline)", "rf": "Random Forest",
         "lgbm": "LightGBM", "cb": "CatBoost", "vote": "Soft voting ensemble"}


def rule_predict(q, tr, te):
    """Simple rule: threshold the obvious score, threshold chosen on training data (best balanced accuracy)."""
    s_tr, s_te = q["rule_score"](tr).values, q["rule_score"](te).values
    y = tr[q["target"]].values
    cands = np.unique(np.quantile(s_tr, np.linspace(0.02, 0.98, 97)))
    th = cands[np.argmax([balanced_accuracy_score(y, s_tr >= c) for c in cands])]
    return (s_te >= th).astype(int), s_te


def scores(y, p, pred=None):
    pred = (p >= 0.5).astype(int) if pred is None else pred
    out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               f1=f1_score(y, pred), n=int(len(y)))
    try:
        out["auc"] = roc_auc_score(y, p)
    except ValueError:
        out["auc"] = float("nan")
    return out


# ---------------------------------------------------------------- tuning
def tune(df, levels, target, trials_lgbm, trials_cb):
    blocks = [(df[df.t <= s - 4], df[df.t.isin([s, s + 1])]) for s in TUNE_STARTS]
    M = Models(levels)

    def lgb_obj(tr):
        p = dict(n_estimators=tr.suggest_int("n_estimators", 150, 900, step=50),
                 learning_rate=tr.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 num_leaves=tr.suggest_int("num_leaves", 7, 63),
                 min_child_samples=tr.suggest_int("min_child_samples", 20, 200),
                 subsample=tr.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                 colsample_bytree=tr.suggest_float("colsample_bytree", 0.4, 1.0),
                 reg_lambda=tr.suggest_float("reg_lambda", 1e-3, 10, log=True))
        return np.mean([roc_auc_score(b[target], M.lgbm(p).fit(M.lgb_frame(a), a[target]).predict_proba(M.lgb_frame(b))[:, 1])
                        for a, b in blocks])

    def cb_obj(tr):
        p = dict(iterations=tr.suggest_int("iterations", 300, 1000, step=100),
                 learning_rate=tr.suggest_float("learning_rate", 0.02, 0.15, log=True),
                 depth=tr.suggest_int("depth", 4, 8), l2_leaf_reg=tr.suggest_float("l2_leaf_reg", 1, 20, log=True))
        return np.mean([roc_auc_score(b[target], M.cb(p).fit(a[NUM + CAT], a[target]).predict_proba(b[NUM + CAT])[:, 1])
                        for a, b in blocks])

    s1 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    s1.optimize(lgb_obj, n_trials=trials_lgbm)
    s2 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    s2.optimize(cb_obj, n_trials=trials_cb)
    lp = dict(s1.best_params, subsample_freq=1)
    return lp, s2.best_params, dict(lgbm_val_auc=s1.best_value, cb_val_auc=s2.best_value)


# ---------------------------------------------------------------- significance and confidence
def cluster_bootstrap(te, y, p_a, p_b, n=2000):
    """95% CIs, resampling whole areas (an area appears in both test quarters, so rows are not independent)."""
    rng = np.random.default_rng(SEED)
    keys = (te["net_type"] + te["quadkey"]).values
    uniq, inv = np.unique(keys, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    acc, auc_diff = [], []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        acc.append(np.mean((p_a[idx] >= 0.5) == y[idx]))
        auc_diff.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    return dict(accuracy_ci=np.percentile(acc, [2.5, 97.5]).tolist(), auc_gain_vs_lr_ci=np.percentile(auc_diff, [2.5, 97.5]).tolist())


def mcnemar_p(correct_a, correct_b):
    """Exact McNemar test: are the two classifiers' accuracies different?"""
    a_only, b_only = int(np.sum(correct_a & ~correct_b)), int(np.sum(~correct_a & correct_b))
    return float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0


def confidence_table(y, p):
    conf = np.maximum(p, 1 - p)
    band = np.where(conf >= HIGH, "High", np.where(conf >= MEDIUM, "Medium", "Low"))
    rows = []
    for b in ("High", "Medium", "Low"):
        m = band == b
        if m.sum():
            rows.append(dict(band=b, share=float(m.mean()), accuracy=float(np.mean((p[m] >= 0.5) == y[m])),
                             majority_in_band=float(max(y[m].mean(), 1 - y[m].mean())), n=int(m.sum())))
    return rows


def importance(model: lgb.LGBMClassifier, X: pd.DataFrame, k=10):
    contrib = model.predict(X, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=X.columns).sort_values(ascending=False)
    return [dict(feature=f, mean_abs_shap=float(v)) for f, v in imp.head(k).items()]


# ---------------------------------------------------------------- speed range forecast
def quantile_models(d, levels):
    M = Models(levels)
    y = np.log1p(d["future_down_mbps"])
    return {a: lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=500, learning_rate=0.03, num_leaves=31,
                                 min_child_samples=50, random_state=SEED, verbosity=-1).fit(M.lgb_frame(d), y)
            for a in (0.1, 0.5, 0.9)}


def conformal_margin(models, cal, levels, cover=0.8):
    """Conformalized quantile regression: how much to widen the 10-90% range (log scale) to really cover 80%."""
    X = Models(levels).lgb_frame(cal)
    y = np.log1p(cal["future_down_mbps"].values)
    e = np.maximum(models[0.1].predict(X) - y, y - models[0.9].predict(X))
    return float(np.quantile(e, min(1.0, cover * (1 + 1 / len(e)))))


def speed_range(df, levels):
    """Median next-year speed plus an 80% range. Calibration uses only data before the test period."""
    tr, te = df[df.t <= TRAIN_END], df[df.t.isin(TEST_T)]
    margin = conformal_margin(quantile_models(df[df.t <= TRAIN_END - 6], levels), df[df.t.isin([19, 20, 21])], levels)
    qm = quantile_models(tr, levels)
    X = Models(levels).lgb_frame(te)
    lo, mid, hi = (np.expm1(qm[0.1].predict(X) - margin), np.expm1(qm[0.5].predict(X)), np.expm1(qm[0.9].predict(X) + margin))
    truth, now = te["future_down_mbps"].values, te["down_mbps"].values
    growth = np.expm1(np.median(np.log1p(tr["future_down_mbps"]) - np.log1p(tr["down_mbps"])))

    def err(p):
        e = np.abs(p - truth) / truth
        return dict(mae_mbps=float(np.mean(np.abs(p - truth))), within_25pct=float(np.mean(e <= .25)),
                    within_50pct=float(np.mean(e <= .5)))
    return dict(model=err(mid), same_as_now=err(now), now_plus_typical_growth=err(now * (1 + growth)),
                range_coverage=float(np.mean((truth >= lo) & (truth <= hi))), conformal_margin_log=margin,
                range_median_width_ratio=float(np.median(hi / lo)))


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
    print(f"labelled rows {len(df)} | train t<={TRAIN_END} ({quarter_name(TRAIN_END)}): {len(tr)} | "
          f"test t={TEST_T} ({quarter_name(TEST_T[0])}-{quarter_name(TEST_T[1])}): {len(te)}")
    metrics = dict(data=dict(rows=len(df), train_rows=len(tr), test_rows=len(te), features=len(NUM) + len(CAT),
                             train_until=quarter_name(TRAIN_END), test_quarters=[quarter_name(t) for t in TEST_T]),
                   questions={})
    test_preds = te[["net_type", "quadkey", "t", "town", "district", "down_mbps", "future_down_mbps"]].copy()
    deployed = {}

    for key, q in QUESTIONS.items():
        target = q["target"]
        print(f"\n=== {key}: {q['title']} (yes rate {df[target].mean():.2f})")
        lp, cp, tune_info = tune(df, levels, target, args.trials_lgbm, args.trials_cb)
        print("  tuned:", {k: round(v, 3) for k, v in tune_info.items()})

        # rolling backtest
        bt = []
        for s in BACKTEST_STARTS:
            a, b = df[df.t <= s - 4], df[df.t.isin([s, s + 1])]
            p = Models(levels, lp, cp).fit(a, a[target]).predict(b)
            rp, _ = rule_predict(q, a, b)
            row = {"start": quarter_name(s), "n": len(b), "rule": accuracy_score(b[target], rp)}
            for k, v in p.items():
                row[k] = scores(b[target].values, v)["auc"]
                row[k + "_acc"] = scores(b[target].values, v)["accuracy"]
            bt.append(row)
        bt = pd.DataFrame(bt)
        mean_auc = {k: float(bt[k].mean()) for k in ["lr", "rf", "lgbm", "cb", "vote"]}
        # Random Forest is trained for comparison only; the deployed model is chosen among the saved ones
        best = max(["lr", "lgbm", "cb", "vote"], key=lambda k: mean_auc[k])
        print("  backtest mean AUC:", {k: round(v, 3) for k, v in mean_auc.items()}, "-> deploy", best)

        # held-out test
        y = te[target].values.astype(int)
        M = Models(levels, lp, cp).fit(tr, tr[target])
        p = M.predict(te)
        rp, rs = rule_predict(q, tr, te)
        table = {"rule": scores(y, rs, rp), "majority": dict(accuracy=float(max(y.mean(), 1 - y.mean())))}
        for k, v in p.items():
            table[k] = scores(y, v)
        pb = p[best]
        corr_best, corr_rule, corr_lr = (pb >= .5) == y, rp == y, (p["lr"] >= .5) == y
        sig = dict(
            mcnemar_vs_rule_p=mcnemar_p(corr_best, corr_rule),
            mcnemar_vs_lr_p=mcnemar_p(corr_best, corr_lr),
            binomial_vs_majority_p=float(binomtest(int(corr_best.sum()), len(y), table["majority"]["accuracy"],
                                                   alternative="greater").pvalue),
            backtest_wins_vs_lr=int((bt[best] > bt["lr"]).sum()), backtest_blocks=len(bt),
            sign_test_vs_lr_p=float(binomtest(int((bt[best] > bt["lr"]).sum()), len(bt), 0.5, alternative="greater").pvalue)
            if best != "lr" else None,
            **cluster_bootstrap(te, y, pb, p["lr"]))
        conf = confidence_table(y, pb)
        extra = {}
        if key == "slowest20":
            order_m, order_r = np.argsort(-pb), np.argsort(-rs)
            extra["priority_precision"] = {str(k): dict(model=float(y[order_m[:k]].mean()), rule=float(y[order_r[:k]].mean()),
                                                        random=float(y.mean())) for k in (100, 300, 600)}
        imp = importance(M.m["lgbm"], M.lgb_frame(te))
        print(f"  test: rule acc {table['rule']['accuracy']:.3f} | LR acc {table['lr']['accuracy']:.3f} auc {table['lr']['auc']:.3f}"
              f" | {best} acc {table[best]['accuracy']:.3f} auc {table[best]['auc']:.3f} | McNemar vs rule p={sig['mcnemar_vs_rule_p']:.2g}")
        for c in conf:
            print(f"  {c['band']:6s} {c['share']:.0%} of areas, {c['accuracy']:.1%} right (majority in band {c['majority_in_band']:.1%})")
        test_preds[f"p_{key}"] = pb
        test_preds[f"y_{key}"] = y
        test_preds[f"p_{key}_lr"] = p["lr"]

        # final models on all labelled data, for the forecasts
        F = Models(levels, lp, cp).fit(df, df[target], which=("lr", "lgbm", "cb"))
        F.m["lgbm"].booster_.save_model(str(MODELS / f"{key}_lgbm.txt"))
        F.m["cb"].save_model(str(MODELS / f"{key}_catboost.cbm"))
        joblib.dump(F.m["lr"], MODELS / f"{key}_lr.joblib")
        deployed[key] = best

        metrics["questions"][key] = dict(
            title=q["title"], rule=q["rule"], yes_rate_test=float(y.mean()), deployed=deployed[key],
            deployed_name=NAMES[deployed[key]], tuned=dict(lgbm=lp, catboost=cp, **tune_info),
            backtest=bt.round(4).to_dict(orient="records"), backtest_mean_auc=mean_auc,
            test={NAMES.get(k, k): v for k, v in table.items()}, significance=sig, confidence=conf,
            top_features=imp, **extra)

    print("\n=== rough speed forecast (quantile LightGBM)")
    metrics["speed_range"] = speed_range(df, levels)
    print(json.dumps(metrics["speed_range"], indent=1))
    # final quantile models on all data; margin from the most recent calibration (fit t <= 21, calibrate t = 25, 26)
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
