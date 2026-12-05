"""How well do the models do on town centres, the only areas the app shows?

Each town is represented by its centre area: the area nearest the town's point (see geo.town_centres).
This script checks two things on the same held-out test quarters as src/train.py:
  1. the deployed models (trained on every area) scored on town-centre areas only;
  2. the same model types retrained on town-centre areas only (about 2,800 training rows instead of 18,000).
Retraining on centres alone did not beat the deployed models, so the deployed models are kept.

Input : data/processed/network_future_lk.parquet, report/test_predictions.parquet
Output: report/centre_metrics.json
Usage : python src/town_centres.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from geo import town_centres
from train import NAMES, QUESTIONS, REPORT, TEST_T, TRAIN_END, Models, load


def score(y, p) -> dict:
    return dict(accuracy=float(accuracy_score(y, p >= .5)), auc=float(roc_auc_score(y, p)))


def main() -> None:
    df, levels = load()
    centre = town_centres(df, by=("net_type", "town", "t"))
    tr, te = centre[centre.t <= TRAIN_END], centre[centre.t.isin(TEST_T)]
    dep = pd.read_parquet(REPORT / "test_predictions.parquet")
    te = te.merge(dep[["net_type", "quadkey", "t"] + [f"p_{k}" for k in QUESTIONS]], on=["net_type", "quadkey", "t"])
    out = dict(train_rows=len(tr), test_rows=len(te), all_area_train_rows=int((df.t <= TRAIN_END).sum()),
               all_area_test_rows=len(dep), questions={})
    for k, q in QUESTIONS.items():
        y_tr, y_te = tr[q["target"]].values, te[q["target"]].values
        p = Models(levels).fit(tr, y_tr, kinds=("lr", "lgbm", "cb")).predict(te)
        p["vote"] = (p["lr"] + p["lgbm"] + p["cb"]) / 3
        res = {"Deployed model (trained on all areas)": score(y_te, te[f"p_{k}"].values)}
        res.update({f"{NAMES[m] if m in NAMES else 'Soft voting ensemble'} (centres only)": score(y_te, v) for m, v in p.items()})
        out["questions"][k] = res
        print(k, {m: f"{r['accuracy']:.3f} / {r['auc']:.3f}" for m, r in res.items()}, flush=True)
    json.dump(out, open(REPORT / "centre_metrics.json", "w"), indent=1)
    print(f"saved {REPORT / 'centre_metrics.json'}: {len(te)} town-centre test rows")


if __name__ == "__main__":
    np.random.seed(0)
    main()
