"""Train the scorecard and the LightGBM challenger, write every artifact.

    python -m risklens.train --features data/features/applicant_features.csv --out artifacts
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import metrics
from .binning import iv_table
from .data import CATEGORICAL, ID, NUMERIC, TARGET, load_features, split
from .ml import fit_lgbm, shap_frame, to_matrix
from .scorecard import fit_scorecard


def decile_table(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Bad rate per score decile (decile 1 = riskiest)."""
    q = pd.qcut(pd.Series(score).rank(method="first"), 10, labels=False)
    d = pd.DataFrame({"decile": q + 1, "y": y, "score": score})  # q=0: lowest score = riskiest
    return (d.groupby("decile").agg(n=("y", "size"), bads=("y", "sum"), min_score=("score", "min"),
                                    max_score=("score", "max")).assign(bad_rate=lambda t: t.bads / t.n)
            .sort_index().reset_index())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/applicant_features.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_features(a.features)
    train, test = split(df)
    ytr, yte = train[TARGET].astype(int), test[TARGET].astype(int)
    info = {"n_train": len(train), "n_test": len(test), "bad_rate_train": float(ytr.mean()),
            "bad_rate_test": float(yte.mean()), "features_csv": str(a.features)}

    t0 = time.time()
    sc = fit_scorecard(train, ytr, NUMERIC, CATEGORICAL)
    info["scorecard_fit_seconds"] = round(time.time() - t0, 1)
    p_sc = sc.predict_proba(test)

    t0 = time.time()
    model, cats = fit_lgbm(train, ytr)
    info["lgbm_fit_seconds"] = round(time.time() - t0, 1)
    info["lgbm_best_iteration"] = int(model.best_iteration_ or model.n_estimators)
    Xte, _ = to_matrix(test, cats)
    p_ml = model.predict_proba(Xte)[:, 1]

    res = {
        "scorecard": {**metrics.summary(yte, p_sc), "ci95": metrics.bootstrap_ci(yte, p_sc, a.n_boot)},
        "lightgbm": {**metrics.summary(yte, p_ml), "ci95": metrics.bootstrap_ci(yte, p_ml, a.n_boot)},
        "lgbm_minus_scorecard_auc": metrics.paired_auc_diff(yte, p_sc, p_ml, a.n_boot),
        "scorecard_train": metrics.summary(ytr, sc.predict_proba(train)),
        "data": info,
        "scorecard_variables": sc.selected,
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    iv_table(sc.binnings).to_csv(out / "iv_table.csv", index=False)
    pd.concat([b.table() for b in sc.binnings.values()]).to_csv(out / "binning_tables.csv", index=False)
    sc.points_table().to_csv(out / "points_table.csv", index=False)
    (out / "scorecard.json").write_text(sc.to_json())
    pd.Series(sc.dropped, name="reason").rename_axis("variable").to_csv(out / "dropped_variables.csv")
    joblib.dump({"scorecard": sc, "lgbm": model, "categories": cats}, out / "models.joblib")

    pts = sc.score(test)
    decile_table(yte.to_numpy(), pts["score"].to_numpy()).to_csv(out / "deciles_scorecard.csv", index=False)
    sv = shap_frame(model, Xte)
    preds = pd.DataFrame({ID: test[ID], TARGET: yte, "pd_scorecard": p_sc, "pd_lgbm": p_ml,
                          "score": pts["score"].round(1)})
    preds.to_csv(out / "test_predictions.csv", index=False)
    sv.insert(0, ID, test[ID].to_numpy())
    sv.to_parquet(out / "test_shap.parquet", index=False)
    test.to_parquet(out / "test_features.parquet", index=False)
    print(json.dumps({k: {m: round(v, 4) for m, v in res[k].items() if m != "ci95"}
                      for k in ("scorecard", "lightgbm")}, indent=1))
    print("vars:", sc.selected)


if __name__ == "__main__":
    main()
