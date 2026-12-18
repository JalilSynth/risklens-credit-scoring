"""LightGBM challenger model and SHAP explanations."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from .data import CATEGORICAL, NUMERIC

# Close to the settings that worked best in public Home Credit solutions:
# shallow trees, low feature fraction, some L2 (NoxMoon, deepsense.ai write-ups).
PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=32, max_depth=8, min_child_samples=100,
              subsample=0.85, subsample_freq=1, colsample_bytree=0.4, reg_lambda=5.0, min_split_gain=0.02,
              n_estimators=10000, n_jobs=4, verbose=-1)


def to_matrix(df: pd.DataFrame, categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict]:
    X = df[NUMERIC + CATEGORICAL].copy()
    if categories is None:
        categories = {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype("string"), categories=categories[c])
    return X, categories


def fit_lgbm(train: pd.DataFrame, y: pd.Series, seed: int = 42) -> tuple[lgb.LGBMClassifier, dict]:
    X, cats = to_matrix(train)
    rng = np.random.default_rng(seed)
    val = rng.random(len(X)) < 0.15  # early stopping set carved from train only
    model = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    model.fit(X[~val], y[~val], eval_set=[(X[val], y[val])], eval_metric="auc",
              callbacks=[lgb.early_stopping(200, verbose=False)])
    return model, cats


def shap_frame(model: lgb.LGBMClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values in log-odds of default (positive = raises risk)."""
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return pd.DataFrame(sv, columns=X.columns, index=X.index)
