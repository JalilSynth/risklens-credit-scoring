"""Fact sheet for one applicant: everything the assistant is allowed to say.

The scorecard is the decision model (points, band, reason codes). LightGBM is
the challenger; its SHAP values are given as a second, independent view.
All numbers are rounded here, once, so the evaluation can check that every
number in an answer comes from this sheet or from the retrieved documents.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .dictionary import describe, family

BANDS = [  # (name, upper PD bound) on the scorecard probability of default
    ("low", 0.04), ("moderate", 0.08), ("high", 0.16), ("very high", 1.01),
]


def band(pd_: float) -> str:
    for name, ub in BANDS:
        if pd_ < ub:
            return name
    return BANDS[-1][0]


def r(v, nd=3):
    """Round for display: None for missing, 3 significant digits otherwise."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (str, np.str_)):
        return str(v)
    v = float(v)
    if v == 0:
        return 0
    if abs(v) >= 1000:
        return round(v)
    digits = nd - int(math.floor(math.log10(abs(v)))) - 1
    out = round(v, max(digits, 0))
    return int(out) if float(out).is_integer() and abs(v) >= 10 else out


def fact_sheet(row: pd.Series, score_row: pd.Series, reasons: list[dict], shap_row: pd.Series,
               pd_sc: float, pd_ml: float, base_rate: float, n_shap: int = 4) -> dict:
    sv = shap_row.drop(labels=["sk_id_curr"], errors="ignore").astype(float)
    up = sv.sort_values(ascending=False)
    raise_ = [k for k, v in up.items() if v > 0][:n_shap]
    lower = [k for k, v in up.sort_values().items() if v < 0][:2]

    def val(k):
        return r(row.get(k)) if k in row.index else None

    return {
        "applicant_id": int(row["sk_id_curr"]),
        "score": r(score_row["score"]),
        "pd_scorecard": r(pd_sc),
        "pd_lightgbm": r(pd_ml),
        "risk_band": band(pd_sc),
        "portfolio_default_rate": r(base_rate),
        "band_definition": {n: f"PD < {ub:.0%}" if ub <= 1 else "PD >= 16%" for n, ub in BANDS},
        "scorecard_reason_codes": [
            {"feature": g["variable"], "description": describe(g["variable"]), "family": family(g["variable"]),
             "applicant_value": val(g["variable"]), "bin": g["bin"],
             "points": r(g["points"]), "max_points": r(g["max_points"]), "points_lost": r(g["shortfall"]),
             "bin_woe": r(g["woe"]),
             # WoE < 0: the applicant's bin defaults more often than the average applicant
             "effect_vs_average": ("increases_risk" if g["woe"] < 0 else
                                   "decreases_risk" if g["woe"] > 0 else "average")}
            for g in reasons
        ],
        "shap_raises_risk": [
            {"feature": k, "description": describe(k), "applicant_value": val(k), "shap_logodds": r(sv[k])}
            for k in raise_
        ],
        "shap_lowers_risk": [
            {"feature": k, "description": describe(k), "applicant_value": val(k), "shap_logodds": r(sv[k])}
            for k in lower
        ],
    }
