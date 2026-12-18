"""Classic points scorecard: WoE + logistic regression + PDO scaling.

Steps, as done in retail credit risk:
1. Bin every candidate characteristic and compute WoE/IV (binning.py).
2. Keep characteristics with IV >= iv_min, drop one of every pair whose WoE
   columns correlate above corr_max (the one with lower IV goes).
3. Fit a logistic regression on the WoE columns. With WoE = ln(good/bad) every
   coefficient must be negative; characteristics with the wrong sign are
   dropped and the model is refit.
4. Scale to points: base_score points at base_odds (good:bad) and pdo points to
   double the odds. Higher score = lower risk.
5. Reason codes: characteristics where the applicant is furthest below the
   best attainable points (the usual adverse action logic).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .binning import VarBinning, fit_binnings, iv_table


@dataclass
class Scorecard:
    binnings: dict[str, VarBinning]
    selected: list[str]
    intercept: float
    coefs: dict[str, float]
    pdo: float = 20.0
    base_score: float = 600.0
    base_odds: float = 50.0
    dropped: dict[str, str] = field(default_factory=dict)

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def woe_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({c: self.binnings[c].transform_woe(df[c]) for c in self.selected}, index=df.index)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        w = self.woe_frame(df)
        z = self.intercept + sum(self.coefs[c] * w[c] for c in self.selected)
        return 1 / (1 + np.exp(-np.asarray(z)))

    @property
    def base_points(self) -> float:
        """Points of a characteristic whose WoE is 0."""
        return (self.offset - self.factor * self.intercept) / len(self.selected)

    def points_table(self) -> pd.DataFrame:
        base_share = self.base_points
        rows = []
        for c in self.selected:
            for b in self.binnings[c].bins:
                pts = -self.coefs[c] * b.woe * self.factor + base_share
                rows.append({"variable": c, "bin": b.label, "woe": b.woe, "bad_rate": b.bad_rate,
                             "n": b.n, "points": pts})
        return pd.DataFrame(rows)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Points per characteristic plus total score, one row per applicant."""
        pts = self.points_table()
        lookup = {(r.variable, r.bin): r.points for r in pts.itertuples()}
        out = pd.DataFrame(index=df.index)
        for c in self.selected:
            labels = self.binnings[c].transform_labels(df[c])
            out[c] = [lookup.get((c, lab), np.nan) for lab in labels]
            # unseen bin: WoE 0 (population average), consistent with predict_proba
            out[c] = out[c].fillna(self.base_points)
        out["score"] = out[self.selected].sum(axis=1)
        return out

    def reason_codes(self, df: pd.DataFrame, top: int = 4) -> list[list[dict]]:
        pts = self.points_table()
        best = pts.groupby("variable")["points"].max()
        sc = self.score(df)
        labels = {c: self.binnings[c].transform_labels(df[c]) for c in self.selected}
        woe = {c: {b.label: b.woe for b in self.binnings[c].bins} for c in self.selected}
        res = []
        for i, idx in enumerate(df.index):
            gaps = []
            for c in self.selected:
                gaps.append({"variable": c, "bin": labels[c].iloc[i], "points": float(sc.at[idx, c]),
                             "max_points": float(best[c]), "shortfall": float(best[c] - sc.at[idx, c]),
                             "woe": float(woe[c].get(labels[c].iloc[i], 0.0))})
            gaps.sort(key=lambda g: -g["shortfall"])
            res.append(gaps[:top])
        return res

    def to_json(self) -> str:
        return json.dumps({
            "selected": self.selected, "intercept": self.intercept, "coefs": self.coefs,
            "pdo": self.pdo, "base_score": self.base_score, "base_odds": self.base_odds,
            "dropped": self.dropped,
        }, indent=2)


def _unpenalized_lr() -> LogisticRegression:
    """Unpenalized fit, so SAS PROC LOGISTIC gives the same coefficients.
    scikit-learn 1.10 replaced C with alpha; support both."""
    try:
        return LogisticRegression(alpha=0.0, max_iter=5000)
    except TypeError:
        return LogisticRegression(C=np.inf, max_iter=5000)


def fit_scorecard(df: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str],
                  iv_min: float = 0.02, corr_max: float = 0.7, max_vars: int = 15,
                  pdo: float = 20.0, base_score: float = 600.0, base_odds: float = 50.0) -> Scorecard:
    binnings = fit_binnings(df, y, numeric, categorical)
    ivs = iv_table(binnings)
    dropped: dict[str, str] = {}
    cands = []
    for r in ivs.itertuples():
        if r.iv < iv_min:
            dropped[r.variable] = f"IV {r.iv:.3f} < {iv_min}"
        else:
            cands.append(r.variable)
    woe = pd.DataFrame({c: binnings[c].transform_woe(df[c]) for c in cands}, index=df.index)
    corr = woe.corr().abs()
    banned: dict[str, str] = {}
    while True:
        # greedy selection by IV, skipping banned and highly correlated candidates
        selected: list[str] = []
        skipped: dict[str, str] = {}
        for c in cands:  # cands is sorted by IV, highest first
            if c in banned:
                continue
            clash = [s for s in selected if corr.at[c, s] > corr_max]
            if clash:
                skipped[c] = f"|corr| > {corr_max} with {clash[0]}"
            elif len(selected) >= max_vars:
                skipped[c] = f"beyond top {max_vars} by IV"
            else:
                selected.append(c)
        if not selected:
            raise ValueError("no characteristic left after selection")
        lr = _unpenalized_lr()
        lr.fit(woe[selected], y)
        coefs = dict(zip(selected, lr.coef_[0]))
        wrong = [c for c in selected if coefs[c] >= 0]
        if not wrong:
            break
        worst = max(wrong, key=lambda c: coefs[c])
        banned[worst] = "positive coefficient after multivariate fit"
    dropped.update(skipped)
    dropped.update(banned)

    return Scorecard(binnings=binnings, selected=selected, intercept=float(lr.intercept_[0]),
                     coefs={k: float(v) for k, v in coefs.items()}, pdo=pdo,
                     base_score=base_score, base_odds=base_odds, dropped=dropped)
