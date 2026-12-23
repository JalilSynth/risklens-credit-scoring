"""Write the model documentation (the RAG corpus) from the training artifacts.

Output: docs/model_documentation.md, one '## ' section per chunk. Every number
in it comes from artifacts/, so the assistant can quote it and the evaluation
can verify it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import EXCLUDED
from .dictionary import describe, family
from .facts import BANDS, r

STATIC = """## Purpose and scope
RiskLens estimates the probability that a consumer loan applicant will have payment difficulties
(the target as Home Credit defines it, with X and Y left undisclosed by the data provider: a payment more than X days late on at least one of the first Y installments).
The scorecard is the decision model. LightGBM is a challenger used for benchmarking and as a
second explanation (SHAP). The assistant explains a decision; it never changes it.

## How to read a reason code
Every scorecard characteristic gives points; the total is the score. Higher score means lower risk.
A reason code is a characteristic where the applicant got fewer points than the best possible
attribute of that characteristic. "points_lost" = best attainable points minus the applicant's points.
The characteristics with the largest points lost are the main reasons for a low score.
effect_vs_average tells whether the applicant's bin is riskier (WoE < 0, increases_risk) or safer
(WoE > 0, decreases_risk) than the average applicant. A characteristic can lose points against the best
bin and still be safer than average.

## How to read SHAP values
SHAP values come from the LightGBM challenger and are in log-odds of default.
Positive SHAP raises the estimated risk, negative SHAP lowers it. They are additive: the sum of all
SHAP values plus the model base value gives the challenger's log-odds for that applicant.
SHAP shows association inside the model, not causation.

## Weight of Evidence and Information Value
WoE of a bin = ln(share of all good applicants in the bin / share of all bad applicants in the bin).
Positive WoE means the bin is safer than average, negative WoE riskier than average.
Information Value (IV) = sum over bins of (share good - share bad) x WoE.
Rule of thumb: IV < 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, 0.3-0.5 strong, > 0.5 check for leakage.

## Fairness and excluded attributes
Gender (code_gender) is never a model input and must not be used to explain a decision.
Explanations must not mention gender, age discrimination or any protected attribute as a reason
beyond what the model actually uses. Age enters only as a scorecard characteristic.

## Limitations
Home Credit has no application date, so validation uses a stratified random hold-out, not an
out-of-time sample. Population drift is not measured. External scores (ext_source_1..3) are
opaque third-party scores. Explanations describe the model, not the applicant's true creditworthiness.

## What the assistant must not do
Do not invent numbers. Do not promise approval or give financial advice. Do not cite features that are
not in the fact sheet. Recommend human review for borderline cases.
"""


def build(artifacts: Path) -> str:
    m = json.loads((artifacts / "metrics.json").read_text())
    sc = json.loads((artifacts / "scorecard.json").read_text())
    iv = pd.read_csv(artifacts / "iv_table.csv")
    pts = pd.read_csv(artifacts / "points_table.csv")
    dropped = pd.read_csv(artifacts / "dropped_variables.csv")
    d = m["data"]
    out = ["# RiskLens model documentation", ""]
    out.append("## Data and validation\n"
               f"Training applicants: {d['n_train']:,}; hold-out applicants: {d['n_test']:,}. "
               f"Default rate: {d['bad_rate_train']:.2%} in training and {d['bad_rate_test']:.2%} in the hold-out. "
               "Features are built in Hive on HDFS from five Home Credit tables (application, bureau, "
               "bureau balance, previous applications, installments).\n")
    s, g = m["scorecard"], m["lightgbm"]
    out.append("## Model performance on the hold-out\n"
               f"Scorecard: AUC {s['auc']:.3f}, Gini {s['gini']:.3f}, KS {s['ks']:.3f}. "
               f"LightGBM challenger: AUC {g['auc']:.3f}, Gini {g['gini']:.3f}, KS {g['ks']:.3f}.\n")
    out.append("## Score scaling and risk bands\n"
               f"Points scale: {sc['base_score']:.0f} points at good:bad odds of {sc['base_odds']:.0f}:1, "
               f"and {sc['pdo']:.0f} more points double the odds. Risk bands on the scorecard PD: "
               + "; ".join(f"{n}: PD < {ub:.0%}" if ub <= 1 else f"{n}: PD >= {BANDS[-2][1]:.0%}" for n, ub in BANDS)
               + ".\n")
    out.append(STATIC)
    out.append("## Variable selection\n"
               f"Candidates with IV below 0.02 were dropped, then of every pair of WoE columns correlated above 0.7 "
               f"the one with lower IV was dropped, then characteristics with a coefficient of the wrong sign. "
               f"Selected characteristics ({len(sc['selected'])}): " + ", ".join(sc["selected"]) + ". "
               f"Excluded by policy: {', '.join(EXCLUDED)}. "
               f"Dropped: {len(dropped)} candidates.\n")
    for v in sc["selected"]:
        t = pts[pts.variable == v]
        ivv = float(iv.loc[iv.variable == v, "iv"].iloc[0])
        lines = [f"## Characteristic {v}",
                 f"{describe(v)}. Family: {family(v)}. Information Value {r(ivv)}. "
                 f"Coefficient {r(sc['coefs'][v])}. Points range {r(t.points.min())} to {r(t.points.max())}.",
                 "Bins (bin: points, default rate, share of applicants):"]
        n_tot = t.n.sum()
        for row in t.itertuples():
            lines.append(f"- {row.bin}: {r(row.points)} points, default rate {row.bad_rate:.1%}, {row.n / n_tot:.1%} of applicants")
        out.append("\n".join(lines) + "\n")
    return "\n".join(out)


def chunks(markdown: str) -> list[dict]:
    parts = markdown.split("\n## ")
    res = []
    for p in parts[1:]:
        title, _, body = p.partition("\n")
        res.append({"title": title.strip(), "text": f"{title.strip()}\n{body.strip()}"})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="docs/model_documentation.md")
    a = ap.parse_args()
    md = build(Path(a.artifacts))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    from .guard import write_pin
    h = write_pin(a.out)  # the app refuses the file if it changes after this
    print(f"wrote {a.out}: {len(chunks(md))} sections, sha256 {h[:12]} pinned")


if __name__ == "__main__":
    main()
