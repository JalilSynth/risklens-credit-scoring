"""Build the test set: hold-out applicants with their expected answer.

Cases are stratified over scorecard score deciles so every risk band is
represented. The expected answer is derived from the models, not written by
hand: risk band, the top reason codes, and the expected direction of every
factor (scorecard: sign of the bin's WoE; SHAP-only factors: sign of SHAP).

    python -m risklens.evals.cases --n 50 --out eval/cases.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..service import RiskLens


def expected(f: dict, k_reason: int = 3) -> dict:
    # Direction ground truth: the scorecard bin's WoE sign; for features only in
    # SHAP, the SHAP sign. Features where the two models disagree are not judged.
    sc_dir = {g["feature"]: g["effect_vs_average"] for g in f["scorecard_reason_codes"]
              if g["effect_vs_average"] != "average"}
    shap_dir = {g["feature"]: "increases_risk" for g in f["shap_raises_risk"]}
    shap_dir |= {g["feature"]: "decreases_risk" for g in f["shap_lowers_risk"]}
    exp_dir = {}
    for k in set(sc_dir) | set(shap_dir):
        a, b = sc_dir.get(k), shap_dir.get(k)
        if a and b and a != b:
            continue
        exp_dir[k] = a or b
    lowers: dict[str, str] = {}
    return {
        "risk_band": f["risk_band"],
        "key_factors": [g["feature"] for g in f["scorecard_reason_codes"][:k_reason]],
        "expected_direction": exp_dir,
        "mitigating_factors": lowers,
        "allowed_features": sorted({g["feature"] for g in f["scorecard_reason_codes"]}
                                   | {g["feature"] for g in f["shap_raises_risk"]}
                                   | {g["feature"] for g in f["shap_lowers_risk"]}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--doc", default="docs/model_documentation.md")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="eval/cases.jsonl")
    a = ap.parse_args()
    rl = RiskLens(a.artifacts, a.doc)
    preds = rl.preds.copy()
    preds["decile"] = pd.qcut(preds["score"].rank(method="first"), 10, labels=False)
    rng = np.random.default_rng(a.seed)
    sizes = [len(c) for c in np.array_split(np.arange(a.n), 10)]
    ids = []
    for d in range(10):
        pool = preds.index[preds.decile == d].to_numpy()
        ids += list(rng.choice(pool, sizes[d], replace=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for i, aid in enumerate(ids):
            f = rl.facts(int(aid))
            fh.write(json.dumps({"case_id": f"c{i:03d}", "applicant_id": int(aid), "facts": f,
                                 "expected": expected(f)}) + "\n")
    print(f"wrote {len(ids)} cases to {a.out}")


if __name__ == "__main__":
    main()
