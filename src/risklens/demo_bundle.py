"""Write the small demo/ bundle the Streamlit app ships with.

Keeps every evaluated case plus a random sample of the hold-out, so the
public app runs without the 300k-row Kaggle data or the full artifacts.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from .data import ID

COPY = ["metrics.json", "iv_table.csv", "points_table.csv", "deciles_scorecard.csv", "scorecard.json",
        "dropped_variables.csv", "binning_tables.csv", "models.joblib"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--cases", default="eval/cases.jsonl")
    ap.add_argument("--out", default="demo")
    ap.add_argument("--n", type=int, default=1500)
    a = ap.parse_args()
    src, out = Path(a.artifacts), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        shutil.copy(src / f, out / f)
    shutil.copy("docs/model_documentation.md", out / "model_documentation.md")
    shutil.copy("docs/model_documentation.md.sha256", out / "model_documentation.md.sha256")
    keep = set()
    if Path(a.cases).exists():
        keep = {json.loads(x)["applicant_id"] for x in Path(a.cases).read_text().splitlines() if x.strip()}
    preds = pd.read_csv(src / "test_predictions.csv")
    sample = set(preds[ID].sample(min(a.n, len(preds)), random_state=0)) | keep
    preds[preds[ID].isin(sample)].to_csv(out / "test_predictions.csv", index=False)
    for f in ("test_features.parquet", "test_shap.parquet"):
        d = pd.read_parquet(src / f)
        d[d[ID].isin(sample)].to_parquet(out / f, index=False)
    print(f"demo bundle: {len(sample)} applicants -> {out}")


if __name__ == "__main__":
    main()
