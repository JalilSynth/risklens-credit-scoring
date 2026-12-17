"""Export WoE-transformed train/test sets for the SAS replication (sas/)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .data import ID, TARGET, load_features, split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/applicant_features.csv")
    ap.add_argument("--artifacts", default="artifacts")
    a = ap.parse_args()
    m = joblib.load(Path(a.artifacts) / "models.joblib")
    sc = m["scorecard"]
    train, test = split(load_features(a.features))
    out = Path(a.artifacts) / "sas"
    out.mkdir(parents=True, exist_ok=True)
    for name, d in (("train", train), ("test", test)):
        w = sc.woe_frame(d).round(6)
        w.columns = [f"w_{c}"[:32] for c in w.columns]  # SAS names max 32 chars
        w.insert(0, TARGET, d[TARGET].astype(int))
        w.insert(0, ID, d[ID])
        w.to_csv(out / f"{name}_woe.csv", index=False)
    py = {"intercept": sc.intercept, **{f"w_{k}"[:32]: v for k, v in sc.coefs.items()}}
    (out / "python_coefficients.json").write_text(json.dumps(py, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
