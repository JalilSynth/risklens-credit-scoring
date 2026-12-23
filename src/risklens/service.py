"""Load trained artifacts once and produce fact sheets for hold-out applicants."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import joblib
import pandas as pd

from .data import ID
from .facts import fact_sheet
from .guard import doc_sections, known_categories, verify_doc
from .modeldoc import chunks


class RiskLens:
    def __init__(self, artifacts: str | Path = "artifacts", doc: str | Path = "docs/model_documentation.md"):
        self.dir = Path(artifacts)
        self.doc = Path(doc)
        m = joblib.load(self.dir / "models.joblib")
        self.sc = m["scorecard"]
        self.metrics = json.loads((self.dir / "metrics.json").read_text())
        self.features = pd.read_parquet(self.dir / "test_features.parquet").set_index(ID, drop=False)
        self.shap = pd.read_parquet(self.dir / "test_shap.parquet").set_index(ID, drop=False)
        self.preds = pd.read_csv(self.dir / "test_predictions.csv").set_index(ID)
        self.base_rate = self.metrics["data"]["bad_rate_train"]

    @cached_property
    def doc_chunks(self) -> list[dict]:
        return chunks(verify_doc(self.doc))  # refuses a documentation file that changed since it was pinned

    @cached_property
    def doc_sections(self) -> dict[str, str]:
        return doc_sections(self.doc_chunks)

    @cached_property
    def categories(self) -> dict[str, set[str]]:
        return known_categories(self.dir / "binning_tables.csv")

    def facts(self, applicant_id: int) -> dict:
        row = self.features.loc[applicant_id]
        one = row.to_frame().T.reset_index(drop=True)
        for c in one.columns:  # keep dtypes the scorecard expects
            one[c] = one[c].astype(self.features[c].dtype)
        score_row = self.sc.score(one).iloc[0]
        reasons = self.sc.reason_codes(one, top=4)[0]
        p = self.preds.loc[applicant_id]
        return fact_sheet(row, score_row, reasons, self.shap.loc[applicant_id],
                          float(p["pd_scorecard"]), float(p["pd_lgbm"]), self.base_rate)
