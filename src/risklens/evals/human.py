"""Create the human rating sheet: a random sample of rag answers to score with
the same rubric as the judge. The person rating does not see the judge scores.

    python -m risklens.evals.human --n 20
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from .judge import CRITERIA
from .run import RES, load_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    ids = sorted(r["case_id"] for r in load_jsonl(RES / "answers_rag.jsonl") if r["answer"])
    random.Random(a.seed).shuffle(ids)
    p = Path("eval/human_ratings.csv")
    if p.exists():
        print(f"{p} exists, not overwriting")
        return
    pd.DataFrame({"case_id": sorted(ids[: a.n]), **{k: [None] * min(a.n, len(ids)) for k in CRITERIA},
                  "notes": [""] * min(a.n, len(ids))}).to_csv(p, index=False)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
