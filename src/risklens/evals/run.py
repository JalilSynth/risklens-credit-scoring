"""Run the assistant over the test set, then the checks and the judge.

    python -m risklens.evals.run generate --variant rag      # facts + retrieved docs
    python -m risklens.evals.run generate --variant no_rag   # facts only (ablation)
    python -m risklens.evals.run judge --variant rag         # needs RISKLENS_JUDGE_URL
    python -m risklens.evals.run perturb                     # judge sanity test

Every step appends to eval/results/*.jsonl and skips cases already done, so a
long CPU run can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

from ..assistant import explain
from ..llm import LLM
from ..modeldoc import chunks
from ..rag import Retriever
from .checks import check
from .judge import judge

RES = Path("eval/results")


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def done_ids(p: Path) -> set[str]:
    return {r["case_id"] for r in load_jsonl(p)}


def judge_llm() -> LLM:
    return LLM(base_url=os.getenv("RISKLENS_JUDGE_URL", "http://localhost:8082/v1"),
               model=os.getenv("RISKLENS_JUDGE_MODEL", "gemma4-12b"),
               api_key=os.getenv("RISKLENS_JUDGE_KEY"))


def generate(cases: list[dict], variant: str, doc: str, limit: int | None) -> None:
    out = RES / f"answers_{variant}.jsonl"
    seen = done_ids(out)
    llm = LLM()
    retriever = Retriever(chunks(Path(doc).read_text())) if variant == "rag" else None
    todo = [c for c in cases if c["case_id"] not in seen][:limit]
    for c in todo:
        res = explain(c["facts"], llm, retriever)
        res["checks"] = check(res["answer"], c["facts"], c["expected"], res["context_text"])
        rec = {"case_id": c["case_id"], "variant": variant, **res}
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(c["case_id"], res["seconds"], "s", json.dumps({k: v for k, v in res["checks"].items()
                                                              if k in ("band_correct", "factor_coverage", "hallucinated_numbers")}), flush=True)


def run_judge(cases: list[dict], variant: str, limit: int | None, with_context: bool = False) -> None:
    src = RES / f"answers_{variant}.jsonl"
    out = RES / f"judge_{variant}{'_ctx' if with_context else ''}.jsonl"
    seen = done_ids(out)
    facts = {c["case_id"]: c["facts"] for c in cases}
    llm = judge_llm()
    todo = [r for r in load_jsonl(src) if r["case_id"] not in seen and r["answer"]][:limit]
    for r in todo:
        j = judge(facts[r["case_id"]], r["answer"], llm, r.get("context_text") if with_context else None)
        with open(out, "a") as fh:
            fh.write(json.dumps({"case_id": r["case_id"], "variant": variant + ("_ctx" if with_context else ""), **j}) + "\n")
        print(r["case_id"], j["seconds"], "s", j["scores"], flush=True)


def _flip(e: str) -> str:
    return "decreases_risk" if e == "increases_risk" else "increases_risk"


def corrupt(answer: dict, facts: dict, expected: dict, rng: random.Random) -> tuple[dict, str]:
    """Inject one known error: a flipped direction or a wrong value.

    Only factors whose direction already matches the expected one are flipped, so
    the injection always turns a correct statement into a wrong one.
    """
    a = copy.deepcopy(answer)
    exp = expected.get("expected_direction", {})
    flippable = [f for f in a.get("factors", []) if exp.get(f.get("feature")) == f.get("effect")]
    g = facts["scorecard_reason_codes"][0]
    v = g["applicant_value"]
    can_value = isinstance(v, (int, float)) and not isinstance(v, bool) and v
    if flippable and (rng.random() < 0.5 or not can_value):
        f = rng.choice(flippable)
        f["effect"] = _flip(f["effect"])
        return a, f"flipped direction of {f['feature']}"
    if can_value:
        wrong = round(v * 3.7, 3)
        for key in ("explanation", "summary"):
            a[key] = a.get(key, "") + f" The applicant's {g['feature']} is {wrong}."
        return a, f"wrong value {wrong} for {g['feature']}"
    return a, ""


def perturb(cases: list[dict], variant: str, n: int, seed: int = 3) -> None:
    """Judge sanity test: same answers, before and after injecting one error."""
    src = {r["case_id"]: r for r in load_jsonl(RES / f"answers_{variant}.jsonl") if r["answer"]}
    out = RES / "judge_perturbed.jsonl"
    seen = {(r["case_id"], r.get("variant", "rag")) for r in load_jsonl(out)} if out.exists() else set()
    by_id = {c["case_id"]: c for c in cases}
    llm = judge_llm()
    for cid in sorted(src)[:n]:
        if (cid, variant) in seen:
            continue
        rng = random.Random(f"{seed}-{cid}")  # per case, so resuming gives the same injection
        bad, what = corrupt(src[cid]["answer"], by_id[cid]["facts"], by_id[cid]["expected"], rng)
        if not what:
            continue
        j = judge(by_id[cid]["facts"], bad, llm)
        with open(out, "a") as fh:
            fh.write(json.dumps({"case_id": cid, "variant": variant, "injected": what, **j}) + "\n")
        print(cid, what, j["scores"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "judge", "perturb"])
    ap.add_argument("--variant", default="rag", choices=["rag", "no_rag"])
    ap.add_argument("--cases", default="eval/cases.jsonl")
    ap.add_argument("--doc", default="docs/model_documentation.md")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--n-perturb", type=int, default=20)
    ap.add_argument("--with-context", action="store_true", help="judge also sees the retrieved documentation")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    cases = load_jsonl(Path(a.cases))
    if a.step == "generate":
        generate(cases, a.variant, a.doc, a.limit)
    elif a.step == "judge":
        run_judge(cases, a.variant, a.limit, a.with_context)
    else:
        perturb(cases, a.variant, a.n_perturb)


if __name__ == "__main__":
    main()
