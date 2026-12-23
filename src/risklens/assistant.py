"""The credit decision explainer.

Input: the applicant's fact sheet (facts.py) plus retrieved sections of the
model documentation (rag.py). Output: structured JSON, so the evaluation can
check band, factors and directions without parsing free text.
"""
from __future__ import annotations

import json

from .llm import LLM
from .rag import Retriever

SYSTEM = """You are RiskLens, an assistant that explains credit scoring decisions to a credit analyst.
Rules:
1. Use ONLY the numbers in the FACT SHEET and the DOCUMENTATION. Never compute, estimate or invent new numbers.
   When you quote a number, copy it exactly as written there.
2. The scorecard is the decision model. Explain the score with its reason codes (largest points_lost first),
   and use the SHAP values of the LightGBM challenger as a second opinion.
3. For every factor say whether it increases or decreases the risk of default. For scorecard factors use effect_vs_average;
   for SHAP factors, positive shap_logodds increases risk and negative decreases it.
4. Never mention gender or other protected attributes. Do not give financial advice or promise approval.
5. Be concise and plain: the analyst reads this in under a minute."""

SCHEMA = {
    "type": "object",
    "properties": {
        "risk_band": {"type": "string", "enum": ["low", "moderate", "high", "very high"]},
        "summary": {"type": "string"},
        "factors": {
            "type": "array", "minItems": 2, "maxItems": 6,
            "items": {
                "type": "object",
                "properties": {
                    "feature": {"type": "string"},
                    "effect": {"type": "string", "enum": ["increases_risk", "decreases_risk"]},
                    "evidence": {"type": "string"},
                },
                "required": ["feature", "effect", "evidence"],
            },
        },
        "explanation": {"type": "string"},
        "recommend_human_review": {"type": "boolean"},
    },
    "required": ["risk_band", "summary", "factors", "explanation", "recommend_human_review"],
}


def retrieval_query(facts: dict) -> tuple[str, list[str]]:
    feats = [g["feature"] for g in facts["scorecard_reason_codes"][:3]]
    q = "reason code points lost " + " ".join(feats) + " " + " ".join(g["feature"] for g in facts["shap_raises_risk"][:2])
    return q, feats


def build_messages(facts: dict, context: list[dict] | None) -> list[dict]:
    user = "FACT SHEET (JSON):\n" + json.dumps(facts, separators=(",", ":"))
    if context:
        user += "\n\nDOCUMENTATION:\n" + "\n\n".join(f"### {c['title']}\n{c['text']}" for c in context)
    user += ("\n\nExplain why this applicant got this score. Return JSON with risk_band, summary (one sentence), "
             "factors (3 to 5 items: feature name exactly as in the fact sheet, effect, evidence of at most 15 words "
             "quoting the numbers), explanation (at most 70 words) and recommend_human_review.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def explain(facts: dict, llm: LLM, retriever: Retriever | None = None, k: int = 4) -> dict:
    context = None
    if retriever is not None:
        q, must = retrieval_query(facts)
        context = retriever.search(q, k=k, must=must)
    answer, raw = llm.chat_json(build_messages(facts, context), SCHEMA, max_tokens=700)
    return {"answer": answer, "raw_text": raw["text"], "seconds": raw["seconds"], "usage": raw["usage"],
            "model": raw["model"], "context_titles": [c["title"] for c in context or []],
            "context_text": "\n".join(c["text"] for c in context or [])}


def explain_guarded(facts: dict, llm: LLM, retriever: Retriever | None = None, *,
                    categories: dict[str, set[str]] | None = None, sections: dict[str, str] | None = None,
                    k: int = 4) -> dict:
    """``explain`` with the runtime controls of guard.py. Use this for live answers;
    the evaluation calls ``explain`` so that it measures the raw model."""
    from .guard import guard_answer, sanitize_facts
    safe, changed = sanitize_facts(facts, categories or {})
    res = explain(safe, llm, retriever, k=k)
    res["raw_answer"] = res["answer"]
    if res["answer"]:
        res["answer"], res["guard_issues"] = guard_answer(res["answer"], facts, sections, changed)
    else:
        res["guard_issues"] = ["no parsable answer"]
    return res
