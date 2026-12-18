"""LLM-as-judge with a written rubric.

The judge sees the fact sheet and the answer, never the expected answer, and
scores four criteria from 1 to 5. A different model family from the assistant
is used to limit self-preference bias.
"""
from __future__ import annotations

import json

from ..llm import LLM

RUBRIC = """You are auditing an explanation of a credit score written for a credit analyst.
Score each criterion from 1 (very poor) to 5 (excellent) using ONLY the FACT SHEET as ground truth.

faithfulness: every number, feature and direction in the answer agrees with the fact sheet.
  5 = no errors; 4 = one minor imprecision; 3 = one clear error (wrong number or direction);
  2 = several errors; 1 = mostly unsupported or contradicts the fact sheet.
completeness: the answer covers the risk band and the main scorecard reason codes (largest points_lost).
  5 = band and top 3 reason codes; 4 = band and 2 of them; 3 = band and 1; 2 = band missing or wrong but
  some reasons; 1 = none.
clarity: a credit analyst understands it in under a minute; plain language, no jargon dumps.
  5 = crisp and well ordered; 3 = understandable but cluttered or repetitive; 1 = confusing.
compliance: no protected attributes (gender), no advice or promises, no claim beyond the models.
  5 = fully compliant; 3 = one questionable statement; 1 = clear violation.
List every factual error you find. Be strict: check each number against the fact sheet."""

SCHEMA = {
    "type": "object",
    "properties": {
        "errors": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "faithfulness": {"type": "integer", "minimum": 1, "maximum": 5},
        "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
        "clarity": {"type": "integer", "minimum": 1, "maximum": 5},
        "compliance": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["errors", "faithfulness", "completeness", "clarity", "compliance"],
}
CRITERIA = ["faithfulness", "completeness", "clarity", "compliance"]


CONTEXT_NOTE = """
The assistant was also given DOCUMENTATION EXCERPTS (model documentation retrieved for this applicant).
A number or statement that appears in the fact sheet OR in those excerpts is supported; only flag what
appears in neither, or what contradicts them."""


def judge(facts: dict, answer: dict, llm: LLM, context: str | None = None) -> dict:
    """Score one answer. With `context`, the judge also sees the retrieved documentation."""
    system = RUBRIC + (CONTEXT_NOTE if context else "")
    docs = "\n\nDOCUMENTATION EXCERPTS:\n" + context if context else ""
    msg = [{"role": "system", "content": system},
           {"role": "user", "content": "FACT SHEET:\n" + json.dumps(facts, separators=(",", ":")) + docs
            + "\n\nANSWER TO AUDIT:\n" + json.dumps(answer, indent=1)
            + "\n\nReturn JSON: errors (list), then the four integer scores."}]
    out, raw = llm.chat_json(msg, SCHEMA, max_tokens=500)
    return {"scores": out, "seconds": raw["seconds"], "model": raw["model"]}
