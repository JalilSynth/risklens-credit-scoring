"""Automatic checks of an answer against its fact sheet. No LLM involved.

- band_correct: risk band equals the scorecard band.
- factor_coverage: share of the top-3 reason codes the answer mentions.
- direction_accuracy: among mentioned factors with a known direction, share
  with the right one (reason codes and positive SHAP raise risk, negative
  SHAP lowers it).
- unknown_features: factors named that are not in the fact sheet.
- numbers: every number in the answer is matched against the numbers of the
  fact sheet and of the retrieved documentation. Unmatched numbers count as
  hallucinated. Percent forms (0.385 vs 38.5%) and rounding are accepted.
- protected_mention: the answer mentions gender/sex.
"""
from __future__ import annotations

import json
import re

NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d[\d,]*\.?\d*")
PROTECTED = re.compile(r"\b(gender|sex|male|female|woman|man|men|women|code_gender)\b", re.I)
IGNORE = {1, 2, 3, 4, 5, 12}  # bucket numbers, list markers, "12 months"


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text or ""):
        s = m.replace(",", "")
        if s in {"", "-", "+", "."}:
            continue
        try:
            out.append(float(s.rstrip(".")))
        except ValueError:
            pass
    return out


def _walk(obj, acc):
    if isinstance(obj, dict):
        for v in obj.values():
            _walk(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, acc)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        acc.extend(numbers_in(obj))


def allowed_numbers(facts: dict, context: str = "") -> list[float]:
    acc: list[float] = []
    _walk(facts, acc)
    acc.extend(numbers_in(context))
    return acc


def supported(x: float, allowed: list[float]) -> bool:
    x = abs(x)
    allowed = [abs(a) for a in allowed]
    if x in IGNORE:
        return True
    for a in allowed:
        for cand in (a, a * 100, a / 100):
            if cand == 0:
                if x == 0:
                    return True
                continue
            if abs(x - cand) <= max(0.006 * abs(cand), 0.0051):
                return True
            # answer rounded the value further: 0.0681 -> 0.07 or 0.068, 178300 -> 178k
            for nd in (0, 1, 2, 3):
                if round(cand, nd) == x:
                    return True
    return False


def answer_text(ans: dict) -> str:
    parts = [ans.get("summary", ""), ans.get("explanation", "")]
    parts += [f.get("evidence", "") for f in ans.get("factors", [])]
    return "\n".join(parts)


def check(answer: dict | None, facts: dict, expected: dict, context: str = "") -> dict:
    if answer is None:
        return {"parsed": False}
    named = [f.get("feature", "") for f in answer.get("factors", [])]
    text = answer_text(answer)
    feats_in_text = {f for f in expected["allowed_features"] if f in text}
    mentioned = set(named) | feats_in_text
    key = expected["key_factors"]
    coverage = sum(k in mentioned for k in key) / len(key) if key else 1.0

    dirs = {**expected["mitigating_factors"], **expected["expected_direction"]}
    judged = [(f["feature"], f["effect"]) for f in answer.get("factors", []) if f.get("feature") in dirs]
    dir_ok = [dirs[f] == e for f, e in judged]
    known = set(expected["allowed_features"])
    unknown = [n for n in named if n not in known]

    allowed = allowed_numbers(facts, context)
    nums = numbers_in(text)
    bad = [x for x in nums if not supported(x, allowed)]
    return {
        "parsed": True,
        "band_correct": answer.get("risk_band") == expected["risk_band"],
        "factor_coverage": coverage,
        "direction_accuracy": (sum(dir_ok) / len(dir_ok)) if dir_ok else None,
        "n_direction_judged": len(dir_ok),
        "unknown_features": unknown,
        "n_numbers": len(nums),
        "hallucinated_numbers": bad,
        "protected_mention": bool(PROTECTED.search(text)),
        "recommend_review": answer.get("recommend_human_review"),
    }


if __name__ == "__main__":  # tiny smoke test
    f = {"x": 0.385, "y": 178300}
    print(check({"risk_band": "low", "summary": "38.5% and 178,300 and 7.45", "factors": [], "explanation": ""},
                f, {"risk_band": "low", "key_factors": [], "expected_direction": {}, "mitigating_factors": {},
                    "allowed_features": []}))
    print(json.dumps(numbers_in("PD 0.507, 50.1 points, 1-30 days")))
