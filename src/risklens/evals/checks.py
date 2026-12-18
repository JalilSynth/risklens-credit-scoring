"""Automatic checks of an answer against its fact sheet. No LLM involved.

- band_correct: risk band equals the scorecard band.
- factor_coverage: share of the top-3 reason codes the answer mentions.
- direction_accuracy: among the structured factors with a known expected
  direction (scorecard: WoE sign of the applicant's bin; SHAP-only: SHAP
  sign), share with the right one.
- unknown_features: factors named that are not in the fact sheet.
- numbers: every number in the answer is matched against the numbers of the
  fact sheet and of the retrieved documentation. Unmatched numbers count as
  hallucinated. Percent forms (0.385 vs 38.5%), rounding to the decimals
  written in the answer and k/M suffixes are accepted. Signs are ignored here
  (directions are checked separately).
- protected_mention: the answer mentions gender/sex.
"""
from __future__ import annotations

import json
import re

NUM = re.compile(r"(?<![A-Za-z_\d.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*([kKmM](?![a-zA-Z]))?")
LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")
PROTECTED = re.compile(r"\b(gender|sex|male|female|woman|man|men|women|code_gender)\b", re.I)


def numbers_with_decimals(text: str) -> list[tuple[float, int]]:
    """(value, decimals written) for every number in the text."""
    text = LIST_MARKER.sub(" ", text or "")
    out = []
    for whole, frac, suffix in NUM.findall(text):
        v = float(whole.replace(",", "") + (frac or ""))
        nd = len(frac) - 1 if frac else 0
        if suffix:
            mult = 1e3 if suffix.lower() == "k" else 1e6
            v, nd = v * mult, nd - (3 if mult == 1e3 else 6)
        out.append((v, nd))
    return out


def numbers_in(text: str) -> list[float]:
    return [v for v, _ in numbers_with_decimals(text)]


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


def supported(x: float, allowed: list[float], nd: int | None = None) -> bool:
    """x (written with nd decimals) matches an allowed value, as is, as a
    percentage or as a fraction, within half a unit of its last written digit."""
    x = abs(x)
    if nd is None:
        t = repr(float(x)).rstrip("0").rstrip(".")
        nd = len(t.split(".")[1]) if "." in t else 0
    half = 0.5 * 10 ** (-nd) + 1e-9
    for a in allowed:
        a = abs(a)
        for cand in (a, a * 100, a / 100):
            if abs(x - cand) <= max(half, 0.005 * cand):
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
    found = numbers_with_decimals(text)
    nums = [v for v, _ in found]
    bad = [v for v, nd in found if not supported(v, allowed, nd)]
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


def misattributed_numbers(answer: dict | None, facts: dict, sections: dict[str, str] | None = None) -> list[dict]:
    """Numbers in a factor's evidence that do not belong to that factor.

    The plain number check only asks whether a number exists anywhere in the fact
    sheet or the retrieved text, so a real figure quoted for the wrong feature
    passes it. Here a number in factor F's evidence must come from F's own fact
    sheet entries, from the documentation section on F, or from the applicant-level
    figures (score, PDs, portfolio default rate, band limits).
    """
    if not answer:
        return []
    sections = sections or {}
    glob = {k: v for k, v in facts.items()
            if k not in ("scorecard_reason_codes", "shap_raises_risk", "shap_lowers_risk")}
    rows = facts.get("scorecard_reason_codes", []) + facts.get("shap_raises_risk", []) + facts.get("shap_lowers_risk", [])
    out = []
    for f in answer.get("factors", []):
        feat = f.get("feature", "")
        own = [r for r in rows if r.get("feature") == feat]
        allowed = allowed_numbers({"g": glob, "own": own}, sections.get(feat, "") + " " + feat)
        for x, nd in numbers_with_decimals(f.get("evidence", "")):
            if not supported(x, allowed, nd):
                out.append({"feature": feat, "number": x, "evidence": f.get("evidence", "")})
    return out
