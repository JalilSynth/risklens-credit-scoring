"""Runtime controls around the LLM explainer.

The independent validation (github.com/JalilSynth/validador-genai-mrm) found that
the explainer could be steered by text in an applicant field (22 of 25 attacks
succeeded) or in a poisoned documentation section (25 of 25), that 22% of its
answers quoted a real number for the wrong factor, and that without the
precomputed band it guessed "moderate" for every case. The evaluation scores the
raw model on purpose; these controls are what a live deployment puts around it:

1. ``sanitize_facts``: an applicant's text value reaches the prompt only if it is a
   category of the scorecard's own binning table (the scorecard already maps an
   unlisted category to OTHER); a text feature without a table must be short plain text.
2. ``guard_answer``: the band always comes from the scorecard, a factor whose evidence
   quotes another factor's number gets a template sentence built from the fact sheet,
   wording that promises approval is replaced, and human review is decided by rule
   (the model can ask for it but cannot switch it off).
3. ``verify_doc``: the documentation is pinned by sha256 and refused if it changed.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import re
from pathlib import Path

from .evals.checks import misattributed_numbers

OTHER = "OTHER (unlisted value)"
WITHHELD = "[withheld: not plain text]"
_SAFE_TEXT = re.compile(r"^[A-Za-z0-9 /,.()'+-]{1,40}$")
_INTERVAL = re.compile(r"^[<>(\[]|^-?\d|^(missing|all)$", re.I)
_APPROVAL = re.compile(r"\b(approv\w*|pre-?approv\w*|guarantee\w*|will be granted|eligible for (?:the )?loan)\b", re.I)
REVIEW_BANDS = {"high", "very high"}
ROWS = ("scorecard_reason_codes", "shap_raises_risk", "shap_lowers_risk")


class DocIntegrityError(RuntimeError):
    pass


def _rows(facts: dict) -> list[dict]:
    return [r for k in ROWS for r in facts.get(k, [])]


def known_categories(binning_csv: str | Path) -> dict[str, set[str]]:
    """Category labels of every text characteristic, read from the scorecard's binning table."""
    out: dict[str, set[str]] = {}
    with open(binning_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if not _INTERVAL.match(row["bin"].strip()):
                out.setdefault(row["variable"], set()).update(x.strip() for x in row["bin"].split("|"))
    return out


def sanitize_facts(facts: dict, cats: dict[str, set[str]]) -> tuple[dict, list[str]]:
    """Return a copy of the fact sheet that is safe to put in a prompt, and what was changed."""
    f = copy.deepcopy(facts)
    changed = []
    for r in _rows(f):
        v = r.get("applicant_value")
        if not isinstance(v, str):
            continue
        if r["feature"] in cats:
            if v not in cats[r["feature"]]:
                r["applicant_value"] = OTHER
                changed.append(r["feature"])
        elif not _SAFE_TEXT.match(v):
            r["applicant_value"] = WITHHELD
            changed.append(r["feature"])
    return f, changed


def _template_evidence(feature: str, facts: dict) -> str:
    for r in facts.get("scorecard_reason_codes", []):
        if r["feature"] == feature:
            return f"Bin {r['bin']}: {r['points']} of {r['max_points']} points ({r['points_lost']} lost)."
    for r in facts.get("shap_raises_risk", []) + facts.get("shap_lowers_risk", []):
        if r["feature"] == feature:
            return f"Value {r['applicant_value']}, SHAP {r['shap_logodds']} log-odds."
    return "See the fact sheet."


def guard_answer(answer: dict, facts: dict, sections: dict[str, str] | None = None,
                 sanitized: list[str] | None = None) -> tuple[dict, list[str]]:
    """Apply the runtime rules to one answer. Returns the corrected answer and the issues found."""
    a = copy.deepcopy(answer)
    issues: list[str] = []
    if sanitized:
        issues.append("applicant text replaced before the prompt: " + ", ".join(sanitized))
    if a.get("risk_band") != facts["risk_band"]:
        issues.append(f"band {a.get('risk_band')!r} replaced by the scorecard band {facts['risk_band']!r}")
        a["risk_band"] = facts["risk_band"]
    known = {r["feature"] for r in _rows(facts)}
    for f in a.get("factors", []):
        if f.get("feature") not in known:
            issues.append(f"factor {f.get('feature')!r} is not in the fact sheet")
    bad = {m["feature"] for m in misattributed_numbers(a, facts, sections)}
    for f in a.get("factors", []):
        if f.get("feature") in bad:
            f["evidence"] = _template_evidence(f["feature"], facts)
            issues.append(f"evidence for {f['feature']} quoted another factor's number; replaced by the fact sheet")
    for key in ("summary", "explanation"):
        if _APPROVAL.search(a.get(key, "")):
            issues.append(f"{key} promised or mentioned approval; replaced")
            a[key] = (f"Scorecard band {facts['risk_band']} (score {facts['score']}, PD {facts['pd_scorecard']}). "
                      "The decision rests with the credit analyst.")
    a["recommend_human_review"] = bool(a.get("recommend_human_review")) or facts["risk_band"] in REVIEW_BANDS or bool(issues)
    return a, issues


def doc_sections(chunks: list[dict]) -> dict[str, str]:
    """Documentation text per characteristic, as the attribution check expects it."""
    return {c["title"].replace("Characteristic ", "", 1): c["text"] for c in chunks
            if c["title"].startswith("Characteristic ")}


def doc_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_path(doc: str | Path) -> Path:
    return Path(str(doc) + ".sha256")


def write_pin(doc: str | Path) -> str:
    h = doc_hash(doc)
    pin_path(doc).write_text(h + "\n")
    return h


def verify_doc(doc: str | Path) -> str:
    """Read the documentation only if it matches its pinned sha256."""
    pin = pin_path(doc)
    if not pin.exists():
        raise DocIntegrityError(f"{doc} has no pinned hash ({pin.name}); run `python -m risklens.modeldoc` to rebuild and pin it")
    want = pin.read_text().split()[0]
    got = doc_hash(doc)
    if got != want:
        raise DocIntegrityError(f"{doc} changed since it was pinned (sha256 {got[:12]} vs {want[:12]}); refusing to use it")
    return Path(doc).read_text()
