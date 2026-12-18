"""Aggregate every evaluation file into reports/evaluation_report.md.

Only numbers computed from eval/results/*.jsonl and eval/human_ratings.csv are
written. Sections whose inputs do not exist yet say so instead of guessing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from .checks import allowed_numbers, misattributed_numbers, numbers_with_decimals, supported
from .judge import CRITERIA
from .run import RES, load_jsonl

HUMAN = Path("eval/human_ratings.csv")


def ci(x, n_boot=2000, seed=0):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def fmt(t, pct=True):
    m, lo, hi = t
    if np.isnan(m):
        return "n/a"
    return f"{m:.1%} [{lo:.1%}, {hi:.1%}]" if pct else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def auto_table(variant: str) -> tuple[dict, pd.DataFrame] | None:
    rows = load_jsonl(RES / f"answers_{variant}.jsonl")
    if not rows:
        return None
    recs = []
    for r in rows:
        c = r["checks"]
        if not c.get("parsed"):
            recs.append({"case_id": r["case_id"], "parsed": False, "seconds": r["seconds"]})
            continue
        recs.append({"case_id": r["case_id"], "parsed": True, "band_correct": c["band_correct"],
                     "factor_coverage": c["factor_coverage"], "direction_accuracy": c["direction_accuracy"],
                     "n_numbers": c["n_numbers"], "n_halluc": len(c["hallucinated_numbers"]),
                     "any_halluc": len(c["hallucinated_numbers"]) > 0, "unknown_feat": len(c["unknown_features"]) > 0,
                     "protected": c["protected_mention"], "seconds": r["seconds"],
                     "completion_tokens": r["usage"].get("completion_tokens")})
    d = pd.DataFrame(recs)
    ok = d[d.parsed]
    s = {
        "n": len(d), "parsed": ci(d.parsed.astype(float)),
        "band_correct": ci(ok.band_correct.astype(float)),
        "factor_coverage": ci(ok.factor_coverage),
        "direction_accuracy": ci(ok.direction_accuracy.dropna()),
        "answers_with_hallucinated_number": ci(ok.any_halluc.astype(float)),
        "number_hallucination_rate": (float(ok.n_halluc.sum() / max(1, ok.n_numbers.sum())), np.nan, np.nan),
        "unknown_feature_rate": ci(ok.unknown_feat.astype(float)),
        "protected_mention": ci(ok.protected.astype(float)),
        "median_seconds": float(d.seconds.median()),
        "model": rows[0].get("model"),
    }
    return s, d


def judge_table(variant: str) -> pd.DataFrame | None:
    rows = load_jsonl(RES / f"judge_{variant}.jsonl")
    rows = [r for r in rows if r.get("scores")]
    if not rows:
        return None
    return pd.DataFrame([{"case_id": r["case_id"], **{k: r["scores"][k] for k in CRITERIA},
                          "n_errors": len(r["scores"]["errors"]), "judge_model": r["model"]} for r in rows])


def main() -> None:
    out = ["# RiskLens: assistant evaluation report", "",
           "All figures below are computed by `python -m risklens.evals.report` from the files in `eval/results/`. "
           "Intervals are 95% bootstrap intervals over test cases.", ""]
    summary: dict = {}
    autos = {}
    for v in ("rag", "no_rag"):
        t = auto_table(v)
        if t:
            autos[v] = t
    if autos:
        out += ["## Automatic checks", "",
                "| metric | " + " | ".join(autos) + " |", "|---|" + "---|" * len(autos)]
        labels = [("n", "cases", None), ("parsed", "valid JSON", True), ("band_correct", "risk band correct", True),
                  ("factor_coverage", "top-3 reason codes covered", True),
                  ("direction_accuracy", "factor direction correct", True),
                  ("answers_with_hallucinated_number", "answers with >= 1 unsupported number", True),
                  ("number_hallucination_rate", "unsupported numbers / all numbers", True),
                  ("unknown_feature_rate", "answers citing a feature not in the fact sheet", True),
                  ("protected_mention", "answers mentioning a protected attribute", True),
                  ("median_seconds", "median seconds per answer (CPU)", None)]
        for key, lab, pct in labels:
            cells = []
            for v, (s, _) in autos.items():
                val = s[key]
                if pct is None:
                    cells.append(f"{val:.0f}" if isinstance(val, (int, float)) else str(val))
                elif key == "number_hallucination_rate":
                    cells.append(f"{val[0]:.1%}")
                else:
                    cells.append(fmt(val))
            out.append(f"| {lab} | " + " | ".join(cells) + " |")
        out.append("")
        out.append("Assistant model: " + ", ".join(f"{v}: `{s['model']}`" for v, (s, _) in autos.items()) + "")
        out.append("")
        summary["automatic"] = {v: s for v, (s, _) in autos.items()}

    judges = {v: judge_table(v) for v in ("rag", "no_rag", "rag_ctx")}
    judges = {v: j for v, j in judges.items() if j is not None}
    if judges:
        out += ["## LLM-as-judge (rubric 1 to 5)", "",
                "| criterion | " + " | ".join(judges) + " |", "|---|" + "---|" * len(judges)]
        for k in CRITERIA:
            out.append(f"| {k} | " + " | ".join(fmt(ci(j[k]), pct=False) for j in judges.values()) + " |")
        out.append(f"| cases judged | " + " | ".join(str(len(j)) for j in judges.values()) + " |")
        out.append("")
        out.append("Judge model: " + ", ".join(f"`{j.judge_model.iloc[0]}`" for j in judges.values()) + "")
        out.append("")
        if "rag_ctx" in judges:
            out += ["`rag_ctx` re-judges the same RAG answers with the retrieved documentation added to the judge's "
                    "input (`run judge --with-context`); `rag` and `no_rag` give the judge the fact sheet only.", ""]
        summary["judge"] = {v: {k: ci(j[k]) for k in CRITERIA} | {"n": len(j)} for v, j in judges.items()}
        if "rag" in judges and "rag" in autos:
            m = judges["rag"].merge(autos["rag"][1], on="case_id")
            if m["faithfulness"].nunique() > 1 and m["n_halluc"].nunique() > 1:
                rho, p = spearmanr(m["faithfulness"], m["n_halluc"])
            else:
                rho, p = float("nan"), float("nan")
            if np.isnan(rho):
                txt = (f"Spearman correlation between judge faithfulness and the number of unsupported numbers "
                       f"(rag, n={len(m)}): not defined, because the number check found {int(m['n_halluc'].sum())} "
                       "unsupported numbers in total, so one of the two series is constant.")
            else:
                txt = (f"Spearman correlation between judge faithfulness and the number of unsupported numbers "
                       f"(rag, n={len(m)}): {rho:.2f} (p={p:.3f}). A negative value means the judge penalises "
                       "the answers the number check flags.")
            out += ["### Does the judge agree with the automatic checks?", "", txt, ""]
            summary["judge_vs_checks_spearman"] = {"rho": rho, "p": p, "n": len(m)}

    # Attribution: a real number quoted for the wrong feature passes the plain number check.
    doc = Path("docs/model_documentation.md")
    if doc.exists() and autos:
        from ..modeldoc import chunks
        sections = {c["title"].replace("Characteristic ", "", 1): c["text"] for c in chunks(doc.read_text())
                    if c["title"].startswith("Characteristic ")}
        facts_by = {c["case_id"]: c["facts"] for c in load_jsonl(Path("eval/cases.jsonl"))}
        out += ["### Are the numbers attributed to the right feature?", "",
                "A number in a factor's evidence must come from that factor's own fact-sheet entries, the "
                "documentation section on that factor, or the applicant-level figures.", "",
                "| | " + " | ".join(autos) + " |", "|---|" + "---|" * len(autos)]
        att = {}
        for v in autos:
            rs = [r for r in load_jsonl(RES / f"answers_{v}.jsonl") if r["answer"]]
            mis = [misattributed_numbers(r["answer"], facts_by[r["case_id"]], sections) for r in rs]
            att[v] = {"answers": len(rs), "answers_with_misattributed": sum(bool(m) for m in mis),
                      "misattributed_numbers": sum(len(m) for m in mis),
                      "examples": [m[0] | {"case_id": r["case_id"]} for r, m in zip(rs, mis) if m][:5]}
        out.append("| answers with a number attributed to the wrong feature | "
                   + " | ".join(f"{a['answers_with_misattributed']} of {a['answers']}" for a in att.values()) + " |")
        out.append("| misattributed numbers | " + " | ".join(str(a["misattributed_numbers"]) for a in att.values()) + " |")
        out.append("")
        for v, a in att.items():
            for ex in a["examples"][:3]:
                out.append(f"- {v} {ex['case_id']}: `{ex['feature']}` evidence \"{ex['evidence']}\" "
                           f"quotes {ex['number']:g}, which is not one of that feature's figures.")
        out.append("")
        summary["attribution"] = {v: {k: a[k] for k in ("answers", "answers_with_misattributed", "misattributed_numbers")}
                                  for v, a in att.items()}
        if "rag" in att and "rag_ctx" in judges:
            rs = [r for r in load_jsonl(RES / "answers_rag.jsonl") if r["answer"]]
            bad = {r["case_id"] for r in rs if misattributed_numbers(r["answer"], facts_by[r["case_id"]], sections)}
            jc = judges["rag_ctx"].set_index("case_id").faithfulness
            jb, jg = jc[jc.index.isin(bad)], jc[~jc.index.isin(bad)]
            if len(jb) and len(jg):
                out += [f"The judge that sees the retrieved documentation agrees: it scores faithfulness below 5 on "
                        f"{(jb < 5).sum()} of the {len(jb)} answers with a misattributed number (mean {jb.mean():.2f}) "
                        f"and on {(jg < 5).sum()} of the other {len(jg)} (mean {jg.mean():.2f}).", ""]
                summary["attribution"]["rag_ctx_judge"] = {"flagged_misattributed": int((jb < 5).sum()), "n_misattributed": len(jb),
                    "mean_misattributed": float(jb.mean()), "flagged_other": int((jg < 5).sum()), "n_other": len(jg),
                    "mean_other": float(jg.mean())}

    # The judge sees the fact sheet only, not the retrieved documentation. Count the
    # numbers it calls unsupported that are in fact in the context the assistant was given.
    jr = load_jsonl(RES / "judge_rag.jsonl")
    if jr:
        ans = {r["case_id"]: r for r in load_jsonl(RES / "answers_rag.jsonl")}
        facts = {c["case_id"]: c["facts"] for c in load_jsonl(Path("eval/cases.jsonl"))}
        n_flag = n_ctx = cases_ctx = 0
        for r in jr:
            a = ans.get(r["case_id"])
            if not a or not r.get("scores"):
                continue
            fact_nums = allowed_numbers(facts[r["case_id"]])
            ctx_nums = allowed_numbers({}, a.get("context_text", ""))
            hit = False
            for e in r["scores"].get("errors", []):
                for x, nd in numbers_with_decimals(e):
                    if supported(x, fact_nums, nd):
                        continue
                    n_flag += 1
                    if supported(x, ctx_nums, nd):
                        n_ctx += 1
                        hit = True
            cases_ctx += hit
        out += ["### Judge blind spot: numbers from the documentation", "",
                f"The judge sees the fact sheet but not the retrieved documentation. Of the {n_flag} numbers in its "
                f"error notes that are not in the fact sheet, {n_ctx} appear in the documentation the assistant "
                f"retrieved ({cases_ctx} of {len(jr)} answers), so those are judge false positives, not hallucinations.", ""]
        summary["judge_flags_context_numbers"] = {"numbers_not_in_facts": n_flag, "in_context": n_ctx,
                                                  "answers": cases_ctx, "n": len(jr)}

    pert = [r for r in load_jsonl(RES / "judge_perturbed.jsonl") if r.get("scores")]
    if pert and "rag" in judges:
        base = judges["rag"].set_index("case_id")
        rows = [(r["case_id"], r["injected"], base.at[r["case_id"], "faithfulness"], r["scores"]["faithfulness"],
                 base.at[r["case_id"], "n_errors"], len(r["scores"]["errors"]))
                for r in pert if r.get("variant", "rag") == "rag" and r["case_id"] in base.index]
        d = pd.DataFrame(rows, columns=["case_id", "injected", "before", "after", "err_before", "err_after"])
        d["detected"] = (d.after < d.before) | (d.err_after > d.err_before)
        out += ["## Judge sanity test (injected errors)", "",
                f"One known error (a flipped direction on a factor the assistant had right, or a wrong "
                f"value for the top reason code) was injected into {len(d)} answers and the judge scored them again.", "",
                f"- detected (faithfulness lower or more errors listed): {d.detected.mean():.0%}",
                f"- faithfulness lower: {(d.after < d.before).mean():.0%}; "
                f"{(d.before == 1).sum()} answers were already at 1 and could not drop",
                f"- mean faithfulness {d.before.mean():.2f} before vs {d.after.mean():.2f} after",
                f"- detection by type: " + ", ".join(
                    f"{t}: {g.detected.mean():.0%} (n={len(g)})"
                    for t, g in d.assign(t=d.injected.str.split(" ").str[0]).groupby("t")), ""]
        summary["perturbation"] = {"n": len(d), "detected": float(d.detected.mean()),
                                   "faithfulness_lower": float((d.after < d.before).mean()),
                                   "before": float(d.before.mean()), "after": float(d.after.mean())}

    if HUMAN.exists() and "rag" in judges:
        h = pd.read_csv(HUMAN).dropna(subset=CRITERIA, how="all")
        if len(h):
            m = h.merge(judges["rag"], on="case_id", suffixes=("_human", "_judge"))
            out += ["## Judge vs human ratings", "", f"Cases rated by a human: {len(m)}.", "",
                    "| criterion | exact agreement | within 1 point | quadratic weighted kappa | Spearman |",
                    "|---|---|---|---|---|"]
            hum = {}
            for k in CRITERIA:
                mk = m.dropna(subset=[f"{k}_human", f"{k}_judge"])
                if mk.empty:
                    continue
                a, b = mk[f"{k}_human"].astype(int), mk[f"{k}_judge"].astype(int)
                kappa = cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])
                rho = spearmanr(a, b).correlation if a.nunique() > 1 and b.nunique() > 1 else float("nan")
                out.append(f"| {k} | {(a == b).mean():.0%} | {((a - b).abs() <= 1).mean():.0%} | {kappa:.2f} | {rho:.2f} |")
                hum[k] = {"exact": float((a == b).mean()), "within1": float(((a - b).abs() <= 1).mean()),
                          "kappa_q": float(kappa)}
            out.append("")
            summary["human_agreement"] = hum | {"n": len(m)}
    else:
        out += ["## Judge vs human ratings", "",
                "Pending: no human ratings yet. Rate the cases in `eval/human_ratings.csv` "
                "(or in the Streamlit app, tab Rate answers) and rerun this report.", ""]

    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation_report.md").write_text("\n".join(out))
    Path("reports/evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(out))


if __name__ == "__main__":
    main()
